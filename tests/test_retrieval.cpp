// Checks the retrieval parts that need no model:
//   the keyword tokenizer (c++ / c# / .net / node.js / ci/cd stay whole), BM25 ranking
//   and length normalisation, the index staying right through add / replace / remove,
//   the candidate's name being taken out of the query, Reciprocal Rank Fusion against
//   hand-computed numbers, and search_batch giving what a loop of search() gives.
//
//   make test_retrieval
#include "../bm25.h"
#include "../vector_store.h"
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

static int passed = 0, failed = 0;
static void check(const char *name, bool ok, const std::string &detail = "") {
    printf("  %s  %s%s%s\n", ok ? "ok  " : "FAIL", name, detail.empty() ? "" : "   ", detail.c_str());
    (ok ? passed : failed)++;
}

typedef std::vector<std::string> Words;
static std::string show(const Words &w) {
    std::string s = "[";
    for (size_t i = 0; i < w.size(); i++) s += (i ? " " : "") + w[i];
    return s + "]";
}
static void tokens(const char *name, const std::string &text, const Words &want) {
    Words got = keyword_tokens(text);
    check(name, got == want, got == want ? "" : "got " + show(got) + ", wanted " + show(want));
}
static bool has(const Words &w, const std::string &x) {
    for (const std::string &s : w) if (s == x) return true;
    return false;
}
static Words ids(const std::vector<std::pair<std::string, float>> &hits) {
    Words w;
    for (const auto &h : hits) w.push_back(h.first);
    return w;
}

static void test_tokenizer() {
    printf("tokenizer\n");
    tokens("c++ and c# stay whole", "C++, C# and C.", {"c++", "c#", "c"});
    tokens(".net and node.js stay whole", "Built with .NET and Node.js.", {"built", ".net", "node.js"});
    tokens("ci/cd is one name", "CI/CD pipelines, UI/UX, I/O", {"ci/cd", "pipeline", "ui/ux", "i/o"});
    tokens("a slash between longer words splits", "Python/Java, C++/C#", {"python", "java", "c++", "c#"});
    tokens("stopwords are dropped", "The owner of a team and the plan", {"owner", "team", "plan"});
    tokens("punctuation", "(React); \"Go\" - Rust! e.g. it's 5+ years, #1", {"react", "go", "rust", "5", "year", "1"});
    tokens("plural s only where safe", "systems drivers class status redis AWS iOS", {"system", "driver", "class", "status", "redis", "aws", "ios"});
    tokens("versions keep their dot", "Python 3.11 on k8s", {"python", "3.11", "k8s"});
    tokens("empty and signs only", " ... +++ ### /// ", {});
    Words c = keyword_tokens("Experience in C required"), cpp = keyword_tokens("Experience in C++ required"), cs = keyword_tokens("Experience in C# required");
    check("c, c++ and c# are three different words", has(c, "c") && !has(cpp, "c") && !has(cs, "c") && has(cpp, "c++") && has(cs, "c#"));

    // Not valid text at all: must not crash, and words around it survive.
    std::string odd = "caf\xc3\xa9 r\xc3\xa9sum\xc3\xa9 \xff\xfe\x80 \xe4\xb8\xad\xe6\x96\x87 C++";
    odd += '\0';
    odd += "tail";
    Words o = keyword_tokens(odd);
    check("unicode and stray bytes do not crash", has(o, "caf\xc3\xa9") && has(o, "c++") && has(o, "tail"), show(o));
}

static void test_bm25() {
    printf("bm25\n");
    Bm25Index ix;
    ix.add("a", "Backend engineer. Build services in Java and SQL for the payments team");
    ix.add("b", "Backend engineer. Build services in C# and SQL for the billing team");
    ix.add("c", "Backend engineer. Build services in C++ and SQL for the trading team");
    ix.add("d", "Warehouse associate. Load trucks and scan packages");
    check("size counts jobs", ix.size() == 4);
    Words r = ids(ix.search("Backend developer, C#, SQL", 10));
    check("the job with the rare word (c#) is first", !r.empty() && r[0] == "b", show(r));
    check("jobs sharing no word are left out", r.size() == 3 && !has(r, "d"), show(r));
    r = ids(ix.search("C++ systems programmer", 10));
    check("c++ finds the c++ job only", r == Words({"c"}), show(r));
    r = ids(ix.search("C programmer", 10));
    check("c alone finds neither c++ nor c#", r.empty(), show(r));
    check("k cuts the list", ix.search("backend sql", 2).size() == 2);
    check("equal scores come out in job id order", ids(ix.search("backend", 10)) == Words({"a", "b", "c"}));
    check("a query of stopwords finds nothing", ix.search("the and of", 10).empty());

    // Length: the same word once in a short post beats once in a long post.
    Bm25Index len;
    std::string filler;
    for (int i = 0; i < 60; i++) filler += " filler" + std::to_string(i);
    len.add("long", "kafka" + filler);
    len.add("short", "kafka streaming");
    len.add("other", "nothing relevant here");
    auto hits = len.search("kafka", 10);
    check("a short post beats a long one for the same word", hits.size() == 2 && hits[0].first == "short" && hits[0].second > hits[1].second);
    // Repeats help, but less each time (k1).
    Bm25Index rep;
    rep.add("one", "rust alpha beta gamma");
    rep.add("three", "rust rust rust gamma");
    rep.add("pad", "alpha beta gamma delta");
    hits = rep.search("rust", 10);
    check("repeating a word helps, but less than in proportion",
          hits.size() == 2 && hits[0].first == "three" && hits[0].second < 3 * hits[1].second);
    // Checked by hand: 3 docs, "kafka" in 2. idf = ln(1 + (3-2+0.5)/(2+0.5)) = ln 1.6.
    // "short" has 2 words, average is (61+2+3)/3 = 22: tf part = 2.2 / (1 + 1.2*(0.25 + 0.75*2/22)).
    float want = (float)(std::log(1.6) * 2.2 / (1 + 1.2 * (0.25 + 0.75 * 2 / 22)));
    hits = len.search("kafka", 1);
    check("the score is the Okapi formula", hits.size() == 1 && std::fabs(hits[0].second - want) < 1e-5,
          hits.empty() ? "" : std::to_string(hits[0].second) + " vs " + std::to_string(want));
}

static void test_index_changes() {
    printf("add / replace / remove\n");
    Bm25Index ix;
    ix.add("j1", "python django");
    ix.add("j2", "golang grpc");
    ix.add("j1", "rust tokio");                               // replace
    check("replacing keeps one copy", ix.size() == 2);
    check("the old words are gone", ix.search("python django", 10).empty());
    check("the new words are found", ids(ix.search("rust", 10)) == Words({"j1"}));
    check("removing works", ix.remove("j1") && ix.size() == 1 && ix.search("rust tokio", 10).empty());
    check("removing twice says no", !ix.remove("j1") && !ix.remove("never"));
    check("the other job is untouched", ids(ix.search("grpc", 10)) == Words({"j2"}));
    ix.remove("j2");
    check("an empty index answers with nothing", ix.size() == 0 && ix.search("grpc", 10).empty());

    // The same index built two ways gives the same scores (lengths and counts are kept right).
    Bm25Index a, b;
    a.add("x", "java spring"); a.add("y", "java kotlin android"); a.add("z", "sql");
    b.add("x", "something else entirely long text here"); b.add("gone", "java java java"); b.add("y", "java kotlin android");
    b.add("z", "sql"); b.add("x", "java spring"); b.remove("gone");
    auto ha = a.search("java android sql", 10), hb = b.search("java android sql", 10);
    bool same = ha.size() == hb.size();
    for (size_t i = 0; same && i < ha.size(); i++) same = ha[i].first == hb[i].first && std::fabs(ha[i].second - hb[i].second) < 1e-6;
    check("after replace and remove, scores equal a freshly built index", same && ha.size() == 3);
}

static void test_name_removal() {
    printf("the candidate's name\n");
    std::string resume = "Dana Driver\ndd@example.com | 555-123-4567\n\nSkills\nPython, SQL, Excel\n\n"
                         "Experience\nData Analyst, Acme Corp\n- Built dashboards in SQL\n";
    Words q = keyword_tokens(keyword_query(resume));
    check("the name is not in the query", !has(q, "driver") && !has(q, "dana"), show(q));
    check("the rest of the resume is", has(q, "python") && has(q, "sql") && has(q, "dashboard"));

    Bm25Index ix;
    ix.add("truck", "Truck driver. CDL class A driver for long haul routes");
    ix.add("analyst", "Data analyst. SQL dashboards and Excel reports");
    ix.add("cook", "Line cook. Prepare food");
    Words r = ids(ix.search(keyword_query(resume), 10));
    check("Dana Driver does not match the truck driver job", r == Words({"analyst"}), show(r));
    check("(with the name left in, it would)", has(ids(ix.search(resume, 10)), "truck"));

    std::string real = "DANA DRIVER\ndd@example.com\n\nExperience\nDelivery driver, Parcel Co\n- Drove a van\n";
    q = keyword_tokens(keyword_query(real));
    check("a real driver keeps the word from their experience", has(q, "driver") && !has(q, "dana"), show(q));
    std::string none = "- built a compiler in rust\n- wrote tests\n";
    check("no name found: the text is used as it is", keyword_query(none) == none);
    check("an empty resume is fine", keyword_query("") == "");
}

static void test_fusion() {
    printf("rank fusion\n");
    // dense: A B C      keyword: C A D
    //   A = 1/61 + 1/62 = 0.032522     C = 1/63 + 1/61 = 0.032266
    //   B = 1/62        = 0.016129     D = 1/63        = 0.015873
    auto f = rrf_fuse({"A", "B", "C"}, {"C", "A", "D"});
    check("equal weights: A C B D", ids(f) == Words({"A", "C", "B", "D"}), show(ids(f)));
    check("scores are 1/(60+rank) summed", f.size() == 4 && std::fabs(f[0].second - (1 / 61.0f + 1 / 62.0f)) < 1e-6 &&
                                               std::fabs(f[3].second - 1 / 63.0f) < 1e-6);
    // keyword counts double: C = 1/63 + 2/61 = 0.048660, A = 1/61 + 2/62 = 0.048652, D = 2/63 = 0.031746, B = 0.016129
    check("keyword weight 2: C A D B", ids(rrf_fuse({"A", "B", "C"}, {"C", "A", "D"}, 1, 2)) == Words({"C", "A", "D", "B"}));
    // dense counts triple: A = 3/61 + 1/62 = 0.065309, C = 3/63 + 1/61 = 0.064012, B = 3/62 = 0.048387, D = 0.015873
    check("dense weight 3: A C B D", ids(rrf_fuse({"A", "B", "C"}, {"C", "A", "D"}, 3, 1)) == Words({"A", "C", "B", "D"}));
    check("weight 0 leaves a list out entirely", ids(rrf_fuse({"A", "B"}, {"C", "A"}, 1, 0)) == Words({"A", "B"}) &&
                                                  ids(rrf_fuse({"A", "B"}, {"C", "A"}, 0, 1)) == Words({"C", "A"}));
    check("ties go by job id", ids(rrf_fuse({"zeta"}, {"alpha"})) == Words({"alpha", "zeta"}));
    check("one empty list keeps the other's order", ids(rrf_fuse({}, {"q", "p"})) == Words({"q", "p"}));
    check("two empty lists give nothing", rrf_fuse({}, {}).empty());
}

static void test_search_batch() {
    printf("batched search\n");
    std::unique_ptr<VectorStore> st = make_brute_store();
    std::vector<StoredPoint> pts;
    unsigned seed = 12345;
    auto rnd = [&]() { seed = seed * 1103515245u + 12345u; return (float)((seed >> 16) & 0x7fff) / 32768.0f - 0.5f; };
    auto unit = [&]() {
        std::vector<float> v(16);
        float n = 0;
        for (float &x : v) { x = rnd(); n += x * x; }
        for (float &x : v) x /= std::sqrt(n);
        return v;
    };
    for (int i = 0; i < 50; i++) pts.push_back({(uint64_t)(i + 1), "job" + std::to_string(i % 9), unit()});
    std::string err;
    st->upsert(pts, err);
    std::vector<std::vector<float>> queries;
    for (int i = 0; i < 7; i++) queries.push_back(unit());

    long before = st->search_calls();
    std::vector<std::vector<SearchHit>> batch;
    bool ok = st->search_batch(queries, 5, batch, err);
    check("search_batch answers every query", ok && batch.size() == queries.size());
    check("the built-in store counts one search per query", st->search_calls() - before == 7);
    bool same = ok;
    for (size_t i = 0; same && i < queries.size(); i++) {
        std::vector<SearchHit> one;
        same = st->search(queries[i], 5, one, err) && one.size() == 5 && batch[i].size() == 5;
        for (size_t k = 0; same && k < one.size(); k++)
            same = one[k].id == batch[i][k].id && one[k].job_id == batch[i][k].job_id && one[k].score == batch[i][k].score;
    }
    check("and gives exactly what search() gives, in the same order", same);
    std::vector<std::vector<SearchHit>> none;
    check("no queries, no hits", st->search_batch({}, 5, none, err) && none.empty());
}

int main() {
    test_tokenizer();
    test_bm25();
    test_index_changes();
    test_name_removal();
    test_fusion();
    test_search_batch();
    printf("\n%d passed, %d failed\n", passed, failed);
    return failed ? 1 : 0;
}
