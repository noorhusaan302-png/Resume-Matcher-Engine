// main.cpp - command line: generate text, benchmark, and a few test hooks.
//
//   ./engine "Once upon a time"                 generate (greedy)
//   ./engine "Once upon a time" -n 80 --temp 0.8 --topk 40 --seed 7
//   ./engine --bench                            tokens/sec, with and without KV cache
//   ./engine --serve                            web server + page on port 8080
//   ./engine --serve --qdrant http://127.0.0.1:6333    keep job vectors in Qdrant
//   ./engine --serve --llm http://127.0.0.1:11434 --llm-model qwen2.5:7b   a local Ollama model gives the top 3
//                                               jobs of each match a score and a one-sentence reason (--llm-top N)
//   ./engine --serve --live                     keep the internship list loaded and fresh by itself (tools/fetch_jobs.py
//                                               is started next to the server; --live-every 6h, --live-url URL)
//   ./engine --serve --live --live-source lists  the helper reads the SimplifyJobs and vanshb03 lists itself
//                                               (new roles only after the first run); the ready-made list is its backup
//   ./engine --serve --state /data              keep everything that should survive a restart in one folder: the
//                                               jobs, the embedding cache, bulk batches, the fetched descriptions
//   ./engine --serve --public                   for a server on the internet: matching only, no adding or removing
//                                               jobs, no bulk uploads, no GPT-2 (the --live helper still loads jobs)
//   ./engine --serve --llm ... --llm-rag        the model reads only the resume lines the matcher retrieved for each
//                                               requirement, and names the lines its answer rests on
//   ./engine --serve --bulk-tries 4 --bulk-backoff-ms 1000   bulk uploads: tries per item, first wait
//   ./engine --serve --fail-store 3             test hook: the vector store refuses its next 3 writes
//   ./engine --match resume.txt                 rank the saved jobs (jobs.json) for a resume
//   ./engine --serve --retrieve hybrid          how candidate jobs are picked before scoring (also for --match):
//                                               hybrid (default) = meaning + keywords, dense = meaning only, keyword = BM25 only
//   ./engine --serve --dense-weight 1 --keyword-weight 1   how much each side counts when hybrid merges them
//   ./engine --serve --no-rules                 score line by line only, without the must-have and years rules
//                                               (fit_rules.h): the scores of the version before those rules
//   ./engine --train-scorer data/scorer_train.tsv   train the scoring model, write scorer.txt
//   add --gpu to the GPT-2 commands in a GPU build
//
// Test hooks used by verify.py:
//   ./engine --encode "some text"               print token ids
//   ./engine --ids 1,2,3 --dump-logits out.bin  feed ids, save the last logits
//   ./engine --ids 1,2,3 --gen-ids 20           feed ids, print 20 greedy ids
//   ./engine --lm-score pairs.txt               GPT-2 as a judge: per line "context<TAB>target",
//                                             print the average log-probability of the target's tokens
//   ./engine --rerank "requirement" "resume line"   the reranker's score for one pair
//   ./engine --wordpiece "some text"            print MiniLM (WordPiece) token ids
//   ./engine --embed "text" --dump-embedding e.bin   save the text's MiniLM embedding
//   ./engine --embed-file lines.txt --dump-embedding e.bin   one embedding per line of the file
//   ./engine --bench-embed                      embeddings/sec (add --gpu in a GPU build)
#include "embed_cache.h"
#include "encoder.h"
#include "generate.h"
#include "matcher.h"
#include "mem.h"
#include "scorer.h"
#include "model.h"
#include "server.h"
#include "tokenizer.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <algorithm>
#include <atomic>
#include <string>
#include <thread>
#include <vector>
#include <cerrno>
#include <sys/stat.h>
#include <sys/types.h>

static double now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static std::vector<int> parse_ids(const char *s) {
    std::vector<int> ids;
    for (const char *p = s; *p;) {
        ids.push_back(atoi(p));
        while (*p && *p != ',') p++;
        if (*p == ',') p++;
    }
    return ids;
}

static void bench(Engine &e, const Tokenizer &tok, const Model &m) {
    std::vector<int> prompt =
        tok.encode("The quick brown fox jumps over the lazy dog. In a land far away, there was");
    GenOptions o;
    o.stop_at_eos = false;
    auto nothing = [](int) { return true; };

    // time to read the prompt
    e.reset();
    double t0 = now();
    for (int t : prompt) e.step(t);
    double prompt_s = now() - t0;

    // with the KV cache
    o.n_new = 64;
    o.use_cache = true;
    t0 = now();
    generate(e, prompt, m.cfg.vocab, m.cfg.max_pos, o, nothing);
    double cached = now() - t0 - prompt_s;   // generation only

    // without it (fewer tokens, because this is slow)
    o.n_new = 16;
    o.use_cache = false;
    t0 = now();
    generate(e, prompt, m.cfg.vocab, m.cfg.max_pos, o, nothing);
    double uncached = now() - t0 - prompt_s;

    double tps_c = 64 / cached, tps_u = 16 / uncached;
    printf("prompt: %d tokens in %.2f s (%.1f tok/s)\n", (int)prompt.size(), prompt_s,
           prompt.size() / prompt_s);
    printf("with KV cache:    64 tokens in %.2f s = %.1f tok/s\n", cached, tps_c);
    printf("without KV cache: 16 tokens in %.2f s = %.1f tok/s\n", uncached, tps_u);
    printf("KV cache speedup: %.1fx (at ~%d tokens of context)\n", tps_c / tps_u,
           (int)prompt.size() + 8);
}

static bool file_exists(const char *path) {
    FILE *f = fopen(path, "rb");
    if (f) fclose(f);
    return f != nullptr;
}

// mkdir -p. True when the folder is there afterwards.
static bool make_dirs(const std::string &path) {
    for (size_t i = 1; i <= path.size(); i++) {
        if (i == path.size() || path[i] == '/') {
            std::string part = path.substr(0, i);
            if (mkdir(part.c_str(), 0755) != 0 && errno != EEXIST) return false;
        }
    }
    struct stat st;
    return stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

// Copies a file through a temporary name, so a half-written copy is never taken for the real one.
static bool copy_file(const std::string &from, const std::string &to) {
    std::ifstream in(from, std::ios::binary);
    if (!in) return false;
    std::string tmp = to + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary);
        if (!out) return false;
        out << in.rdbuf();
        if (!out) { std::remove(tmp.c_str()); return false; }
    }
    return std::rename(tmp.c_str(), to.c_str()) == 0;
}

// Everything the resume matcher needs, loaded together.
struct MatchStack {
    Encoder enc;
    EmbedCache cache;
    std::unique_ptr<VectorStore> store;
    std::unique_ptr<Matcher> matcher;
    std::string store_name = "built-in";
    std::unique_ptr<BatchEmbedder> gpu;
    Encoder reranker;                 // optional second model (reranker.bin)
    Scorer scorer;                    // optional trained scorer (scorer.txt)
    bool have_reranker = false;
    static bool use_rerank, no_scorer; // --reranker turns the second stage on; --no-scorer uses the hand-tuned formula

    static std::string cache_path;     // embed_cache.bin, or inside --state
    static int fail_store;             // --fail-store N: the store refuses its next N writes (to test retries)
    static MatchOptions retrieval;     // --retrieve, --dense-weight, --keyword-weight

    bool load(const std::string &qdrant_url, const std::string &collection, const std::string &jobs_file, bool use_gpu) {
        if (!enc.load("minilm.bin", "minilm_vocab.txt")) return false;
        if (use_gpu) {
#ifdef WITH_GPU
            gpu.reset(make_gpu_embedder(enc));
#else
            printf("this build has no GPU backend (make engine_cuda)\n");
            return false;
#endif
        }
        cache.open(cache_path.c_str(), enc.cfg.hidden);
        if (!qdrant_url.empty()) {
            std::string err;
            store = make_qdrant_store(qdrant_url, collection, enc.cfg.hidden, err);
            if (!store) { printf("Qdrant: %s\n", err.c_str()); return false; }
            store_name = "qdrant";
        } else {
            store = make_brute_store();
        }
        auto refuse = std::make_shared<std::atomic<int>>(0);
        if (fail_store > 0) store = make_flaky_store(std::move(store), refuse);
        matcher.reset(new Matcher(enc, cache, *store));
        matcher->set_batch_embedder(gpu.get());
        matcher->set_match_defaults(retrieval);
        if (use_rerank) {
            if (!file_exists("reranker.bin")) { printf("no reranker.bin here. Run: python export_reranker.py\n"); return false; }
            if (!reranker.load("reranker.bin", "minilm_vocab.txt") || !reranker.has_head()) return false;
            have_reranker = true;
            matcher->set_reranker(&reranker);
        }
        if (!no_scorer && scorer.load("scorer.txt")) matcher->set_scorer(&scorer);
        matcher->set_file(jobs_file);
        std::string err;
        matcher->load_file(err);
        if (!err.empty()) printf("warning: %s\n", err.c_str());
        give_back_memory();                // reading the saved file built a copy of it that is gone now
        *refuse = fail_store;              // only now: loading the saved jobs above must not use up the refusals
        return true;
    }
};

bool MatchStack::use_rerank = false, MatchStack::no_scorer = false;
int MatchStack::fail_store = 0;
std::string MatchStack::cache_path = "embed_cache.bin";
MatchOptions MatchStack::retrieval;

static int match_cli(MatchStack &ms, const char *resume_path, int top_k) {
    std::ifstream f(resume_path, std::ios::binary);
    if (!f) { printf("can't open %s\n", resume_path); return 1; }
    std::stringstream ss;
    ss << f.rdbuf();
    MatchResult r = ms.matcher->match(ss.str(), top_k, 0.5f);
    if (r.jobs_total == 0) { printf("no saved jobs yet. Add some on the page (./engine --serve) first.\n"); return 1; }
    if (!r.warning.empty()) printf("warning: %s\n", r.warning.c_str());
    for (size_t i = 0; i < r.jobs.size(); i++) {
        const JobMatch &m = r.jobs[i];
        printf("%2zu. %3.0f%%  %s%s%s   (%d of %d requirements)\n", i + 1, m.fit * 100, m.title.c_str(),
               m.company.empty() ? "" : " - ", m.company.c_str(), m.matched, m.total);
        if (!m.skills_missing.empty()) {
            printf("          missing:");
            for (const std::string &s : m.skills_missing) printf(" %s,", s.c_str());
            printf("\n");
        }
    }
    printf("\n[%d resume lines, %d jobs, cache %zu hit / %zu miss, %.2f s, %s search, %s retrieval]\n", r.resume_lines,
           r.jobs_total, r.cache_hits, r.cache_misses, r.seconds, r.store.c_str(), r.retrieve.c_str());
    return 0;
}

// Embeddings per second: one CPU thread, all CPU threads, and (in a GPU build) the GPU in batches.
// The cache is not involved: every text really goes through the model each time.
static int bench_embed(bool use_gpu) {
    Encoder enc;
    if (!enc.load("minilm.bin", "minilm_vocab.txt")) return 1;
    const char *samples[] = {
        "Built a multithreaded HTTP forward proxy in C that relays requests upstream and streams responses back.",
        "Experience writing software in one or more of C++, Java, Python, or JavaScript",
        "Languages: C, Java, Python, SQL, Bash, C++, Rust, CUDA, HTML/CSS",
        "Solid understanding of data structures and algorithms",
        "Added a TTL response cache, per-client token-bucket rate limiting, domain blacklisting, and a JSON stats endpoint, protecting shared state with POSIX mutexes.",
        "Debug and fix performance and reliability problems in large-scale distributed systems",
        "Currently pursuing a Bachelor's or Master's degree in Computer Science or a related technical field",
        "Published it on the GitHub Marketplace as a GitHub Action that scans each pull request and marks findings on the exact line.",
    };
    const int N = 512;                                  // about 15 resumes' worth of lines
    std::vector<std::vector<int>> ids;
    long tokens = 0;
    for (int i = 0; i < N; i++) {
        ids.push_back(enc.tok.encode(std::string(samples[i % 8]) + " " + std::to_string(i), enc.max_tokens));
        tokens += (long)ids.back().size();
    }
    printf("%d texts, %ld tokens (%.1f per text)\n", N, tokens, (double)tokens / N);

    auto report = [&](const char *name, int count, double secs) {
        printf("%-22s %4d texts in %6.2f s = %8.1f texts/s\n", name, count, secs, count / secs);
        return count / secs;
    };
    int n1 = 48;                                        // one thread is slow, so time fewer and scale
    double t0 = now();
    for (int i = 0; i < n1; i++) enc.embed_ids(ids[i]);
    double one = report("CPU, 1 thread:", n1, now() - t0);

    unsigned hw = std::thread::hardware_concurrency();
    int threads = (int)std::min<unsigned>(hw ? hw : 2, 8);
    std::atomic<int> next{0};
    auto work = [&]() { for (int i = next++; i < N; i = next++) enc.embed_ids(ids[i]); };
    t0 = now();
    std::vector<std::thread> pool;
    for (int t = 1; t < threads; t++) pool.emplace_back(work);
    work();
    for (std::thread &t : pool) t.join();
    char label[40];
    snprintf(label, sizeof(label), "CPU, %d threads:", threads);
    double all = report(label, N, now() - t0);
    printf("threads speedup: %.1fx\n", all / one);

    if (use_gpu) {
#ifdef WITH_GPU
        std::unique_ptr<BatchEmbedder> gpu(make_gpu_embedder(enc));
        gpu->embed_batch({ids[0]});                     // first call pays one-time setup costs
        t0 = now();
        gpu->embed_batch(ids);
        double g = report("GPU, batched:", N, now() - t0);
        printf("GPU vs 1 CPU thread: %.1fx    GPU vs %d CPU threads: %.1fx\n", g / one, threads, g / all);
#else
        printf("this build has no GPU backend (make engine_cuda)\n");
        return 1;
#endif
    }
    return 0;
}

int main(int argc, char **argv) {
    GenOptions o;
    std::string prompt_text, encode_text, wp_text, embed_text;
    const char *embed_file = nullptr;
    bool do_bench_embed = false;
    const char *embed_dump = nullptr;
    bool have_wp = false, have_embed = false;
    const char *ids_arg = nullptr, *dump_path = nullptr;
    int gen_ids = 0;
    bool do_bench = false, use_gpu = false, have_prompt = false, do_serve = false;
    ServerOptions so;
    std::string qdrant_url, collection = "job_requirements", jobs_file = "jobs.json", state_dir;
    bool jobs_given = false, bulk_given = false;
    const char *match_path = nullptr, *lm_score_path = nullptr;
    std::string rr_query, rr_passage;
    bool have_rr = false;
    const char *train_path = nullptr, *train_out = "scorer.txt";
    int top_k = 10;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) { printf("%s needs a value\n", a.c_str()); exit(1); }
            return argv[++i];
        };
        if (a == "-n") o.n_new = atoi(next());
        else if (a == "--temp") o.temp = (float)atof(next());
        else if (a == "--topk") o.top_k = atoi(next());
        else if (a == "--seed") o.seed = (unsigned)atoi(next());
        else if (a == "--no-cache") o.use_cache = false;
        else if (a == "--gpu") use_gpu = true;
        else if (a == "--bench") do_bench = true;
        else if (a == "--serve") do_serve = true;
        else if (a == "--port") so.port = atoi(next());
        else if (a == "--host") so.host = next();
        else if (a == "--qdrant") qdrant_url = next();
        else if (a == "--collection") collection = next();
        else if (a == "--jobs") { jobs_file = next(); jobs_given = true; }
        else if (a == "--llm") so.llm_url = next();
        else if (a == "--llm-model") so.llm_model = next();
        else if (a == "--llm-top") so.llm_top = atoi(next());
        else if (a == "--llm-timeout") so.llm_timeout_s = atoi(next());
        else if (a == "--llm-rag") so.llm_rag = true;
        else if (a == "--live") so.live = true;
        else if (a == "--public") so.public_mode = true;
        else if (a == "--live-every") so.live_every = next();
        else if (a == "--live-url") so.live_url = next();
        else if (a == "--bulk-dir") { so.bulk_dir = next(); bulk_given = true; }
        else if (a == "--state") state_dir = next();
        else if (a == "--live-source") so.live_source = next();
        else if (a == "--bulk-tries") so.bulk_tries = atoi(next());
        else if (a == "--bulk-backoff-ms") so.bulk_backoff_ms = atol(next());
        else if (a == "--fail-store") MatchStack::fail_store = atoi(next());
        else if (a == "--match") match_path = next();
        else if (a == "--retrieve") {
            if (!parse_retrieve(next(), MatchStack::retrieval.retrieve)) { printf("--retrieve takes hybrid, dense or keyword\n"); return 1; }
        }
        else if (a == "--dense-weight") MatchStack::retrieval.w_dense = (float)atof(next());
        else if (a == "--keyword-weight") MatchStack::retrieval.w_keyword = (float)atof(next());
        else if (a == "--lm-score") lm_score_path = next();
        else if (a == "--reranker") MatchStack::use_rerank = true;
        else if (a == "--no-scorer") MatchStack::no_scorer = true;
        else if (a == "--no-rules") MatchStack::retrieval.rules = false;
        else if (a == "--train-scorer") train_path = next();
        else if (a == "--out") train_out = next();
        else if (a == "--rerank") { rr_query = next(); rr_passage = next(); have_rr = true; }
        else if (a == "--top") top_k = atoi(next());
        else if (a == "--encode") encode_text = next();
        else if (a == "--ids") ids_arg = next();
        else if (a == "--dump-logits") dump_path = next();
        else if (a == "--gen-ids") gen_ids = atoi(next());
        else if (a == "--wordpiece") { wp_text = next(); have_wp = true; }
        else if (a == "--embed") { embed_text = next(); have_embed = true; }
        else if (a == "--dump-embedding") embed_dump = next();
        else if (a == "--embed-file") embed_file = next();
        else if (a == "--bench-embed") do_bench_embed = true;
        else if (a[0] == '-' && a.size() > 1) { printf("unknown option %s\n", a.c_str()); return 1; }
        else { prompt_text = a; have_prompt = true; }
    }

    if (so.live_source != "ready" && so.live_source != "lists") {
        printf("--live-source takes ready or lists\n");
        return 1;
    }
    if (!state_dir.empty()) {              // --state DIR: one folder for everything a restart should find again
        while (state_dir.size() > 1 && state_dir.back() == '/') state_dir.pop_back();
        if (!make_dirs(state_dir)) { printf("--state: cannot make the folder %s\n", state_dir.c_str()); return 1; }
        if (!jobs_given) jobs_file = state_dir + "/jobs.json";
        if (!bulk_given) so.bulk_dir = state_dir + "/bulk";
        MatchStack::cache_path = state_dir + "/embed_cache.bin";
        // A fresh folder starts from the cache the image was built with (if there is one here), so the first
        // start after a disk is added does not embed every job again.
        if (!file_exists(MatchStack::cache_path.c_str()) && file_exists("embed_cache.bin")) {
            if (copy_file("embed_cache.bin", MatchStack::cache_path)) printf("--state: started %s from ./embed_cache.bin\n", MatchStack::cache_path.c_str());
        }
        so.state_dir = state_dir;
    }

    if (have_wp) {                         // --wordpiece: MiniLM tokenizer only
        WordPiece wp;
        if (!wp.load("minilm_vocab.txt")) return 1;
        std::vector<int> ids = wp.encode(wp_text, 512);
        for (size_t i = 0; i < ids.size(); i++) printf(i ? ",%d" : "%d", ids[i]);
        printf("\n");
        return 0;
    }
    if (train_path) return train_scorer(train_path, train_out);   // --train-scorer data.tsv: learn the scoring weights
    if (do_bench_embed) return bench_embed(use_gpu);
    if (have_rr) {                         // --rerank "requirement" "resume line": the reranker's score (test hook)
        Encoder rr;
        if (!rr.load("reranker.bin", "minilm_vocab.txt")) return 1;
        if (!rr.has_head()) { printf("reranker.bin has no scoring head\n"); return 1; }
        printf("%.6f\n", rr.relevance(rr_query, rr_passage));
        return 0;
    }
    if (have_embed || embed_file) {        // --embed / --embed-file: MiniLM embeddings (test hooks)
        Encoder enc;
        if (!enc.load("minilm.bin", "minilm_vocab.txt")) return 1;
        std::vector<std::string> texts;
        if (embed_file) {
            std::ifstream f(embed_file, std::ios::binary);
            if (!f) { printf("can't open %s\n", embed_file); return 1; }
            for (std::string line; std::getline(f, line);) texts.push_back(line);
        } else texts.push_back(embed_text);
        std::vector<std::vector<int>> ids;
        for (const std::string &t : texts) ids.push_back(enc.tok.encode(t, enc.max_tokens));
        std::vector<std::vector<float>> vecs;
        if (use_gpu) {
#ifdef WITH_GPU
            std::unique_ptr<BatchEmbedder> gpu(make_gpu_embedder(enc));
            vecs = gpu->embed_batch(ids);
#else
            printf("this build has no GPU backend (make engine_cuda)\n");
            return 1;
#endif
        } else {
            for (const std::vector<int> &x : ids) vecs.push_back(enc.embed_ids(x));
        }
        if (embed_dump) {
            FILE *f = fopen(embed_dump, "wb");
            if (!f) { printf("can't write %s\n", embed_dump); return 1; }
            for (const std::vector<float> &e : vecs) fwrite(e.data(), sizeof(float), e.size(), f);
            fclose(f);
        } else {
            for (size_t k = 0; k < vecs.size(); k++) {
                printf("%zu tokens -> %zu numbers:", ids[k].size(), vecs[k].size());
                for (size_t i = 0; i < vecs[k].size() && i < 8; i++) printf(" %.4f", vecs[k][i]);
                printf(" ...\n");
            }
        }
        return 0;
    }

    if (match_path) {                      // --match: rank the saved jobs for one resume
        MatchStack ms;
        if (!ms.load(qdrant_url, collection, jobs_file, use_gpu)) return 1;
        return match_cli(ms, match_path, top_k < 1 ? 10 : top_k);
    }
    if (do_serve) {                        // --serve: load whichever models have their files here
        bool have_gpt2 = file_exists("gpt2_124M.bin") && file_exists("tokenizer.bin");
        bool have_minilm = file_exists("minilm.bin") && file_exists("minilm_vocab.txt");
        if (!have_gpt2 && !have_minilm) {
            printf("no model files here. Run:  python export.py   and/or   python export_minilm.py\n");
            return 1;
        }
        Tokenizer tok;
        Model m;
        Engine *e = nullptr;
        if (have_gpt2) {
            if (!tok.load("tokenizer.bin") || !load_model(m, "gpt2_124M.bin")) return 1;
            if (use_gpu) {
#ifdef WITH_GPU
                e = make_gpu_engine(m);
#else
                printf("this build has no GPU backend (make engine_cuda)\n");
                return 1;
#endif
            } else {
                e = make_cpu_engine(m);
            }
        }
        MatchStack ms;
        if (have_minilm && !ms.load(qdrant_url, collection, jobs_file, use_gpu)) return 1;
        so.backend = use_gpu ? "cuda" : "cpu";
        so.vector_store = ms.store_name;
        so.embed_backend = ms.gpu ? "cuda" : "cpu";
        so.reranker = ms.have_reranker;
        so.scoring = (ms.scorer.loaded && (!ms.scorer.uses_ce || ms.have_reranker)) ? "trained" : "hand-tuned";
        return run_server(e, have_gpt2 ? &tok : nullptr, have_gpt2 ? &m : nullptr, ms.matcher.get(),
                          have_minilm ? &ms.cache : nullptr, so);
    }

    Tokenizer tok;
    if (!tok.load("tokenizer.bin")) return 1;

    if (!encode_text.empty()) {            // --encode: tokenizer only, no model needed
        std::vector<int> ids = tok.encode(encode_text);
        for (size_t i = 0; i < ids.size(); i++) printf(i ? ",%d" : "%d", ids[i]);
        printf("\n");
        return 0;
    }

    Model m;
    if (!load_model(m, "gpt2_124M.bin")) return 1;

    Engine *e = nullptr;
    if (use_gpu) {
#ifdef WITH_GPU
        e = make_gpu_engine(m);
#else
        printf("this build has no GPU backend (make engine_cuda)\n");
        return 1;
#endif
    } else {
        e = make_cpu_engine(m);
    }

    int rc = 0;
    if (lm_score_path) {                   // how likely does GPT-2 find each target, given its context?
        std::ifstream f(lm_score_path, std::ios::binary);
        if (!f) { printf("can't open %s\n", lm_score_path); rc = 1; }
        for (std::string line; rc == 0 && std::getline(f, line);) {
            for (size_t p; (p = line.find("\\n")) != std::string::npos;) line.replace(p, 2, "\n");
            size_t tab = line.find('\t');
            if (tab == std::string::npos) { printf("nan 0\n"); continue; }
            std::vector<int> ctx = tok.encode(line.substr(0, tab)), tgt = tok.encode(line.substr(tab + 1));
            if (ctx.empty() || tgt.empty() || (int)(ctx.size() + tgt.size()) >= m.cfg.max_pos) { printf("nan 0\n"); continue; }
            e->reset();
            const float *logits = nullptr;
            for (int t : ctx) logits = e->step(t);
            double sum = 0;
            for (size_t i = 0; i < tgt.size(); i++) {
                float mx = logits[0];                              // log-softmax of the token that really came next
                for (int v = 1; v < m.cfg.vocab; v++) if (logits[v] > mx) mx = logits[v];
                double z = 0;
                for (int v = 0; v < m.cfg.vocab; v++) z += exp((double)logits[v] - mx);
                sum += (double)logits[tgt[i]] - mx - log(z);
                if (i + 1 < tgt.size()) logits = e->step(tgt[i]);
            }
            printf("%.5f %zu\n", sum / tgt.size(), tgt.size());
        }
    } else if (ids_arg) {                  // test hooks
        std::vector<int> ids = parse_ids(ids_arg);
        if (dump_path) {
            const float *logits = nullptr;
            e->reset();
            for (int t : ids) logits = e->step(t);
            FILE *f = fopen(dump_path, "wb");
            if (!f || !logits) { printf("dump failed\n"); rc = 1; }
            else { fwrite(logits, sizeof(float), m.cfg.vocab, f); fclose(f); }
        } else {
            o.n_new = gen_ids;
            o.stop_at_eos = false;
            std::vector<int> out = generate(*e, ids, m.cfg.vocab, m.cfg.max_pos, o, [](int) { return true; });
            for (size_t i = 0; i < out.size(); i++) printf(i ? ",%d" : "%d", out[i]);
            printf("\n");
        }
    } else if (do_bench) {
        bench(*e, tok, m);
    } else if (have_prompt) {
        std::vector<int> prompt = tok.encode(prompt_text);
        if (prompt.empty() || (int)prompt.size() >= m.cfg.max_pos) {
            printf("prompt must be 1 to %d tokens\n", m.cfg.max_pos - 1);
            rc = 1;
        } else {
            printf("%s", prompt_text.c_str());
            fflush(stdout);
            double t0 = now();
            std::vector<int> out = generate(*e, prompt, m.cfg.vocab, m.cfg.max_pos, o, [&](int t) {
                printf("%s", tok.decode(t).c_str());
                fflush(stdout);
                return true;
            });
            double s = now() - t0;
            printf("\n\n[%d tokens in %.2f s, %.1f tok/s incl. prompt]\n", (int)out.size(), s,
                   (prompt.size() + out.size()) / s);
        }
    } else {
        printf("usage: %s \"prompt\" [-n N] [--temp T] [--topk K] [--seed S] [--no-cache] [--gpu]\n"
               "       %s --bench [--gpu]\n"
               "       %s --serve [--port 8080] [--host 127.0.0.1] [--gpu] [--qdrant http://127.0.0.1:6333] [--public]\n"
               "                [--retrieve hybrid|dense|keyword] [--dense-weight 1] [--keyword-weight 1] [--no-rules]\n"
               "       %s --match resume.txt [--top 10]\n", argv[0], argv[0], argv[0], argv[0]);
        rc = 1;
    }

    delete e;
    free_model(m);
    return rc;
}
