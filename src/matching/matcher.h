// matcher.h - ranks jobs by how well a resume fits them.
//
// How a match is computed:
//   1. Cut the resume into lines and each job post into requirement lines.
//   2. Turn every line into an embedding with the MiniLM encoder (cached).
//   3. Retrieve the candidate jobs, two ways, and merge the two rankings:
//        - meaning:  for each resume line, ask the vector store for the nearest
//                    job lines (one batched request). Jobs that keep showing up rank high.
//        - keywords: BM25 over the words of the resume and of each job (bm25.h),
//                    which catches exact names like "C#" that embeddings blur.
//      Merged with Reciprocal Rank Fusion; MatchOptions can pick one side only.
//   4. Rerank: for each candidate job, score every requirement by
//        - meaning: its best cosine similarity with any resume line
//        - skills:  which named skills in it (Python, AWS, ...) the resume has
//      and average those into the job's fit.
//   5. Two checks on the whole job (fit_rules.h): a required licence, certification or degree the
//      resume does not show, and fewer years than the post asks for, each cut the fit.
#pragma once
#include "bm25.h"
#include "embed_cache.h"
#include "encoder.h"
#include "fit_rules.h"
#include "scorer.h"
#include "vector_store.h"
#include <unordered_set>
#include <algorithm>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <string>
#include <vector>

enum class Kind { Required, Preferred, Responsibility, Other, Boilerplate };
const char *kind_name(Kind k);

struct TextChunk {
    std::string text;
    Kind kind = Kind::Other;
    // A qualification too short to score on meaning ("RN license", "BLS and ACLS") that names a must-have
    // (fit_rules.h). Kept for that check only: it is not searched, and without the rules it is not scored.
    bool rules_only = false;
};

// Text handling (no model involved; unit-testable on its own).
std::vector<TextChunk> split_resume(const std::string &text);
std::vector<TextChunk> split_job(const std::string &text);
std::vector<std::string> find_skills(const std::string &text);    // canonical names, in lexicon order
// The words of a requirement line that the resume text does not have, most telling first (see matcher.cpp).
std::vector<std::string> words_not_in_resume(const std::string &line, const std::string &resume, const Bm25Index &index);
// Every phrase a job line names, as the "missing keywords" row would write it (the company's own name left out).
std::vector<std::string> line_phrases(const std::string &line, const Bm25Index &index, const std::string &company = "",
                                      const std::unordered_set<std::string> *ordinary = nullptr);

// What the saved jobs say between them, for telling a keyword from one post's own wording.
struct PhraseTable {
    std::unordered_map<std::string, int> said;         // phrase -> how many companies use it
    std::unordered_set<std::string> ordinary;          // words the postings also write in lower case: not names
};

struct JobChunk {
    uint64_t id = 0;
    std::string text;
    Kind kind = Kind::Other;
    SharedVec vec;                         // the line's embedding: the one copy the cache and the vector store also hold
    std::vector<std::string> skills;
    // What fit_rules.h reads from the line, once, when the job is added.
    MustHave must;                         // a licence, certification, degree or initials the line insists on
    double years = 0;                      // years of experience the line asks for
    bool demanded = false;                 // the line is a requirement: under a Requirements heading, or it says "required"
    bool rules_only = false;               // see TextChunk
};

// What a job list (tools/fetch_jobs.py) knows about a post besides its text. All optional:
// a job added by hand has none of it.
struct JobMeta {
    std::string location, source;          // source: which list it came from ("SimplifyJobs", "vanshb03")
    std::string category;                  // the list's kind of role: "software", "ai", "quant", "hardware", "product", "other"
    long long posted = 0, fetched = 0;     // unix seconds; 0 = not known
    bool no_sponsorship = false, citizen_only = false;
    bool title_only = false;               // the description could not be fetched: the text is only the title
    // What tools/job_facts.py read from the post. Empty or 0 = the post does not say (or nobody looked).
    std::string regions;                   // where it is, comma separated: "us", "canada", "other"
    bool remote = false;
    std::string levels;                    // the students it is open to: "freshman", "sophomore", "junior", "senior", "grad"
    int grad_from = 0, grad_to = 0;        // graduation dates it accepts, YYYYMM; 0 = no limit on that side
    std::string size;                      // an estimate: "startup", "mid", "big"
    int facts = 0;                         // version of the rules those came from; 0 = none of them were read
    // Worked out by the engine from the text, never taken from a request or saved: the post has no qualifications
    // section and only a few lines to score (the intro paragraph of a page, say). Its score says little.
    bool incomplete = false;
    static bool in_list(const std::string &list, const std::string &item) {       // is `item` one of the comma separated words?
        for (size_t a = 0; a <= list.size();) {
            size_t b = list.find(',', a);
            if (b == std::string::npos) b = list.size();
            if (list.compare(a, b - a, item) == 0 && b - a == item.size()) return true;
            a = b + 1;
        }
        return false;
    }
};

// Which jobs a match may look at. A job the filter hides is never a candidate and never scored.
struct JobFilter {
    long long posted_after = 0;            // unix seconds; 0 = no limit. A job with no known date is hidden when this is set.
    bool hide_no_sponsorship = false, hide_citizen_only = false;
    bool hide_title_only = false;          // leave out jobs whose description could not be fetched
    std::string place;                     // "us", "canada" or "remote": only jobs there. A job with no known place is hidden.
    std::string level;                     // a student's year: jobs that name years without this one are hidden
    int graduating = 0;                    // YYYYMM: jobs whose graduation window leaves it out are hidden
    std::string size;                      // "startup", "mid" or "big": only jobs of companies estimated that size
    std::string from;                      // "own": only jobs somebody added by hand. "lists": only jobs from a job list.
    std::vector<std::string> categories;   // empty = every kind. Otherwise only jobs whose category is in the list.
    std::unordered_set<std::string> exclude;   // job ids to leave out (the page sends the ones a person marked "applied")
    bool any() const { return posted_after > 0 || hide_no_sponsorship || hide_citizen_only || hide_title_only || !categories.empty() || !exclude.empty() ||
                              !place.empty() || !level.empty() || graduating > 0 || !size.empty() || !from.empty(); }
    bool allows(const std::string &id, const JobMeta &m) const { return !exclude.count(id) && allows(m); }
    bool allows(const JobMeta &m) const {
        if (!categories.empty() && std::find(categories.begin(), categories.end(), m.category) == categories.end()) return false;
        if (posted_after > 0 && m.posted < posted_after) return false;
        if (hide_no_sponsorship && m.no_sponsorship) return false;
        if (hide_citizen_only && m.citizen_only) return false;
        if (hide_title_only && (m.title_only || m.incomplete)) return false;       // no description, or only a scrap of one
        if (!place.empty() && !(place == "remote" ? m.remote : JobMeta::in_list(m.regions, place))) return false;
        // A post that names no class year, or no graduation date, is open to everyone as far as it says.
        if (!level.empty() && !m.levels.empty() && !JobMeta::in_list(m.levels, level)) return false;
        if (graduating > 0 && ((m.grad_from > 0 && graduating < m.grad_from) || (m.grad_to > 0 && graduating > m.grad_to))) return false;
        if (!size.empty() && m.size != size) return false;
        if (!from.empty() && (from == "own") != m.source.empty()) return false;      // a job with no source was added by hand
        return true;
    }
};

struct Job {
    std::string id, title, company, url, text;
    JobMeta meta;
    std::vector<JobChunk> chunks;
    int n_scored = 0;                      // chunks that count toward the score
};

struct ReqMatch {
    std::string requirement, kind, resume_line;
    int resume_line_index = -1;            // which resume line that is (index into MatchResult::lines), -1 = none
    float semantic = 0, score = 0;
    Features feat;                         // the raw measurements the score was computed from
    std::vector<std::string> skills_have, skills_missing;
    bool matched = false;
    // fit_rules.h. must: what the line insists on ("RN", "bachelor's degree"), empty for most lines.
    std::string must;
    bool must_shown = true;                // false: the resume does not show it, and the line's score was capped
    std::vector<std::string> skills_listed;   // of skills_have: only in the resume's skills list, in no line of work
};

struct JobMatch {
    std::string id, title, company, url;
    JobMeta meta;
    float fit = 0;                         // 0..1: fit_lines times the must-have and years factors
    float fit_lines = 0;                   // the weighted average over the requirements, before those two factors
    std::vector<std::string> must_missing; // required must-haves the resume does not show
    double years_asked = 0, years_shown = 0;   // years the post requires; years the resume shows (the same for every job)
    std::vector<std::string> skills_listed;    // of skills_have: only in the resume's skills list
    int matched = 0, total = 0;
    std::vector<std::string> skills_have, skills_missing;
    // Words of the requirements that were not met and that the resume does not have: what a score under 100% is
    // missing when no named skill explains it. terms_weak: when even that finds nothing, the words of the
    // weakest requirement (they are in the resume, the line as a whole still matched poorly).
    std::vector<std::string> terms_missing, terms_weak;
    std::vector<ReqMatch> reqs;            // strongest first
};

// How the candidate jobs are picked (stage 3 above). Scoring is not affected.
struct MatchOptions {
    enum Retrieve { Hybrid, Dense, Keyword };
    Retrieve retrieve = Hybrid;
    int candidates = 0;                    // how many jobs go on to scoring. 0 = the usual max(top_k * 3, 30)
    bool debug = false;                    // also report the candidates in retrieval order (never changes the result)
    float w_dense = 1, w_keyword = 1;      // weights of the two rankings in the fusion
    JobFilter filter;                      // jobs it hides are left out before candidates are picked
    bool rules = true;                     // the must-have and years rules of fit_rules.h. false = the line-by-line score alone
    double today = 0;                      // what "present" means in a resume's dates, as a year with a fraction. 0 = the clock
};
const char *retrieve_name(MatchOptions::Retrieve r);
bool parse_retrieve(const std::string &name, MatchOptions::Retrieve &out);   // "hybrid" | "dense" | "keyword"

struct MatchResult {
    std::vector<JobMatch> jobs;            // best fit first
    int resume_lines = 0, jobs_considered = 0, jobs_total = 0;
    int jobs_hidden = 0;                   // saved jobs the request's filter left out (part of jobs_total)
    std::vector<std::string> lines;        // the resume as the matcher cut it, in order (the page highlights these)
    size_t cache_hits = 0, cache_misses = 0;
    double seconds = 0;
    // Where the seconds went; they add up to `seconds`. t_search is the vector store, t_keyword the BM25 index.
    double t_embed = 0, t_search = 0, t_keyword = 0, t_rerank = 0, t_score = 0;
    std::string retrieve;                  // how candidates were picked: "hybrid", "dense" or "keyword"
    int store_calls = 0;                   // searches sent to the vector store for this match
    std::vector<std::string> candidate_ids;   // job ids in retrieval order, best first (only with MatchOptions::debug)
    std::string store, warning, scoring;   // scoring: "trained" or "hand-tuned"
    bool rules = true;                     // were the must-have and years rules applied
    double resume_years = 0;               // years of work the resume shows (fit_rules.h)
    int resume_degree = 0;                 // highest degree it shows: 0 none, 1 associate, 2 bachelor, 3 master, 4 doctorate
    bool reranked = false;
    size_t pairs_reranked = 0;
};

class Matcher {
  public:
    Matcher(const Encoder &enc, EmbedCache &cache, VectorStore &store) : enc_(enc), cache_(cache), store_(store) {}

    // Adds (or replaces) a job. Fills `out` with what was stored.
    bool add_job(const std::string &title, const std::string &company, const std::string &url,
                 const std::string &text, Job &out, std::string &err, const JobMeta &meta = JobMeta());
    bool remove_job(const std::string &id);
    std::vector<std::shared_ptr<const Job>> jobs();

    MatchResult match(const std::string &resume, int top_k, float threshold) { return match(resume, top_k, threshold, defaults_); }
    MatchResult match(const std::string &resume, int top_k, float threshold, const MatchOptions &opt);
    // What the three-argument match() uses (set from the command line flags).
    void set_match_defaults(const MatchOptions &o) { defaults_ = o; }
    const MatchOptions &match_defaults() const { return defaults_; }

    // Embed texts, using the cache and several threads. Counts what the cache did.
    // embed_shared hands back the cache's own copies (nothing is duplicated); embed_all copies them out.
    std::vector<SharedVec> embed_shared(const std::vector<std::string> &texts, size_t *hits = nullptr,
                                        size_t *misses = nullptr, long *tokens = nullptr);
    std::vector<std::vector<float>> embed_all(const std::vector<std::string> &texts, size_t *hits = nullptr,
                                              size_t *misses = nullptr, long *tokens = nullptr);

    // With a GPU, texts that miss the cache are embedded there in batches instead of on CPU threads.
    void set_batch_embedder(BatchEmbedder *b) { batch_ = b; }

    // Optional second stage: a reranker reads each requirement together with its three closest
    // resume lines and picks the one that really answers it. Slower, so only the top three get read.
    void set_reranker(const Encoder *r) { rerank_ = r; }
    // Optional trained scorer (scorer.h). Without it the hand-tuned formula is used.
    void set_scorer(const Scorer *s) { scorer_ = s; }

    // Keep the job list in a JSON file so it survives a restart.
    void set_file(const std::string &path) { file_ = path; }
    int load_file(std::string &err);

    static const int MAX_JOBS = 3000;
    static const size_t MAX_JOB_TEXT = 60000, MAX_RESUME_TEXT = 30000;

  private:
    void save_file();
    std::shared_ptr<const PhraseTable> phrase_table();

    const Encoder &enc_;
    EmbedCache &cache_;
    VectorStore &store_;
    std::mutex mu_;
    std::vector<std::shared_ptr<const Job>> jobs_;
    Bm25Index keywords_;                   // one document per job; changed together with jobs_, under mu_
    std::mutex ph_mu_;                     // one rebuild of the phrase table at a time
    std::shared_ptr<const PhraseTable> phrases_;   // rebuilt on the first match after the jobs changed
    bool phrases_stale_ = true;            // the jobs changed since phrases_ was built (under mu_)
    MatchOptions defaults_;
    std::string file_;
    BatchEmbedder *batch_ = nullptr;
    const Encoder *rerank_ = nullptr;
    const Scorer *scorer_ = nullptr;
    std::mutex rr_mu_;
    std::unordered_map<std::string, float> rr_cache_;      // (requirement, line) -> reranker score
};
