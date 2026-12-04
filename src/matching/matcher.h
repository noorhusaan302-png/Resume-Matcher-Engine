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
#pragma once
#include "bm25.h"
#include "embed_cache.h"
#include "encoder.h"
#include "scorer.h"
#include "vector_store.h"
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
};

// Text handling (no model involved; unit-testable on its own).
std::vector<TextChunk> split_resume(const std::string &text);
std::vector<TextChunk> split_job(const std::string &text);
std::vector<std::string> find_skills(const std::string &text);    // canonical names, in lexicon order

struct JobChunk {
    uint64_t id = 0;
    std::string text;
    Kind kind = Kind::Other;
    std::vector<float> vec;
    std::vector<std::string> skills;
};

struct Job {
    std::string id, title, company, url, text;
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
};

struct JobMatch {
    std::string id, title, company, url;
    float fit = 0;                         // 0..1, weighted average over the requirements
    int matched = 0, total = 0;
    std::vector<std::string> skills_have, skills_missing;
    std::vector<ReqMatch> reqs;            // strongest first
};

// How the candidate jobs are picked (stage 3 above). Scoring is not affected.
struct MatchOptions {
    enum Retrieve { Hybrid, Dense, Keyword };
    Retrieve retrieve = Hybrid;
    int candidates = 0;                    // how many jobs go on to scoring. 0 = the usual max(top_k * 3, 30)
    bool debug = false;                    // also report the candidates in retrieval order (never changes the result)
    float w_dense = 1, w_keyword = 1;      // weights of the two rankings in the fusion
};
const char *retrieve_name(MatchOptions::Retrieve r);
bool parse_retrieve(const std::string &name, MatchOptions::Retrieve &out);   // "hybrid" | "dense" | "keyword"

struct MatchResult {
    std::vector<JobMatch> jobs;            // best fit first
    int resume_lines = 0, jobs_considered = 0, jobs_total = 0;
    std::vector<std::string> lines;        // the resume as the matcher cut it, in order (the page highlights these)
    size_t cache_hits = 0, cache_misses = 0;
    double seconds = 0;
    // Where the seconds went; they add up to `seconds`. t_search is the vector store, t_keyword the BM25 index.
    double t_embed = 0, t_search = 0, t_keyword = 0, t_rerank = 0, t_score = 0;
    std::string retrieve;                  // how candidates were picked: "hybrid", "dense" or "keyword"
    int store_calls = 0;                   // searches sent to the vector store for this match
    std::vector<std::string> candidate_ids;   // job ids in retrieval order, best first (only with MatchOptions::debug)
    std::string store, warning, scoring;   // scoring: "trained" or "hand-tuned"
    bool reranked = false;
    size_t pairs_reranked = 0;
};

class Matcher {
  public:
    Matcher(const Encoder &enc, EmbedCache &cache, VectorStore &store) : enc_(enc), cache_(cache), store_(store) {}

    // Adds (or replaces) a job. Fills `out` with what was stored.
    bool add_job(const std::string &title, const std::string &company, const std::string &url,
                 const std::string &text, Job &out, std::string &err);
    bool remove_job(const std::string &id);
    std::vector<std::shared_ptr<const Job>> jobs();

    MatchResult match(const std::string &resume, int top_k, float threshold) { return match(resume, top_k, threshold, defaults_); }
    MatchResult match(const std::string &resume, int top_k, float threshold, const MatchOptions &opt);
    // What the three-argument match() uses (set from the command line flags).
    void set_match_defaults(const MatchOptions &o) { defaults_ = o; }
    const MatchOptions &match_defaults() const { return defaults_; }

    // Embed texts, using the cache and several threads. Counts what the cache did.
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

    static const int MAX_JOBS = 500;
    static const size_t MAX_JOB_TEXT = 60000, MAX_RESUME_TEXT = 30000;

  private:
    void save_file();

    const Encoder &enc_;
    EmbedCache &cache_;
    VectorStore &store_;
    std::mutex mu_;
    std::vector<std::shared_ptr<const Job>> jobs_;
    Bm25Index keywords_;                   // one document per job; changed together with jobs_, under mu_
    MatchOptions defaults_;
    std::string file_;
    BatchEmbedder *batch_ = nullptr;
    const Encoder *rerank_ = nullptr;
    const Scorer *scorer_ = nullptr;
    std::mutex rr_mu_;
    std::unordered_map<std::string, float> rr_cache_;      // (requirement, line) -> reranker score
};
