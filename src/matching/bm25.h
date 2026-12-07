// bm25.h - the keyword side of retrieval: an inverted index over job posts, scored with BM25.
//
// Embeddings find jobs that mean the same as the resume; they are weak on exact
// names (a resume that says "C#" should find the posts that say "C#"). This
// index finds jobs that share words with the resume. Rare words count more
// (IDF), repeating a word counts less each time (k1), and a long post does not
// win just by being long (b). The two rankings are then merged with rrf_fuse.
//
// No model involved, so all of this is unit-testable on its own (tests/test_retrieval.cpp).
#pragma once
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// Lowercase words. Tech names stay whole: "c++", "c#", ".net", "node.js", "ci/cd",
// so "c" is not the same word as "c++" or "c#". Common English words are dropped.
std::vector<std::string> keyword_tokens(const std::string &text);

// The resume text to search with: the candidate's own name is taken out, so that
// somebody called "Dana Driver" does not match truck-driver posts by surname.
std::string keyword_query(const std::string &resume);

class Bm25Index {
  public:
    void add(const std::string &job_id, const std::string &text);    // replaces the job if it is already there
    bool remove(const std::string &job_id);
    // Jobs sharing at least one word with the query, best first (ties: job id).
    std::vector<std::pair<std::string, float>> search(const std::string &query, int k) const;
    size_t size() const;
    int doc_count(const std::string &word) const;      // how many jobs have that word (as keyword_tokens writes it)

  private:
    struct Doc { std::vector<std::pair<std::string, int>> terms; int len = 0; };   // word -> times it occurs
    void remove_locked(const std::string &job_id);

    mutable std::mutex mu_;
    std::map<std::string, Doc> docs_;                                             // by job id
    std::unordered_map<std::string, std::map<std::string, int>> postings_;        // word -> job id -> times
    long total_len_ = 0;
};

// Reciprocal Rank Fusion of two ranked lists of job ids (best first):
//   score(job) = w_dense / (60 + rank in dense) + w_keyword / (60 + rank in keyword)
// Ranks start at 1; a job missing from a list gets nothing from it. Only ranks are
// used, so the two lists' scores need not be on the same scale. Ties: job id.
std::vector<std::pair<std::string, float>> rrf_fuse(const std::vector<std::string> &dense,
                                                    const std::vector<std::string> &keyword,
                                                    float w_dense = 1, float w_keyword = 1);
