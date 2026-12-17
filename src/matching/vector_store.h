// vector_store.h - where job-requirement vectors live, and how to find the nearest ones.
//
// Two interchangeable backends behind one interface:
//   BruteStore   built in. Compares the query with every stored vector. Exact,
//                zero setup, and fast enough for thousands of vectors.
//   QdrantStore  talks to a Qdrant server over its REST API. Qdrant builds an
//                index (HNSW) so search stays fast at millions of vectors.
#pragma once
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct StoredPoint {
    uint64_t id;               // unique per chunk
    std::string job_id;        // which job the chunk belongs to
    // Unit-length embedding. Shared, not copied: the job line and the embedding cache
    // point at the same numbers, so a vector is in memory once.
    std::shared_ptr<const std::vector<float>> vec;
    StoredPoint(uint64_t i, std::string j, std::shared_ptr<const std::vector<float>> v)
        : id(i), job_id(std::move(j)), vec(std::move(v)) {}
    StoredPoint(uint64_t i, std::string j, std::vector<float> v)
        : id(i), job_id(std::move(j)), vec(std::make_shared<const std::vector<float>>(std::move(v))) {}
};

struct SearchHit {
    uint64_t id;
    std::string job_id;
    float score;               // cosine similarity, higher is closer
};

class VectorStore {
  public:
    virtual ~VectorStore() {}
    virtual const char *name() const = 0;
    virtual bool upsert(const std::vector<StoredPoint> &points, std::string &err) = 0;
    virtual bool remove_job(const std::string &job_id, std::string &err) = 0;
    virtual bool search(const std::vector<float> &query, int k, std::vector<SearchHit> &hits, std::string &err) = 0;
    // Many searches at once: hits[i] answers queries[i]. A store that sits behind a
    // network (Qdrant) does this in one request instead of one per query. The default
    // just calls search() in a loop.
    virtual bool search_batch(const std::vector<std::vector<float>> &queries, int k,
                              std::vector<std::vector<SearchHit>> &hits, std::string &err);
    // Searches sent to the store since it was made (for Qdrant: HTTP requests). A caller
    // takes the difference around its own work to see what that work cost.
    virtual long search_calls() const = 0;
};

std::unique_ptr<VectorStore> make_brute_store();

// url like http://127.0.0.1:6333 . Creates the collection if it does not exist.
// Returns nullptr and sets err if the server cannot be reached or refuses.
std::unique_ptr<VectorStore> make_qdrant_store(const std::string &url, const std::string &collection,
                                               int dim, std::string &err);

// For testing retries: wraps a store so that it refuses writes while `refuse` is above
// zero (counting down one per refused write), the way a store that is down for a
// moment would. Everything else passes through.
std::unique_ptr<VectorStore> make_flaky_store(std::unique_ptr<VectorStore> inner, std::shared_ptr<std::atomic<int>> refuse);
