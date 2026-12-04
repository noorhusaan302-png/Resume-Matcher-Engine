// bulk.h - many uploads in one request, without losing any of them.
//
// A "batch" is a list of items: job posts to add, or resumes to match. The
// request that sends a batch gets an answer right away (an id to ask about
// later); the items are worked through in the background.
//
// What keeps an item from being lost or done twice:
//   1. Journal.   Before anything runs, the whole batch is written to a file.
//                 Every finished item is added to that file as it finishes.
//                 After a crash or restart the file is read back and whatever
//                 was not finished goes into the line again.
//   2. Item ids.  An item's id is a hash of its content. The same item twice in
//                 one batch runs once, and sending the same batch twice returns
//                 the batch that already exists instead of starting a second one.
//   3. Retries.   A failure that might pass (the vector store is down) is tried
//                 again after a wait that doubles each time: 1 s, 2 s, 4 s.
//                 A failure that will never pass (empty text) is not retried.
//   4. Failed list. An item that used up its tries is kept, with the reason,
//                 and can be sent round again once the cause is fixed.
//
// This file knows nothing about resumes or jobs. The server gives it a function
// (the "runner") that does one item and says how it went.
#pragma once
#include "work_queue.h"
#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

// How one try at one item went.
struct BulkOutcome {
    enum Kind { Done, Retry, Fail } kind = Done;
    std::string detail;                    // Done: the result as JSON. Retry or Fail: the reason.
    static BulkOutcome done(const std::string &result_json) { return {Done, result_json}; }
    static BulkOutcome retry(const std::string &why) { return {Retry, why}; }     // might work later
    static BulkOutcome fail(const std::string &why) { return {Fail, why}; }       // will never work
};

// One item as the caller hands it in.
struct BulkInput {
    std::string id;                        // hash of the content
    std::string label;                     // something a person recognises: a job title, a resume's name
    std::string payload;                   // the item as JSON, given to the runner as is
};

struct BulkOptions {
    std::string dir = "bulk";              // where the journals are kept. Empty = keep nothing on disk.
    int workers = 2;
    int max_attempts = 4;                  // tries per item before it goes on the failed list
    long backoff_ms = 1000;                // wait before the 2nd try; doubles each time after
    long backoff_max_ms = 30000;
    int max_batches = 20;                  // kept in memory; the oldest finished one is dropped first
    int max_items = 500;                   // per batch
};

class BulkManager {
  public:
    // (kind, payload, params) -> how it went. Called on a worker thread.
    using Runner = std::function<BulkOutcome(const std::string &kind, const std::string &payload,
                                             const std::string &params)>;

    BulkManager(const BulkOptions &o, Runner run);
    ~BulkManager();

    // Reads the journals left by an earlier run and puts unfinished items back
    // in the line. Returns how many items were put back.
    int recover();

    // Starts a batch. Returns false and sets err if it cannot be accepted.
    // `existing` is set when this exact batch was already sent: its id is
    // returned and nothing is started again.
    bool submit(const std::string &kind, const std::string &params_json, const std::vector<BulkInput> &items,
                std::string &batch_id, bool &existing, std::string &err);

    // Puts every failed item of a batch back in the line with a fresh set of tries.
    // Returns how many, or -1 if there is no such batch.
    int retry_failed(const std::string &batch_id);

    // Progress as JSON; empty string if there is no such batch.
    // with_items adds every item and its result, not just the counts and the failed list.
    std::string status_json(const std::string &batch_id, bool with_items);
    std::string list_json();

    // Blocks until the batch has no item left to do (for tests and the command line).
    void wait(const std::string &batch_id);

    const BulkOptions &options() const { return opt_; }

  private:
    enum class St { Queued, Running, Retrying, Done, Failed, Duplicate };
    struct Item {
        std::string id, label, payload;
        St st = St::Queued;
        int attempts = 0;
        std::string result, error;         // result: JSON from the runner. error: the last reason.
        double retry_at = 0;               // when the next try is due (for display)
    };
    struct Batch {
        std::string id, kind, params;
        std::vector<Item> items;
        double created = 0, finished = 0;
        long retries = 0;                  // tries beyond the first, over all items
        FILE *journal = nullptr;
    };

    void run_item(const std::shared_ptr<Batch> &b, size_t index);
    void enqueue(const std::shared_ptr<Batch> &b, size_t index, long delay_ms);
    void note(Batch &b, const std::string &line);                 // append one line to the journal
    bool open_journal(Batch &b, bool fresh);
    std::string path_of(const std::string &batch_id) const;
    long backoff_for(int attempts_so_far);
    bool is_finished(const Batch &b) const;                       // caller holds mu_
    void drop_oldest_finished();                                  // caller holds mu_
    static const char *st_name(St s);

    BulkOptions opt_;
    Runner run_;
    std::mutex mu_;                        // guards batches_ and everything inside them
    std::condition_variable changed_;      // wait() sleeps on this
    std::map<std::string, std::shared_ptr<Batch>> batches_;
    std::vector<std::string> order_;       // batch ids, oldest first
    std::mt19937 rng_{std::random_device{}()};
    std::atomic<bool> stopping_{false};
    std::unique_ptr<WorkQueue> queue_;     // last member: its threads stop before the rest is torn down
};

// A 12-hex-digit id from any text (FNV-1a). Same text, same id.
std::string bulk_hash(const std::string &text);
