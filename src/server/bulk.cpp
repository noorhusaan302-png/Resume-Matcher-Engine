// bulk.cpp - batches of work that survive failures and restarts. See bulk.h.
#include "bulk.h"
#include "json.h"
#include "mem.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <set>
#include <sys/stat.h>
#include <unistd.h>

namespace {

double wall_s() {
    using namespace std::chrono;
    return duration<double>(system_clock::now().time_since_epoch()).count();
}

std::string num(double v, int decimals = 3) {
    char b[48];
    snprintf(b, sizeof(b), "%.*f", decimals, v);
    return b;
}

}  // namespace

std::string bulk_hash(const std::string &text) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : text) h = (h ^ c) * 1099511628211ull;
    char b[20];
    snprintf(b, sizeof(b), "%012llx", (unsigned long long)(h & 0xFFFFFFFFFFFFull));
    return b;
}

const char *BulkManager::st_name(St s) {
    switch (s) {
        case St::Queued: return "queued";
        case St::Running: return "running";
        case St::Retrying: return "retrying";
        case St::Done: return "done";
        case St::Failed: return "failed";
        case St::Duplicate: return "duplicate";
    }
    return "?";
}

BulkManager::BulkManager(const BulkOptions &o, Runner run) : opt_(o), run_(std::move(run)) {
    if (opt_.workers < 1) opt_.workers = 1;
    if (opt_.max_attempts < 1) opt_.max_attempts = 1;
    if (!opt_.dir.empty()) mkdir(opt_.dir.c_str(), 0700);       // fine if it is already there
    queue_.reset(new WorkQueue(opt_.workers));
}

BulkManager::~BulkManager() {
    stopping_ = true;                      // work still in the line is skipped, not run: the journal has it
    queue_.reset();                        // waits for the workers to come back
    for (auto &kv : batches_)
        if (kv.second->journal) fclose(kv.second->journal);
}

std::string BulkManager::path_of(const std::string &batch_id) const { return opt_.dir + "/" + batch_id + ".jsonl"; }

// ---------------------------------------------------------------- the journal

// One line per fact, added at the end of the file and pushed to the disk before
// we carry on. A crash can at worst cut the last line short; a short line is
// ignored when the file is read back, so that item simply runs again.
void BulkManager::note(Batch &b, const std::string &line) {
    if (!b.journal) return;
    fputs(line.c_str(), b.journal);
    fputc('\n', b.journal);
    fflush(b.journal);
    fsync(fileno(b.journal));
}

// fresh: write the batch and all its items to a new file. The file is written
// under a temporary name and renamed when complete, so a half-written batch is
// never mistaken for a real one.
bool BulkManager::open_journal(Batch &b, bool fresh) {
    if (opt_.dir.empty()) return true;
    std::string path = path_of(b.id);
    if (fresh) {
        std::string tmp = path + ".tmp";
        FILE *f = fopen(tmp.c_str(), "w");
        if (!f) return false;
        std::string head = "{\"batch\":" + json_string(b.id) + ",\"kind\":" + json_string(b.kind) + ",\"params\":" +
                           (b.params.empty() ? "{}" : b.params) + ",\"created\":" + num(b.created) + ",\"total\":" +
                           std::to_string(b.items.size()) + "}\n";
        bool ok = fputs(head.c_str(), f) >= 0;
        for (size_t i = 0; ok && i < b.items.size(); i++) {
            const Item &it = b.items[i];
            std::string line = "{\"item\":" + std::to_string(i) + ",\"id\":" + json_string(it.id) + ",\"label\":" +
                               json_string(it.label) + ",\"payload\":" + it.payload + "}\n";
            ok = fputs(line.c_str(), f) >= 0;
        }
        ok = ok && fflush(f) == 0 && fsync(fileno(f)) == 0;
        fclose(f);
        if (!ok || rename(tmp.c_str(), path.c_str()) != 0) { remove(tmp.c_str()); return false; }
    }
    b.journal = fopen(path.c_str(), "a");
    return b.journal != nullptr;
}

// Read every journal in the folder. Finished items keep their results;
// everything else goes back in the line.
int BulkManager::recover() {
    if (opt_.dir.empty()) return 0;
    std::vector<std::string> files;
    if (DIR *d = opendir(opt_.dir.c_str())) {
        while (dirent *e = readdir(d)) {
            std::string n = e->d_name;
            if (n.size() > 6 && n.compare(n.size() - 6, 6, ".jsonl") == 0) files.push_back(n);
            else if (n.size() > 4 && n.compare(n.size() - 4, 4, ".tmp") == 0) remove((opt_.dir + "/" + n).c_str());
        }
        closedir(d);
    }

    std::vector<std::shared_ptr<Batch>> loaded;
    for (const std::string &name : files) {
        std::ifstream in(opt_.dir + "/" + name);
        std::string line, err;
        auto b = std::make_shared<Batch>();
        size_t total = 0;
        bool good = false;
        while (std::getline(in, line)) {
            Json j;
            if (!json_parse(line, j, err, 64) || !j.is_object()) continue;      // a line cut short by a crash
            if (j.has("batch")) {
                b->id = j["batch"].s;
                b->kind = j["kind"].s;
                b->params = json_dump(j["params"]);
                b->created = j["created"].n;
                total = (size_t)j["total"].n;
                good = !b->id.empty() && name == b->id + ".jsonl";
            } else if (j.has("item")) {
                Item it;
                it.id = j["id"].s;
                it.label = j["label"].s;
                it.payload = json_dump(j["payload"]);
                if ((size_t)j["item"].n == b->items.size()) b->items.push_back(std::move(it));
            } else if (j.has("ev")) {
                size_t i = (size_t)j["i"].n;
                if (i >= b->items.size()) continue;
                Item &it = b->items[i];
                const std::string &ev = j["ev"].s;
                if (ev == "done") { it.st = St::Done; it.attempts = (int)j["attempts"].n; it.result = json_dump(j["result"]); it.error.clear(); }
                else if (ev == "failed") { it.st = St::Failed; it.attempts = (int)j["attempts"].n; it.error = j["error"].s; }
                else if (ev == "requeue") { it.st = St::Queued; it.attempts = 0; it.error.clear(); it.result.clear(); }
                if (j["at"].is_number()) b->finished = j["at"].n;                 // time of the last finished item
            }
        }
        if (!good || b->items.size() != total || total == 0) { remove((opt_.dir + "/" + name).c_str()); continue; }
        std::set<std::string> seen;                                // same rule as submit(): a repeat runs once
        for (Item &it : b->items) {
            if (!seen.insert(it.id).second) it.st = St::Duplicate;
        }
        loaded.push_back(b);
    }
    std::sort(loaded.begin(), loaded.end(), [](const std::shared_ptr<Batch> &a, const std::shared_ptr<Batch> &b) { return a->created < b->created; });

    int requeued = 0;
    std::lock_guard<std::mutex> g(mu_);
    for (auto &b : loaded) {
        if (batches_.count(b->id)) continue;
        if (!open_journal(*b, false)) continue;
        batches_[b->id] = b;
        order_.push_back(b->id);
        if (!is_finished(*b)) b->finished = 0;
        for (size_t i = 0; i < b->items.size(); i++) {
            Item &it = b->items[i];
            if (it.st == St::Done || it.st == St::Failed || it.st == St::Duplicate) continue;
            it.st = St::Queued;                                    // was waiting or half done when the program stopped
            it.attempts = 0;
            enqueue(b, i, 0);
            requeued++;
        }
    }
    while ((int)order_.size() > opt_.max_batches) {
        size_t before = order_.size();
        drop_oldest_finished();
        if (order_.size() == before) break;
    }
    return requeued;
}

// ---------------------------------------------------------------- batches

bool BulkManager::is_finished(const Batch &b) const {
    for (const Item &it : b.items)
        if (it.st == St::Queued || it.st == St::Running || it.st == St::Retrying) return false;
    return true;
}

void BulkManager::drop_oldest_finished() {
    for (size_t k = 0; k < order_.size(); k++) {
        auto it = batches_.find(order_[k]);
        if (it == batches_.end() || !is_finished(*it->second)) continue;
        if (it->second->journal) { fclose(it->second->journal); it->second->journal = nullptr; }
        if (!opt_.dir.empty()) remove(path_of(order_[k]).c_str());
        batches_.erase(it);
        order_.erase(order_.begin() + (long)k);
        return;
    }
}

bool BulkManager::submit(const std::string &kind, const std::string &params_json, const std::vector<BulkInput> &items,
                         std::string &batch_id, bool &existing, std::string &err) {
    existing = false;
    if (items.empty()) { err = "the batch is empty"; return false; }
    if ((int)items.size() > opt_.max_items) { err = "too many items in one batch (limit " + std::to_string(opt_.max_items) + ")"; return false; }

    // The batch's id comes from what is in it, so the same batch always gets the same id.
    std::string key = kind + "\n" + params_json;
    for (const BulkInput &in : items) key += "\n" + in.id;
    batch_id = bulk_hash(key);

    auto b = std::make_shared<Batch>();
    b->id = batch_id;
    b->kind = kind;
    b->params = params_json;
    b->created = wall_s();
    std::set<std::string> seen;
    for (const BulkInput &in : items) {
        Item it;
        it.id = in.id;
        it.label = in.label;
        it.payload = in.payload;
        if (!seen.insert(in.id).second) it.st = St::Duplicate;    // already in this batch: it runs once, not twice
        b->items.push_back(std::move(it));
    }

    {
        std::lock_guard<std::mutex> g(mu_);
        if (batches_.count(batch_id)) { existing = true; return true; }
        if ((int)batches_.size() >= opt_.max_batches) drop_oldest_finished();
        if ((int)batches_.size() >= opt_.max_batches) { err = "too many batches are still running, try again when one finishes"; return false; }
        batches_[batch_id] = b;                                    // reserve the id; items are not in the line yet
        order_.push_back(batch_id);
    }

    // Write it down before doing any of it. If this fails the batch is refused:
    // work that is not written down could be lost without anyone knowing.
    if (!open_journal(*b, true)) {
        std::lock_guard<std::mutex> g(mu_);
        batches_.erase(batch_id);
        order_.erase(std::remove(order_.begin(), order_.end(), batch_id), order_.end());
        err = "could not write the batch to disk (" + path_of(batch_id) + ")";
        return false;
    }

    std::lock_guard<std::mutex> g(mu_);
    if (is_finished(*b)) b->finished = wall_s();
    for (size_t i = 0; i < b->items.size(); i++)
        if (b->items[i].st == St::Queued) enqueue(b, i, 0);
    return true;
}

void BulkManager::enqueue(const std::shared_ptr<Batch> &b, size_t index, long delay_ms) {
    auto task = [this, b, index] { run_item(b, index); };
    if (delay_ms > 0) queue_->push_after(task, delay_ms);
    else queue_->push(task);
}

// Wait before try number attempts_so_far+1: 1 s, 2 s, 4 s ... up to a limit,
// plus a little randomness so many failed items do not all come back at once.
long BulkManager::backoff_for(int attempts_so_far) {
    long wait = opt_.backoff_ms;
    for (int i = 1; i < attempts_so_far && wait < opt_.backoff_max_ms; i++) wait *= 2;
    wait = std::min(wait, opt_.backoff_max_ms);
    std::uniform_int_distribution<long> jitter(0, wait / 4);
    return wait + jitter(rng_);
}

// One try at one item. Runs on a worker thread.
void BulkManager::run_item(const std::shared_ptr<Batch> &b, size_t index) {
    if (stopping_) return;
    std::string kind, payload, params;
    {
        std::lock_guard<std::mutex> g(mu_);
        Item &it = b->items[index];
        if (it.st != St::Queued && it.st != St::Retrying) return;  // already handled: never run an item twice at once
        it.st = St::Running;
        it.attempts++;
        kind = b->kind;
        payload = it.payload;
        params = b->params;
    }

    BulkOutcome out;
    try {
        out = run_(kind, payload, params);                         // the slow part, with no lock held
    } catch (const std::exception &e) {
        out = BulkOutcome::retry(std::string("unexpected error: ") + e.what());
    } catch (...) {
        out = BulkOutcome::retry("unexpected error");
    }

    std::lock_guard<std::mutex> g(mu_);
    Item &it = b->items[index];
    std::string i = std::to_string(index), tries = std::to_string(it.attempts);
    if (out.kind == BulkOutcome::Done) {
        it.st = St::Done;
        it.result = out.detail.empty() ? "{}" : out.detail;
        it.error.clear();
        note(*b, "{\"ev\":\"done\",\"i\":" + i + ",\"attempts\":" + tries + ",\"at\":" + num(wall_s()) + ",\"result\":" + it.result + "}");
    } else if (out.kind == BulkOutcome::Fail || it.attempts >= opt_.max_attempts) {
        it.st = St::Failed;
        it.error = out.detail;
        if (out.kind == BulkOutcome::Retry) it.error += " (gave up after " + tries + " tries)";
        note(*b, "{\"ev\":\"failed\",\"i\":" + i + ",\"attempts\":" + tries + ",\"at\":" + num(wall_s()) + ",\"error\":" + json_string(it.error) + "}");
    } else {
        long wait = backoff_for(it.attempts);
        it.st = St::Retrying;
        it.error = out.detail;
        it.retry_at = wall_s() + wait / 1000.0;
        b->retries++;
        enqueue(b, index, wait);                                   // not written down: a restart retries it anyway
    }
    if (is_finished(*b) && b->finished == 0) {
        b->finished = wall_s();
        give_back_memory();                                        // a whole batch was just let go of
    }
    changed_.notify_all();
}

int BulkManager::retry_failed(const std::string &batch_id) {
    std::lock_guard<std::mutex> g(mu_);
    auto f = batches_.find(batch_id);
    if (f == batches_.end()) return -1;
    std::shared_ptr<Batch> b = f->second;
    int n = 0;
    for (size_t i = 0; i < b->items.size(); i++) {
        Item &it = b->items[i];
        if (it.st != St::Failed) continue;
        it.st = St::Queued;
        it.attempts = 0;
        it.error.clear();
        note(*b, "{\"ev\":\"requeue\",\"i\":" + std::to_string(i) + "}");
        enqueue(b, i, 0);
        n++;
    }
    if (n) b->finished = 0;
    return n;
}

void BulkManager::wait(const std::string &batch_id) {
    std::unique_lock<std::mutex> g(mu_);
    changed_.wait(g, [&] {
        auto f = batches_.find(batch_id);
        return f == batches_.end() || is_finished(*f->second);
    });
}

// ---------------------------------------------------------------- reporting

std::string BulkManager::status_json(const std::string &batch_id, bool with_items) {
    std::lock_guard<std::mutex> g(mu_);
    auto f = batches_.find(batch_id);
    if (f == batches_.end()) return "";
    const Batch &b = *f->second;
    int n[6] = {0, 0, 0, 0, 0, 0};
    for (const Item &it : b.items) n[(int)it.st]++;
    int done = n[(int)St::Done], failed = n[(int)St::Failed], dup = n[(int)St::Duplicate];
    bool fin = is_finished(b);
    double now = wall_s(), took = (fin && b.finished > 0 ? b.finished : now) - b.created;
    if (took < 0) took = 0;

    std::string o = "{\"object\":\"bulk\",\"id\":" + json_string(b.id) + ",\"kind\":" + json_string(b.kind) +
                    ",\"state\":\"" + (fin ? "finished" : "running") + "\",\"total\":" + std::to_string(b.items.size()) +
                    ",\"done\":" + std::to_string(done) + ",\"failed\":" + std::to_string(failed) +
                    ",\"duplicates\":" + std::to_string(dup) + ",\"queued\":" + std::to_string(n[(int)St::Queued]) +
                    ",\"running\":" + std::to_string(n[(int)St::Running]) + ",\"retrying\":" + std::to_string(n[(int)St::Retrying]) +
                    ",\"retries\":" + std::to_string(b.retries) + ",\"seconds\":" + num(took, 2) +
                    ",\"per_second\":" + num(took > 0 ? (done + failed) / took : 0, 2) + ",\"created\":" + num(b.created, 0);

    o += ",\"failed_items\":[";
    bool first = true;
    for (size_t i = 0; i < b.items.size(); i++) {
        const Item &it = b.items[i];
        if (it.st != St::Failed) continue;
        o += std::string(first ? "" : ",") + "{\"index\":" + std::to_string(i) + ",\"id\":" + json_string(it.id) + ",\"label\":" +
             json_string(it.label) + ",\"attempts\":" + std::to_string(it.attempts) + ",\"error\":" + json_string(it.error) + "}";
        first = false;
    }
    o += "],\"waiting_to_retry\":[";
    first = true;
    for (size_t i = 0; i < b.items.size(); i++) {
        const Item &it = b.items[i];
        if (it.st != St::Retrying) continue;
        o += std::string(first ? "" : ",") + "{\"index\":" + std::to_string(i) + ",\"label\":" + json_string(it.label) +
             ",\"attempts\":" + std::to_string(it.attempts) + ",\"error\":" + json_string(it.error) + ",\"retry_in_seconds\":" +
             num(std::max(0.0, it.retry_at - now), 1) + "}";
        first = false;
    }
    o += "]";

    if (with_items) {
        o += ",\"items\":[";
        for (size_t i = 0; i < b.items.size(); i++) {
            const Item &it = b.items[i];
            o += std::string(i ? "," : "") + "{\"index\":" + std::to_string(i) + ",\"id\":" + json_string(it.id) + ",\"label\":" +
                 json_string(it.label) + ",\"status\":\"" + st_name(it.st) + "\",\"attempts\":" + std::to_string(it.attempts);
            if (!it.error.empty()) o += ",\"error\":" + json_string(it.error);
            if (it.st == St::Done) o += ",\"result\":" + it.result;
            o += "}";
        }
        o += "]";
    }
    return o + "}";
}

std::string BulkManager::list_json() {
    std::lock_guard<std::mutex> g(mu_);
    std::string o = "{\"object\":\"list\",\"data\":[";
    bool first = true;
    for (auto r = order_.rbegin(); r != order_.rend(); ++r) {      // newest first
        auto f = batches_.find(*r);
        if (f == batches_.end()) continue;
        const Batch &b = *f->second;
        int done = 0, failed = 0;
        for (const Item &it : b.items) { done += it.st == St::Done || it.st == St::Duplicate; failed += it.st == St::Failed; }
        o += std::string(first ? "" : ",") + "{\"id\":" + json_string(b.id) + ",\"kind\":" + json_string(b.kind) + ",\"state\":\"" +
             (is_finished(b) ? "finished" : "running") + "\",\"total\":" + std::to_string(b.items.size()) + ",\"done\":" +
             std::to_string(done) + ",\"failed\":" + std::to_string(failed) + ",\"created\":" + num(b.created, 0) + "}";
        first = false;
    }
    return o + "]}";
}
