// Checks bulk.h with a pretend runner, so no model is needed:
//   every item runs, a passing failure is retried with a growing wait, a permanent
//   failure is not, items that keep failing land on the failed list and can be sent
//   round again, repeats run once, and a restart picks up where it stopped.
//
//   make test_bulk
#include "../bulk.h"
#include "../json.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <unistd.h>

static int passed = 0, failed = 0;
static void check(const char *name, bool ok, const std::string &detail = "") {
    printf("  %s  %s%s%s\n", ok ? "ok  " : "FAIL", name, detail.empty() ? "" : "   ", detail.c_str());
    (ok ? passed : failed)++;
}

static Json status(BulkManager &m, const std::string &id, bool items = false) {
    Json j;
    std::string err;
    json_parse(m.status_json(id, items), j, err);
    return j;
}

static std::vector<BulkInput> make_items(int n, const std::string &prefix = "item") {
    std::vector<BulkInput> v;
    for (int i = 0; i < n; i++) {
        std::string name = prefix + std::to_string(i);
        v.push_back({bulk_hash(name), name, "{\"name\":\"" + name + "\"}"});
    }
    return v;
}

static std::string name_of(const std::string &payload) {
    Json j;
    std::string err;
    json_parse(payload, j, err);
    return j["name"].s;
}

static double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

int main() {
    char tmpl[] = "/tmp/bulk_test_XXXXXX";
    std::string dir = mkdtemp(tmpl);
    BulkOptions o;
    o.dir = dir;
    o.workers = 4;
    o.max_attempts = 4;
    o.backoff_ms = 40;                     // short waits so the test is quick
    std::string id, err;
    bool existing;

    printf("1. every item runs exactly once\n");
    {
        std::mutex mu;
        std::map<std::string, int> calls;
        BulkManager m(o, [&](const std::string &, const std::string &p, const std::string &) {
            std::lock_guard<std::mutex> g(mu);
            calls[name_of(p)]++;
            return BulkOutcome::done("{\"ok\":true}");
        });
        check("batch accepted", m.submit("test", "{}", make_items(300, "a"), id, existing, err), err);
        m.wait(id);
        Json s = status(m, id);
        int once = 0;
        for (auto &kv : calls) once += kv.second == 1;
        check("300 of 300 done", s["done"].n == 300 && s["failed"].n == 0 && s["state"].s == "finished");
        check("each ran once", once == 300 && calls.size() == 300);

        printf("2. the same batch sent again starts nothing new\n");
        std::string id2;
        check("accepted", m.submit("test", "{}", make_items(300, "a"), id2, existing, err));
        check("same id, marked as existing", id2 == id && existing);
        usleep(50000);
        once = 0;
        for (auto &kv : calls) once += kv.second == 1;
        check("still ran once each", once == 300);
    }

    printf("3. a failure that passes is retried, with a wait that grows\n");
    {
        std::mutex mu;
        std::map<std::string, std::vector<double>> times;
        BulkManager m(o, [&](const std::string &, const std::string &p, const std::string &) {
            std::lock_guard<std::mutex> g(mu);
            std::vector<double> &t = times[name_of(p)];
            t.push_back(now_s());
            return t.size() < 3 ? BulkOutcome::retry("store is down") : BulkOutcome::done("{}");
        });
        m.submit("test", "{}", make_items(20, "b"), id, existing, err);
        m.wait(id);
        Json s = status(m, id, true);
        check("20 of 20 done after retries", s["done"].n == 20 && s["failed"].n == 0);
        check("40 retries counted (2 each)", s["retries"].n == 40, std::to_string((int)s["retries"].n));
        bool three = true, growing = true;
        for (auto &kv : times) {
            if (kv.second.size() != 3) { three = false; continue; }
            double w1 = kv.second[1] - kv.second[0], w2 = kv.second[2] - kv.second[1];
            if (w1 < 0.039 || w2 < 0.079) growing = false;         // 40 ms, then 80 ms (plus up to a quarter)
        }
        check("each item took 3 tries", three);
        check("waited at least 40 ms, then at least 80 ms", growing);
        check("attempts recorded per item", s["items"].a[0]["attempts"].n == 3);
    }

    printf("4. a failure that will never pass is not retried\n");
    {
        std::atomic<int> calls{0};
        BulkManager m(o, [&](const std::string &, const std::string &p, const std::string &) {
            calls++;
            return name_of(p) == "c3" ? BulkOutcome::fail("text is required") : BulkOutcome::done("{}");
        });
        m.submit("test", "{}", make_items(10, "c"), id, existing, err);
        m.wait(id);
        Json s = status(m, id);
        check("9 done, 1 failed", s["done"].n == 9 && s["failed"].n == 1);
        check("ran 10 times in all (no retry)", calls == 10);
        const Json &f = s["failed_items"].a[0];
        check("failed list says which and why", f["label"].s == "c3" && f["error"].s == "text is required" && f["attempts"].n == 1);
    }

    printf("5. items that keep failing go on the failed list, and can be sent round again\n");
    {
        std::atomic<bool> store_up{false};
        std::atomic<int> calls{0};
        BulkManager m(o, [&](const std::string &, const std::string &, const std::string &) {
            calls++;
            return store_up ? BulkOutcome::done("{}") : BulkOutcome::retry("store is down");
        });
        m.submit("test", "{}", make_items(6, "d"), id, existing, err);
        m.wait(id);
        Json s = status(m, id);
        check("0 done, 6 failed", s["done"].n == 0 && s["failed"].n == 6 && s["state"].s == "finished");
        check("4 tries each before giving up", calls == 24, std::to_string(calls.load()));
        check("reason kept", s["failed_items"].a[0]["error"].s == "store is down (gave up after 4 tries)", s["failed_items"].a[0]["error"].s);
        store_up = true;                                           // the cause is fixed
        check("6 put back in the line", m.retry_failed(id) == 6);
        m.wait(id);
        s = status(m, id);
        check("6 done, failed list empty", s["done"].n == 6 && s["failed"].n == 0 && s["failed_items"].a.empty());
        check("no such batch reports -1", m.retry_failed("nope") == -1);
    }

    printf("6. the same item twice in one batch runs once\n");
    {
        std::atomic<int> calls{0};
        BulkManager m(o, [&](const std::string &, const std::string &, const std::string &) { calls++; return BulkOutcome::done("{}"); });
        std::vector<BulkInput> v = make_items(5, "e");
        v.push_back(v[1]);
        v.push_back(v[1]);
        m.submit("test", "{}", v, id, existing, err);
        m.wait(id);
        Json s = status(m, id);
        check("5 done, 2 marked duplicate", s["done"].n == 5 && s["duplicates"].n == 2 && s["total"].n == 7);
        check("ran 5 times", calls == 5);
    }

    printf("7. limits\n");
    {
        BulkManager m(o, [&](const std::string &, const std::string &, const std::string &) { return BulkOutcome::done("{}"); });
        check("empty batch refused", !m.submit("test", "{}", {}, id, existing, err));
        check("over 500 items refused", !m.submit("test", "{}", make_items(501, "f"), id, existing, err));
    }

    printf("8. a restart picks up where it stopped\n");
    {
        char t2[] = "/tmp/bulk_test_XXXXXX";
        BulkOptions o2 = o;
        o2.dir = mkdtemp(t2);
        o2.workers = 2;
        std::mutex mu;
        std::map<std::string, int> calls;
        auto runner = [&](const std::string &, const std::string &p, const std::string &) {
            usleep(4000);
            std::lock_guard<std::mutex> g(mu);
            calls[name_of(p)]++;
            return BulkOutcome::done("{\"by\":\"" + name_of(p) + "\"}");
        };
        int done_before;
        {
            BulkManager a(o2, runner);
            a.submit("test", "{\"top_k\":3}", make_items(60, "g"), id, existing, err);
            usleep(45000);                                         // let some of it finish
            done_before = (int)status(a, id)["done"].n;
        }                                                          // the program "stops" here, mid-batch
        check("stopped part way", done_before > 0 && done_before < 60, std::to_string(done_before) + " of 60 done");

        std::ofstream(o2.dir + "/" + id + ".jsonl", std::ios::app) << "{\"ev\":\"done\",\"i\":59,\"atte";   // a line cut short by the crash

        BulkManager b(o2, runner);
        int back = b.recover();
        check("unfinished items put back in the line", back >= 60 - done_before - 2 && back <= 60 - done_before,
              std::to_string(back) + " put back");
        b.wait(id);
        Json s = status(b, id, true);
        check("60 of 60 done after the restart", s["done"].n == 60 && s["failed"].n == 0);
        check("results from before the restart were kept", s["items"].a[0]["result"]["by"].s == "g0");
        int twice = 0, never = 0;
        for (int i = 0; i < 60; i++) {
            int c = calls["g" + std::to_string(i)];
            twice += c == 2;
            never += c == 0;
        }
        check("nothing dropped", never == 0);
        check("only items caught mid-run ran again (at most one per worker)", twice <= 2, std::to_string(twice) + " ran twice");
        Json p;
        json_parse(b.status_json(id, false), p, err);
        check("batch settings survived", p["kind"].s == "test");
    }

    printf("\n%d passed, %d failed\n", passed, failed);
    return failed ? 1 : 0;
}
