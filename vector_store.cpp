// vector_store.cpp - the built-in exact search, and a Qdrant client on raw sockets.
#include "vector_store.h"
#include "http_client.h"
#include "json.h"
#include "ops.h"
#include <algorithm>
#include <arpa/inet.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

// ---------------------------------------------------------------- built in

namespace {

class BruteStore : public VectorStore {
    std::mutex mu;
    std::vector<StoredPoint> pts;

  public:
    const char *name() const override { return "built-in"; }

    bool upsert(const std::vector<StoredPoint> &points, std::string &) override {
        std::lock_guard<std::mutex> g(mu);
        for (const StoredPoint &p : points) {
            auto it = std::find_if(pts.begin(), pts.end(), [&](const StoredPoint &q) { return q.id == p.id; });
            if (it != pts.end()) *it = p; else pts.push_back(p);
        }
        return true;
    }

    bool remove_job(const std::string &job_id, std::string &) override {
        std::lock_guard<std::mutex> g(mu);
        pts.erase(std::remove_if(pts.begin(), pts.end(), [&](const StoredPoint &p) { return p.job_id == job_id; }),
                  pts.end());
        return true;
    }

    // Score every stored vector against the query and keep the best k.
    bool search(const std::vector<float> &query, int k, std::vector<SearchHit> &hits, std::string &) override {
        std::lock_guard<std::mutex> g(mu);
        hits.clear();
        for (const StoredPoint &p : pts) {
            if (p.vec.size() != query.size()) continue;
            hits.push_back({p.id, p.job_id, dot(query.data(), p.vec.data(), (int)query.size())});
        }
        size_t keep = std::min(hits.size(), (size_t)std::max(k, 0));
        std::partial_sort(hits.begin(), hits.begin() + keep, hits.end(),
                          [](const SearchHit &a, const SearchHit &b) { return a.score > b.score; });
        hits.resize(keep);
        return true;
    }
};

// ---------------------------------------------------------------- Qdrant

class QdrantStore : public VectorStore {
    std::string host, collection;
    int port;
    bool use_query_api = true;       // newer Qdrant: /points/query. Older: /points/search.

    bool call(const char *method, const std::string &path, const std::string &body, Json &out, int &status,
              std::string &err) {
        HttpReply r;
        if (!http_request(host, port, method, path, body, r, err)) return false;
        status = r.status;
        std::string perr;
        if (!r.body.empty() && !json_parse(r.body, out, perr, 64)) out = Json();
        return true;
    }

    static std::string why(const Json &j, int status) {
        const Json &e = j["status"]["error"];
        return "Qdrant said " + std::to_string(status) + (e.is_string() ? ": " + e.s : "");
    }

  public:
    QdrantStore(const std::string &h, int p, const std::string &c) : host(h), collection(c), port(p) {}
    const char *name() const override { return "qdrant"; }

    bool init(int dim, std::string &err) {
        Json j;
        int status = 0;
        std::string base = "/collections/" + collection;
        if (!call("GET", base, "", j, status, err)) return false;
        if (status == 200) {
            const Json &size = j["result"]["config"]["params"]["vectors"]["size"];
            if (size.is_number() && (int)size.n != dim) {
                err = "Qdrant collection '" + collection + "' holds vectors of size " + std::to_string((int)size.n) +
                      ", not " + std::to_string(dim);
                return false;
            }
            return true;
        }
        if (status != 404) { err = why(j, status); return false; }
        std::string body = "{\"vectors\":{\"size\":" + std::to_string(dim) + ",\"distance\":\"Cosine\"}}";
        if (!call("PUT", base, body, j, status, err)) return false;
        if (status != 200) { err = why(j, status); return false; }
        return true;
    }

    bool upsert(const std::vector<StoredPoint> &points, std::string &err) override {
        if (points.empty()) return true;
        std::string body = "{\"points\":[";
        for (size_t i = 0; i < points.size(); i++) {
            if (i) body += ',';
            body += "{\"id\":" + std::to_string(points[i].id) + ",\"vector\":" + json_floats(points[i].vec) +
                    ",\"payload\":{\"job_id\":" + json_string(points[i].job_id) + "}}";
        }
        body += "]}";
        Json j;
        int status = 0;
        if (!call("PUT", "/collections/" + collection + "/points?wait=true", body, j, status, err)) return false;
        if (status != 200) { err = why(j, status); return false; }
        return true;
    }

    bool remove_job(const std::string &job_id, std::string &err) override {
        std::string body = "{\"filter\":{\"must\":[{\"key\":\"job_id\",\"match\":{\"value\":" + json_string(job_id) + "}}]}}";
        Json j;
        int status = 0;
        if (!call("POST", "/collections/" + collection + "/points/delete?wait=true", body, j, status, err)) return false;
        if (status != 200) { err = why(j, status); return false; }
        return true;
    }

    bool search(const std::vector<float> &query, int k, std::vector<SearchHit> &hits, std::string &err) override {
        hits.clear();
        Json j;
        int status = 0;
        const Json *list = nullptr;
        if (use_query_api) {
            std::string body = "{\"query\":" + json_floats(query) + ",\"limit\":" + std::to_string(k) + ",\"with_payload\":true}";
            if (!call("POST", "/collections/" + collection + "/points/query", body, j, status, err)) return false;
            if (status == 404 || status == 405) use_query_api = false;      // an older server
            else if (status != 200) { err = why(j, status); return false; }
            else list = &j["result"]["points"];
        }
        if (!use_query_api) {
            std::string body = "{\"vector\":" + json_floats(query) + ",\"limit\":" + std::to_string(k) + ",\"with_payload\":true}";
            if (!call("POST", "/collections/" + collection + "/points/search", body, j, status, err)) return false;
            if (status != 200) { err = why(j, status); return false; }
            list = &j["result"];
        }
        if (!list || !list->is_array()) { err = "unexpected reply from Qdrant"; return false; }
        for (const Json &p : list->a) {
            if (!p["id"].is_number() || !p["score"].is_number()) continue;
            const Json &job = p["payload"]["job_id"];
            hits.push_back({(uint64_t)p["id"].n, job.is_string() ? job.s : "", (float)p["score"].n});
        }
        return true;
    }
};

// A store that refuses writes while the shared counter is above zero. Used to watch retries work.
class FlakyStore : public VectorStore {
    std::unique_ptr<VectorStore> inner;
    std::shared_ptr<std::atomic<int>> refuse;

  public:
    FlakyStore(std::unique_ptr<VectorStore> s, std::shared_ptr<std::atomic<int>> r) : inner(std::move(s)), refuse(std::move(r)) {}
    const char *name() const override { return inner->name(); }
    bool upsert(const std::vector<StoredPoint> &points, std::string &err) override {
        if (refuse->fetch_sub(1) > 0) { err = "write refused (--fail-store test)"; return false; }
        refuse->fetch_add(1);                              // nothing to refuse: put the count back
        return inner->upsert(points, err);
    }
    bool remove_job(const std::string &job_id, std::string &err) override { return inner->remove_job(job_id, err); }
    bool search(const std::vector<float> &query, int k, std::vector<SearchHit> &hits, std::string &err) override {
        return inner->search(query, k, hits, err);
    }
};

}  // namespace

std::unique_ptr<VectorStore> make_brute_store() { return std::unique_ptr<VectorStore>(new BruteStore()); }

std::unique_ptr<VectorStore> make_qdrant_store(const std::string &url, const std::string &collection, int dim,
                                               std::string &err) {
    std::string rest = url;
    if (rest.compare(0, 8, "https://") == 0) { err = "https is not supported, use http:// to reach Qdrant"; return nullptr; }
    if (rest.compare(0, 7, "http://") == 0) rest = rest.substr(7);
    while (!rest.empty() && rest.back() == '/') rest.pop_back();
    int port = 6333;
    size_t colon = rest.rfind(':');
    if (colon != std::string::npos) {
        port = atoi(rest.c_str() + colon + 1);
        rest = rest.substr(0, colon);
    }
    if (rest.empty() || port <= 0 || port > 65535) { err = "bad Qdrant address: " + url; return nullptr; }
    for (char c : collection)
        if (!isalnum((unsigned char)c) && c != '_' && c != '-') { err = "bad collection name"; return nullptr; }

    std::unique_ptr<QdrantStore> s(new QdrantStore(rest, port, collection));
    if (!s->init(dim, err)) return nullptr;
    return std::unique_ptr<VectorStore>(s.release());
}

std::unique_ptr<VectorStore> make_flaky_store(std::unique_ptr<VectorStore> inner, std::shared_ptr<std::atomic<int>> refuse) {
    return std::unique_ptr<VectorStore>(new FlakyStore(std::move(inner), std::move(refuse)));
}
