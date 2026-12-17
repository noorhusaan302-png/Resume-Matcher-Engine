// embed_cache.h - remembers embeddings so the same text is never run through the model twice.
//
// An LRU cache: a hash map for instant lookup plus a linked list ordered by
// last use. When it is full, the least recently used entry is dropped.
// Optionally saved to disk (append-only), so a restart starts warm.
//
// An embedding is held once and shared: the cache, the job line it belongs to and the
// vector store all point at the same numbers. A line the cache drops stays alive for as
// long as a job still uses it.
#pragma once
#include <cstdint>
#include <cstdio>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

typedef std::shared_ptr<const std::vector<float>> SharedVec;

class EmbedCache {
  public:
    // 60,000 lines: the live internship list alone is about 30,000 (1,400 posts), and a line that fell out of
    // the cache has to go through the model again the next time the server starts.
    explicit EmbedCache(size_t capacity = 60000) : cap_(capacity) {}
    ~EmbedCache() { if (file_) fclose(file_); }

    // Load entries saved earlier and keep the file open to append new ones.
    // dim = numbers per embedding; a file written for another size is ignored.
    void open(const std::string &path, int dim) {
        std::lock_guard<std::mutex> g(mu_);
        dim_ = dim;
        FILE *f = fopen(path.c_str(), "rb");
        if (f) {
            int head[2];
            if (fread(head, sizeof(int), 2, f) == 2 && head[0] == MAGIC && head[1] == dim) {
                Key k;
                std::vector<float> v(dim);
                while (fread(&k, sizeof(k), 1, f) == 1 && fread(v.data(), sizeof(float), dim, f) == (size_t)dim)
                    insert(k, std::make_shared<const std::vector<float>>(v));
                loaded_ = map_.size();
                fclose(f);
                file_ = fopen(path.c_str(), "ab");
            } else {
                fclose(f);
                file_ = nullptr;
            }
        }
        if (!file_) {                                  // no file yet, or wrong format: start a new one
            file_ = fopen(path.c_str(), "wb");
            if (file_) {
                int head[2] = {MAGIC, dim};
                fwrite(head, sizeof(int), 2, file_);
                fflush(file_);
            }
        }
    }

    // The remembered embedding of this text, or nullptr. Nothing is copied.
    SharedVec get(const std::string &text) {
        std::lock_guard<std::mutex> g(mu_);
        auto it = map_.find(key_of(text));
        if (it == map_.end()) { misses_++; return nullptr; }
        order_.splice(order_.begin(), order_, it->second);    // mark as just used
        hits_++;
        return it->second->second;
    }

    // Remembers v and returns the copy every holder should share. If the text is already
    // known, the one that is kept is returned and v is dropped.
    SharedVec put(const std::string &text, std::vector<float> v) {
        std::lock_guard<std::mutex> g(mu_);
        Key k = key_of(text);
        auto it = map_.find(k);
        if (it != map_.end()) return it->second->second;
        SharedVec sv = std::make_shared<const std::vector<float>>(std::move(v));
        insert(k, sv);
        if (file_ && (int)sv->size() == dim_) {
            fwrite(&k, sizeof(k), 1, file_);
            fwrite(sv->data(), sizeof(float), sv->size(), file_);
            fflush(file_);
        }
        return sv;
    }

    struct Stats { size_t entries, capacity, hits, misses, loaded_from_disk; };
    Stats stats() {
        std::lock_guard<std::mutex> g(mu_);
        return {map_.size(), cap_, hits_, misses_, loaded_};
    }

  private:
    // The key is two independent 64-bit hashes of the text plus its length, so
    // two different texts landing on the same key is not a practical concern.
    struct Key {
        uint64_t a, b;
        uint64_t len;
        bool operator==(const Key &o) const { return a == o.a && b == o.b && len == o.len; }
    };
    struct KeyHash { size_t operator()(const Key &k) const { return (size_t)(k.a ^ (k.b * 0x9E3779B97F4A7C15ull)); } };
    typedef std::pair<Key, SharedVec> Entry;

    static Key key_of(const std::string &s) {
        uint64_t a = 1469598103934665603ull;           // FNV-1a
        uint64_t b = 5381;                             // djb2-style, different mixing
        for (unsigned char c : s) {
            a = (a ^ c) * 1099511628211ull;
            b = (b * 33) ^ ((uint64_t)c + 0x9E3779B97F4A7C15ull + (b << 6) + (b >> 2));
        }
        return {a, b, (uint64_t)s.size()};
    }

    void insert(const Key &k, const SharedVec &v) {             // caller holds the lock
        auto it = map_.find(k);
        if (it != map_.end()) { it->second->second = v; return; }
        order_.emplace_front(k, v);
        map_[k] = order_.begin();
        if (map_.size() > cap_) {
            map_.erase(order_.back().first);
            order_.pop_back();
        }
    }

    static const int MAGIC = 34567;
    size_t cap_;
    int dim_ = 0;
    std::mutex mu_;
    std::list<Entry> order_;                           // most recently used first
    std::unordered_map<Key, std::list<Entry>::iterator, KeyHash> map_;
    size_t hits_ = 0, misses_ = 0, loaded_ = 0;
    FILE *file_ = nullptr;
};
