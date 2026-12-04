// tokenizer.h - text <-> token ids, using GPT-2's byte-pair encoding (BPE).
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

struct Tokenizer {
    std::vector<std::string> vocab;   // id -> the raw bytes of that token
    int byte_to_id[256];              // the 256 single-byte tokens
    // merge rules: (left id, right id) -> (priority, merged id). Lower priority number wins.
    std::unordered_map<uint64_t, std::pair<int, int>> merges;

    bool load(const char *path);
    std::vector<int> encode(const std::string &text) const;
    std::string decode(int id) const;
    std::string decode(const std::vector<int> &ids) const;

  private:
    void bpe(std::vector<int> &ids) const;
};
