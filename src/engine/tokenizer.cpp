// tokenizer.cpp - GPT-2's tokenizer.
//
// encode() has two stages:
//   1. Cut the text into chunks: a word with its leading space, a number,
//      a run of punctuation, a run of whitespace.
//   2. Inside each chunk, start with one token per byte, then keep gluing the
//      highest-priority neighbouring pair together until no rule applies (BPE).
#include "tokenizer.h"
#include <climits>
#include <cstdio>

static uint64_t pair_key(int a, int b) { return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b; }

bool Tokenizer::load(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { printf("can't open %s (run: python export.py)\n", path); return false; }
    int head[2];
    if (fread(head, sizeof(int), 2, f) != 2 || head[0] != 54321) {
        printf("%s: bad header\n", path);
        fclose(f);
        return false;
    }
    vocab.resize(head[1]);
    for (int i = 0; i < 256; i++) byte_to_id[i] = -1;
    for (int i = 0; i < head[1]; i++) {
        int len;
        if (fread(&len, sizeof(int), 1, f) != 1) { fclose(f); return false; }
        vocab[i].resize(len);
        if (len > 0 && fread(&vocab[i][0], 1, len, f) != (size_t)len) { fclose(f); return false; }
        if (len == 1) byte_to_id[(unsigned char)vocab[i][0]] = i;
    }
    int n_merges;
    if (fread(&n_merges, sizeof(int), 1, f) != 1) { fclose(f); return false; }
    for (int r = 0; r < n_merges; r++) {
        int t[3];   // left id, right id, merged id
        if (fread(t, sizeof(int), 3, f) != 3) { fclose(f); return false; }
        merges[pair_key(t[0], t[1])] = {r, t[2]};
    }
    fclose(f);
    return true;
}

std::string Tokenizer::decode(int id) const {
    if (id < 0 || id >= (int)vocab.size()) return "";
    return vocab[id];
}

std::string Tokenizer::decode(const std::vector<int> &ids) const {
    std::string s;
    for (int id : ids) s += decode(id);
    return s;
}

// Glue pairs together until no merge rule matches.
void Tokenizer::bpe(std::vector<int> &ids) const {
    while (ids.size() >= 2) {
        // find the neighbouring pair with the best (lowest) priority
        int best_rank = INT_MAX, best_a = 0, best_b = 0, best_merged = -1;
        for (size_t i = 0; i + 1 < ids.size(); i++) {
            auto it = merges.find(pair_key(ids[i], ids[i + 1]));
            if (it != merges.end() && it->second.first < best_rank) {
                best_rank = it->second.first;
                best_merged = it->second.second;
                best_a = ids[i];
                best_b = ids[i + 1];
            }
        }
        if (best_merged < 0) break;   // nothing left to merge
        // replace every occurrence of that pair, left to right
        std::vector<int> out;
        for (size_t i = 0; i < ids.size();) {
            if (i + 1 < ids.size() && ids[i] == best_a && ids[i + 1] == best_b) {
                out.push_back(best_merged);
                i += 2;
            } else {
                out.push_back(ids[i]);
                i++;
            }
        }
        ids.swap(out);
    }
}

// Character classes for the chunking stage.
// Simplification: every non-ASCII byte counts as a letter. That is right for
// accented letters and most scripts, but emoji and fancy punctuation (curly
// quotes, long dashes) may be split differently from OpenAI's tokenizer.
static bool is_space(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}
static bool is_letter(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80;
}
static bool is_digit(unsigned char c) { return c >= '0' && c <= '9'; }

// Length of the chunk that starts at s[i]. Mirrors GPT-2's regex:
//   's|'t|'re|'ve|'m|'ll|'d| ?letters+| ?digits+| ?other+|\s+(?!\S)|\s+
static size_t chunk_len(const std::string &s, size_t i) {
    size_t n = s.size();
    auto at = [&](size_t j) { return (unsigned char)s[j]; };

    // contractions: 's 't 're 've 'm 'll 'd
    if (s[i] == '\'' && i + 1 < n) {
        char c1 = s[i + 1], c2 = (i + 2 < n) ? s[i + 2] : 0;
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }

    // an optional single space, then a run of one kind of character
    size_t j = (s[i] == ' ' && i + 1 < n) ? i + 1 : i;
    if (!is_space(at(j))) {
        size_t e = j;
        if (is_letter(at(j))) {
            while (e < n && is_letter(at(e))) e++;
        } else if (is_digit(at(j))) {
            while (e < n && is_digit(at(e))) e++;
        } else {
            while (e < n && !is_space(at(e)) && !is_letter(at(e)) && !is_digit(at(e))) e++;
        }
        return e - i;
    }

    // a run of whitespace. If text follows it, leave the last whitespace
    // character behind so it can attach to the next word (" word").
    size_t e = i;
    while (e < n && is_space(at(e))) e++;
    if (e < n && e - i > 1) e--;
    return e - i;
}

std::vector<int> Tokenizer::encode(const std::string &text) const {
    std::vector<int> out;
    for (size_t i = 0; i < text.size();) {
        size_t len = chunk_len(text, i);
        std::vector<int> ids;
        for (size_t j = i; j < i + len; j++) ids.push_back(byte_to_id[(unsigned char)text[j]]);
        bpe(ids);
        out.insert(out.end(), ids.begin(), ids.end());
        i += len;
    }
    return out;
}
