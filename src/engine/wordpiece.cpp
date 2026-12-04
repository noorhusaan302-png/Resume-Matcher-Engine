// wordpiece.cpp - BERT uncased tokenizer, step for step the same as Hugging Face's
// BertTokenizer (BasicTokenizer + WordpieceTokenizer).
//
//   1. clean:   drop control characters, turn every kind of space into ' '
//   2. CJK:     put spaces around Chinese/Japanese characters (each is its own word)
//   3. split on whitespace
//   4. fold:    lowercase and strip accents  (Café -> cafe)
//   5. split off every punctuation character as its own word
//   6. WordPiece each word: longest piece from the vocab, then "##" pieces for the rest
#include "wordpiece.h"
#include "unicode_tables.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>

namespace {

template <size_t N>
bool in_ranges(const uint32_t (&r)[N][2], uint32_t cp) {
    size_t lo = 0, hi = N;                         // binary search over sorted ranges
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (cp < r[mid][0]) hi = mid;
        else if (cp > r[mid][1]) lo = mid + 1;
        else return true;
    }
    return false;
}

bool is_whitespace(uint32_t cp) { return in_ranges(UT_WHITESPACE, cp); }
bool is_control(uint32_t cp) { return in_ranges(UT_CONTROL, cp); }
bool is_punct(uint32_t cp) { return in_ranges(UT_PUNCT, cp); }

bool is_cjk(uint32_t cp) {
    return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
           (cp >= 0x20000 && cp <= 0x2A6DF) || (cp >= 0x2A700 && cp <= 0x2B73F) ||
           (cp >= 0x2B740 && cp <= 0x2B81F) || (cp >= 0x2B820 && cp <= 0x2CEAF) ||
           (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0x2F800 && cp <= 0x2FA1F);
}

void put_utf8(std::string &out, uint32_t cp) {
    if (cp < 0x80) out += (char)cp;
    else if (cp < 0x800) { out += (char)(0xC0 | (cp >> 6)); out += (char)(0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) {
        out += (char)(0xE0 | (cp >> 12)); out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F));
    } else {
        out += (char)(0xF0 | (cp >> 18)); out += (char)(0x80 | ((cp >> 12) & 0x3F));
        out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F));
    }
}

// UTF-8 bytes -> codepoints. Broken bytes become U+FFFD, which step 1 then drops
// (Python would refuse to decode them at all).
std::vector<uint32_t> decode_utf8(const std::string &s) {
    std::vector<uint32_t> out;
    size_t i = 0, n = s.size();
    while (i < n) {
        unsigned char c = (unsigned char)s[i];
        uint32_t cp;
        size_t len;
        if (c < 0x80) { cp = c; len = 1; }
        else if (c >= 0xC2 && c <= 0xDF) { cp = c & 0x1F; len = 2; }
        else if (c >= 0xE0 && c <= 0xEF) { cp = c & 0x0F; len = 3; }
        else if (c >= 0xF0 && c <= 0xF4) { cp = c & 0x07; len = 4; }
        else { out.push_back(0xFFFD); i++; continue; }
        bool ok = i + len <= n;
        for (size_t k = 1; ok && k < len; k++) {
            unsigned char d = (unsigned char)s[i + k];
            if ((d & 0xC0) != 0x80) ok = false;
            else cp = (cp << 6) | (d & 0x3F);
        }
        if (ok && ((len == 3 && cp < 0x800) || (len == 4 && (cp < 0x10000 || cp > 0x10FFFF)) ||
                   (cp >= 0xD800 && cp <= 0xDFFF)))
            ok = false;                              // overlong forms and surrogates are invalid
        if (!ok) { out.push_back(0xFFFD); i++; continue; }
        out.push_back(cp);
        i += len;
    }
    return out;
}

// Step 4 for one character: lowercase + remove accents, as UTF-8.
void fold_into(std::string &out, uint32_t cp) {
    if (cp >= 0xAC00 && cp <= 0xD7A3) {              // Korean syllables split into their jamo
        uint32_t s = cp - 0xAC00;
        put_utf8(out, 0x1100 + s / (21 * 28));
        put_utf8(out, 0x1161 + (s % (21 * 28)) / 28);
        if (s % 28) put_utf8(out, 0x11A7 + s % 28);
        return;
    }
    size_t lo = 0, hi = sizeof(UT_FOLD) / sizeof(UT_FOLD[0]);
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (cp < UT_FOLD[mid][0]) hi = mid;
        else if (cp > UT_FOLD[mid][0]) lo = mid + 1;
        else { out.append(UT_FOLD_BLOB + UT_FOLD[mid][1], UT_FOLD[mid][2]); return; }
    }
    put_utf8(out, cp);
}

}  // namespace

bool WordPiece::load(const char *path) {
    std::ifstream f(path);
    if (!f) { printf("can't open %s (run: python export_minilm.py)\n", path); return false; }
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        ids.emplace(line, (int)vocab.size());
        vocab.push_back(line);
    }
    auto find = [&](const char *t, int fallback) { auto it = ids.find(t); return it == ids.end() ? fallback : it->second; };
    cls = find("[CLS]", 101);
    sep = find("[SEP]", 102);
    unk = find("[UNK]", 100);
    return !vocab.empty();
}

std::vector<std::string> WordPiece::pieces(const std::string &text) const {
    // Steps 1-3: clean, space out CJK, and cut into words at whitespace.
    std::vector<std::vector<uint32_t>> words(1);
    for (uint32_t cp : decode_utf8(text)) {
        if (cp == 0 || cp == 0xFFFD || is_control(cp)) continue;
        if (is_whitespace(cp) || is_cjk(cp)) {
            if (!words.back().empty()) words.emplace_back();
            if (is_cjk(cp)) { words.back().push_back(cp); words.emplace_back(); }
            continue;
        }
        words.back().push_back(cp);
    }

    // Steps 4-5: fold each word, then make every punctuation character its own word.
    std::vector<std::string> basic;
    for (const auto &w : words) {
        if (w.empty()) continue;
        std::string folded;
        for (uint32_t cp : w) fold_into(folded, cp);
        std::string cur;
        for (uint32_t cp : decode_utf8(folded)) {
            if (is_whitespace(cp)) { if (!cur.empty()) basic.push_back(cur); cur.clear(); continue; }
            if (is_punct(cp)) {
                if (!cur.empty()) basic.push_back(cur);
                cur.clear();
                std::string p;
                put_utf8(p, cp);
                basic.push_back(p);
                continue;
            }
            put_utf8(cur, cp);
        }
        if (!cur.empty()) basic.push_back(cur);
    }

    // Step 6: WordPiece, greedy longest match first.
    std::vector<std::string> out;
    for (const std::string &word : basic) {
        std::vector<uint32_t> cps = decode_utf8(word);
        if (cps.size() > 100) { out.push_back("[UNK]"); continue; }
        std::vector<size_t> starts;                   // byte offset of each character
        size_t off = 0;
        for (uint32_t cp : cps) {
            starts.push_back(off);
            off += cp < 0x80 ? 1 : cp < 0x800 ? 2 : cp < 0x10000 ? 3 : 4;
        }
        starts.push_back(off);

        std::vector<std::string> sub;
        bool bad = false;
        size_t start = 0;
        while (start < cps.size()) {
            size_t end = cps.size();
            std::string found;
            while (start < end) {
                std::string piece = word.substr(starts[start], starts[end] - starts[start]);
                if (start > 0) piece = "##" + piece;
                if (ids.count(piece)) { found = piece; break; }
                end--;
            }
            if (found.empty()) { bad = true; break; }
            sub.push_back(found);
            start = end;
        }
        if (bad) out.push_back("[UNK]");
        else out.insert(out.end(), sub.begin(), sub.end());
    }
    return out;
}

std::vector<int> WordPiece::encode(const std::string &text, int max_len) const {
    std::vector<int> out{cls};
    for (const std::string &p : pieces(text)) {
        if ((int)out.size() >= max_len - 1) break;   // leave room for [SEP]
        auto it = ids.find(p);
        out.push_back(it == ids.end() ? unk : it->second);
    }
    out.push_back(sep);
    return out;
}
