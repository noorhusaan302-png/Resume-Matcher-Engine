// bm25.cpp - tokenizer, BM25 index and rank fusion for the keyword side of retrieval.
#include "bm25.h"
#include "resume.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <set>

static const float K1 = 1.2f, B = 0.75f;      // the usual Okapi BM25 settings
static const float RRF_K = 60;                // the usual RRF constant: flattens the gap between rank 1 and rank 2

namespace {

// Words that say nothing about a job. "s" and "t" are what is left of "'s" and "n't".
const std::set<std::string> &stopwords() {
    static const std::set<std::string> w = {
        "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "do", "for", "from", "had", "has", "have",
        "i", "if", "in", "into", "is", "it", "its", "may", "must", "my", "not", "of", "on", "or", "other", "our", "s",
        "such", "t", "than", "that", "the", "their", "them", "then", "these", "they", "this", "to", "was", "we", "were",
        "will", "with", "you", "your", "etc", "e.g", "i.e"};
    return w;
}

bool word_char(unsigned char c) { return isalnum(c) || c >= 0x80; }     // bytes of UTF-8 letters stay inside a word

bool all_digits(const std::string &s) {
    for (unsigned char c : s) if (!isdigit(c)) return false;
    return !s.empty();
}

// One piece between spaces or slashes -> a clean word, or "" if nothing is left.
//   "c++," -> "c++"    ".net" -> ".net"    "node.js." -> "node.js"    "5+" -> "5"    "#1" -> "1"
std::string clean(std::string s) {
    while (!s.empty() && s.back() == '.') s.pop_back();
    size_t start = 0;
    while (start < s.size() && (s[start] == '+' || s[start] == '#')) start++;
    while (start < s.size() && s[start] == '.' && !(start + 1 < s.size() && isalpha((unsigned char)s[start + 1]))) start++;
    s = s.substr(start);
    size_t stem = s.size();
    while (stem > 0 && (s[stem - 1] == '+' || s[stem - 1] == '#')) stem--;
    if (stem < s.size() && all_digits(s.substr(0, stem))) s.resize(stem);        // "5+ years": the plus is not part of a name
    bool any = false;
    for (unsigned char c : s) any = any || word_char(c);
    if (!any) return "";

    // The only stemming: "systems" -> "system". Left alone when it could be wrong:
    // short words (aws, ios, news), "ss/us/is" endings (class, status, redis), and anything that is not plain letters.
    size_t n = s.size();
    if (n >= 5 && s[n - 1] == 's' && s[n - 2] != 's' && s[n - 2] != 'u' && s[n - 2] != 'i') {
        bool letters = true;
        for (unsigned char c : s) letters = letters && isalpha(c);
        if (letters) s.pop_back();
    }
    return s;
}

}  // namespace

std::vector<std::string> keyword_tokens(const std::string &text) {
    std::vector<std::string> out;
    auto emit = [&](const std::string &w) { if (!w.empty() && !stopwords().count(w)) out.push_back(w); };
    size_t i = 0;
    while (i < text.size()) {
        // A raw word: letters and digits, plus the few signs that tech names use.
        size_t j = i;
        std::string raw;
        for (; j < text.size(); j++) {
            unsigned char c = (unsigned char)text[j];
            if (!word_char(c) && c != '+' && c != '#' && c != '.' && c != '/') break;
            raw += (char)(c < 0x80 ? tolower(c) : c);
        }
        if (j == i) { i++; continue; }
        i = j;

        std::vector<std::string> parts;
        size_t at = 0;
        while (at <= raw.size()) {
            size_t slash = std::min(raw.find('/', at), raw.size());
            std::string p = clean(raw.substr(at, slash - at));
            if (!p.empty()) parts.push_back(p);
            at = slash + 1;
        }
        // "ci/cd", "ui/ux", "i/o", "a/b" are one name. "python/java" is two words.
        bool one_name = parts.size() >= 2;
        for (const std::string &p : parts) one_name = one_name && p.size() <= 2;
        if (one_name) {
            std::string joined = parts[0];
            for (size_t k = 1; k < parts.size(); k++) joined += "/" + parts[k];
            out.push_back(joined);
        } else {
            for (const std::string &p : parts) emit(p);
        }
    }
    return out;
}

std::string keyword_query(const std::string &resume) {
    std::string name = parse_resume(resume).name;
    if (name.empty()) return resume;
    // Find the name without minding upper and lower case (the parser turns "DANA DRIVER" into "Dana Driver").
    auto low = [](std::string s) { for (char &c : s) c = (char)tolower((unsigned char)c); return s; };
    size_t at = low(resume).find(low(name));
    if (at == std::string::npos) return resume;
    // Only the first place it stands (the header). "Driver" further down is the person's work, not their name.
    return resume.substr(0, at) + " " + resume.substr(at + name.size());
}

// ---------------------------------------------------------------- the index

void Bm25Index::remove_locked(const std::string &job_id) {
    auto it = docs_.find(job_id);
    if (it == docs_.end()) return;
    for (const auto &t : it->second.terms) {
        auto p = postings_.find(t.first);
        if (p == postings_.end()) continue;
        p->second.erase(job_id);
        if (p->second.empty()) postings_.erase(p);
    }
    total_len_ -= it->second.len;
    docs_.erase(it);
}

void Bm25Index::add(const std::string &job_id, const std::string &text) {
    std::map<std::string, int> count;
    Doc d;
    for (const std::string &w : keyword_tokens(text)) { count[w]++; d.len++; }
    d.terms.assign(count.begin(), count.end());

    std::lock_guard<std::mutex> g(mu_);
    remove_locked(job_id);
    for (const auto &t : d.terms) postings_[t.first][job_id] = t.second;
    total_len_ += d.len;
    docs_[job_id] = std::move(d);
}

bool Bm25Index::remove(const std::string &job_id) {
    std::lock_guard<std::mutex> g(mu_);
    if (!docs_.count(job_id)) return false;
    remove_locked(job_id);
    return true;
}

size_t Bm25Index::size() const {
    std::lock_guard<std::mutex> g(mu_);
    return docs_.size();
}

int Bm25Index::doc_count(const std::string &word) const {
    std::lock_guard<std::mutex> g(mu_);
    auto f = postings_.find(word);
    return f == postings_.end() ? 0 : (int)f->second.size();
}

std::vector<std::pair<std::string, float>> Bm25Index::search(const std::string &query, int k) const {
    std::vector<std::string> words = keyword_tokens(query);
    std::sort(words.begin(), words.end());
    words.erase(std::unique(words.begin(), words.end()), words.end());   // a word the resume repeats still counts once

    std::lock_guard<std::mutex> g(mu_);
    std::vector<std::pair<std::string, float>> out;
    if (docs_.empty()) return out;
    double n = (double)docs_.size(), avg_len = std::max(1.0, (double)total_len_ / n);
    std::map<std::string, double> score;
    for (const std::string &w : words) {
        auto p = postings_.find(w);
        if (p == postings_.end()) continue;
        double df = (double)p->second.size();
        double idf = std::log(1.0 + (n - df + 0.5) / (df + 0.5));        // rare words count more; never negative
        for (const auto &hit : p->second) {
            double tf = hit.second, len = docs_.at(hit.first).len;
            score[hit.first] += idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * len / avg_len));
        }
    }
    for (const auto &s : score) out.push_back({s.first, (float)s.second});
    std::stable_sort(out.begin(), out.end(), [](const std::pair<std::string, float> &a, const std::pair<std::string, float> &b) {
        return a.second > b.second;                                      // `score` is in job-id order, so ties stay in id order
    });
    if (k >= 0 && out.size() > (size_t)k) out.resize((size_t)k);
    return out;
}

// ---------------------------------------------------------------- fusion

std::vector<std::pair<std::string, float>> rrf_fuse(const std::vector<std::string> &dense,
                                                    const std::vector<std::string> &keyword, float w_dense,
                                                    float w_keyword) {
    std::map<std::string, float> score;
    if (w_dense > 0)
        for (size_t i = 0; i < dense.size(); i++) score[dense[i]] += w_dense / (RRF_K + (float)(i + 1));
    if (w_keyword > 0)
        for (size_t i = 0; i < keyword.size(); i++) score[keyword[i]] += w_keyword / (RRF_K + (float)(i + 1));
    std::vector<std::pair<std::string, float>> out(score.begin(), score.end());
    std::stable_sort(out.begin(), out.end(), [](const std::pair<std::string, float> &a, const std::pair<std::string, float> &b) {
        return a.second > b.second;                                      // `score` is in job-id order, so ties stay in id order
    });
    return out;
}
