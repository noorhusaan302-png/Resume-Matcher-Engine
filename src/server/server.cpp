// server.cpp - HTTP server written on raw POSIX sockets, no libraries.
//
//   GET    /                  the page (demo.html)
//   POST   /v1/completions    GPT-2 text, same request and response shape as OpenAI's completions API
//   POST   /v1/embeddings     MiniLM embeddings, same shape as OpenAI's embeddings API
//   GET    /v1/jobs           the saved job posts
//   POST   /v1/jobs           add a job post {title, company, url, text}; a job list may add
//                             {location, source, category, posted, fetched, no_sponsorship, citizen_only, title_only}
//   DELETE /v1/jobs/{id}      remove one
//   POST   /v1/match          {resume, top_k, threshold, llm} -> jobs ranked by fit; with --llm, the top few
//                             also get a language model's score and one-sentence reason.
//                             Optional: "retrieve": "hybrid"|"dense"|"keyword" (how candidates are picked),
//                             "candidates": N (how many go on to scoring), "debug": true (adds "candidate_ids";
//                             with debug, "dense_weight" and "keyword_weight" set the fusion weights)
//                             Filters: "posted_within_hours": N, "hide_no_sponsorship": true,
//                             "hide_citizen_only": true, "hide_title_only": true, "category": "software" or a list,
//                             "location": "us", "level": "sophomore", "graduating": 202812, "company_size": "startup",
//                             "jobs_from": "own" (only jobs added by hand) or "lists" (only jobs from a job list),
//                             "exclude": [job ids] (hidden jobs are never candidates), "min_fit": 0..1
//                             Scoring: "rules": false leaves out the must-have and years rules (fit_rules.h),
//                             "today": 202612 says what "present" means in the resume's dates
//   POST   /v1/parse          {resume} -> the resume as fields (name, education, skills, projects, jobs)
//   POST   /v1/bulk/jobs      {jobs:[{title, company, url, text}, ...]} -> add many job posts in the background
//   POST   /v1/bulk/match     {resumes:[{name, resume}, ...], top_k, threshold} -> match many resumes in the background
//   GET    /v1/bulk           the batches
//   GET    /v1/bulk/{id}      progress: done, failed, retrying, and the failed list with reasons
//   GET    /v1/bulk/{id}/items   every item with its result
//   POST   /v1/bulk/{id}/retry   send the failed items round again
//   GET    /v1/models         lists the loaded models
//   GET    /stats             request, token and cache counters
//   GET    /health            "ok"
//
// One thread per connection. There is only one GPT-2 engine (one KV cache), so a
// mutex lets one request generate at a time; the others wait their turn.
#include "server.h"
#include "bulk.h"
#include "llm.h"
#include "generate.h"
#include "json.h"
#include "resume.h"
#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cctype>
#include <vector>
#include <cerrno>
#include <cstdint>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <map>
#include <mutex>
#include <netinet/in.h>
#include <set>
#include <sstream>
#include <sys/socket.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>

// Limits. A public server has to assume every request is hostile.
static const size_t MAX_HEADER = 16 * 1024;     // bytes of HTTP headers
static const size_t MAX_BODY = 64 * 1024;       // bytes of JSON for a completion
static const size_t MAX_BODY_MATCH = 256 * 1024; // resumes and job posts are longer
static const size_t MAX_BODY_BULK = 8 * 1024 * 1024;   // a whole batch of them
static const int MAX_EMBED_INPUTS = 64;         // texts per /v1/embeddings request
static const int MAX_TOP_K = 50;                // jobs returned by /v1/match
static const int MAX_NEW_TOKENS = 512;          // per request
static const int MAX_CONNECTIONS = 32;          // open at once
static const int IO_TIMEOUT_S = 10;             // a silent client is dropped after this
static const double READ_DEADLINE_S = 20;       // the whole request must arrive within this

namespace {

struct Server {
    Engine *engine;                              // GPT-2. Null if its files are not there.
    const Tokenizer *tok;
    const Model *model;
    Matcher *matcher;                            // the resume matcher. Null if MiniLM is not there.
    EmbedCache *cache;
    ServerOptions opt;
    std::string demo_page;
    std::mutex engine_lock;                      // one generation at a time
    std::mutex embed_lock;                       // one embedding job at a time (each already uses every core)
    std::atomic<int> open_connections{0};
    std::atomic<long> n_requests{0}, n_completions{0}, n_tokens{0}, next_id{1};
    std::atomic<long> n_matches{0}, n_embeddings{0};
    double started = 0;
    std::unique_ptr<LlmJudge> llm;               // the optional language model. Null without --llm.
    std::atomic<long> n_llm{0};                  // verdicts given
    std::string admin_token;                     // --public: requests with this X-Admin-Token may still write
    // How many people used the page: matches, and the browsers they came from. A browser is a random id the page
    // makes once and keeps (localStorage), never an address, and nothing of the resume is counted or kept. With
    // --state the numbers are written to usage.json there, so they survive a restart.
    struct Usage {
        std::mutex mu;
        std::string file;
        long long since = 0;                     // unix seconds of the first count
        long matches = 0;                        // every /v1/match
        long page_matches = 0;                   // the ones the page sent (they carry a browser id)
        std::set<std::string> browsers;
    } usage;
    std::unique_ptr<BulkManager> bulk;           // background batches. Declared last: its workers stop first.

    Server(Engine *e, const Tokenizer *t, const Model *m, Matcher *mt, EmbedCache *c, const ServerOptions &o)
        : engine(e), tok(t), model(m), matcher(mt), cache(c), opt(o) {}
};

// The page's browser id: 8 to 64 letters, digits, '-' or '_'. Anything else is not counted as a browser.
bool good_browser_id(const std::string &s) {
    if (s.size() < 8 || s.size() > 64) return false;
    for (char c : s) if (!(isalnum((unsigned char)c) || c == '-' || c == '_')) return false;
    return true;
}

// Writes usage.json through a temporary file, so a crash mid-write never leaves half a file. Caller holds mu.
void usage_save(Server::Usage &u) {
    if (u.file.empty()) return;
    std::string out = "{\"since\":" + std::to_string(u.since) + ",\"matches\":" + std::to_string(u.matches) +
                      ",\"page_matches\":" + std::to_string(u.page_matches) + ",\"browsers\":[";
    bool first = true;
    for (const std::string &b : u.browsers) { out += (first ? "\"" : ",\"") + b + "\""; first = false; }
    out += "]}\n";
    std::string tmp = u.file + ".tmp";
    FILE *f = fopen(tmp.c_str(), "wb");
    if (!f) return;
    bool ok = fwrite(out.data(), 1, out.size(), f) == out.size();
    ok = fclose(f) == 0 && ok;
    if (ok) rename(tmp.c_str(), u.file.c_str());
    else remove(tmp.c_str());
}

void usage_load(Server::Usage &u) {
    u.since = (long long)time(nullptr);
    if (u.file.empty()) return;
    std::ifstream in(u.file, std::ios::binary);
    if (!in) return;
    std::stringstream ss;
    ss << in.rdbuf();
    Json j;
    std::string err;
    if (!json_parse(ss.str(), j, err) || !j.is_object()) { printf("  usage:          %s cannot be read (%s), counting from 0\n", u.file.c_str(), err.c_str()); return; }
    if (j["since"].is_number() && j["since"].n > 0) u.since = (long long)j["since"].n;
    if (j["matches"].is_number() && j["matches"].n >= 0) u.matches = (long)j["matches"].n;
    if (j["page_matches"].is_number() && j["page_matches"].n >= 0) u.page_matches = (long)j["page_matches"].n;
    for (const Json &b : j["browsers"].a) if (b.is_string() && good_browser_id(b.s)) u.browsers.insert(b.s);
}

void usage_count(Server &sv, const Json &req) {
    std::lock_guard<std::mutex> g(sv.usage.mu);
    sv.usage.matches++;
    if (req["browser"].is_string() && good_browser_id(req["browser"].s)) {
        sv.usage.page_matches++;
        sv.usage.browsers.insert(req["browser"].s);
    }
    usage_save(sv.usage);
}

double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------- sockets

// send() may send only part of the data. Keep going until all of it is out.
bool send_all(int fd, const char *data, size_t len) {
    while (len > 0) {
        ssize_t n = send(fd, data, len, 0);
        if (n <= 0) return false;                // client went away or timed out
        data += n;
        len -= (size_t)n;
    }
    return true;
}
bool send_all(int fd, const std::string &s) { return send_all(fd, s.data(), s.size()); }

// Has the client closed the connection? (Lets us stop generating for nobody.)
bool client_gone(int fd) {
    char c;
    ssize_t n = recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
    return n == 0;
}

const char *status_text(int code) {
    switch (code) {
        case 200: return "OK";
        case 202: return "Accepted";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 411: return "Length Required";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        case 431: return "Request Header Fields Too Large";
        case 503: return "Service Unavailable";
        default:  return "Error";
    }
}

bool send_response(int fd, int code, const char *type, const std::string &body) {
    char head[256];
    int n = snprintf(head, sizeof(head),
                     "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n"
                     "X-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n",
                     code, status_text(code), type, body.size());
    return send_all(fd, head, (size_t)n) && send_all(fd, body);
}

// ---------------------------------------------------------------- JSON out

// Model output is raw bytes and a token can end halfway through a UTF-8
// character. This moves the complete, valid characters from `pending` to the
// result and leaves an unfinished tail behind for the next token. Bytes that
// can never be valid become U+FFFD (the "?" diamond). flush = no more is coming.
std::string take_valid_utf8(std::string &pending, bool flush) {
    std::string out;
    size_t i = 0, n = pending.size();
    while (i < n) {
        unsigned char c = (unsigned char)pending[i];
        size_t len = c < 0x80 ? 1 : (c >= 0xC2 && c <= 0xDF) ? 2 : (c >= 0xE0 && c <= 0xEF) ? 3
                   : (c >= 0xF0 && c <= 0xF4) ? 4 : 0;
        bool bad = (len == 0);
        size_t have = 1;
        while (!bad && have < len && i + have < n) {
            unsigned char d = (unsigned char)pending[i + have];
            unsigned char lo = 0x80, hi = 0xBF;
            if (have == 1) {                      // tighter range for some second bytes
                if (c == 0xE0) lo = 0xA0;
                if (c == 0xED) hi = 0x9F;
                if (c == 0xF0) lo = 0x90;
                if (c == 0xF4) hi = 0x8F;
            }
            if (d < lo || d > hi) bad = true; else have++;
        }
        if (bad) { out += "\xEF\xBF\xBD"; i++; continue; }
        if (have < len) {                         // cut off at the end
            if (!flush) break;
            out += "\xEF\xBF\xBD";
            i = n;
            break;
        }
        out.append(pending, i, len);
        i += len;
    }
    pending.erase(0, i);
    return out;
}

std::string error_json(const std::string &msg) {
    return "{\"error\":{\"message\":" + json_string(msg) + ",\"type\":\"invalid_request_error\"}}";
}

// ---------------------------------------------------------------- JSON in

// A tiny JSON reader. It only understands what a completions request needs:
// one object whose values we care about are strings, numbers and booleans.
struct JsonReader {
    const std::string &s;
    size_t i = 0;
    std::string err;
    explicit JsonReader(const std::string &text) : s(text) {}

    void ws() { while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) i++; }
    bool eat(char c) { ws(); if (i < s.size() && s[i] == c) { i++; return true; } return false; }
    bool fail(const char *m) { if (err.empty()) err = m; return false; }

    static void add_utf8(std::string &o, unsigned cp) {
        if (cp < 0x80) o += (char)cp;
        else if (cp < 0x800) { o += (char)(0xC0 | (cp >> 6)); o += (char)(0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) {
            o += (char)(0xE0 | (cp >> 12)); o += (char)(0x80 | ((cp >> 6) & 0x3F)); o += (char)(0x80 | (cp & 0x3F));
        } else {
            o += (char)(0xF0 | (cp >> 18)); o += (char)(0x80 | ((cp >> 12) & 0x3F));
            o += (char)(0x80 | ((cp >> 6) & 0x3F)); o += (char)(0x80 | (cp & 0x3F));
        }
    }
    bool hex4(unsigned &v) {
        if (i + 4 > s.size()) return false;
        v = 0;
        for (int k = 0; k < 4; k++) {
            char c = s[i++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (unsigned)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (unsigned)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (unsigned)(c - 'A' + 10);
            else return false;
        }
        return true;
    }
    bool string(std::string &out) {
        out.clear();
        if (!eat('"')) return fail("expected a string");
        while (i < s.size()) {
            unsigned char c = (unsigned char)s[i++];
            if (c == '"') return true;
            if (c < 0x20) return fail("control character in string");
            if (c != '\\') { out += (char)c; continue; }
            if (i >= s.size()) break;
            char e = s[i++];
            switch (e) {
                case '"': out += '"'; break;   case '\\': out += '\\'; break;
                case '/': out += '/'; break;   case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;  case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;  case 't': out += '\t'; break;
                case 'u': {
                    unsigned cp;
                    if (!hex4(cp)) return fail("bad \\u escape");
                    if (cp >= 0xD800 && cp <= 0xDBFF) {          // first half of a surrogate pair
                        unsigned lo;
                        if (i + 2 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                            i += 2;
                            if (!hex4(lo) || lo < 0xDC00 || lo > 0xDFFF) return fail("bad surrogate pair");
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        } else cp = 0xFFFD;
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) cp = 0xFFFD;
                    add_utf8(out, cp);
                    break;
                }
                default: return fail("bad escape");
            }
        }
        return fail("unterminated string");
    }
    bool number(double &v) {
        ws();
        size_t start = i;
        while (i < s.size() && (isdigit((unsigned char)s[i]) || strchr("+-.eE", s[i]))) i++;
        if (i == start || i - start > 40) return fail("bad number");
        char *end = nullptr;
        std::string t = s.substr(start, i - start);
        v = strtod(t.c_str(), &end);
        if (!end || *end != 0) return fail("bad number");
        return true;
    }
    bool literal(const char *word) {
        ws();
        size_t n = strlen(word);
        if (s.compare(i, n, word) != 0) return false;
        i += n;
        return true;
    }
    // Skip any value we do not care about (nested objects and arrays included).
    bool skip(int depth = 0) {
        if (depth > 32) return fail("nested too deep");
        ws();
        if (i >= s.size()) return fail("unexpected end");
        char c = s[i];
        if (c == '"') { std::string t; return string(t); }
        if (c == '{' || c == '[') {
            char close = (c == '{') ? '}' : ']';
            i++;
            if (eat(close)) return true;
            while (true) {
                if (c == '{') { std::string k; if (!string(k) || !eat(':')) return fail("bad object"); }
                if (!skip(depth + 1)) return false;
                if (eat(',')) continue;
                if (eat(close)) return true;
                return fail("expected , or closing bracket");
            }
        }
        if (literal("true") || literal("false") || literal("null")) return true;
        double d;
        return number(d);
    }
};

struct CompletionRequest {
    std::string prompt;
    bool has_prompt = false;
    double max_tokens = 64, temperature = 1.0, top_k = 40, seed = -1;
    bool stream = false;
};

bool parse_request(const std::string &body, CompletionRequest &r, std::string &err) {
    JsonReader j(body);
    if (!j.eat('{')) { err = "body must be a JSON object"; return false; }
    if (!j.eat('}')) {
        while (true) {
            std::string key;
            if (!j.string(key) || !j.eat(':')) { err = j.err.empty() ? "bad JSON" : j.err; return false; }
            j.ws();
            bool ok = true;
            if (key == "prompt") {
                if (j.i < body.size() && body[j.i] != '"') { err = "prompt must be a string"; return false; }
                ok = j.string(r.prompt);
                r.has_prompt = ok;
            } else if (key == "max_tokens") ok = j.number(r.max_tokens);
            else if (key == "temperature") ok = j.number(r.temperature);
            else if (key == "top_k") ok = j.number(r.top_k);
            else if (key == "seed") { if (!j.literal("null")) ok = j.number(r.seed); }
            else if (key == "stream") {
                if (j.literal("true")) r.stream = true;
                else if (j.literal("false")) r.stream = false;
                else { err = "stream must be true or false"; return false; }
            } else ok = j.skip();             // model, n, stop, user, ... are accepted and ignored
            if (!ok) { err = j.err.empty() ? "bad JSON" : j.err; return false; }
            if (j.eat(',')) continue;
            if (j.eat('}')) break;
            err = "bad JSON";
            return false;
        }
    }
    j.ws();
    if (j.i != body.size()) { err = "extra text after JSON"; return false; }
    if (!r.has_prompt || r.prompt.empty()) { err = "prompt is required"; return false; }
    if (!(r.max_tokens >= 1 && r.max_tokens <= MAX_NEW_TOKENS)) {
        err = "max_tokens must be between 1 and " + std::to_string(MAX_NEW_TOKENS);
        return false;
    }
    if (!(r.temperature >= 0 && r.temperature <= 2)) { err = "temperature must be between 0 and 2"; return false; }
    if (!(r.top_k >= 0 && r.top_k <= 100000)) { err = "top_k must be 0 or more"; return false; }
    return true;
}

// ---------------------------------------------------------------- completions

void handle_completion(Server &sv, int fd, const std::string &body) {
    CompletionRequest req;
    std::string err;
    if (!parse_request(body, req, err)) { send_response(fd, 400, "application/json", error_json(err)); return; }

    std::vector<int> prompt = sv.tok->encode(req.prompt);
    int max_pos = sv.model->cfg.max_pos;
    if (prompt.empty() || (int)prompt.size() >= max_pos) {
        send_response(fd, 400, "application/json",
                      error_json("prompt is too long: the limit is " + std::to_string(max_pos - 1) + " tokens"));
        return;
    }

    GenOptions o;
    o.n_new = std::min((int)req.max_tokens, max_pos - (int)prompt.size());
    o.temp = (float)req.temperature;
    o.top_k = (int)req.top_k;
    o.seed = req.seed >= 0 ? (unsigned)req.seed : std::random_device{}();

    std::string id = "cmpl-" + std::to_string(sv.next_id++);
    long created = (long)time(nullptr);
    std::string head = "{\"id\":\"" + id + "\",\"object\":\"text_completion\",\"created\":" +
                       std::to_string(created) + ",\"model\":\"gpt2\",\"choices\":[{\"index\":0,\"text\":";

    if (req.stream) {
        if (!send_all(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                          "X-Accel-Buffering: no\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n"))
            return;
    }

    // Only one request may use the engine at a time.
    std::unique_lock<std::mutex> lock(sv.engine_lock);
    if (client_gone(fd)) return;                 // they gave up while waiting in line

    std::string pending, text;
    bool alive = true, hit_eos = false;
    double t0 = now_s();
    std::vector<int> out = generate(*sv.engine, prompt, sv.model->cfg.vocab, max_pos, o, [&](int t) {
        pending += sv.tok->decode(t);
        std::string piece = take_valid_utf8(pending, false);
        if (req.stream) {
            if (!piece.empty())
                alive = send_all(fd, "data: " + head + json_string(piece) + ",\"finish_reason\":null}]}\n\n");
        } else {
            text += piece;
            alive = !client_gone(fd);
        }
        return alive;                            // false stops the generation
    }, &hit_eos);
    double secs = now_s() - t0;
    lock.unlock();

    std::string tail = take_valid_utf8(pending, true);
    int n_out = (int)out.size();
    double tps = secs > 0 ? (prompt.size() + n_out) / secs : 0;
    sv.n_completions++;
    sv.n_tokens += n_out;
    printf("completion  prompt=%d tokens  generated=%d tokens  %.1f tok/s  %s%s\n", (int)prompt.size(),
           n_out, tps, req.stream ? "stream" : "json", alive ? "" : "  (client left)");
    fflush(stdout);
    if (!alive) return;

    char extra[256];
    snprintf(extra, sizeof(extra),
             ",\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d},"
             "\"timings\":{\"seconds\":%.3f,\"tokens_per_second\":%.1f}}",
             (int)prompt.size(), n_out, (int)prompt.size() + n_out, secs, tps);
    const char *finish = hit_eos ? "\"stop\"" : "\"length\"";

    if (req.stream) {
        send_all(fd, "data: " + head + json_string(tail) + ",\"finish_reason\":" + finish + "}]" + extra +
                         "\n\ndata: [DONE]\n\n");
    } else {
        send_response(fd, 200, "application/json",
                      head + json_string(text + tail) + ",\"finish_reason\":" + finish + "}]" + extra);
    }
}

// ---------------------------------------------------------------- embeddings and the matcher

bool starts_with(const std::string &s, const char *p) { return s.compare(0, strlen(p), p) == 0; }

void send_json(int fd, int code, const std::string &body) { send_response(fd, code, "application/json", body); }
void send_error(int fd, int code, const std::string &msg) { send_json(fd, code, error_json(msg)); }

std::string json_list(const std::vector<std::string> &v) {
    std::string o = "[";
    for (size_t i = 0; i < v.size(); i++) o += (i ? "," : "") + json_string(v[i]);
    return o + "]";
}

// Every request body here is one JSON object.
bool parse_object(int fd, const std::string &body, Json &j) {
    std::string err;
    if (!json_parse(body, j, err, 16)) { send_error(fd, 400, "bad JSON: " + err); return false; }
    if (!j.is_object()) { send_error(fd, 400, "body must be a JSON object"); return false; }
    return true;
}

// Text from the outside must be valid UTF-8 before it is stored or echoed back.
std::string clean_utf8(std::string s) { return take_valid_utf8(s, true); }

void handle_embeddings(Server &sv, int fd, const std::string &body) {
    Json j;
    if (!parse_object(fd, body, j)) return;
    std::vector<std::string> texts;
    const Json &in = j["input"];
    if (in.is_string()) texts.push_back(in.s);
    else if (in.is_array()) {
        for (const Json &e : in.a) {
            if (!e.is_string()) { send_error(fd, 400, "input must be a string or a list of strings"); return; }
            texts.push_back(e.s);
        }
    } else { send_error(fd, 400, "input is required: a string or a list of strings"); return; }
    if (texts.empty() || (int)texts.size() > MAX_EMBED_INPUTS) {
        send_error(fd, 400, "input must hold 1 to " + std::to_string(MAX_EMBED_INPUTS) + " texts");
        return;
    }
    for (std::string &t : texts) {
        t = clean_utf8(t);
        if (t.empty()) { send_error(fd, 400, "input texts must not be empty"); return; }
    }

    long tokens = 0;
    std::vector<std::vector<float>> vecs;
    {
        std::lock_guard<std::mutex> g(sv.embed_lock);
        vecs = sv.matcher->embed_all(texts, nullptr, nullptr, &tokens);
    }
    sv.n_embeddings += (long)texts.size();

    std::string out = "{\"object\":\"list\",\"model\":\"all-MiniLM-L6-v2\",\"data\":[";
    for (size_t i = 0; i < vecs.size(); i++) {
        out += (i ? "," : "");
        out += "{\"object\":\"embedding\",\"index\":" + std::to_string(i) + ",\"embedding\":" + json_floats(vecs[i]) + "}";
    }
    out += "],\"usage\":{\"prompt_tokens\":" + std::to_string(tokens) + ",\"total_tokens\":" + std::to_string(tokens) + "}}";
    send_json(fd, 200, out);
}

// Is `s` one word of the comma separated `allowed` (or, with `many`, a comma separated list of such words, or "")?
static bool words_allowed(const std::string &s, const std::string &allowed, bool many) {
    if (s.empty()) return true;
    if (s.size() > 80 || (!many && s.find(',') != std::string::npos)) return false;
    for (size_t a = 0; a <= s.size();) {
        size_t b = s.find(',', a);
        if (b == std::string::npos) b = s.size();
        if (b == a || !JobMeta::in_list(allowed, s.substr(a, b - a))) return false;
        a = b + 1;
    }
    return true;
}
// A month written as YYYYMM, 2000 to 2100.
static bool is_year_month(double n) {
    if (n != (double)(int)n) return false;
    int v = (int)n;
    return v >= 200001 && v <= 210012 && v % 100 >= 1 && v % 100 <= 12;
}

// The fields a job list adds to a post (tools/fetch_jobs.py). All optional. Returns false with `err` set
// when one has the wrong type; a field that is absent keeps its default.
bool read_job_meta(const Json &j, JobMeta &m, std::string &err) {
    for (const char *key : {"location", "source", "category"}) {
        const Json &v = j[key];
        if (v.is_null()) continue;
        if (!v.is_string()) { err = "location, source and category must be strings"; return false; }
        std::string s = v.s;
        (key[0] == 'l' ? m.location : key[0] == 's' ? m.source : m.category) = take_valid_utf8(s, true);
    }
    for (const char *key : {"posted", "fetched"}) {
        const Json &v = j[key];
        if (v.is_null()) continue;
        // Unix seconds. Anything before 2000 or after 2100 is a mistake (milliseconds, a year, a negative).
        if (!v.is_number() || v.n != (double)(long long)v.n || v.n < 946684800.0 || v.n > 4102444800.0) {
            err = "posted and fetched must be unix seconds (a whole number)";
            return false;
        }
        (key[0] == 'p' ? m.posted : m.fetched) = (long long)v.n;
    }
    for (const char *key : {"no_sponsorship", "citizen_only", "title_only"}) {
        const Json &v = j[key];
        if (v.is_null()) continue;
        if (!v.is_bool()) { err = "no_sponsorship, citizen_only and title_only must be true or false"; return false; }
        (key[0] == 'n' ? m.no_sponsorship : key[0] == 'c' ? m.citizen_only : m.title_only) = v.b;
    }
    // What tools/job_facts.py read from the post: where it is, which students it is for, how big the company is.
    struct Words { const char *key; std::string *to; const char *allowed; bool many; };
    for (const Words &w : {Words{"regions", &m.regions, "us,canada,other", true}, Words{"levels", &m.levels, "freshman,sophomore,junior,senior,grad", true},
                           Words{"size", &m.size, "startup,mid,big", false}}) {
        const Json &v = j[w.key];
        if (v.is_null()) continue;
        if (!v.is_string() || !words_allowed(v.s, w.allowed, w.many)) {
            err = std::string(w.key) + " must be " + (w.many ? "a comma separated list of: " : "one of: ") + w.allowed;
            return false;
        }
        *w.to = v.s;
    }
    for (const char *key : {"grad_from", "grad_to"}) {
        const Json &v = j[key];
        if (v.is_null()) continue;
        if (!v.is_number() || !(v.n == 0 || is_year_month(v.n))) { err = "grad_from and grad_to must be a month as YYYYMM, or 0"; return false; }
        (key[5] == 'f' ? m.grad_from : m.grad_to) = (int)v.n;
    }
    if (!j["remote"].is_null()) {
        if (!j["remote"].is_bool()) { err = "remote must be true or false"; return false; }
        m.remote = j["remote"].b;
    }
    if (!j["facts"].is_null()) {
        const Json &v = j["facts"];
        if (!v.is_number() || v.n != (double)(int)v.n || v.n < 0 || v.n > 100000) { err = "facts must be a small whole number"; return false; }
        m.facts = (int)v.n;
    }
    return true;
}

// The same fields as JSON members (with a leading comma). Always all of them, so the page need not guess.
std::string meta_json(const JobMeta &m) {
    return ",\"location\":" + json_string(m.location) + ",\"source\":" + json_string(m.source) + ",\"category\":" +
           json_string(m.category) + ",\"posted\":" +
           std::to_string(m.posted) + ",\"fetched\":" + std::to_string(m.fetched) + ",\"no_sponsorship\":" +
           (m.no_sponsorship ? "true" : "false") + ",\"citizen_only\":" + (m.citizen_only ? "true" : "false") +
           ",\"title_only\":" + (m.title_only ? "true" : "false") + ",\"regions\":" + json_string(m.regions) +
           ",\"remote\":" + (m.remote ? "true" : "false") + ",\"levels\":" + json_string(m.levels) +
           ",\"grad_from\":" + std::to_string(m.grad_from) + ",\"grad_to\":" + std::to_string(m.grad_to) +
           ",\"size\":" + json_string(m.size) + ",\"incomplete\":" + (m.incomplete ? "true" : "false");
}

// One job as JSON. `full` adds every line the post was cut into.
std::string job_json(const Job &job, bool full) {
    std::vector<std::string> skills = find_skills(job.text);
    std::string o = "{\"id\":" + json_string(job.id) + ",\"title\":" + json_string(job.title) + ",\"company\":" +
                    json_string(job.company) + ",\"url\":" + json_string(job.url) + meta_json(job.meta) + ",\"requirements\":" +
                    std::to_string(job.n_scored) + ",\"skills\":" + json_list(skills);
    if (full) {
        o += ",\"lines\":[";
        bool first = true;
        for (const JobChunk &c : job.chunks) {
            o += first ? "" : ",";
            first = false;
            o += "{\"text\":" + json_string(c.text) + ",\"kind\":\"" + kind_name(c.kind) + "\"}";
        }
        o += "]";
    }
    return o + "}";
}

void handle_jobs_list(Server &sv, int fd) {
    std::string o = "{\"object\":\"list\",\"data\":[";
    bool first = true;
    for (const std::shared_ptr<const Job> &j : sv.matcher->jobs()) {
        o += first ? "" : ",";
        first = false;
        o += job_json(*j, false);
    }
    send_json(fd, 200, o + "]}");
}

void handle_job_add(Server &sv, int fd, const std::string &body) {
    Json j;
    if (!parse_object(fd, body, j)) return;
    auto text_of = [&](const char *key, std::string &out) {
        const Json &v = j[key];
        if (v.is_null()) return true;
        if (!v.is_string()) return false;
        out = clean_utf8(v.s);
        return true;
    };
    std::string title, company, url, text;
    if (!text_of("title", title) || !text_of("company", company) || !text_of("url", url) || !text_of("text", text)) {
        send_error(fd, 400, "title, company, url and text must be strings");
        return;
    }
    // Only web links are stored: the page shows this as a clickable link.
    if (!url.empty() && !starts_with(url, "http://") && !starts_with(url, "https://")) {
        send_error(fd, 400, "url must start with http:// or https://");
        return;
    }
    Job job;
    std::string err;
    JobMeta meta;
    if (!read_job_meta(j, meta, err)) { send_error(fd, 400, err); return; }
    bool ok;
    {
        std::lock_guard<std::mutex> g(sv.embed_lock);
        ok = sv.matcher->add_job(title, company, url, text, job, err, meta);
    }
    if (!ok) { send_error(fd, 400, err); return; }
    printf("job added   %s  (%d requirement lines)\n", job.id.c_str(), job.n_scored);
    fflush(stdout);
    send_json(fd, 200, job_json(job, true));
}

void handle_job_delete(Server &sv, int fd, const std::string &id) {
    bool valid = !id.empty() && id.size() <= 32;
    for (char c : id) if (!isxdigit((unsigned char)c)) valid = false;
    if (!valid || !sv.matcher->remove_job(id)) { send_error(fd, 404, "no such job"); return; }
    send_json(fd, 200, "{\"id\":" + json_string(id) + ",\"deleted\":true}");
}

// The language model's view of the best few jobs: one request per job, sent at
// the same time. The answers go in `out`, in the same order as r.jobs. A job the
// model could not judge gets ok = false and the reason; the match itself is unaffected.
double llm_opinions(Server &sv, const std::string &resume, const MatchResult &r, std::vector<LlmVerdict> &out) {
    out.clear();
    if (!sv.llm) return 0;
    size_t n = std::min(r.jobs.size(), (size_t)std::max(sv.llm->options().top, 0));
    out.resize(n);
    double t0 = now_s();
    std::vector<std::thread> pool;
    for (size_t i = 0; i < n; i++)
        pool.emplace_back([&, i] {
            const JobMatch &m = r.jobs[i];
            if (sv.llm->options().rag) {
                // Retrieval-augmented: the matcher already found, for every requirement, the
                // resume line closest to it. The model reads those pairs and nothing else.
                // A line only counts as evidence when the matcher itself took it as an answer
                // (score at or over the threshold). The closest line to a requirement the resume
                // does not meet is still some line, and showing it made wrong jobs look half right:
                // measured with real models, that lowered the AUC (see README).
                std::vector<RagItem> items;
                for (const ReqMatch &q : m.reqs) {
                    if (q.matched) items.push_back({q.requirement, q.resume_line_index, q.resume_line});
                    else items.push_back({q.requirement, -1, ""});
                }
                out[i] = sv.llm->judge_rag(m.title, m.company, items);
                return;
            }
            std::vector<std::string> reqs;
            for (const ReqMatch &q : m.reqs) reqs.push_back(q.requirement);
            out[i] = sv.llm->judge(resume, m.title, m.company, reqs);
        });
    for (std::thread &t : pool) t.join();
    for (const LlmVerdict &v : out) sv.n_llm += v.ok;
    return now_s() - t0;
}

std::string llm_json(const LlmVerdict &v) {
    if (!v.ok) return "{\"error\":" + json_string(v.error) + "}";
    std::string o = "{\"score\":" + std::to_string(v.score) + ",\"reason\":" + json_string(v.reason) + ",\"ms\":" +
                    json_number(v.ms, 5) + ",\"cached\":" + (v.cached ? "true" : "false");
    if (v.rag) {
        o += ",\"cites\":[";
        for (size_t i = 0; i < v.cites.size(); i++)
            o += std::string(i ? "," : "") + "{\"line\":" + std::to_string(v.cites[i].line) + ",\"text\":" + json_string(v.cites[i].text) + "}";
        o += "],\"gaps\":" + json_list(v.gaps);
    }
    return o + "}";
}

void handle_match(Server &sv, int fd, const std::string &body) {
    Json j;
    if (!parse_object(fd, body, j)) return;
    if (!j["resume"].is_string()) { send_error(fd, 400, "resume is required (the resume as plain text)"); return; }
    std::string resume = clean_utf8(j["resume"].s);
    if (resume.size() > Matcher::MAX_RESUME_TEXT) {
        send_error(fd, 400, "resume is too long (limit " + std::to_string(Matcher::MAX_RESUME_TEXT) + " characters)");
        return;
    }
    double top_k = 10, threshold = 0.5;
    if (!j["top_k"].is_null()) {
        if (!j["top_k"].is_number()) { send_error(fd, 400, "top_k must be a number"); return; }
        top_k = j["top_k"].n;
    }
    if (!j["threshold"].is_null()) {
        if (!j["threshold"].is_number()) { send_error(fd, 400, "threshold must be a number"); return; }
        threshold = j["threshold"].n;
    }
    if (!(top_k >= 1 && top_k <= MAX_TOP_K)) { send_error(fd, 400, "top_k must be between 1 and " + std::to_string(MAX_TOP_K)); return; }
    if (!(threshold >= 0 && threshold <= 1)) { send_error(fd, 400, "threshold must be between 0 and 1"); return; }
    if (!j["llm"].is_null() && !j["llm"].is_bool()) { send_error(fd, 400, "llm must be true or false"); return; }
    bool want_llm = j["llm"].is_null() ? true : j["llm"].b;   // on when the server has a model, unless the request says no

    // How candidates are picked: the server's defaults (--retrieve and the weights), unless the request says otherwise.
    MatchOptions mo = sv.matcher->match_defaults();
    if (!j["retrieve"].is_null() && !(j["retrieve"].is_string() && parse_retrieve(j["retrieve"].s, mo.retrieve))) {
        send_error(fd, 400, "retrieve must be \"hybrid\", \"dense\" or \"keyword\"");
        return;
    }
    if (!j["candidates"].is_null()) {
        const Json &c = j["candidates"];
        if (!c.is_number() || c.n != (double)(int)c.n || c.n < 1 || c.n > Matcher::MAX_JOBS) {
            send_error(fd, 400, "candidates must be a whole number between 1 and " + std::to_string(Matcher::MAX_JOBS));
            return;
        }
        mo.candidates = (int)c.n;
    }
    if (!j["debug"].is_null() && !j["debug"].is_bool()) { send_error(fd, 400, "debug must be true or false"); return; }
    mo.debug = j["debug"].is_bool() && j["debug"].b;
    // The fusion weights can be tried per request, but only by somebody who is measuring (debug).
    for (const char *key : {"dense_weight", "keyword_weight"}) {
        const Json &w = j[key];
        if (w.is_null()) continue;
        if (!mo.debug) { send_error(fd, 400, std::string(key) + " needs \"debug\": true"); return; }
        if (!w.is_number() || !(w.n >= 0 && w.n <= 100)) { send_error(fd, 400, std::string(key) + " must be a number between 0 and 100"); return; }
        (key[0] == 'd' ? mo.w_dense : mo.w_keyword) = (float)w.n;
    }

    // Filters for a job list: how new the post is, and the two flags the lists carry.
    if (!j["posted_within_hours"].is_null()) {
        const Json &h = j["posted_within_hours"];
        if (!h.is_number() || !(h.n > 0 && h.n <= 24 * 366)) {
            send_error(fd, 400, "posted_within_hours must be a number between 0 and 8784 (one year)");
            return;
        }
        mo.filter.posted_after = (long long)time(nullptr) - (long long)(h.n * 3600);
    }
    for (const char *key : {"hide_no_sponsorship", "hide_citizen_only", "hide_title_only"}) {
        const Json &v = j[key];
        if (v.is_null()) continue;
        if (!v.is_bool()) { send_error(fd, 400, std::string(key) + " must be true or false"); return; }
        (key[5] == 'n' ? mo.filter.hide_no_sponsorship : key[5] == 'c' ? mo.filter.hide_citizen_only : mo.filter.hide_title_only) = v.b;
    }
    // "location": "us", "canada" or "remote". "level": the student's year. "company_size": "startup", "mid", "big".
    // "jobs_from": "own" or "lists", so the page can ask for a person's own jobs apart from the thousand listed ones.
    struct Pick { const char *key; std::string *to; const char *allowed; };
    for (const Pick &p : {Pick{"location", &mo.filter.place, "us,canada,remote"}, Pick{"level", &mo.filter.level, "freshman,sophomore,junior,senior,grad"},
                          Pick{"company_size", &mo.filter.size, "startup,mid,big"}, Pick{"jobs_from", &mo.filter.from, "own,lists"}}) {
        const Json &v = j[p.key];
        if (v.is_null()) continue;
        if (!v.is_string() || v.s.empty() || !words_allowed(v.s, p.allowed, false)) {
            send_error(fd, 400, std::string(p.key) + " must be one of: " + p.allowed);
            return;
        }
        *p.to = v.s;
    }
    // "graduating": the student's graduation month as YYYYMM. Jobs whose stated window leaves it out are hidden.
    if (!j["graduating"].is_null()) {
        if (!j["graduating"].is_number() || !is_year_month(j["graduating"].n)) { send_error(fd, 400, "graduating must be a month as YYYYMM, like 202812"); return; }
        mo.filter.graduating = (int)j["graduating"].n;
    }
    // "category": "software", or a list of them. Only jobs of those kinds are looked at.
    if (!j["category"].is_null()) {
        const Json &c = j["category"];
        std::vector<Json> one;
        if (c.is_string()) one.push_back(c);
        const std::vector<Json> &list = c.is_array() ? c.a : one;
        bool ok = (c.is_string() || c.is_array()) && !list.empty() && list.size() <= 16;
        for (const Json &e : list) {
            if (!ok) break;
            if (!e.is_string() || e.s.empty() || e.s.size() > 40) { ok = false; break; }
            std::string name = e.s;
            for (char &ch : name) ch = (char)tolower((unsigned char)ch);
            mo.filter.categories.push_back(name);
        }
        if (!ok) { send_error(fd, 400, "category must be a name like \"software\", or a list of up to 16 names"); return; }
    }
    // "exclude": job ids to leave out. The page sends the jobs a person has marked as applied.
    if (!j["exclude"].is_null()) {
        const Json &x = j["exclude"];
        bool ok = x.is_array() && x.a.size() <= (size_t)Matcher::MAX_JOBS;
        for (size_t i = 0; ok && i < x.a.size(); i++) {
            const Json &e = x.a[i];
            if (!e.is_string() || e.s.empty() || e.s.size() > 32) ok = false;
            else mo.filter.exclude.insert(e.s);
        }
        if (!ok) { send_error(fd, 400, "exclude must be a list of job ids (at most " + std::to_string(Matcher::MAX_JOBS) + ")"); return; }
    }
    // "rules": false gives the line-by-line score alone, without the must-have and years rules (the server's --no-rules).
    if (!j["rules"].is_null()) {
        if (!j["rules"].is_bool()) { send_error(fd, 400, "rules must be true or false"); return; }
        mo.rules = j["rules"].b;
    }
    // "today": the month that "present" in the resume's dates means, as YYYYMM. Default: now. For results that can be repeated.
    if (!j["today"].is_null()) {
        if (!j["today"].is_number() || !is_year_month(j["today"].n)) { send_error(fd, 400, "today must be a month as YYYYMM, like 202612"); return; }
        mo.today = year_month((int)j["today"].n);
    }
    double min_fit = 0;
    if (!j["min_fit"].is_null()) {
        if (!j["min_fit"].is_number() || !(j["min_fit"].n >= 0 && j["min_fit"].n <= 1)) {
            send_error(fd, 400, "min_fit must be a number between 0 and 1");
            return;
        }
        min_fit = j["min_fit"].n;
    }

    MatchResult r;
    {
        std::lock_guard<std::mutex> g(sv.embed_lock);
        r = sv.matcher->match(resume, (int)top_k, (float)threshold, mo);
    }
    sv.n_matches++;
    usage_count(sv, j);
    // min_fit: the list is best first, so everything from the first job under the bar goes. Done before
    // the language model, so it never reads a job the reply will not show.
    int below_min_fit = 0;
    if (min_fit > 0) {
        size_t keep = 0;
        while (keep < r.jobs.size() && r.jobs[keep].fit >= (float)min_fit) keep++;
        below_min_fit = (int)(r.jobs.size() - keep);
        r.jobs.resize(keep);
    }
    std::vector<LlmVerdict> opinions;                         // outside the lock: other matches need not wait for the model
    double t_llm = want_llm ? llm_opinions(sv, resume, r, opinions) : 0;
    printf("match       %d resume lines  %d of %d jobs scored  cache %zu hit / %zu miss  %zu pairs reranked  %.2f s"
           "  (embed %.1f ms, search %.1f ms in %d store calls, keywords %.1f ms, rerank %.1f ms, score %.1f ms,"
           " language model %.0f ms for %zu jobs)  retrieve %s\n",
           r.resume_lines, r.jobs_considered, r.jobs_total, r.cache_hits, r.cache_misses, r.pairs_reranked, r.seconds,
           r.t_embed * 1000, r.t_search * 1000, r.store_calls, r.t_keyword * 1000, r.t_rerank * 1000, r.t_score * 1000,
           t_llm * 1000, opinions.size(), r.retrieve.c_str());
    fflush(stdout);

    std::string o = "{\"object\":\"match\",\"jobs\":[";
    for (size_t i = 0; i < r.jobs.size(); i++) {
        const JobMatch &m = r.jobs[i];
        o += (i ? "," : "");
        o += "{\"id\":" + json_string(m.id) + ",\"title\":" + json_string(m.title) + ",\"company\":" +
             json_string(m.company) + ",\"url\":" + json_string(m.url) + meta_json(m.meta) + ",\"fit\":" + json_number(m.fit, 4) +
             ",\"matched\":" + std::to_string(m.matched) + ",\"total\":" + std::to_string(m.total) +
             ",\"skills_have\":" + json_list(m.skills_have) + ",\"skills_missing\":" + json_list(m.skills_missing) +
             ",\"keywords_missing\":" + json_list(m.terms_missing) + ",\"keywords_weak\":" + json_list(m.terms_weak) +
             // fit_rules.h: fit = fit_lines, cut for required must-haves that are missing and for too few years
             ",\"fit_lines\":" + json_number(m.fit_lines, 4) + ",\"must_have_missing\":" + json_list(m.must_missing) +
             ",\"years_asked\":" + json_number(m.years_asked, 4) + ",\"years_shown\":" + json_number(m.years_shown, 4) +
             ",\"skills_listed_only\":" + json_list(m.skills_listed);
        if (i < opinions.size()) o += ",\"llm\":" + llm_json(opinions[i]);
        o += ",\"requirements\":[";
        for (size_t k = 0; k < m.reqs.size(); k++) {
            const ReqMatch &q = m.reqs[k];
            o += (k ? "," : "");
            o += "{\"text\":" + json_string(q.requirement) + ",\"kind\":" + json_string(q.kind) + ",\"score\":" +
                 json_number(q.score, 4) + ",\"meaning\":" + json_number(q.semantic, 4) + ",\"matched\":" +
                 (q.matched ? "true" : "false") + ",\"resume_line\":" + json_string(q.resume_line) +
                 ",\"resume_line_index\":" + std::to_string(q.resume_line_index) +
                 ",\"skills_have\":" + json_list(q.skills_have) + ",\"skills_missing\":" + json_list(q.skills_missing) +
                 ",\"skills_listed_only\":" + json_list(q.skills_listed) +
                 ",\"must_have\":" + json_string(q.must) + ",\"must_have_shown\":" + (q.must_shown ? "true" : "false") +
                 ",\"features\":{\"cos\":" + json_number(q.feat.cos, 4) + ",\"cos3\":" + json_number(q.feat.cos3, 4) +
                 ",\"skill\":" + json_number(q.feat.skill, 4) + ",\"has_skills\":" + json_number(q.feat.has_skills, 1) +
                 ",\"ce\":" + json_number(q.feat.ce, 4) + "}}";
        }
        o += "]}";
    }
    o += "],\"resume_lines\":" + std::to_string(r.resume_lines) + ",\"resume_text_lines\":" + json_list(r.lines) + ",\"jobs_total\":" + std::to_string(r.jobs_total) +
         ",\"jobs_scored\":" + std::to_string(r.jobs_considered) + ",\"jobs_hidden\":" + std::to_string(r.jobs_hidden) +
         ",\"below_min_fit\":" + std::to_string(below_min_fit) + ",\"threshold\":" + json_number(threshold, 3) +
         ",\"cache\":{\"hits\":" + std::to_string(r.cache_hits) + ",\"misses\":" + std::to_string(r.cache_misses) +
         "},\"seconds\":" + json_number(r.seconds, 4) + ",\"timing_ms\":{\"embed\":" + json_number(r.t_embed * 1000, 4) +
         ",\"search\":" + json_number(r.t_search * 1000, 4) + ",\"keyword\":" + json_number(r.t_keyword * 1000, 4) + ",\"rerank\":" + json_number(r.t_rerank * 1000, 4) +
         ",\"score\":" + json_number(r.t_score * 1000, 4) + ",\"llm\":" + json_number(t_llm * 1000, 5) +
         "},\"vector_store\":" + json_string(r.store) +
         ",\"scoring\":" + json_string(r.scoring) + ",\"reranked\":" + (r.reranked ? "true" : "false") +
         ",\"pairs_reranked\":" + std::to_string(r.pairs_reranked) +
         ",\"retrieve\":" + json_string(r.retrieve) + ",\"store_calls\":" + std::to_string(r.store_calls) +
         ",\"rules\":" + (r.rules ? "true" : "false") + ",\"resume_years\":" + json_number(r.resume_years, 4) +
         ",\"resume_degree\":" + std::to_string(r.resume_degree);
    if (mo.debug) o += ",\"candidate_ids\":" + json_list(r.candidate_ids);
    if (sv.llm) o += ",\"llm_model\":" + json_string(sv.llm->options().model) + ",\"llm_jobs\":" + std::to_string(opinions.size());
    if (!r.warning.empty()) o += ",\"warning\":" + json_string(r.warning);
    send_json(fd, 200, o + "}");
}

// ---------------------------------------------------------------- bulk
//
// A batch is accepted, written to disk, and answered at once with an id. The
// items are then done in the background by run_bulk_item below, one try at a
// time. bulk.h decides what happens after each try (done, retry later, give up).

// The first line of a text with something on it, cut to a readable length.
std::string first_line(const std::string &text, size_t limit = 60) {
    size_t a = text.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = text.find_first_of("\r\n", a);
    std::string line = text.substr(a, b == std::string::npos ? std::string::npos : b - a);
    if (line.size() > limit) {
        line.resize(limit);
        line = clean_utf8(line);              // the cut may have landed inside a character
    }
    return line;
}

std::string text_field(const Json &obj, const char *key) {
    const Json &v = obj[key];
    return v.is_string() ? clean_utf8(v.s) : "";
}

// One try at one bulk item. Runs on a bulk worker thread.
//   Done   the item is finished; detail is its result
//   Fail   the item itself is wrong (no text, too long): trying again cannot help
//   Retry  something outside the item went wrong (the vector store refused the write): try again later
BulkOutcome run_bulk_item(Server &sv, const std::string &kind, const std::string &payload, const std::string &params) {
    Json item, par;
    std::string perr;
    if (!json_parse(payload, item, perr, 16) || !item.is_object())
        return BulkOutcome::fail(kind == "jobs" ? "each job must be an object like {\"title\": ..., \"text\": ...}"
                                                : "each resume must be text, or an object like {\"name\": ..., \"resume\": ...}");
    json_parse(params, par, perr, 16);

    if (kind == "jobs") {
        for (const char *key : {"title", "company", "url", "text"})
            if (!item[key].is_null() && !item[key].is_string()) return BulkOutcome::fail("title, company, url and text must be strings");
        std::string title = text_field(item, "title"), company = text_field(item, "company"),
                    url = text_field(item, "url"), text = text_field(item, "text");
        if (!url.empty() && !starts_with(url, "http://") && !starts_with(url, "https://"))
            return BulkOutcome::fail("url must start with http:// or https://");
        Job job;
        std::string err;
        JobMeta meta;
        if (!read_job_meta(item, meta, err)) return BulkOutcome::fail(err);
        bool ok;
        {
            std::lock_guard<std::mutex> g(sv.embed_lock);         // same lock as a single upload, so the two take turns
            ok = sv.matcher->add_job(title, company, url, text, job, err, meta);
        }
        if (!ok) return starts_with(err, "vector store:") ? BulkOutcome::retry(err) : BulkOutcome::fail(err);
        return BulkOutcome::done("{\"id\":" + json_string(job.id) + ",\"title\":" + json_string(job.title) + ",\"company\":" +
                                 json_string(job.company) + ",\"requirements\":" + std::to_string(job.n_scored) + "}");
    }

    // kind == "match"
    std::string resume = text_field(item, "resume");
    if (resume.find_first_not_of(" \t\r\n") == std::string::npos) return BulkOutcome::fail("resume is required (the resume as plain text)");
    if (resume.size() > Matcher::MAX_RESUME_TEXT)
        return BulkOutcome::fail("resume is too long (limit " + std::to_string(Matcher::MAX_RESUME_TEXT) + " characters)");
    int top_k = par["top_k"].is_number() ? (int)par["top_k"].n : 5;
    float threshold = par["threshold"].is_number() ? (float)par["threshold"].n : 0.5f;
    MatchResult r;
    {
        std::lock_guard<std::mutex> g(sv.embed_lock);
        r = sv.matcher->match(resume, top_k, threshold);
    }
    sv.n_matches++;
    if (r.resume_lines == 0) return BulkOutcome::fail(r.warning.empty() ? "could not find any lines in the resume" : r.warning);
    // A batch that asked for the language model wants it for every resume. If the
    // model cannot be reached the item is tried again later, like a store that is down.
    std::vector<LlmVerdict> opinions;
    if (par["llm"].is_bool() && par["llm"].b && sv.llm) {
        llm_opinions(sv, resume, r, opinions);
        for (const LlmVerdict &v : opinions)
            if (!v.ok) return BulkOutcome::retry(v.error);
    }
    std::string o = "{\"resume_lines\":" + std::to_string(r.resume_lines) + ",\"jobs_scored\":" + std::to_string(r.jobs_considered) +
                    ",\"seconds\":" + json_number(r.seconds, 4) + ",\"jobs\":[";
    for (size_t i = 0; i < r.jobs.size(); i++) {
        const JobMatch &m = r.jobs[i];
        o += (i ? "," : "");
        o += "{\"id\":" + json_string(m.id) + ",\"title\":" + json_string(m.title) + ",\"company\":" + json_string(m.company) +
             ",\"fit\":" + json_number(m.fit, 4) + ",\"matched\":" + std::to_string(m.matched) + ",\"total\":" +
             std::to_string(m.total) + ",\"skills_have\":" + json_list(m.skills_have) + ",\"skills_missing\":" +
             json_list(m.skills_missing) + ",\"keywords_missing\":" + json_list(m.terms_missing) +
             (i < opinions.size() ? ",\"llm\":" + llm_json(opinions[i]) : "") + "}";
    }
    o += "]";
    if (!r.warning.empty()) o += ",\"warning\":" + json_string(r.warning);
    return BulkOutcome::done(o + "}");
}

void send_bulk_accepted(Server &sv, int fd, const std::string &kind, const std::string &params,
                        const std::vector<BulkInput> &items) {
    std::string id, err;
    bool existing = false;
    if (!sv.bulk->submit(kind, params, items, id, existing, err)) {
        send_error(fd, starts_with(err, "too many batches") || starts_with(err, "could not write") ? 503 : 400, err);
        return;
    }
    printf("bulk %-6s %s  %zu items%s\n", kind.c_str(), id.c_str(), items.size(), existing ? "  (already known, not started again)" : "");
    fflush(stdout);
    send_json(fd, 202, "{\"object\":\"bulk\",\"id\":" + json_string(id) + ",\"kind\":" + json_string(kind) + ",\"total\":" +
                       std::to_string(items.size()) + ",\"existing\":" + (existing ? "true" : "false") +
                       ",\"status\":" + json_string("/v1/bulk/" + id) + "}");
}

// POST /v1/bulk/jobs  {"jobs":[{title, company, url, text, and the optional job-list fields}, ...]}
void handle_bulk_jobs(Server &sv, int fd, const std::string &body) {
    Json j;
    if (!parse_object(fd, body, j)) return;
    if (!j["jobs"].is_array()) { send_error(fd, 400, "jobs is required (a list of job posts)"); return; }
    std::vector<BulkInput> items;
    for (const Json &e : j["jobs"].a) {
        BulkInput in;
        if (e.is_object()) {
            // Only the fields that are used are kept, and the id is a hash of them (below): the same post with the
            // same list fields always gets the same id, however the rest of the request looks. The list fields
            // count too: a list read again later carries a new "fetched" time, and that has to reach the job, or
            // the loader would take the job for one that left the lists and remove it.
            std::string title = text_field(e, "title");
            in.label = title.empty() ? "(no title)" : first_line(title);
            in.payload = "{";
            bool first = true;
            for (const char *key : {"title", "company", "url", "text", "location", "source", "category", "posted", "fetched",
                                    "no_sponsorship", "citizen_only", "title_only", "regions", "remote", "levels", "grad_from", "grad_to",
                                    "size", "facts"}) {
                if (!e.has(key)) continue;
                in.payload += std::string(first ? "" : ",") + json_string(key) + ":" +
                              (e[key].is_string() ? json_string(clean_utf8(e[key].s)) : json_dump(e[key]));
                first = false;
            }
            in.payload += "}";
            in.id = bulk_hash(in.payload);
        } else {
            in.payload = json_dump(e);                              // not an object: it will fail with a clear reason
            in.id = bulk_hash(in.payload);
            in.label = "(not a job post)";
        }
        items.push_back(std::move(in));
    }
    send_bulk_accepted(sv, fd, "jobs", "{}", items);
}

// POST /v1/bulk/match  {"resumes":["text", {"name": ..., "resume": ...}, ...], "top_k": 5, "threshold": 0.5}
void handle_bulk_match(Server &sv, int fd, const std::string &body) {
    Json j;
    if (!parse_object(fd, body, j)) return;
    if (!j["resumes"].is_array()) { send_error(fd, 400, "resumes is required (a list of resumes)"); return; }
    double top_k = 5, threshold = 0.5;
    if (!j["top_k"].is_null()) {
        if (!j["top_k"].is_number()) { send_error(fd, 400, "top_k must be a number"); return; }
        top_k = j["top_k"].n;
    }
    if (!j["threshold"].is_null()) {
        if (!j["threshold"].is_number()) { send_error(fd, 400, "threshold must be a number"); return; }
        threshold = j["threshold"].n;
    }
    if (!(top_k >= 1 && top_k <= MAX_TOP_K)) { send_error(fd, 400, "top_k must be between 1 and " + std::to_string(MAX_TOP_K)); return; }
    if (!(threshold >= 0 && threshold <= 1)) { send_error(fd, 400, "threshold must be between 0 and 1"); return; }
    if (!j["llm"].is_null() && !j["llm"].is_bool()) { send_error(fd, 400, "llm must be true or false"); return; }
    bool want_llm = j["llm"].is_bool() && j["llm"].b;         // off unless asked: it is slow for a whole batch
    if (want_llm && !sv.llm) { send_error(fd, 400, "this server was started without a language model (--llm)"); return; }

    std::vector<BulkInput> items;
    int n = 0;
    for (const Json &e : j["resumes"].a) {
        n++;
        BulkInput in;
        std::string name, resume;
        bool usable = true;
        if (e.is_string()) resume = clean_utf8(e.s);
        else if (e.is_object() && (e["resume"].is_string() || e["resume"].is_null())) { name = text_field(e, "name"); resume = text_field(e, "resume"); }
        else usable = false;
        if (usable) {
            if (name.empty()) name = first_line(resume);            // usually the person's name
            if (name.empty()) name = "resume " + std::to_string(n);
            in.id = bulk_hash(resume);
            in.label = first_line(name);
            in.payload = "{\"name\":" + json_string(in.label) + ",\"resume\":" + json_string(resume) + "}";
        } else {
            in.payload = json_dump(e);
            in.id = bulk_hash(in.payload);
            in.label = "(not a resume)";
        }
        items.push_back(std::move(in));
    }
    std::string params = "{\"top_k\":" + std::to_string((int)top_k) + ",\"threshold\":" + json_number(threshold, 3) +
                         (want_llm ? ",\"llm\":true" : "") + "}";
    send_bulk_accepted(sv, fd, "match", params, items);
}

// GET /v1/bulk/{id}, GET /v1/bulk/{id}/items, POST /v1/bulk/{id}/retry
void handle_bulk_one(Server &sv, int fd, const std::string &method, const std::string &rest) {
    size_t slash = rest.find('/');
    std::string id = rest.substr(0, slash), action = slash == std::string::npos ? "" : rest.substr(slash + 1);
    bool valid = !id.empty() && id.size() <= 32;
    for (char c : id) if (!isxdigit((unsigned char)c)) valid = false;
    if (!valid) { send_error(fd, 404, "no such batch"); return; }

    if (action == "retry") {
        if (method != "POST") { send_error(fd, 405, "use POST"); return; }
        int n = sv.bulk->retry_failed(id);
        if (n < 0) { send_error(fd, 404, "no such batch"); return; }
        printf("bulk retry  %s  %d failed items put back in the line\n", id.c_str(), n);
        fflush(stdout);
        send_json(fd, 200, "{\"id\":" + json_string(id) + ",\"requeued\":" + std::to_string(n) + "}");
        return;
    }
    if (!action.empty() && action != "items") { send_error(fd, 404, "not found"); return; }
    if (method != "GET") { send_error(fd, 405, "use GET"); return; }
    std::string o = sv.bulk->status_json(id, action == "items");
    if (o.empty()) send_error(fd, 404, "no such batch");
    else send_json(fd, 200, o);
}

// The resume as fields. No model involved, so this works even when MiniLM is not loaded.
void handle_parse(int fd, const std::string &body) {
    Json j;
    if (!parse_object(fd, body, j)) return;
    if (!j["resume"].is_string()) { send_error(fd, 400, "resume is required (the resume as plain text)"); return; }
    std::string resume = clean_utf8(j["resume"].s);
    if (resume.size() > Matcher::MAX_RESUME_TEXT) {
        send_error(fd, 400, "resume is too long (limit " + std::to_string(Matcher::MAX_RESUME_TEXT) + " characters)");
        return;
    }
    ParsedResume r = parse_resume(resume);
    std::vector<std::string> skills = find_skills(resume);
    std::string o = resume_json(r);
    o.pop_back();                                            // reopen the object to add the skills the matcher recognises
    send_json(fd, 200, o + ",\"recognised_skills\":" + json_list(skills) + "}");
}

std::string stats_json(Server &sv) {
    char b[600];
    snprintf(b, sizeof(b),
             "{\"backend\":\"%s\",\"uptime_seconds\":%.0f,\"requests\":%ld,\"gpt2\":%s,\"matcher\":%s,"
             "\"completions\":%ld,\"tokens_generated\":%ld,\"max_new_tokens\":%d,\"context_tokens\":%d",
             sv.opt.backend.c_str(), now_s() - sv.started, sv.n_requests.load(), sv.engine ? "true" : "false",
             sv.matcher ? "true" : "false", sv.n_completions.load(), sv.n_tokens.load(), MAX_NEW_TOKENS,
             sv.model ? sv.model->cfg.max_pos : 0);
    std::string o = b;
    o += sv.opt.public_mode ? ",\"public\":true" : ",\"public\":false";
    {
        std::lock_guard<std::mutex> g(sv.usage.mu);
        o += ",\"usage\":{\"since\":" + std::to_string(sv.usage.since) + ",\"matches\":" + std::to_string(sv.usage.matches) +
             ",\"page_matches\":" + std::to_string(sv.usage.page_matches) + ",\"browsers\":" + std::to_string(sv.usage.browsers.size()) + "}";
    }
    if (sv.matcher) {
        EmbedCache::Stats c = sv.cache->stats();
        snprintf(b, sizeof(b),
                 ",\"matches\":%ld,\"texts_embedded\":%ld,\"jobs\":%zu,\"vector_store\":\"%s\",\"embed_backend\":\"%s\",\"reranker\":%s,\"scoring\":\"%s\","
                 "\"embedding_cache\":{\"entries\":%zu,\"capacity\":%zu,\"hits\":%zu,\"misses\":%zu,\"loaded_from_disk\":%zu}",
                 sv.n_matches.load(), sv.n_embeddings.load(), sv.matcher->jobs().size(), sv.opt.vector_store.c_str(), sv.opt.embed_backend.c_str(), sv.opt.reranker ? "true" : "false", sv.opt.scoring.c_str(),
                 c.entries, c.capacity, c.hits, c.misses, c.loaded_from_disk);
        o += b;
        // The jobs that came from a job list: how many per list, and when the list was last read.
        std::map<std::string, int> per_source;
        long long updated = 0, newest = 0;
        int listed = 0, facts = 0;
        for (const std::shared_ptr<const Job> &j : sv.matcher->jobs()) {
            if (j->meta.source.empty()) continue;
            listed++;
            // A role that is on two lists carries both names ("SimplifyJobs, vanshb03"): it counts for each.
            const std::string &src = j->meta.source;
            for (size_t a = 0; a <= src.size();) {
                size_t b = src.find(',', a);
                if (b == std::string::npos) b = src.size();
                size_t x = a, y = b;
                while (x < y && src[x] == ' ') x++;
                while (y > x && src[y - 1] == ' ') y--;
                if (y > x) per_source[src.substr(x, y - x)]++;
                a = b + 1;
            }
            updated = std::max(updated, j->meta.fetched);
            newest = std::max(newest, j->meta.posted);
            facts = listed == 1 ? j->meta.facts : std::min(facts, j->meta.facts);       // the oldest rules any listed job was read with
        }
        o += ",\"job_list\":{\"jobs\":" + std::to_string(listed) + ",\"updated\":" + std::to_string(updated) +
             ",\"newest_posted\":" + std::to_string(newest) + ",\"facts\":" + std::to_string(facts) + ",\"sources\":{";
        bool first = true;
        for (const auto &p : per_source) {
            o += (first ? "" : ",") + json_string(p.first) + ":" + std::to_string(p.second);
            first = false;
        }
        o += "}}";
    }
    if (sv.llm)
        o += ",\"llm\":{\"model\":" + json_string(sv.llm->options().model) + ",\"top\":" + std::to_string(sv.llm->options().top) +
             ",\"rag\":" + (sv.llm->options().rag ? "true" : "false") + ",\"verdicts\":" + std::to_string(sv.n_llm.load()) + ",\"requests\":" + std::to_string(sv.llm->calls()) +
             ",\"from_cache\":" + std::to_string(sv.llm->cache_hits()) + "}";
    return o + "}";
}

// --public: is this a request that changes the server, or reads what another visitor sent? Matching, parsing,
// the page and the job list are fine. Adding or removing jobs, every bulk upload, retry and result list, and
// GPT-2 are not. Reading a batch's progress is fine: the only batches are the job list's own.
bool public_refuses(const std::string &method, const std::string &path) {
    if (path == "/v1/completions") return true;
    if (path == "/v1/jobs") return method != "GET";
    if (starts_with(path, "/v1/jobs/")) return true;
    if (starts_with(path, "/v1/bulk")) {
        if (method != "GET") return true;
        if (path == "/v1/bulk" || path == "/v1/bulk/") return false;
        return path.find('/', 9) != std::string::npos;      // /v1/bulk/{id} is fine, /v1/bulk/{id}/items is not
    }
    return false;
}

// Compares every byte, so how long the answer takes says nothing about how much of the token was right.
bool same_token(const std::string &a, const std::string &b) {
    if (a.empty() || a.size() != b.size()) return false;
    unsigned char d = 0;
    for (size_t i = 0; i < a.size(); i++) d |= (unsigned char)(a[i] ^ b[i]);
    return d == 0;
}

// Decide what a request is asking for.
void route(Server &sv, int fd, const std::string &method, const std::string &path, const std::string &body,
           const std::string &token) {
    bool get = method == "GET", post = method == "POST";
    if (sv.opt.public_mode && public_refuses(method, path) && !same_token(token, sv.admin_token)) {
        send_error(fd, 403, "this is the public demo: matching works, but adding or removing jobs, bulk uploads and "
                            "GPT-2 are turned off. Run the engine yourself to use your own jobs.");
        return;
    }
    const char *no_gpt2 = "GPT-2 is not loaded on this server (run export.py, then restart)";
    const char *no_minilm = "the embedding model is not loaded on this server (run export_minilm.py, then restart)";

    if (path == "/v1/completions") {
        if (!post) send_error(fd, 405, "use POST");
        else if (!sv.engine) send_error(fd, 503, no_gpt2);
        else handle_completion(sv, fd, body);
    } else if (path == "/v1/embeddings" || path == "/v1/match") {
        if (!post) send_error(fd, 405, "use POST");
        else if (!sv.matcher) send_error(fd, 503, no_minilm);
        else if (path == "/v1/match") handle_match(sv, fd, body);
        else handle_embeddings(sv, fd, body);
    } else if (path == "/v1/parse") {
        if (!post) send_error(fd, 405, "use POST");
        else handle_parse(fd, body);
    } else if (starts_with(path, "/v1/bulk")) {
        if (!sv.matcher) send_error(fd, 503, no_minilm);
        else if (path == "/v1/bulk/jobs" || path == "/v1/bulk/match") {
            if (!post) send_error(fd, 405, "use POST");
            else if (path == "/v1/bulk/jobs") handle_bulk_jobs(sv, fd, body);
            else handle_bulk_match(sv, fd, body);
        } else if (path == "/v1/bulk" || path == "/v1/bulk/") {
            if (!get) send_error(fd, 405, "use GET");
            else send_json(fd, 200, sv.bulk->list_json());
        } else if (starts_with(path, "/v1/bulk/")) handle_bulk_one(sv, fd, method, path.substr(9));
        else send_error(fd, 404, "not found");
    } else if (path == "/v1/jobs") {
        if (!get && !post) send_error(fd, 405, "use GET or POST");
        else if (!sv.matcher) send_error(fd, 503, no_minilm);
        else if (get) handle_jobs_list(sv, fd);
        else handle_job_add(sv, fd, body);
    } else if (starts_with(path, "/v1/jobs/")) {
        if (method != "DELETE") send_error(fd, 405, "use DELETE");
        else if (!sv.matcher) send_error(fd, 503, no_minilm);
        else handle_job_delete(sv, fd, path.substr(9));
    } else if (!get) {
        send_error(fd, 405, "use GET");
    } else if (path == "/" || path == "/index.html") {
        send_response(fd, 200, "text/html; charset=utf-8", sv.demo_page);
    } else if (path == "/health") {
        send_response(fd, 200, "text/plain", "ok\n");
    } else if (path == "/v1/models") {
        std::string o = "{\"object\":\"list\",\"data\":[";
        if (sv.engine) o += "{\"id\":\"gpt2\",\"object\":\"model\",\"owned_by\":\"openai-community\"}";
        if (sv.engine && sv.matcher) o += ",";
        if (sv.matcher) o += "{\"id\":\"all-MiniLM-L6-v2\",\"object\":\"model\",\"owned_by\":\"sentence-transformers\"}";
        send_json(fd, 200, o + "]}");
    } else if (path == "/stats") {
        send_json(fd, 200, stats_json(sv));
    } else {
        send_error(fd, 404, "not found");
    }
}

// ---------------------------------------------------------------- HTTP

// Read one request: headers, then exactly Content-Length bytes of body.
// Returns 0 on success, or the HTTP error code to send back (-1 = just hang up).
int read_request(int fd, std::string &method, std::string &path, std::string &body, std::string &token) {
    std::string buf;
    size_t header_end = std::string::npos;
    char tmp[4096];
    double deadline = now_s() + READ_DEADLINE_S;   // stops clients that send 1 byte at a time forever
    while (header_end == std::string::npos) {
        ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0 || now_s() > deadline) return -1;
        buf.append(tmp, (size_t)n);
        header_end = buf.find("\r\n\r\n");
        if (header_end == std::string::npos && buf.size() > MAX_HEADER) return 431;
    }
    if (header_end > MAX_HEADER) return 431;

    std::istringstream head(buf.substr(0, header_end));
    std::string version, line;
    head >> method >> path >> version;
    if (method.empty() || path.empty() || version.compare(0, 5, "HTTP/") != 0) return 400;
    size_t q = path.find('?');
    if (q != std::string::npos) path.erase(q);

    long content_length = -1;
    bool chunked = false;
    std::getline(head, line);
    while (std::getline(head, line)) {
        size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string name = line.substr(0, colon), value = line.substr(colon + 1);
        for (char &c : name) c = (char)tolower((unsigned char)c);
        if (name == "content-length") {
            char *end = nullptr;
            content_length = strtol(value.c_str(), &end, 10);
            if (content_length < 0) return 400;
        } else if (name == "transfer-encoding") chunked = true;
        else if (name == "x-admin-token") {
            size_t a = value.find_first_not_of(" \t"), b = value.find_last_not_of(" \t\r");
            token = a == std::string::npos ? "" : value.substr(a, b - a + 1);
        }
    }

    body = buf.substr(header_end + 4);
    if (method == "POST") {
        if (chunked || content_length < 0) return 411;
        bool big = path == "/v1/match" || path == "/v1/jobs" || path == "/v1/embeddings" || path == "/v1/parse";
        bool bulk = path == "/v1/bulk/jobs" || path == "/v1/bulk/match";
        if ((size_t)content_length > (bulk ? MAX_BODY_BULK : big ? MAX_BODY_MATCH : MAX_BODY)) return 413;
        while (body.size() < (size_t)content_length) {
            ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0 || now_s() > deadline) return -1;
            body.append(tmp, (size_t)n);
        }
        body.resize((size_t)content_length);
    }
    return 0;
}

void handle_connection(Server &sv, int fd) {
    timeval tv{IO_TIMEOUT_S, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    std::string method, path, body, token;
    int rc = read_request(fd, method, path, body, token);
    sv.n_requests++;
    if (rc > 0) {
        send_response(fd, rc, "application/json", error_json(status_text(rc)));
        // The client may still be sending (say, a body that was too big). Closing
        // now would reset the connection and it would never see our answer. So:
        // say we are done writing, then swallow what is left for a moment.
        shutdown(fd, SHUT_WR);
        timeval quick{1, 0};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &quick, sizeof(quick));
        char sink[4096];
        size_t swallowed = 0;
        ssize_t n;
        while (swallowed < 1024 * 1024 && (n = recv(fd, sink, sizeof(sink), 0)) > 0) swallowed += (size_t)n;
    } else if (rc == 0) {
        route(sv, fd, method, path, body, token);
    }
    close(fd);
    sv.open_connections--;
}

// --live. The internship list is kept full by a helper, not by the person: tools/fetch_jobs.py is started
// next to the server, loads the ready-made list straight away (the one the repo's workflow builds every 6
// hours), and does it again every `live_every`. It is given this process's id and stops when the server is
// gone, so nothing is left running. The server is already listening when the helper starts, and a job the
// helper loads is used by the next match: nobody waits for a fetch when they press Match.
void start_live_jobs(const ServerOptions &o) {
    const char *script = "tools/fetch_jobs.py";
    if (access(script, R_OK) != 0) {
        printf("  live jobs:      off, %s is not here (start the engine from the repo folder)\n", script);
        return;
    }
    bool ok_every = !o.live_every.empty() && o.live_every.size() <= 8;
    for (size_t i = 0; ok_every && i < o.live_every.size(); i++) {
        char c = o.live_every[i];
        bool last = i + 1 == o.live_every.size();
        if (last ? !(c == 'm' || c == 'h' || c == 'd') : !(isdigit((unsigned char)c) || c == '.')) ok_every = false;
    }
    if (!ok_every || o.live_every.size() < 2) {
        printf("  live jobs:      off, --live-every wants a number and m, h or d, like 6h\n");
        return;
    }
    std::string host = o.host == "0.0.0.0" ? "127.0.0.1" : o.host;
    std::string push = "http://" + host + ":" + std::to_string(o.port);
    std::string parent = std::to_string((long)getpid());
    std::vector<std::string> args = {"python3", script, o.live_source == "lists" ? "--fallback-ready" : "--ready",
                                     "--push", push, "--every", o.live_every, "--while-pid", parent};
    if (!o.live_url.empty()) { args.push_back("--ready-url"); args.push_back(o.live_url); }
    if (!o.state_dir.empty()) {                // the list and the fetched descriptions survive a restart too
        args.push_back("--out"); args.push_back(o.state_dir + "/live_jobs.json");
        args.push_back("--cache"); args.push_back(o.state_dir + "/live_cache");
    }
    std::vector<char *> argv;                      // built before the fork: the child may only close, exec and exit
    for (std::string &a : args) argv.push_back(&a[0]);
    argv.push_back(nullptr);
    static const char failed[] = "live jobs: could not run python3. The engine works without it; jobs are not loaded by themselves.\n";
    fflush(stdout);
    pid_t pid = fork();
    if (pid < 0) { printf("  live jobs:      off, could not start the helper\n"); return; }
    if (pid == 0) {
        // The helper must not hold the server's sockets: with the listening socket still open in it, the
        // port would stay open after the server died and the helper's own requests would hang on it.
        for (int fd = 3; fd < 1024; fd++) close(fd);
        execvp("python3", argv.data());
        ssize_t w = write(2, failed, sizeof(failed) - 1);
        (void)w;
        _exit(127);
    }
    signal(SIGCHLD, SIG_IGN);                      // the helper is not waited for: let the system clear it when it ends
    if (o.live_source == "lists")
        printf("  live jobs:      on, %s reads the SimplifyJobs and vanshb03 lists now and again every %s (the ready-made list is the backup)\n", script, o.live_every.c_str());
    else
        printf("  live jobs:      on, the internship list is loaded now and again every %s (%s)\n", o.live_every.c_str(), script);
}

}  // namespace

int run_server(Engine *e, const Tokenizer *tok, const Model *m, Matcher *matcher, EmbedCache *cache,
               const ServerOptions &o) {
    Server sv(e, tok, m, matcher, cache, o);
    sv.started = now_s();
    sv.usage.file = o.state_dir.empty() ? "" : o.state_dir + "/usage.json";
    usage_load(sv.usage);

    std::ifstream page("demo.html", std::ios::binary);
    if (page) { std::stringstream ss; ss << page.rdbuf(); sv.demo_page = ss.str(); }
    else sv.demo_page = "<!doctype html><meta charset=utf-8><title>Resume-Matcher-Engine</title>"
                        "<p>demo.html not found. POST to /v1/completions.";

    signal(SIGPIPE, SIG_IGN);    // a client hanging up must not kill the server

    if (o.public_mode) {
        // The secret the --live helper writes with. Taken from RME_ADMIN_TOKEN when it is set (the tests do
        // that), else 32 random hex digits. Put in the environment, where the helper started below finds it.
        const char *given = getenv("RME_ADMIN_TOKEN");
        if (given && strlen(given) >= 16) sv.admin_token = given;
        else {
            unsigned char raw[16];
            FILE *r = fopen("/dev/urandom", "rb");
            bool ok = r && fread(raw, 1, sizeof(raw), r) == sizeof(raw);
            if (r) fclose(r);
            if (!ok) { fprintf(stderr, "--public: could not read /dev/urandom for the admin token\n"); return 1; }
            char hex[33];
            for (int i = 0; i < 16; i++) snprintf(hex + 2 * i, 3, "%02x", raw[i]);
            sv.admin_token = hex;
            setenv("RME_ADMIN_TOKEN", hex, 1);
        }
    }

    if (matcher && !o.llm_url.empty()) {
        LlmOptions lo;
        lo.url = o.llm_url;
        lo.model = o.llm_model;
        lo.top = o.llm_top;
        lo.timeout_s = o.llm_timeout_s;
        lo.rag = o.llm_rag;
        sv.llm.reset(new LlmJudge(lo));
        std::string err;
        if (!sv.llm->init(err)) { printf("--llm: %s\n", err.c_str()); return 1; }
    }

    int bulk_back = 0;
    if (matcher) {
        BulkOptions bo;
        bo.dir = o.bulk_dir;
        bo.max_attempts = o.bulk_tries;
        bo.backoff_ms = o.bulk_backoff_ms;
        sv.bulk.reset(new BulkManager(bo, [&sv](const std::string &kind, const std::string &payload, const std::string &params) {
            return run_bulk_item(sv, kind, payload, params);
        }));
        bulk_back = sv.bulk->recover();          // finish whatever an earlier run left undone
    }

    int listener = socket(AF_INET, SOCK_STREAM, 0);
    if (listener < 0) { perror("socket"); return 1; }
    int yes = 1;
    setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)o.port);
    if (inet_pton(AF_INET, o.host.c_str(), &addr.sin_addr) != 1) {
        printf("bad --host %s (use an IPv4 address like 127.0.0.1 or 0.0.0.0)\n", o.host.c_str());
        return 1;
    }
    if (bind(listener, (sockaddr *)&addr, sizeof(addr)) < 0) { perror("bind"); return 1; }
    if (listen(listener, 64) < 0) { perror("listen"); return 1; }

    printf("Resume-Matcher-Engine server on http://%s:%d   Ctrl-C to stop\n", o.host.c_str(), o.port);
    printf("  GPT-2:          %s\n", e ? ("loaded, " + o.backend).c_str() : "not loaded (no gpt2_124M.bin)");
    if (matcher) printf("  resume matcher: loaded, %s, %zu saved jobs, vector store: %s, reranker: %s, scoring: %s\n", o.embed_backend.c_str(),
                       matcher->jobs().size(), o.vector_store.c_str(), o.reranker ? "on" : "off", o.scoring.c_str());
    else printf("  resume matcher: not loaded (no minilm.bin)\n");
    if (o.public_mode) printf("  public:         on, matching only. Adding or removing jobs, bulk uploads and GPT-2 are refused\n");
    if (matcher) {
        printf("  bulk uploads:   %d tries per item, first wait %ld ms, written down in %s/\n", sv.bulk->options().max_attempts,
               sv.bulk->options().backoff_ms, o.bulk_dir.c_str());
        if (bulk_back) printf("  bulk uploads:   %d unfinished items from the last run are back in the line\n", bulk_back);
        if (sv.llm) printf("  language model: %s at %s, reads the top %d jobs of each match%s\n", o.llm_model.c_str(), o.llm_url.c_str(), o.llm_top,
                           o.llm_rag ? " (only the resume lines retrieved for each requirement)" : "");
        else printf("  language model: off (--llm http://127.0.0.1:11434 turns it on)\n");
        if (o.live) start_live_jobs(o);
        else printf("  live jobs:      off (--live keeps the internship list loaded and fresh by itself)\n");
    }
    fflush(stdout);

    while (true) {
        int fd = accept(listener, nullptr, nullptr);
        if (fd < 0) continue;
        if (sv.open_connections.load() >= MAX_CONNECTIONS) {
            send_response(fd, 503, "application/json", error_json("server is busy, try again"));
            close(fd);
            continue;
        }
        sv.open_connections++;
        std::thread(handle_connection, std::ref(sv), fd).detach();
    }
}
