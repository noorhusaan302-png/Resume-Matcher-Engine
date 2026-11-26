// server.cpp - HTTP server written on raw POSIX sockets, no libraries.
//
//   GET  /                  the demo page (demo.html)
//   POST /v1/completions    same request and response shape as OpenAI's completions API
//   GET  /v1/models         lists the one model
//   GET  /stats             request and token counters
//   GET  /health            "ok"
//
// One thread per connection. There is only one engine (one KV cache), so a
// mutex lets one request generate at a time; the others wait their turn.
#include "server.h"
#include "generate.h"
#include <arpa/inet.h>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <mutex>
#include <netinet/in.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>

// Limits. A public server has to assume every request is hostile.
static const size_t MAX_HEADER = 16 * 1024;     // bytes of HTTP headers
static const size_t MAX_BODY = 64 * 1024;       // bytes of JSON
static const int MAX_NEW_TOKENS = 512;          // per request
static const int MAX_CONNECTIONS = 32;          // open at once
static const int IO_TIMEOUT_S = 10;             // a silent client is dropped after this
static const double READ_DEADLINE_S = 20;       // the whole request must arrive within this

namespace {

struct Server {
    Engine &engine;
    const Tokenizer &tok;
    const Model &model;
    ServerOptions opt;
    std::string demo_page;
    std::mutex engine_lock;                      // one generation at a time
    std::atomic<int> open_connections{0};
    std::atomic<long> n_requests{0}, n_completions{0}, n_tokens{0}, next_id{1};
    double started = 0;

    Server(Engine &e, const Tokenizer &t, const Model &m, const ServerOptions &o)
        : engine(e), tok(t), model(m), opt(o) {}
};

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
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 411: return "Length Required";
        case 413: return "Payload Too Large";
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

// Put a string inside JSON quotes safely.
std::string json_string(const std::string &s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) { char b[8]; snprintf(b, sizeof(b), "\\u%04x", c); o += b; }
                else o += (char)c;
        }
    }
    return o + "\"";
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

    std::vector<int> prompt = sv.tok.encode(req.prompt);
    int max_pos = sv.model.cfg.max_pos;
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
    std::vector<int> out = generate(sv.engine, prompt, sv.model.cfg.vocab, max_pos, o, [&](int t) {
        pending += sv.tok.decode(t);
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

// ---------------------------------------------------------------- HTTP

// Read one request: headers, then exactly Content-Length bytes of body.
// Returns 0 on success, or the HTTP error code to send back (-1 = just hang up).
int read_request(int fd, std::string &method, std::string &path, std::string &body) {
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
    }

    body = buf.substr(header_end + 4);
    if (method == "POST") {
        if (chunked || content_length < 0) return 411;
        if ((size_t)content_length > MAX_BODY) return 413;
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

    std::string method, path, body;
    int rc = read_request(fd, method, path, body);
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
        if (path == "/v1/completions") {
            if (method == "POST") handle_completion(sv, fd, body);
            else send_response(fd, 405, "application/json", error_json("use POST"));
        } else if (method != "GET") {
            send_response(fd, 405, "application/json", error_json("use GET"));
        } else if (path == "/" || path == "/index.html") {
            send_response(fd, 200, "text/html; charset=utf-8", sv.demo_page);
        } else if (path == "/health") {
            send_response(fd, 200, "text/plain", "ok\n");
        } else if (path == "/v1/models") {
            send_response(fd, 200, "application/json",
                          "{\"object\":\"list\",\"data\":[{\"id\":\"gpt2\",\"object\":\"model\","
                          "\"owned_by\":\"openai-community\"}]}");
        } else if (path == "/stats") {
            char b[320];
            snprintf(b, sizeof(b),
                     "{\"backend\":\"%s\",\"uptime_seconds\":%.0f,\"requests\":%ld,\"completions\":%ld,"
                     "\"tokens_generated\":%ld,\"max_new_tokens\":%d,\"context_tokens\":%d}",
                     sv.opt.backend.c_str(), now_s() - sv.started, sv.n_requests.load(),
                     sv.n_completions.load(), sv.n_tokens.load(), MAX_NEW_TOKENS, sv.model.cfg.max_pos);
            send_response(fd, 200, "application/json", b);
        } else {
            send_response(fd, 404, "application/json", error_json("not found"));
        }
    }
    close(fd);
    sv.open_connections--;
}

}  // namespace

int run_server(Engine &e, const Tokenizer &tok, const Model &m, const ServerOptions &o) {
    Server sv(e, tok, m, o);
    sv.started = now_s();

    std::ifstream page("demo.html", std::ios::binary);
    if (page) { std::stringstream ss; ss << page.rdbuf(); sv.demo_page = ss.str(); }
    else sv.demo_page = "<!doctype html><meta charset=utf-8><title>gpt2-engine</title>"
                        "<p>demo.html not found. POST to /v1/completions.";

    signal(SIGPIPE, SIG_IGN);    // a client hanging up must not kill the server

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

    printf("gpt2-engine server (%s) on http://%s:%d   Ctrl-C to stop\n", o.backend.c_str(),
           o.host.c_str(), o.port);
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
