// json.cpp - recursive-descent JSON parser and a few writers.
#include "json.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static const Json NULL_JSON;

const Json &Json::operator[](const std::string &key) const {
    if (type != Object) return NULL_JSON;
    for (const auto &kv : o)
        if (kv.first == key) return kv.second;
    return NULL_JSON;
}

bool Json::has(const std::string &key) const {
    if (type != Object) return false;
    for (const auto &kv : o)
        if (kv.first == key) return true;
    return false;
}

namespace {

struct Parser {
    const std::string &s;
    size_t i = 0;
    int max_depth;
    std::string err;
    Parser(const std::string &text, int depth) : s(text), max_depth(depth) {}

    bool fail(const char *m) { if (err.empty()) err = m; return false; }
    void ws() { while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) i++; }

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
        if (i >= s.size() || s[i] != '"') return fail("expected a string");
        i++;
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
                    if (cp >= 0xD800 && cp <= 0xDBFF) {              // first half of a surrogate pair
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
        size_t start = i;
        if (i < s.size() && s[i] == '-') i++;
        if (i >= s.size() || !isdigit((unsigned char)s[i])) return fail("bad number");
        while (i < s.size() && (isdigit((unsigned char)s[i]) || strchr("+-.eE", s[i]))) i++;
        if (i - start > 64) return fail("bad number");
        std::string t = s.substr(start, i - start);
        char *end = nullptr;
        v = strtod(t.c_str(), &end);
        if (!end || *end != 0) return fail("bad number");
        return true;
    }

    bool word(const char *w) {
        size_t n = strlen(w);
        if (s.compare(i, n, w) != 0) return false;
        i += n;
        return true;
    }

    bool value(Json &out, int depth) {
        if (depth > max_depth) return fail("nested too deep");
        ws();
        if (i >= s.size()) return fail("unexpected end");
        char c = s[i];
        if (c == '"') { out.type = Json::String; return string(out.s); }
        if (c == '{') {
            out.type = Json::Object;
            i++;
            ws();
            if (i < s.size() && s[i] == '}') { i++; return true; }
            while (true) {
                ws();
                std::string key;
                if (!string(key)) return false;
                ws();
                if (i >= s.size() || s[i] != ':') return fail("expected :");
                i++;
                out.o.emplace_back(std::move(key), Json());
                if (!value(out.o.back().second, depth + 1)) return false;
                ws();
                if (i < s.size() && s[i] == ',') { i++; continue; }
                if (i < s.size() && s[i] == '}') { i++; return true; }
                return fail("expected , or }");
            }
        }
        if (c == '[') {
            out.type = Json::Array;
            i++;
            ws();
            if (i < s.size() && s[i] == ']') { i++; return true; }
            while (true) {
                out.a.emplace_back();
                if (!value(out.a.back(), depth + 1)) return false;
                ws();
                if (i < s.size() && s[i] == ',') { i++; continue; }
                if (i < s.size() && s[i] == ']') { i++; return true; }
                return fail("expected , or ]");
            }
        }
        if (word("true")) { out.type = Json::Bool; out.b = true; return true; }
        if (word("false")) { out.type = Json::Bool; out.b = false; return true; }
        if (word("null")) { out.type = Json::Null; return true; }
        out.type = Json::Number;
        return number(out.n);
    }
};

}  // namespace

bool json_parse(const std::string &text, Json &out, std::string &err, int max_depth) {
    Parser p(text, max_depth);
    out = Json();
    if (!p.value(out, 0)) { err = p.err.empty() ? "bad JSON" : p.err; return false; }
    p.ws();
    if (p.i != text.size()) { err = "extra text after JSON"; return false; }
    return true;
}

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

std::string json_number(double v, int precision) {
    if (!std::isfinite(v)) return "null";
    char b[64];
    snprintf(b, sizeof(b), "%.*g", precision, v);
    return b;
}

std::string json_floats(const std::vector<float> &v, int precision) {
    std::string o = "[";
    char b[48];
    for (size_t i = 0; i < v.size(); i++) {
        if (i) o += ',';
        if (!std::isfinite(v[i])) { o += "0"; continue; }
        snprintf(b, sizeof(b), "%.*g", precision, (double)v[i]);
        o += b;
    }
    return o + "]";
}

std::string json_dump(const Json &v) {
    switch (v.type) {
        case Json::Null: return "null";
        case Json::Bool: return v.b ? "true" : "false";
        case Json::Number: {
            if (std::isnan(v.n) || std::isinf(v.n)) return "null";
            char b[40];
            if (v.n == std::floor(v.n) && std::fabs(v.n) < 9e15) snprintf(b, sizeof(b), "%.0f", v.n);
            else snprintf(b, sizeof(b), "%.17g", v.n);
            return b;
        }
        case Json::String: return json_string(v.s);
        case Json::Array: {
            std::string o = "[";
            for (size_t i = 0; i < v.a.size(); i++) o += (i ? "," : "") + json_dump(v.a[i]);
            return o + "]";
        }
        case Json::Object: {
            std::string o = "{";
            for (size_t i = 0; i < v.o.size(); i++)
                o += (i ? "," : "") + json_string(v.o[i].first) + ":" + json_dump(v.o[i].second);
            return o + "}";
        }
    }
    return "null";
}
