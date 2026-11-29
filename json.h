// json.h - a small JSON reader and writer, enough for the server's requests and Qdrant's replies.
#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

struct Json {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    bool b = false;
    double n = 0;
    std::string s;
    std::vector<Json> a;
    std::vector<std::pair<std::string, Json>> o;   // keeps key order

    bool is_null() const { return type == Null; }
    bool is_bool() const { return type == Bool; }
    bool is_number() const { return type == Number; }
    bool is_string() const { return type == String; }
    bool is_array() const { return type == Array; }
    bool is_object() const { return type == Object; }

    // Object lookup. Returns a shared null value if the key is missing or this is not an object.
    const Json &operator[](const std::string &key) const;
    bool has(const std::string &key) const;
};

// Parse a whole document. On failure returns false and sets err to a short reason.
// Rejects nesting deeper than max_depth (a hostile body can't blow the stack).
bool json_parse(const std::string &text, Json &out, std::string &err, int max_depth = 32);

// Writing: a string inside JSON quotes, with everything escaped that needs it.
std::string json_string(const std::string &s);
// A number, with "null" for NaN or infinity (JSON has no way to say those).
std::string json_number(double v, int precision = 6);
// An array of floats like [0.1,-0.2,...].
std::string json_floats(const std::vector<float> &v, int precision = 7);
// Any value back to JSON text (used to write the bulk journal).
std::string json_dump(const Json &v);
