// http_client.h - a tiny HTTP client, used to talk to Qdrant and to a local LLM server.
#pragma once
#include <string>

struct HttpReply {
    int status = 0;
    std::string body;
};

// One request, one reply, then close. Plain HTTP only (servers on this machine
// or a private network). Handles both Content-Length and chunked replies.
// timeout_s: how long to wait on the server before giving up.
bool http_request(const std::string &host, int port, const char *method, const std::string &path,
                  const std::string &body, HttpReply &reply, std::string &err, int timeout_s = 10);

// "http://127.0.0.1:6333" -> host and port. Returns false and sets err if it is not a plain http address.
bool split_http_url(const std::string &url, int default_port, std::string &host, int &port, std::string &err);
