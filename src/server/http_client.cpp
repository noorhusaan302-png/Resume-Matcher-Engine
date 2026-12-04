// http_client.cpp - one HTTP request over a raw socket. See http_client.h.
#include "http_client.h"
#include <arpa/inet.h>
#include <cstdlib>
#include <cstring>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

bool http_request(const std::string &host, int port, const char *method, const std::string &path,
                  const std::string &body, HttpReply &reply, std::string &err, int timeout_s) {
    addrinfo hints{}, *res = nullptr;
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &res) != 0 || !res) {
        err = "cannot resolve " + host;
        return false;
    }
    int fd = -1;
    for (addrinfo *a = res; a; a = a->ai_next) {
        fd = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (fd < 0) continue;
        timeval tv{timeout_s, 0};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        if (connect(fd, a->ai_addr, a->ai_addrlen) == 0) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    if (fd < 0) { err = "cannot connect to " + host + ":" + std::to_string(port); return false; }

    std::string req = std::string(method) + " " + path + " HTTP/1.1\r\nHost: " + host + ":" + std::to_string(port) +
                      "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
                      "\r\nConnection: close\r\n\r\n" + body;
    size_t sent = 0;
    while (sent < req.size()) {
        ssize_t n = send(fd, req.data() + sent, req.size() - sent, 0);
        if (n <= 0) { close(fd); err = "send failed"; return false; }
        sent += (size_t)n;
    }

    std::string raw;
    char tmp[8192];
    const size_t LIMIT = 64u * 1024 * 1024;
    ssize_t n;
    while ((n = recv(fd, tmp, sizeof(tmp), 0)) > 0) {
        raw.append(tmp, (size_t)n);
        if (raw.size() > LIMIT) break;
    }
    close(fd);

    size_t head_end = raw.find("\r\n\r\n");
    if (head_end == std::string::npos || raw.compare(0, 5, "HTTP/") != 0) { err = "bad reply from server"; return false; }
    size_t sp = raw.find(' ');
    reply.status = (sp == std::string::npos) ? 0 : atoi(raw.c_str() + sp + 1);

    std::string head = raw.substr(0, head_end);
    for (char &c : head) c = (char)tolower((unsigned char)c);
    std::string payload = raw.substr(head_end + 4);
    if (head.find("transfer-encoding: chunked") != std::string::npos) {
        std::string out;
        size_t i = 0;
        while (i < payload.size()) {
            size_t eol = payload.find("\r\n", i);
            if (eol == std::string::npos) break;
            size_t len = strtoul(payload.substr(i, eol - i).c_str(), nullptr, 16);
            if (len == 0) break;
            if (eol + 2 + len > payload.size()) { err = "truncated reply"; return false; }
            out.append(payload, eol + 2, len);
            i = eol + 2 + len + 2;
        }
        reply.body = out;
    } else {
        reply.body = payload;
    }
    return true;
}

bool split_http_url(const std::string &url, int default_port, std::string &host, int &port, std::string &err) {
    std::string rest = url;
    if (rest.compare(0, 8, "https://") == 0) { err = "https is not supported, use http://"; return false; }
    if (rest.compare(0, 7, "http://") == 0) rest = rest.substr(7);
    while (!rest.empty() && rest.back() == '/') rest.pop_back();
    port = default_port;
    size_t colon = rest.rfind(':');
    if (colon != std::string::npos) {
        port = atoi(rest.c_str() + colon + 1);
        rest = rest.substr(0, colon);
    }
    if (rest.empty() || port <= 0 || port > 65535 || rest.find('/') != std::string::npos) { err = "bad address: " + url; return false; }
    host = rest;
    return true;
}
