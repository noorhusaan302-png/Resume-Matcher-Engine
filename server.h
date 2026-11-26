// server.h - a small HTTP server so other programs (and a browser) can use the engine.
#pragma once
#include "model.h"
#include "tokenizer.h"
#include <string>

struct ServerOptions {
    std::string host = "127.0.0.1";   // only this computer. Use 0.0.0.0 to accept outside connections.
    int port = 8080;
    std::string backend = "cpu";      // just for display: "cpu" or "cuda"
};

// Runs until the process is killed. Returns non-zero if it could not start.
int run_server(Engine &e, const Tokenizer &tok, const Model &m, const ServerOptions &o);
