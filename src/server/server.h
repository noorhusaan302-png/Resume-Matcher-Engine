// server.h - a small HTTP server so other programs (and a browser) can use the engine.
#pragma once
#include "embed_cache.h"
#include "matcher.h"
#include "model.h"
#include "tokenizer.h"
#include <string>

struct ServerOptions {
    std::string host = "127.0.0.1";   // only this computer. Use 0.0.0.0 to accept outside connections.
    int port = 8080;
    std::string backend = "cpu";      // just for display: "cpu" or "cuda"
    std::string vector_store = "built-in";   // just for display: "built-in" or "qdrant"
    std::string embed_backend = "cpu";       // just for display: where MiniLM runs
    bool reranker = false;                   // just for display: is the reranker loaded
    std::string scoring = "hand-tuned";      // just for display: "trained" or "hand-tuned"
    std::string bulk_dir = "bulk";           // where bulk batches are written down so a restart can finish them
    int bulk_tries = 4;                      // tries per bulk item before it goes on the failed list
    long bulk_backoff_ms = 1000;             // wait before a bulk item's 2nd try; doubles after that
    std::string llm_url;                     // an Ollama server, like http://127.0.0.1:11434 . Empty = no language model
    std::string llm_model = "qwen2.5:7b";    // which of its models to ask
    int llm_top = 3;                         // how many of the best jobs the model reads per match
    int llm_timeout_s = 60;                  // per request to the model
    bool llm_rag = false;                    // the model reads the retrieved resume lines, not the whole resume
    // --live: keep the job list full by itself. The server starts tools/fetch_jobs.py next to it, which loads
    // the ready-made internship list now and again every `live_every`, and stops when the server stops.
    bool live = false;
    std::string live_every = "6h";           // a number and m, h or d
    std::string live_url;                    // where the ready-made list is; empty = the script's own default
    // Where the helper gets the list. "ready": the list the repo's workflow builds every 6 hours (one download).
    // "lists": it reads the SimplifyJobs and vanshb03 lists itself and fetches each new role's description, with
    // the ready-made list as the backup (used at once when the engine is empty, and when the lists cannot be read).
    std::string live_source = "ready";
    std::string state_dir;                   // --state DIR: the helper keeps its list and descriptions there too
    // --public: for a server anyone on the internet can reach. Matching works for everyone; adding or removing
    // jobs, bulk uploads and GPT-2 are refused, so one visitor cannot change what the next one sees and no
    // resume is ever kept on the server. The --live helper still loads jobs: it sends a secret header
    // (X-Admin-Token) that the server makes up at start, or takes from the RME_ADMIN_TOKEN variable.
    bool public_mode = false;
};

// Runs until the process is killed. Returns non-zero if it could not start.
// GPT-2 (e, tok, m) and the matcher (matcher, cache) are each optional: pass
// null for the one whose model files are missing, and its routes answer 503.
int run_server(Engine *e, const Tokenizer *tok, const Model *m, Matcher *matcher, EmbedCache *cache,
               const ServerOptions &o);
