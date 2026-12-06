// llm.h - a last opinion from a language model, on the few jobs that came out on top.
//
// The matcher scores every requirement with embeddings and a small trained
// model. That is fast, but it only ever compares one line with one line. A
// language model can read the whole resume against the whole list of
// requirements and say, in a sentence, what fits and what is missing.
//
// It is slow (around a second per job on a GPU), so it only looks at the top
// few jobs, after everything else is done. It talks to a local Ollama server
// (https://ollama.com) over HTTP; nothing leaves the machine.
//
// The model's answer never replaces the matcher's score. If the model is down,
// slow or talks nonsense, the match is returned without its opinion.
#pragma once
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

struct LlmOptions {
    std::string url;                       // like http://127.0.0.1:11434 . Empty = no language model.
    std::string model = "qwen2.5:7b";      // any model the Ollama server has pulled
    int top = 3;                           // how many of the best jobs it looks at per match
    int timeout_s = 60;                    // per request
    int tries = 2;                         // a failed request is tried once more
    bool rag = false;                      // true: the model is shown only the resume lines the matcher retrieved
};

// One requirement with the resume line the matcher retrieved for it (line = -1: none).
struct RagItem {
    std::string requirement;
    int line = -1;                         // index into the resume's lines
    std::string text;                      // that line
};

struct LlmCite {
    int line = -1;                         // index into the resume's lines
    std::string text;
};

struct LlmVerdict {
    bool ok = false;
    int score = 0;                         // 0..100, the model's view of the fit
    std::string reason;                    // one sentence
    std::string error;                     // why there is no verdict, when ok is false
    double ms = 0;                         // how long the model took (0 when the answer was remembered)
    bool cached = false;
    bool rag = false;                      // the verdict came from retrieved lines, and cites them
    std::vector<LlmCite> cites;            // resume lines the model pointed at (only lines it was shown)
    std::vector<std::string> gaps;         // requirements the model says no line covers
};

class LlmJudge {
  public:
    explicit LlmJudge(const LlmOptions &o) : opt_(o) {}

    // Checks the address and that the server answers and has the model. Sets err if not.
    bool init(std::string &err);

    // One job against one resume. Never throws; a failure comes back in the verdict.
    LlmVerdict judge(const std::string &resume, const std::string &title, const std::string &company,
                     const std::vector<std::string> &requirements);

    // The retrieval-augmented version: the model reads each requirement next to the one
    // resume line the matcher picked for it, and has to say which lines its answer rests on.
    LlmVerdict judge_rag(const std::string &title, const std::string &company, const std::vector<RagItem> &items);

    const LlmOptions &options() const { return opt_; }
    long calls() const { return calls_; }             // requests that reached the model
    long cache_hits() const { return hits_; }

    // The exact text sent to the model (also used by the tests).
    static std::string build_prompt(const std::string &resume, const std::string &title, const std::string &company,
                                    const std::vector<std::string> &requirements);
    static std::string build_rag_prompt(const std::string &title, const std::string &company,
                                        const std::vector<RagItem> &items);
    // Reads the reply to a retrieval prompt. Line numbers the model was not shown, and
    // requirement numbers that do not exist, are dropped: it cannot cite what it did not read.
    static bool parse_rag_reply(const std::string &content, const std::vector<RagItem> &items, LlmVerdict &v);
    // Reads the model's reply. Returns false if it is not the JSON that was asked for.
    static bool parse_reply(const std::string &content, int &score, std::string &reason);

  private:
    LlmVerdict ask(const std::string &prompt, const std::string &format, int num_predict,
                   const std::vector<RagItem> *items);
    LlmOptions opt_;
    std::string host_;
    int port_ = 11434;
    std::mutex mu_;
    std::unordered_map<std::string, LlmVerdict> seen_;   // same model, job and resume: same answer, asked once
    long calls_ = 0, hits_ = 0;
};
