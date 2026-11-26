// main.cpp - command line: generate text, benchmark, and a few test hooks.
//
//   ./gpt2 "Once upon a time"                 generate (greedy)
//   ./gpt2 "Once upon a time" -n 80 --temp 0.8 --topk 40 --seed 7
//   ./gpt2 --bench                            tokens/sec, with and without KV cache
//   add --gpu to any of these in a GPU build
//
// Test hooks used by verify.py:
//   ./gpt2 --encode "some text"               print token ids
//   ./gpt2 --ids 1,2,3 --dump-logits out.bin  feed ids, save the last logits
//   ./gpt2 --ids 1,2,3 --gen-ids 20           feed ids, print 20 greedy ids
#include "model.h"
#include "tokenizer.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static const int EOS = 50256;   // <|endoftext|>

static double now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// Pick the next token from the logits.
//   temp <= 0 : greedy, always the highest score
//   otherwise : keep the top_k best, soften with temperature, roll the dice
static int sample(const float *logits, int V, float temp, int top_k, std::mt19937 &rng) {
    if (temp <= 0) return (int)(std::max_element(logits, logits + V) - logits);

    std::vector<int> idx(V);
    for (int i = 0; i < V; i++) idx[i] = i;
    int k = (top_k > 0 && top_k < V) ? top_k : V;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });

    std::vector<double> prob(k);
    double mx = logits[idx[0]], sum = 0;
    for (int i = 0; i < k; i++) { prob[i] = exp((logits[idx[i]] - mx) / temp); sum += prob[i]; }
    double r = std::uniform_real_distribution<double>(0, sum)(rng);
    for (int i = 0; i < k; i++) {
        r -= prob[i];
        if (r <= 0) return idx[i];
    }
    return idx[k - 1];
}

struct GenOptions {
    int n_new = 50;
    float temp = 0;       // 0 = greedy
    int top_k = 40;
    unsigned seed = 1;
    bool use_cache = true;
    bool stop_at_eos = true;
};

// Feed the prompt, then keep generating. Calls on_token for each new token.
template <class F>
static std::vector<int> generate(Engine &e, const std::vector<int> &prompt, int V, int max_pos,
                                 const GenOptions &o, F on_token) {
    std::mt19937 rng(o.seed);
    std::vector<int> ctx = prompt, out;
    const float *logits = nullptr;

    e.reset();
    for (int t : ctx) logits = e.step(t);

    while ((int)out.size() < o.n_new && (int)ctx.size() < max_pos && logits) {
        int next = sample(logits, V, o.temp, o.top_k, rng);
        if (o.stop_at_eos && next == EOS) break;
        out.push_back(next);
        ctx.push_back(next);
        on_token(next);
        if ((int)out.size() == o.n_new || (int)ctx.size() >= max_pos) break;

        if (o.use_cache) {
            logits = e.step(next);                    // just the 1 new token
        } else {
            e.reset();                                // throw the cache away...
            for (int t : ctx) logits = e.step(t);     // ...and redo every token
        }
    }
    return out;
}

static std::vector<int> parse_ids(const char *s) {
    std::vector<int> ids;
    for (const char *p = s; *p;) {
        ids.push_back(atoi(p));
        while (*p && *p != ',') p++;
        if (*p == ',') p++;
    }
    return ids;
}

static void bench(Engine &e, const Tokenizer &tok, const Model &m) {
    std::vector<int> prompt =
        tok.encode("The quick brown fox jumps over the lazy dog. In a land far away, there was");
    GenOptions o;
    o.stop_at_eos = false;
    auto nothing = [](int) {};

    // time to read the prompt
    e.reset();
    double t0 = now();
    for (int t : prompt) e.step(t);
    double prompt_s = now() - t0;

    // with the KV cache
    o.n_new = 64;
    o.use_cache = true;
    t0 = now();
    generate(e, prompt, m.cfg.vocab, m.cfg.max_pos, o, nothing);
    double cached = now() - t0 - prompt_s;   // generation only

    // without it (fewer tokens, because this is slow)
    o.n_new = 16;
    o.use_cache = false;
    t0 = now();
    generate(e, prompt, m.cfg.vocab, m.cfg.max_pos, o, nothing);
    double uncached = now() - t0 - prompt_s;

    double tps_c = 64 / cached, tps_u = 16 / uncached;
    printf("prompt: %d tokens in %.2f s (%.1f tok/s)\n", (int)prompt.size(), prompt_s,
           prompt.size() / prompt_s);
    printf("with KV cache:    64 tokens in %.2f s = %.1f tok/s\n", cached, tps_c);
    printf("without KV cache: 16 tokens in %.2f s = %.1f tok/s\n", uncached, tps_u);
    printf("KV cache speedup: %.1fx (at ~%d tokens of context)\n", tps_c / tps_u,
           (int)prompt.size() + 8);
}

int main(int argc, char **argv) {
    GenOptions o;
    std::string prompt_text, encode_text;
    const char *ids_arg = nullptr, *dump_path = nullptr;
    int gen_ids = 0;
    bool do_bench = false, use_gpu = false, have_prompt = false;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) { printf("%s needs a value\n", a.c_str()); exit(1); }
            return argv[++i];
        };
        if (a == "-n") o.n_new = atoi(next());
        else if (a == "--temp") o.temp = (float)atof(next());
        else if (a == "--topk") o.top_k = atoi(next());
        else if (a == "--seed") o.seed = (unsigned)atoi(next());
        else if (a == "--no-cache") o.use_cache = false;
        else if (a == "--gpu") use_gpu = true;
        else if (a == "--bench") do_bench = true;
        else if (a == "--encode") encode_text = next();
        else if (a == "--ids") ids_arg = next();
        else if (a == "--dump-logits") dump_path = next();
        else if (a == "--gen-ids") gen_ids = atoi(next());
        else if (a[0] == '-' && a.size() > 1) { printf("unknown option %s\n", a.c_str()); return 1; }
        else { prompt_text = a; have_prompt = true; }
    }

    Tokenizer tok;
    if (!tok.load("tokenizer.bin")) return 1;

    if (!encode_text.empty()) {            // --encode: tokenizer only, no model needed
        std::vector<int> ids = tok.encode(encode_text);
        for (size_t i = 0; i < ids.size(); i++) printf(i ? ",%d" : "%d", ids[i]);
        printf("\n");
        return 0;
    }

    Model m;
    if (!load_model(m, "gpt2_124M.bin")) return 1;

    Engine *e = nullptr;
    if (use_gpu) {
#ifdef WITH_GPU
        e = make_gpu_engine(m);
#else
        printf("this build has no GPU backend (make gpt2_cuda)\n");
        return 1;
#endif
    } else {
        e = make_cpu_engine(m);
    }

    int rc = 0;
    if (ids_arg) {                         // test hooks
        std::vector<int> ids = parse_ids(ids_arg);
        if (dump_path) {
            const float *logits = nullptr;
            e->reset();
            for (int t : ids) logits = e->step(t);
            FILE *f = fopen(dump_path, "wb");
            if (!f || !logits) { printf("dump failed\n"); rc = 1; }
            else { fwrite(logits, sizeof(float), m.cfg.vocab, f); fclose(f); }
        } else {
            o.n_new = gen_ids;
            o.stop_at_eos = false;
            std::vector<int> out = generate(*e, ids, m.cfg.vocab, m.cfg.max_pos, o, [](int) {});
            for (size_t i = 0; i < out.size(); i++) printf(i ? ",%d" : "%d", out[i]);
            printf("\n");
        }
    } else if (do_bench) {
        bench(*e, tok, m);
    } else if (have_prompt) {
        std::vector<int> prompt = tok.encode(prompt_text);
        if (prompt.empty() || (int)prompt.size() >= m.cfg.max_pos) {
            printf("prompt must be 1 to %d tokens\n", m.cfg.max_pos - 1);
            rc = 1;
        } else {
            printf("%s", prompt_text.c_str());
            fflush(stdout);
            double t0 = now();
            std::vector<int> out = generate(*e, prompt, m.cfg.vocab, m.cfg.max_pos, o, [&](int t) {
                printf("%s", tok.decode(t).c_str());
                fflush(stdout);
            });
            double s = now() - t0;
            printf("\n\n[%d tokens in %.2f s, %.1f tok/s incl. prompt]\n", (int)out.size(), s,
                   (prompt.size() + out.size()) / s);
        }
    } else {
        printf("usage: %s \"prompt\" [-n N] [--temp T] [--topk K] [--seed S] [--no-cache] [--gpu]\n"
               "       %s --bench [--gpu]\n", argv[0], argv[0]);
        rc = 1;
    }

    delete e;
    free_model(m);
    return rc;
}
