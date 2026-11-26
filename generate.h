// generate.h - picking the next token, and the generation loop.
// Shared by the command line (main.cpp) and the web server (server.cpp).
#pragma once
#include "model.h"
#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

static const int EOS = 50256;   // <|endoftext|>

// Pick the next token from the logits.
//   temp <= 0 : greedy, always the highest score
//   otherwise : keep the top_k best, soften with temperature, roll the dice
inline int sample(const float *logits, int V, float temp, int top_k, std::mt19937 &rng) {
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

// Feed the prompt, then keep generating.
// on_token(id) is called for each new token; return false from it to stop early.
// *hit_eos (optional) is set when the model chose to end the text itself.
template <class F>
std::vector<int> generate(Engine &e, const std::vector<int> &prompt, int V, int max_pos,
                          const GenOptions &o, F on_token, bool *hit_eos = nullptr) {
    std::mt19937 rng(o.seed);
    std::vector<int> ctx = prompt, out;
    const float *logits = nullptr;
    if (hit_eos) *hit_eos = false;

    e.reset();
    for (int t : ctx) logits = e.step(t);

    while ((int)out.size() < o.n_new && (int)ctx.size() < max_pos && logits) {
        int next = sample(logits, V, o.temp, o.top_k, rng);
        if (o.stop_at_eos && next == EOS) {
            if (hit_eos) *hit_eos = true;
            break;
        }
        out.push_back(next);
        ctx.push_back(next);
        if (!on_token(next)) break;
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
