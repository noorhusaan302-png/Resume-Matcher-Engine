// model.h - the weights, and the "engine" interface both backends implement.
#pragma once
#include <cstddef>
#include <vector>

struct Config {
    int n_layer;   // L = 12 transformer blocks
    int n_head;    // 12 attention heads per block
    int n_embd;    // C = 768 numbers per token
    int vocab;     // V = 50257 possible tokens
    int max_pos;   // T = 1024 max tokens in the context
};

// Every weight is a pointer into ONE big float array (Weights::buf).
// Nothing is copied. Shapes are in the comments; matrices are [in, out]
// because that is how Hugging Face stores GPT-2's layers.
struct LayerWeights {
    float *ln1_w, *ln1_b;        // [C], [C]      layernorm before attention
    float *attn_w, *attn_b;      // [C, 3C], [3C] makes query, key, value in one go
    float *proj_w, *proj_b;      // [C, C], [C]   mixes the heads back together
    float *ln2_w, *ln2_b;        // [C], [C]      layernorm before the MLP
    float *fc_w, *fc_b;          // [C, 4C], [4C] MLP expand
    float *fcproj_w, *fcproj_b;  // [4C, C], [C]  MLP shrink
};

struct Model {
    Config cfg;
    float *buf = nullptr;        // all the floats, in file order
    size_t total = 0;            // how many floats
    float *wte = nullptr;        // [V, C] token embeddings (also the output layer)
    float *wpe = nullptr;        // [T, C] position embeddings
    std::vector<LayerWeights> layers;
    float *lnf_w = nullptr, *lnf_b = nullptr;   // final layernorm
};

bool load_model(Model &m, const char *path);
void free_model(Model &m);

// An engine eats one token at a time and returns the scores (logits) for
// what the next token should be. It remembers earlier tokens in its KV cache.
// Same idea as a Java interface: CpuEngine and GpuEngine both implement it.
struct Engine {
    virtual ~Engine() {}
    virtual void reset() = 0;                  // forget everything (empty the KV cache)
    virtual const float *step(int token) = 0;  // feed 1 token, get [V] logits back
    virtual int pos() const = 0;               // how many tokens fed so far
};

Engine *make_cpu_engine(const Model &m);       // model.cpp
Engine *make_gpu_engine(const Model &m);       // gpu.cu (only in GPU builds)
