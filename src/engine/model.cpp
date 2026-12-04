// model.cpp - load the weights, and run GPT-2 on the CPU.
#include "model.h"
#include "ops.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>

// ---------------------------------------------------------------- loading

// Hand out the next n floats from the buffer and move the cursor forward.
static float *take(float *&cur, size_t n) {
    float *p = cur;
    cur += n;
    return p;
}

bool load_model(Model &m, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { printf("can't open %s (run: python export.py)\n", path); return false; }

    int header[6];
    if (fread(header, sizeof(int), 6, f) != 6 || header[0] != 12345) {
        printf("%s: bad header\n", path);
        fclose(f);
        return false;
    }
    m.cfg = {header[1], header[2], header[3], header[4], header[5]};
    size_t L = m.cfg.n_layer, C = m.cfg.n_embd, V = m.cfg.vocab, T = m.cfg.max_pos;

    // total floats = V*C + T*C + L*(12C^2 + 13C) + 2C  = 124,439,808 for GPT-2 small
    m.total = V * C + T * C + L * (12 * C * C + 13 * C) + 2 * C;
    m.buf = (float *)malloc(m.total * sizeof(float));
    if (!m.buf) { printf("out of memory\n"); fclose(f); return false; }
    size_t got = fread(m.buf, sizeof(float), m.total, f);
    fclose(f);
    if (got != m.total) { printf("%s: file too short\n", path); return false; }

    // Point each weight at its slice. Order must match export.py exactly.
    float *cur = m.buf;
    m.wte = take(cur, V * C);
    m.wpe = take(cur, T * C);
    m.layers.resize(L);
    for (size_t i = 0; i < L; i++) {
        LayerWeights &l = m.layers[i];
        l.ln1_w = take(cur, C);            l.ln1_b = take(cur, C);
        l.attn_w = take(cur, C * 3 * C);   l.attn_b = take(cur, 3 * C);
        l.proj_w = take(cur, C * C);       l.proj_b = take(cur, C);
        l.ln2_w = take(cur, C);            l.ln2_b = take(cur, C);
        l.fc_w = take(cur, C * 4 * C);     l.fc_b = take(cur, 4 * C);
        l.fcproj_w = take(cur, 4 * C * C); l.fcproj_b = take(cur, C);
    }
    m.lnf_w = take(cur, C);
    m.lnf_b = take(cur, C);
    return (size_t)(cur - m.buf) == m.total;
}

void free_model(Model &m) {
    free(m.buf);
    m.buf = nullptr;
}

// The math (dot, linear, layernorm, gelu) lives in ops.h, shared with encoder.cpp.

// ---------------------------------------------------------------- engine

class CpuEngine : public Engine {
    const Model &m;
    int C, H, hd, T;                 // embedding size, heads, head size, max tokens
    int n = 0;                       // tokens fed so far
    // KV cache: for every layer, the key and value vector of every past token.
    // kcache[layer] is [T, C]. Without this we would recompute them every step.
    std::vector<std::vector<float>> kcache, vcache;
    std::vector<float> x, h, qkv, att, mixed, tmp, fc, logits;

  public:
    CpuEngine(const Model &model) : m(model) {
        C = m.cfg.n_embd;
        H = m.cfg.n_head;
        hd = C / H;
        T = m.cfg.max_pos;
        kcache.assign(m.cfg.n_layer, std::vector<float>((size_t)T * C));
        vcache.assign(m.cfg.n_layer, std::vector<float>((size_t)T * C));
        x.resize(C); h.resize(C); qkv.resize(3 * C); att.resize(T);
        mixed.resize(C); tmp.resize(C); fc.resize(4 * C); logits.resize(m.cfg.vocab);
    }

    void reset() override { n = 0; }
    int pos() const override { return n; }

    const float *step(int token) override {
        if (n >= T || token < 0 || token >= m.cfg.vocab) return nullptr;
        int p = n;   // this token's position

        // 1. Embedding: what the token is + where it is.
        const float *te = m.wte + (size_t)token * C;
        const float *pe = m.wpe + (size_t)p * C;
        for (int i = 0; i < C; i++) x[i] = te[i] + pe[i];

        for (int l = 0; l < m.cfg.n_layer; l++) {
            const LayerWeights &w = m.layers[l];
            float *kc = kcache[l].data(), *vc = vcache[l].data();

            // 2. Attention: let this token look at every token so far.
            layernorm(h.data(), x.data(), w.ln1_w, w.ln1_b, C, 1e-5f);
            linear(qkv.data(), h.data(), w.attn_w, w.attn_b, C, 3 * C);
            const float *q = qkv.data();            // query: what am I looking for?
            const float *k = qkv.data() + C;        // key:   what do I contain?
            const float *v = qkv.data() + 2 * C;    // value: what do I hand over?

            // Save this token's key and value. Later tokens will reuse them.
            for (int i = 0; i < C; i++) { kc[(size_t)p * C + i] = k[i]; vc[(size_t)p * C + i] = v[i]; }

            float scale = 1.0f / sqrtf((float)hd);
            for (int hh = 0; hh < H; hh++) {        // each head works on its own 64 numbers
                int off = hh * hd;
                // score every past token: how well does its key match my query?
                float mx = -1e30f;
                for (int t = 0; t <= p; t++) {
                    att[t] = dot(q + off, kc + (size_t)t * C + off, hd) * scale;
                    if (att[t] > mx) mx = att[t];
                }
                // softmax: turn scores into weights that add up to 1
                float sum = 0;
                for (int t = 0; t <= p; t++) { att[t] = expf(att[t] - mx); sum += att[t]; }
                // blend the past tokens' values using those weights
                for (int d = 0; d < hd; d++) mixed[off + d] = 0;
                for (int t = 0; t <= p; t++) {
                    float a = att[t] / sum;
                    const float *vt = vc + (size_t)t * C + off;
                    for (int d = 0; d < hd; d++) mixed[off + d] += a * vt[d];
                }
            }
            linear(tmp.data(), mixed.data(), w.proj_w, w.proj_b, C, C);
            for (int i = 0; i < C; i++) x[i] += tmp[i];          // residual: add, don't replace

            // 3. MLP: think about what attention gathered.
            layernorm(h.data(), x.data(), w.ln2_w, w.ln2_b, C, 1e-5f);
            linear(fc.data(), h.data(), w.fc_w, w.fc_b, C, 4 * C);
            gelu_tanh(fc.data(), 4 * C);
            linear(tmp.data(), fc.data(), w.fcproj_w, w.fcproj_b, 4 * C, C);
            for (int i = 0; i < C; i++) x[i] += tmp[i];          // residual again
        }

        // 4. Output: compare the final vector with every token's embedding.
        // The best match is the model's guess for the next token.
        layernorm(h.data(), x.data(), m.lnf_w, m.lnf_b, C, 1e-5f);
        for (int vv = 0; vv < m.cfg.vocab; vv++)
            logits[vv] = dot(h.data(), m.wte + (size_t)vv * C, C);

        n++;
        return logits.data();
    }
};

Engine *make_cpu_engine(const Model &m) { return new CpuEngine(m); }
