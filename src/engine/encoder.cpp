// encoder.cpp - MiniLM forward pass on the CPU.
//
// Same building blocks as GPT-2 (embeddings, attention, MLP, layernorm), with
// three differences worth knowing for an interview:
//   1. Attention looks both ways: every token sees every other token, because
//      the goal is to understand the whole text, not to predict the next word.
//      So there is no KV cache: all tokens go through in one pass.
//   2. Layernorm comes AFTER each part (BERT's "post-LN"), not before (GPT-2's "pre-LN").
//   3. At the end, the token vectors are averaged into one vector ("mean
//      pooling") and scaled to length 1, so comparing two texts is one dot product.
#include "encoder.h"
#include "ops.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>

static float *take(float *&cur, size_t n) {
    float *p = cur;
    cur += n;
    return p;
}

bool Encoder::load(const char *weights_path, const char *vocab_path) {
    FILE *f = fopen(weights_path, "rb");
    if (!f) { printf("can't open %s (run: python export_minilm.py)\n", weights_path); return false; }
    int h[8];
    if (fread(h, sizeof(int), 8, f) != 8 || (h[0] != 23456 && h[0] != 23457)) {
        printf("%s: bad header\n", weights_path);
        fclose(f);
        return false;
    }
    cfg = {h[1], h[2], h[3], h[4], h[5], h[6], h[7]};
    size_t L = cfg.n_layer, C = cfg.hidden, I = cfg.inter, V = cfg.vocab, P = cfg.max_pos, Ty = cfg.type_vocab;
    if (cfg.n_head <= 0 || C % cfg.n_head != 0) { printf("%s: bad config\n", weights_path); fclose(f); return false; }

    // per layer: qkv 3C*C + 3C, out C*C + C, two layernorms 4C, MLP 2*C*I + I + C
    size_t per_layer = 4 * C * C + 2 * C * I + I + 9 * C;
    bool head = (h[0] == 23457);                 // a reranker file: the same model plus a scoring head
    total = V * C + P * C + Ty * C + 2 * C + L * per_layer + (head ? C * C + C + C + 1 : 0);
    buf = (float *)malloc(total * sizeof(float));
    if (!buf) { printf("out of memory\n"); fclose(f); return false; }
    size_t got = fread(buf, sizeof(float), total, f);
    char extra;
    bool trailing = fread(&extra, 1, 1, f) == 1;
    fclose(f);
    if (got != total || trailing) { printf("%s: wrong size for this config\n", weights_path); return false; }

    float *cur = buf;
    word_emb = take(cur, V * C);
    pos_emb = take(cur, P * C);
    type_emb = take(cur, Ty * C);
    emb_ln_w = take(cur, C);
    emb_ln_b = take(cur, C);
    layers.resize(L);
    for (auto &l : layers) {
        l.qkv_w = take(cur, C * 3 * C); l.qkv_b = take(cur, 3 * C);
        l.o_w = take(cur, C * C);       l.o_b = take(cur, C);
        l.ln1_w = take(cur, C);         l.ln1_b = take(cur, C);
        l.ff1_w = take(cur, C * I);     l.ff1_b = take(cur, I);
        l.ff2_w = take(cur, I * C);     l.ff2_b = take(cur, C);
        l.ln2_w = take(cur, C);         l.ln2_b = take(cur, C);
    }
    if (head) {
        pool_w = take(cur, C * C); pool_b = take(cur, C);
        cls_w = take(cur, C);      cls_b = take(cur, 1);
    }
    if ((size_t)(cur - buf) != total) return false;

    if (!tok.load(vocab_path)) return false;
    if ((int)tok.vocab.size() != cfg.vocab) {
        printf("%s has %zu tokens but the model expects %d\n", vocab_path, tok.vocab.size(), cfg.vocab);
        return false;
    }
    if (max_tokens > cfg.max_pos) max_tokens = cfg.max_pos;
    return true;
}

Encoder::~Encoder() { free(buf); }

std::vector<float> Encoder::embed(const std::string &text, int *n_tokens) const {
    std::vector<int> ids = tok.encode(text, max_tokens);
    if (n_tokens) *n_tokens = (int)ids.size();
    return embed_ids(ids);
}

std::vector<float> Encoder::embed_ids(const std::vector<int> &ids) const {
    const int C = cfg.hidden;
    std::vector<float> x = forward(ids, nullptr);
    const int T = (int)(x.size() / C);
    if (T == 0) return std::vector<float>(C, 0.0f);

    // Mean pooling, then scale to length 1.
    std::vector<float> e(C, 0.0f);
    for (int t = 0; t < T; t++)
        for (int i = 0; i < C; i++) e[i] += x[(size_t)t * C + i];
    double norm = 0;
    for (int i = 0; i < C; i++) { e[i] /= T; norm += (double)e[i] * e[i]; }
    float inv = norm > 0 ? (float)(1.0 / sqrt(norm)) : 0.0f;
    for (int i = 0; i < C; i++) e[i] *= inv;
    return e;
}

// The reranker: both texts go through the model as ONE sequence,
//     [CLS] requirement [SEP] resume line [SEP]
// so every word of one can attend to every word of the other. The [CLS] token's
// final vector then goes through a small head that turns it into one score.
float Encoder::relevance(const std::string &query, const std::string &passage) const {
    if (!pool_w) return 0.0f;
    const int C = cfg.hidden;
    std::vector<int> a = tok.encode(query, 96), b = tok.encode(passage, 256);   // each is [CLS] ... [SEP]
    std::vector<int> ids = a, types(a.size(), 0);                               // segment 0: the requirement
    for (size_t i = 1; i < b.size(); i++) { ids.push_back(b[i]); types.push_back(1); }   // segment 1: the resume line
    std::vector<float> x = forward(ids, &types);
    if (x.empty()) return 0.0f;

    std::vector<float> pooled(C);
    linear(pooled.data(), x.data(), pool_w, pool_b, C, C);                     // x.data() = the [CLS] row
    for (int i = 0; i < C; i++) pooled[i] = tanhf(pooled[i]);
    return dot(pooled.data(), cls_w, C) + cls_b[0];
}

// Run the tokens through the model. Returns every token's final vector: [T, C].
// `types` says which segment each token belongs to (all 0 for a single text).
std::vector<float> Encoder::forward(const std::vector<int> &ids_in, const std::vector<int> *types) const {
    const int C = cfg.hidden, I = cfg.inter, H = cfg.n_head, hd = C / H;
    std::vector<int> ids = ids_in;
    if ((int)ids.size() > cfg.max_pos) ids.resize(cfg.max_pos);
    const int T = (int)ids.size();
    if (T == 0) return {};

    std::vector<float> x((size_t)T * C), tmp((size_t)T * C), qkv((size_t)T * 3 * C), ctx((size_t)T * C);
    std::vector<float> ff(I), scores(T);

    // 1. Embedding: which token + which position + which segment, then layernorm.
    for (int t = 0; t < T; t++) {
        int id = (ids[t] >= 0 && ids[t] < cfg.vocab) ? ids[t] : tok.unk;
        float *xt = &x[(size_t)t * C];
        int ty = types && (*types)[t] > 0 && (*types)[t] < cfg.type_vocab ? (*types)[t] : 0;
        for (int i = 0; i < C; i++)
            xt[i] = word_emb[(size_t)id * C + i] + pos_emb[(size_t)t * C + i] + type_emb[(size_t)ty * C + i];
        layernorm(xt, xt, emb_ln_w, emb_ln_b, C, 1e-12f);
    }

    const float scale = 1.0f / sqrtf((float)hd);
    for (const EncoderLayer &w : layers) {
        // 2. Attention, both directions.
        for (int t = 0; t < T; t++) linear(&qkv[(size_t)t * 3 * C], &x[(size_t)t * C], w.qkv_w, w.qkv_b, C, 3 * C);
        for (int h = 0; h < H; h++) {
            int off = h * hd;
            for (int t = 0; t < T; t++) {
                const float *q = &qkv[(size_t)t * 3 * C + off];
                float mx = -1e30f;
                for (int s = 0; s < T; s++) {                     // every token, not just earlier ones
                    scores[s] = dot(q, &qkv[(size_t)s * 3 * C + C + off], hd) * scale;
                    if (scores[s] > mx) mx = scores[s];
                }
                float sum = 0;
                for (int s = 0; s < T; s++) { scores[s] = expf(scores[s] - mx); sum += scores[s]; }
                float *out = &ctx[(size_t)t * C + off];
                for (int d = 0; d < hd; d++) out[d] = 0;
                for (int s = 0; s < T; s++) {
                    float a = scores[s] / sum;
                    const float *v = &qkv[(size_t)s * 3 * C + 2 * C + off];
                    for (int d = 0; d < hd; d++) out[d] += a * v[d];
                }
            }
        }
        for (int t = 0; t < T; t++) {
            float *xt = &x[(size_t)t * C], *o = &tmp[(size_t)t * C];
            linear(o, &ctx[(size_t)t * C], w.o_w, w.o_b, C, C);
            for (int i = 0; i < C; i++) o[i] += xt[i];            // residual
            layernorm(xt, o, w.ln1_w, w.ln1_b, C, 1e-12f);        // then layernorm (post-LN)
        }

        // 3. MLP, one token at a time.
        for (int t = 0; t < T; t++) {
            float *xt = &x[(size_t)t * C], *o = &tmp[(size_t)t * C];
            linear(ff.data(), xt, w.ff1_w, w.ff1_b, C, I);
            gelu_erf(ff.data(), I);
            linear(o, ff.data(), w.ff2_w, w.ff2_b, I, C);
            for (int i = 0; i < C; i++) o[i] += xt[i];
            layernorm(xt, o, w.ln2_w, w.ln2_b, C, 1e-12f);
        }
    }

    return x;
}

float cosine(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size() || a.empty()) return 0.0f;
    return dot(a.data(), b.data(), (int)a.size());
}
