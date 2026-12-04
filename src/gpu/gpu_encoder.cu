// gpu_encoder.cu - MiniLM on the GPU, many texts at once.
//
// GPT-2 on the GPU (gpu.cu) handles one token per step. An embedding model has
// no steps: the whole text goes through in one pass, and so can many texts.
// So here everything is a batch:
//     B texts, each padded to T tokens  ->  N = B * T rows of C numbers.
// Same rule as gpu.cu: one thread per output, so threads never collide.
// Read encoder.cpp first; every kernel is a loop from there.
//
// Padding: shorter texts are filled up to T with a dummy token. Two places make
// sure the dummies change nothing: attention never looks at them (k_scores),
// and the final average skips them (k_pool).
#include "encoder.h"
#include "gpu_common.h"
#include <algorithm>
#include <cmath>
#include <mutex>
#include <numeric>
#include <vector>

// ---------------------------------------------------------------- kernels

// x[r][i] = token embedding + position embedding + segment-0 embedding.  n = N * C
__global__ void e_embed(float *x, const int *ids, const float *word, const float *pos, const float *type,
                        int N, int T, int C) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)N * C) return;
    int r = (int)(idx / C), i = (int)(idx % C);
    int t = r % T;                                   // position inside its text
    x[idx] = word[(size_t)ids[r] * C + i] + pos[(size_t)t * C + i] + type[i];
}

// Layernorm in two steps. Step 1: one thread per row finds that row's mean and
// 1/spread. (gpu.cu recomputes these in every thread; with thousands of rows
// that would be wasteful, so here they are computed once and stored.)
__global__ void e_ln_stats(float *stats, const float *x, int N, int C, float eps) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= N) return;
    const float *row = x + (size_t)r * C;
    float mean = 0;
    for (int i = 0; i < C; i++) mean += row[i];
    mean /= C;
    float var = 0;
    for (int i = 0; i < C; i++) var += (row[i] - mean) * (row[i] - mean);
    var /= C;
    stats[2 * r] = mean;
    stats[2 * r + 1] = 1.0f / sqrtf(var + eps);
}
// Step 2: one thread per number applies them.  n = N * C
__global__ void e_ln_apply(float *out, const float *x, const float *stats, const float *g, const float *b,
                           int N, int C) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)N * C) return;
    int r = (int)(idx / C), i = (int)(idx % C);
    out[idx] = (x[idx] - stats[2 * r]) * stats[2 * r + 1] * g[i] + b[i];
}

// Matmul for every row: out[r] = x[r] * w + b.  w is [C_in, C_out].  n = N * C_out
__global__ void e_linear(float *out, const float *x, const float *w, const float *b,
                         int N, int C_in, int C_out) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)N * C_out) return;
    int r = (int)(idx / C_out), o = (int)(idx % C_out);
    const float *row = x + (size_t)r * C_in;
    float sum = b[o];
    for (int i = 0; i < C_in; i++) sum += row[i] * w[(size_t)i * C_out + o];
    out[idx] = sum;
}

// Attention scores: token i's query against token j's key, for every text and
// head.  n = B * H * T * T.  scores is [B, H, T, T].
// A padded token j gets a huge negative score, so softmax gives it weight 0.
__global__ void e_scores(float *scores, const float *qkv, const int *len, int B, int T, int H, int hd, int C) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)B * H * T * T) return;
    int j = (int)(idx % T), i = (int)((idx / T) % T), h = (int)((idx / ((size_t)T * T)) % H);
    int b = (int)(idx / ((size_t)T * T * H));
    if (j >= len[b]) { scores[idx] = -1e30f; return; }
    const float *q = qkv + ((size_t)b * T + i) * 3 * C + h * hd;          // query: first third
    const float *k = qkv + ((size_t)b * T + j) * 3 * C + C + h * hd;      // key: second third
    float s = 0;
    for (int d = 0; d < hd; d++) s += q[d] * k[d];
    scores[idx] = s / sqrtf((float)hd);
}

// Softmax over each row of T scores. One thread per row; it owns the whole row,
// so it can overwrite it in place.  n = B * H * T
__global__ void e_softmax(float *scores, int rows, int T) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float *row = scores + (size_t)r * T;
    float mx = row[0];
    for (int t = 1; t < T; t++) if (row[t] > mx) mx = row[t];
    float sum = 0;
    for (int t = 0; t < T; t++) { row[t] = expf(row[t] - mx); sum += row[t]; }
    for (int t = 0; t < T; t++) row[t] /= sum;
}

// Blend the values with the attention weights.  n = N * C
// Output number c of token i belongs to head c / hd.
__global__ void e_mix(float *out, const float *att, const float *qkv, int B, int T, int H, int hd, int C) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)B * T * C) return;
    int c = (int)(idx % C), i = (int)((idx / C) % T), b = (int)(idx / ((size_t)C * T));
    int h = c / hd;
    const float *a = att + (((size_t)b * H + h) * T + i) * T;
    const float *v = qkv + (size_t)b * T * 3 * C + 2 * C + c;             // value: last third
    float s = 0;
    for (int j = 0; j < T; j++) s += a[j] * v[(size_t)j * 3 * C];
    out[idx] = s;
}

// x += y (the residual connection)
__global__ void e_add(float *x, const float *y, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] += y[i];
}

// GELU, the exact (erf) version BERT models use.
__global__ void e_gelu(float *x, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = 0.5f * x[i] * (1.0f + erff(x[i] * 0.70710678118f));
}

// Mean pooling: average each text's real tokens (not its padding).  n = B * C
__global__ void e_pool(float *out, const float *x, const int *len, int B, int T, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C) return;
    int b = idx / C, i = idx % C;
    float s = 0;
    for (int t = 0; t < len[b]; t++) s += x[((size_t)b * T + t) * C + i];
    out[idx] = s / len[b];
}

// ---------------------------------------------------------------- embedder

class GpuEmbedder : public BatchEmbedder {
    const Encoder &m;
    int C, I, H, hd;
    // How much one batch may hold. These set the GPU memory used (about 250 MB).
    static const size_t MAX_ROWS = 8192;             // B * T
    static const size_t MAX_SCORES = 8u << 20;       // B * H * T * T
    static const int MAX_TEXTS = 1024;               // B

    float *d_w = nullptr;                            // all the weights, on the GPU
    float *d_x, *d_tmp, *d_ctx, *d_qkv, *d_ff, *d_scores, *d_stats, *d_out;
    int *d_ids, *d_len;
    std::mutex mu;                                   // one batch on the GPU at a time

    static void *dalloc(size_t bytes) {
        void *p = nullptr;
        CHECK(cudaMalloc(&p, bytes));
        return p;
    }
    static float *falloc(size_t count) { return (float *)dalloc(count * sizeof(float)); }
    // Where a weight lives on the GPU: same offset as on the CPU.
    const float *dev(const float *host) const { return d_w + (host - m.buf); }

    void layernorm(float *out, const float *x, const float *g, const float *b, int N) {
        LAUNCH(e_ln_stats, N, d_stats, x, N, C, 1e-12f);
        LAUNCH(e_ln_apply, (size_t)N * C, out, x, d_stats, dev(g), dev(b), N, C);
    }

    // Run B texts, already padded to T tokens each, through the model.
    void run(const std::vector<int> &ids, const std::vector<int> &len, int B, int T, std::vector<float> &pooled) {
        int N = B * T;
        CHECK(cudaMemcpy(d_ids, ids.data(), (size_t)N * sizeof(int), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_len, len.data(), (size_t)B * sizeof(int), cudaMemcpyHostToDevice));

        LAUNCH(e_embed, (size_t)N * C, d_x, d_ids, dev(m.word_emb), dev(m.pos_emb), dev(m.type_emb), N, T, C);
        layernorm(d_x, d_x, m.emb_ln_w, m.emb_ln_b, N);

        for (const EncoderLayer &w : m.layers) {
            // attention, both directions
            LAUNCH(e_linear, (size_t)N * 3 * C, d_qkv, d_x, dev(w.qkv_w), dev(w.qkv_b), N, C, 3 * C);
            LAUNCH(e_scores, (size_t)B * H * T * T, d_scores, d_qkv, d_len, B, T, H, hd, C);
            LAUNCH(e_softmax, (size_t)B * H * T, d_scores, B * H * T, T);
            LAUNCH(e_mix, (size_t)N * C, d_ctx, d_scores, d_qkv, B, T, H, hd, C);
            LAUNCH(e_linear, (size_t)N * C, d_tmp, d_ctx, dev(w.o_w), dev(w.o_b), N, C, C);
            LAUNCH(e_add, (size_t)N * C, d_tmp, d_x, (size_t)N * C);          // residual
            layernorm(d_x, d_tmp, w.ln1_w, w.ln1_b, N);                       // then layernorm (post-LN)

            // MLP
            LAUNCH(e_linear, (size_t)N * I, d_ff, d_x, dev(w.ff1_w), dev(w.ff1_b), N, C, I);
            LAUNCH(e_gelu, (size_t)N * I, d_ff, (size_t)N * I);
            LAUNCH(e_linear, (size_t)N * C, d_tmp, d_ff, dev(w.ff2_w), dev(w.ff2_b), N, I, C);
            LAUNCH(e_add, (size_t)N * C, d_tmp, d_x, (size_t)N * C);
            layernorm(d_x, d_tmp, w.ln2_w, w.ln2_b, N);
        }

        LAUNCH(e_pool, B * C, d_out, d_x, d_len, B, T, C);
        // Bring the B averaged vectors back. This copy also waits for every kernel above.
        pooled.resize((size_t)B * C);
        CHECK(cudaMemcpy(pooled.data(), d_out, (size_t)B * C * sizeof(float), cudaMemcpyDeviceToHost));
    }

  public:
    GpuEmbedder(const Encoder &enc) : m(enc) {
        C = m.cfg.hidden; I = m.cfg.inter; H = m.cfg.n_head; hd = C / H;
        d_w = falloc(m.total);                       // one upload of all 22M floats
        CHECK(cudaMemcpy(d_w, m.buf, m.total * sizeof(float), cudaMemcpyHostToDevice));
        d_x = falloc(MAX_ROWS * C); d_tmp = falloc(MAX_ROWS * C); d_ctx = falloc(MAX_ROWS * C);
        d_qkv = falloc(MAX_ROWS * 3 * C); d_ff = falloc(MAX_ROWS * I);
        d_scores = falloc(MAX_SCORES); d_stats = falloc(MAX_ROWS * 2); d_out = falloc((size_t)MAX_TEXTS * C);
        d_ids = (int *)dalloc(MAX_ROWS * sizeof(int));
        d_len = (int *)dalloc(MAX_TEXTS * sizeof(int));
    }
    ~GpuEmbedder() override {
        cudaFree(d_w); cudaFree(d_x); cudaFree(d_tmp); cudaFree(d_ctx); cudaFree(d_qkv); cudaFree(d_ff);
        cudaFree(d_scores); cudaFree(d_stats); cudaFree(d_out); cudaFree(d_ids); cudaFree(d_len);
    }

    std::vector<std::vector<float>> embed_batch(const std::vector<std::vector<int>> &ids_in) override {
        std::lock_guard<std::mutex> g(mu);
        std::vector<std::vector<float>> out(ids_in.size(), std::vector<float>(C, 0.0f));

        // Sort by length, so texts in one batch are about the same size and little padding is needed.
        std::vector<size_t> order;
        for (size_t i = 0; i < ids_in.size(); i++)
            if (!ids_in[i].empty()) order.push_back(i);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return ids_in[a].size() < ids_in[b].size(); });
        auto length = [&](size_t i) { return (int)std::min<size_t>(ids_in[i].size(), (size_t)m.cfg.max_pos); };

        std::vector<int> ids, len;
        std::vector<float> pooled;
        size_t start = 0;
        while (start < order.size()) {
            // Grow the batch while it still fits. T is the longest text in it (the last one, since sorted).
            size_t end = start + 1;
            while (end < order.size()) {
                size_t B = end - start + 1, T = (size_t)length(order[end]);
                if (B > (size_t)MAX_TEXTS || B * T > MAX_ROWS || B * H * T * T > MAX_SCORES) break;
                end++;
            }
            int B = (int)(end - start), T = length(order[end - 1]);
            ids.assign((size_t)B * T, 0);                                 // 0 = [PAD]
            len.resize(B);
            for (int b = 0; b < B; b++) {
                const std::vector<int> &src = ids_in[order[start + b]];
                len[b] = length(order[start + b]);
                for (int t = 0; t < len[b]; t++)
                    ids[(size_t)b * T + t] = (src[t] >= 0 && src[t] < m.cfg.vocab) ? src[t] : m.tok.unk;
            }
            run(ids, len, B, T, pooled);
            for (int b = 0; b < B; b++) {                                 // scale each vector to length 1
                std::vector<float> &e = out[order[start + b]];
                double norm = 0;
                for (int i = 0; i < C; i++) { e[i] = pooled[(size_t)b * C + i]; norm += (double)e[i] * e[i]; }
                float inv = norm > 0 ? (float)(1.0 / sqrt(norm)) : 0.0f;
                for (int i = 0; i < C; i++) e[i] *= inv;
            }
            start = end;
        }
        return out;
    }
};

BatchEmbedder *make_gpu_embedder(const Encoder &enc) { return new GpuEmbedder(enc); }
