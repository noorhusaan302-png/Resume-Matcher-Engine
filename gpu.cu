// gpu.cu - GPT-2 on the GPU with hand-written CUDA kernels.
//
// A kernel is a function the GPU runs on thousands of threads at once.
// Every thread runs the same code; the only thing that differs is its index:
//     idx = blockIdx.x * blockDim.x + threadIdx.x
// The pattern used everywhere below is "one thread per output number":
// thread idx computes out[idx] and nothing else, so threads never collide.
//
// The steps are exactly the ones in model.cpp (CpuEngine::step). Read that first.
#include "model.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef GPU_EMULATE
#include "cuda_shim.h"                 // no GPU: run the kernels as plain loops
#else
#include <cuda_runtime.h>
// Launch a kernel with enough 256-thread blocks to cover n outputs.
#define LAUNCH(kernel, n, ...) kernel<<<((n) + 255) / 256, 256>>>(__VA_ARGS__)
#endif
#include <cmath>

#define CHECK(call)                                                              \
    do {                                                                         \
        cudaError_t err_ = (call);                                               \
        if (err_ != cudaSuccess) {                                               \
            printf("CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
            exit(1);                                                             \
        }                                                                        \
    } while (0)

// ---------------------------------------------------------------- kernels

// x[i] = token embedding + position embedding
__global__ void k_embed(float *x, const float *wte, const float *wpe, int tok, int pos, int C) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= C) return;
    x[i] = wte[(size_t)tok * C + i] + wpe[(size_t)pos * C + i];
}

// Layernorm. Each thread works out the mean and variance for itself.
// That repeats work (C threads each loop over C numbers), but C is only 768
// and it needs no communication between threads. A parallel reduction would
// be the faster, fancier version.
__global__ void k_layernorm(float *out, const float *x, const float *g, const float *b, int C) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= C) return;
    float mean = 0;
    for (int j = 0; j < C; j++) mean += x[j];
    mean /= C;
    float var = 0;
    for (int j = 0; j < C; j++) var += (x[j] - mean) * (x[j] - mean);
    var /= C;
    out[i] = (x[i] - mean) / sqrtf(var + 1e-5f) * g[i] + b[i];
}

// Matmul for one token: out = x * w + b.  w is [C_in, C_out].
// Thread o computes output number o: x dotted with column o of w.
__global__ void k_linear(float *out, const float *x, const float *w, const float *b,
                         int C_in, int C_out) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= C_out) return;
    float sum = b[o];
    for (int i = 0; i < C_in; i++) sum += x[i] * w[(size_t)i * C_out + o];
    out[o] = sum;
}

// x += y (the residual connection)
__global__ void k_add(float *x, const float *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] += y[i];
}

__global__ void k_gelu(float *x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    x[i] = 0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
}

__global__ void k_copy(float *dst, const float *src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = src[i];
}

// Attention scores. One thread per (head, past token): n = H * T threads.
// scores[h*T + t] = (this token's query for head h) . (token t's cached key for head h)
__global__ void k_attn_scores(float *scores, const float *q, const float *kcache,
                              int T, int H, int hd, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H * T) return;
    int h = idx / T, t = idx % T;
    const float *qh = q + h * hd;
    const float *kt = kcache + (size_t)t * C + h * hd;
    float s = 0;
    for (int d = 0; d < hd; d++) s += qh[d] * kt[d];
    scores[idx] = s / sqrtf((float)hd);
}

// Softmax inside each head. Reads scores, writes att (two separate arrays,
// so no thread reads something another thread is writing).
__global__ void k_softmax(float *att, const float *scores, int T, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H * T) return;
    int h = idx / T;
    const float *row = scores + (size_t)h * T;
    float mx = row[0];
    for (int t = 1; t < T; t++) if (row[t] > mx) mx = row[t];
    float sum = 0;
    for (int t = 0; t < T; t++) sum += expf(row[t] - mx);
    att[idx] = expf(scores[idx] - mx) / sum;
}

// Blend the cached values. Thread c computes output number c (which belongs to head c / hd).
__global__ void k_attn_mix(float *out, const float *att, const float *vcache,
                           int T, int hd, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float *a = att + (size_t)(c / hd) * T;
    float s = 0;
    for (int t = 0; t < T; t++) s += a[t] * vcache[(size_t)t * C + c];
    out[c] = s;
}

// Final scores. Thread v computes the logit for token v: x . wte[v]
__global__ void k_logits(float *logits, const float *x, const float *wte, int C, int V) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= V) return;
    const float *e = wte + (size_t)v * C;
    float s = 0;
    for (int i = 0; i < C; i++) s += x[i] * e[i];
    logits[v] = s;
}

// ---------------------------------------------------------------- engine

class GpuEngine : public Engine {
    const Model &m;
    int C, H, hd, T, V, L;
    int n = 0;
    float *d_w = nullptr;                       // all the weights, on the GPU
    float *d_kcache = nullptr, *d_vcache = nullptr;   // [L, T, C] each
    float *d_x, *d_h, *d_qkv, *d_scores, *d_att, *d_mixed, *d_tmp, *d_fc, *d_logits;
    std::vector<float> logits;                  // copy of the logits back on the CPU

    static float *dalloc(size_t count) {
        void *p = nullptr;
        CHECK(cudaMalloc(&p, count * sizeof(float)));
        return (float *)p;
    }
    // Where a weight lives on the GPU: same offset as on the CPU.
    const float *dev(const float *host) const { return d_w + (host - m.buf); }

  public:
    GpuEngine(const Model &model) : m(model) {
        C = m.cfg.n_embd; H = m.cfg.n_head; hd = C / H;
        T = m.cfg.max_pos; V = m.cfg.vocab; L = m.cfg.n_layer;

        d_w = dalloc(m.total);                  // one upload of all 124M floats
        CHECK(cudaMemcpy(d_w, m.buf, m.total * sizeof(float), cudaMemcpyHostToDevice));

        d_kcache = dalloc((size_t)L * T * C);
        d_vcache = dalloc((size_t)L * T * C);
        d_x = dalloc(C); d_h = dalloc(C); d_qkv = dalloc(3 * C);
        d_scores = dalloc((size_t)H * T); d_att = dalloc((size_t)H * T);
        d_mixed = dalloc(C); d_tmp = dalloc(C); d_fc = dalloc(4 * C);
        d_logits = dalloc(V);
        logits.resize(V);
    }

    ~GpuEngine() override {
        cudaFree(d_w); cudaFree(d_kcache); cudaFree(d_vcache);
        cudaFree(d_x); cudaFree(d_h); cudaFree(d_qkv); cudaFree(d_scores); cudaFree(d_att);
        cudaFree(d_mixed); cudaFree(d_tmp); cudaFree(d_fc); cudaFree(d_logits);
    }

    void reset() override { n = 0; }
    int pos() const override { return n; }

    const float *step(int token) override {
        if (n >= T || token < 0 || token >= V) return nullptr;
        int p = n;
        int seen = p + 1;   // tokens to attend over, including this one

        LAUNCH(k_embed, C, d_x, dev(m.wte), dev(m.wpe), token, p, C);

        for (int l = 0; l < L; l++) {
            const LayerWeights &w = m.layers[l];
            float *kc = d_kcache + (size_t)l * T * C;
            float *vc = d_vcache + (size_t)l * T * C;

            // attention
            LAUNCH(k_layernorm, C, d_h, d_x, dev(w.ln1_w), dev(w.ln1_b), C);
            LAUNCH(k_linear, 3 * C, d_qkv, d_h, dev(w.attn_w), dev(w.attn_b), C, 3 * C);
            LAUNCH(k_copy, C, kc + (size_t)p * C, d_qkv + C, C);        // cache the key
            LAUNCH(k_copy, C, vc + (size_t)p * C, d_qkv + 2 * C, C);    // cache the value
            LAUNCH(k_attn_scores, H * seen, d_scores, d_qkv, kc, seen, H, hd, C);
            LAUNCH(k_softmax, H * seen, d_att, d_scores, seen, H);
            LAUNCH(k_attn_mix, C, d_mixed, d_att, vc, seen, hd, C);
            LAUNCH(k_linear, C, d_tmp, d_mixed, dev(w.proj_w), dev(w.proj_b), C, C);
            LAUNCH(k_add, C, d_x, d_tmp, C);

            // MLP
            LAUNCH(k_layernorm, C, d_h, d_x, dev(w.ln2_w), dev(w.ln2_b), C);
            LAUNCH(k_linear, 4 * C, d_fc, d_h, dev(w.fc_w), dev(w.fc_b), C, 4 * C);
            LAUNCH(k_gelu, 4 * C, d_fc, 4 * C);
            LAUNCH(k_linear, C, d_tmp, d_fc, dev(w.fcproj_w), dev(w.fcproj_b), 4 * C, C);
            LAUNCH(k_add, C, d_x, d_tmp, C);
        }

        LAUNCH(k_layernorm, C, d_h, d_x, dev(m.lnf_w), dev(m.lnf_b), C);
        LAUNCH(k_logits, V, d_logits, d_h, dev(m.wte), C, V);

        // Bring the logits back to the CPU for sampling. This copy also waits
        // for every kernel above to finish.
        CHECK(cudaMemcpy(logits.data(), d_logits, V * sizeof(float), cudaMemcpyDeviceToHost));
        n++;
        return logits.data();
    }
};

Engine *make_gpu_engine(const Model &m) { return new GpuEngine(m); }
