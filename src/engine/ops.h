// ops.h - the CPU math both models share (GPT-2 in model.cpp, MiniLM in encoder.cpp).
#pragma once
#include <cmath>
#include <cstddef>

// Dot product: multiply matching numbers and add them all up.
// Four running sums instead of one lets the compiler use SIMD.
inline float dot(const float *a, const float *b, int n) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    for (; i < n; i++) s0 += a[i] * b[i];
    return s0 + s1 + s2 + s3;
}

// out = x * w + b      x: [C_in]   w: [C_in, C_out]   out: [C_out]
// Matmul for one token. The loops are swapped compared to the textbook
// version (input on the outside) so we walk w row by row, in the order it
// sits in memory. Same answer, much faster.
inline void linear(float *out, const float *x, const float *w, const float *b, int C_in, int C_out) {
    for (int o = 0; o < C_out; o++) out[o] = b ? b[o] : 0.0f;
    for (int i = 0; i < C_in; i++) {
        float xi = x[i];
        const float *row = w + (size_t)i * C_out;    // row i of w
        for (int o = 0; o < C_out; o++) out[o] += xi * row[o];
    }
}

// Layernorm: shift the numbers so their mean is 0, scale so their spread is 1,
// then apply a learned scale (g) and shift (b). Keeps values from blowing up.
// GPT-2 uses eps = 1e-5, BERT models use 1e-12.
inline void layernorm(float *out, const float *x, const float *g, const float *b, int C, float eps) {
    float mean = 0;
    for (int i = 0; i < C; i++) mean += x[i];
    mean /= C;
    float var = 0;
    for (int i = 0; i < C; i++) var += (x[i] - mean) * (x[i] - mean);
    var /= C;
    float inv = 1.0f / sqrtf(var + eps);
    for (int i = 0; i < C; i++) out[i] = (x[i] - mean) * inv * g[i] + b[i];
}

// GELU, tanh version: what GPT-2 was trained with.
inline void gelu_tanh(float *x, int n) {
    const float k = 0.7978845608f;   // sqrt(2 / pi)
    for (int i = 0; i < n; i++) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + tanhf(k * (v + 0.044715f * v * v * v)));
    }
}

// GELU, exact version with erf: what BERT models like MiniLM were trained with.
inline void gelu_erf(float *x, int n) {
    for (int i = 0; i < n; i++) x[i] = 0.5f * x[i] * (1.0f + erff(x[i] * 0.70710678118f));
}
