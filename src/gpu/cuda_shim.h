// cuda_shim.h - lets gpu.cu compile and run on a machine with NO GPU.
//
// It fakes the handful of CUDA things gpu.cu uses: memory calls become
// malloc/memcpy, and "launching a kernel" becomes two plain for-loops that
// call the kernel once per (block, thread), one after another.
//
// What this proves: the kernels' index math and the engine logic are right.
// What it does not prove: anything about a real GPU (speed, memory limits,
// real parallel execution). Only used when built with -DGPU_EMULATE.
#pragma once
#include <cstdlib>
#include <cstring>

struct ShimDim { unsigned x = 1, y = 1, z = 1; };
static ShimDim threadIdx, blockIdx, blockDim, gridDim;

#define __global__
#define __device__

typedef int cudaError_t;
enum { cudaSuccess = 0 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };

static inline cudaError_t cudaMalloc(void **p, size_t bytes) {
    *p = malloc(bytes);
    return *p ? 0 : 1;
}
static inline cudaError_t cudaFree(void *p) { free(p); return 0; }
static inline cudaError_t cudaMemcpy(void *dst, const void *src, size_t bytes, cudaMemcpyKind) {
    memcpy(dst, src, bytes);
    return 0;
}
static inline cudaError_t cudaDeviceSynchronize() { return 0; }
static inline const char *cudaGetErrorString(cudaError_t) { return "emulated error"; }

// Real CUDA runs all the threads at once. Here they run one at a time.
#define LAUNCH(kernel, n, ...)                                              \
    do {                                                                    \
        blockDim.x = 256;                                                   \
        gridDim.x = ((unsigned)(n) + 255) / 256;                            \
        for (unsigned b_ = 0; b_ < gridDim.x; b_++)                         \
            for (unsigned t_ = 0; t_ < blockDim.x; t_++) {                  \
                blockIdx.x = b_;                                            \
                threadIdx.x = t_;                                           \
                kernel(__VA_ARGS__);                                        \
            }                                                               \
    } while (0)
