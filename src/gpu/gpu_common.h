// gpu_common.h - the few lines every GPU file needs: how to launch a kernel, and error checks.
#pragma once
#include <cstdio>
#include <cstdlib>

#ifdef GPU_EMULATE
#include "cuda_shim.h"                 // no GPU: run the kernels as plain loops
#else
#include <cuda_runtime.h>
// Launch a kernel with enough 256-thread blocks to cover n outputs.
#define LAUNCH(kernel, n, ...) kernel<<<((n) + 255) / 256, 256>>>(__VA_ARGS__)
#endif

#define CHECK(call)                                                              \
    do {                                                                         \
        cudaError_t err_ = (call);                                               \
        if (err_ != cudaSuccess) {                                               \
            printf("CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
            exit(1);                                                             \
        }                                                                        \
    } while (0)
