# gpu

The CUDA kernels. Built only with `make engine_cuda` (needs nvcc) or `make engine_emu`.

- `gpu_encoder.cu` runs MiniLM on the GPU, many texts in one batch.
- `gpu.cu` runs GPT-2 on the GPU, with a KV cache.
- `gpu_common.h` has the kernel launch macro and error checks.
- `cuda_shim.h` is fake CUDA: `make engine_emu` runs the same kernels as plain loops on the CPU, so the kernel logic is checked on machines with no GPU (CI does this).
