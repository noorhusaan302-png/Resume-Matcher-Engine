CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -pthread
SRC       = main.cpp model.cpp tokenizer.cpp server.cpp encoder.cpp wordpiece.cpp json.cpp vector_store.cpp matcher.cpp scorer.cpp resume.cpp
HDR       = model.h tokenizer.h generate.h server.h ops.h encoder.h wordpiece.h unicode_tables.h json.h \
            vector_store.h embed_cache.h matcher.h scorer.h resume.h
GPU       = gpu.cu gpu_encoder.cu gpu_common.h

# CPU engine. Works anywhere, including a Mac.
engine: $(SRC) $(HDR)
	$(CXX) $(CXXFLAGS) $(SRC) -o $@

# The CUDA kernels, run as plain loops on the CPU. For checking the kernel
# logic without a GPU. Slow on purpose; not a benchmark.
engine_emu: $(SRC) $(HDR) $(GPU) cuda_shim.h
	$(CXX) $(CXXFLAGS) -DWITH_GPU -DGPU_EMULATE $(SRC) -x c++ gpu.cu gpu_encoder.cu -o $@

# The real thing. Needs an NVIDIA GPU and the CUDA toolkit (nvcc).
engine_cuda: $(SRC) $(HDR) $(GPU)
	nvcc -O3 -std=c++17 -DWITH_GPU $(SRC) gpu.cu gpu_encoder.cu -o $@ -lpthread

verify: engine
	python verify.py

clean:
	rm -f engine engine_emu engine_cuda

.PHONY: verify clean
