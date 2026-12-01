CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -pthread
SRC       = main.cpp model.cpp tokenizer.cpp server.cpp encoder.cpp wordpiece.cpp json.cpp vector_store.cpp matcher.cpp scorer.cpp resume.cpp bulk.cpp http_client.cpp llm.cpp bm25.cpp
HDR       = model.h tokenizer.h generate.h server.h ops.h encoder.h wordpiece.h unicode_tables.h json.h \
            vector_store.h embed_cache.h matcher.h scorer.h resume.h bulk.h work_queue.h http_client.h llm.h bm25.h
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

# Bulk uploads, checked without any model: the waiting line, retries, the failed
# list and picking up after a restart.
test_bulk: tests/test_bulk.cpp tests/test_work_queue.cpp bulk.cpp bulk.h work_queue.h http_client.h llm.h json.cpp json.h
	$(CXX) $(CXXFLAGS) tests/test_work_queue.cpp -o tests/test_work_queue && ./tests/test_work_queue
	$(CXX) $(CXXFLAGS) tests/test_bulk.cpp bulk.cpp json.cpp -o tests/test_bulk && ./tests/test_bulk

# Retrieval, checked without any model: the keyword tokenizer, BM25, rank fusion
# and batched search in the built-in store.
test_retrieval: tests/test_retrieval.cpp bm25.cpp bm25.h resume.cpp resume.h vector_store.cpp vector_store.h http_client.cpp json.cpp json.h
	$(CXX) $(CXXFLAGS) tests/test_retrieval.cpp bm25.cpp resume.cpp vector_store.cpp http_client.cpp json.cpp -o tests/test_retrieval && ./tests/test_retrieval

clean:
	rm -f engine engine_emu engine_cuda tests/test_bulk tests/test_work_queue tests/test_retrieval

.PHONY: verify test_bulk test_retrieval clean
