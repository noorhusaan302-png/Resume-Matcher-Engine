CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -pthread

# The code lives in src/, one folder per part:
#   src/engine    the from-scratch inference engine (tokenizers, GPT-2, MiniLM)
#   src/gpu       the CUDA kernels
#   src/matching  retrieval, the trained scorer, the vector store
#   src/server    the HTTP server, bulk uploads, the language-model step
INC       = -Isrc/engine -Isrc/gpu -Isrc/matching -Isrc/server
E_DIR     = src/engine
M_DIR     = src/matching
S_DIR     = src/server
G_DIR     = src/gpu

SRC       = src/main.cpp \
            $(E_DIR)/model.cpp $(E_DIR)/tokenizer.cpp $(E_DIR)/encoder.cpp $(E_DIR)/wordpiece.cpp \
            $(M_DIR)/matcher.cpp $(M_DIR)/fit_rules.cpp $(M_DIR)/scorer.cpp $(M_DIR)/resume.cpp $(M_DIR)/bm25.cpp $(M_DIR)/vector_store.cpp \
            $(S_DIR)/server.cpp $(S_DIR)/json.cpp $(S_DIR)/bulk.cpp $(S_DIR)/http_client.cpp $(S_DIR)/llm.cpp
HDR       = $(wildcard src/*/*.h)
GPU       = $(G_DIR)/gpu.cu $(G_DIR)/gpu_encoder.cu $(G_DIR)/gpu_common.h

# CPU engine. Works anywhere, including a Mac.
engine: $(SRC) $(HDR)
	$(CXX) $(CXXFLAGS) $(INC) $(SRC) -o $@

# The CUDA kernels, run as plain loops on the CPU. For checking the kernel
# logic without a GPU. Slow on purpose; not a benchmark.
engine_emu: $(SRC) $(HDR) $(GPU) $(G_DIR)/cuda_shim.h
	$(CXX) $(CXXFLAGS) $(INC) -DWITH_GPU -DGPU_EMULATE $(SRC) -x c++ $(G_DIR)/gpu.cu $(G_DIR)/gpu_encoder.cu -o $@

# The real thing. Needs an NVIDIA GPU and the CUDA toolkit (nvcc).
engine_cuda: $(SRC) $(HDR) $(GPU)
	nvcc -O3 -std=c++17 $(INC) -DWITH_GPU $(SRC) $(G_DIR)/gpu.cu $(G_DIR)/gpu_encoder.cu -o $@ -lpthread

verify: engine
	python scripts/verify.py

# Bulk uploads, checked without any model: the waiting line, retries, the failed
# list and picking up after a restart.
test_bulk: tests/test_bulk.cpp tests/test_work_queue.cpp $(S_DIR)/bulk.cpp $(S_DIR)/bulk.h $(S_DIR)/work_queue.h $(S_DIR)/http_client.h $(S_DIR)/llm.h $(S_DIR)/json.cpp $(S_DIR)/json.h
	$(CXX) $(CXXFLAGS) $(INC) tests/test_work_queue.cpp -o tests/test_work_queue && ./tests/test_work_queue
	$(CXX) $(CXXFLAGS) $(INC) tests/test_bulk.cpp $(S_DIR)/bulk.cpp $(S_DIR)/json.cpp -o tests/test_bulk && ./tests/test_bulk

# Retrieval, checked without any model: the keyword tokenizer, BM25, rank fusion
# and batched search in the built-in store.
test_retrieval: tests/test_retrieval.cpp $(M_DIR)/bm25.cpp $(M_DIR)/bm25.h $(M_DIR)/resume.cpp $(M_DIR)/resume.h $(M_DIR)/vector_store.cpp $(M_DIR)/vector_store.h $(S_DIR)/http_client.cpp $(S_DIR)/json.cpp $(S_DIR)/json.h
	$(CXX) $(CXXFLAGS) $(INC) tests/test_retrieval.cpp $(M_DIR)/bm25.cpp $(M_DIR)/resume.cpp $(M_DIR)/vector_store.cpp $(S_DIR)/http_client.cpp $(S_DIR)/json.cpp -o tests/test_retrieval && ./tests/test_retrieval

# The must-have and years rules, checked without any model: the years a line asks for, licences, certifications,
# degrees and initials, and what is read from a resume.
test_rules: tests/test_fit_rules.cpp $(M_DIR)/fit_rules.cpp $(M_DIR)/fit_rules.h
	$(CXX) $(CXXFLAGS) $(INC) tests/test_fit_rules.cpp $(M_DIR)/fit_rules.cpp -o tests/test_fit_rules && ./tests/test_fit_rules

# How far the engine's scores agree with an independent judge (see eval/README.md).
# eval asks the real judge and needs ANTHROPIC_API_KEY; eval_mock tests the same steps with a stand-in and no key.
eval:
	python eval/judge.py && python eval/metrics.py

# The large set: 1,504 pairs, 150 of them read twice. About $7 the first time, nothing after that (answers are cached).
eval_large:
	python eval/judge.py --set large --workers 8 --recheck-n 150 --max-usd 12 --max-requests 2000 && python eval/metrics.py --set large

eval_mock:
	python eval/test_eval.py && python eval/judge.py --mock && python eval/metrics.py --mock

eval_engine: engine
	python eval/run_engine.py

clean:
	rm -f engine engine_emu engine_cuda tests/test_bulk tests/test_work_queue tests/test_retrieval tests/test_fit_rules

.PHONY: verify test_bulk test_retrieval test_rules eval eval_large eval_mock eval_engine clean
