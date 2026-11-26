# GPT-2-Engine

An inference engine written from scratch in C++ and CUDA, and a resume-to-job
matcher built on top of it. No PyTorch, no BLAS, no ML libraries at run time.

It runs two models from their original weights:

- **all-MiniLM-L6-v2**, which turns a sentence into 384 numbers (an embedding).
  The matcher uses it to compare resume lines with job requirements.
- **GPT-2 (124M)**, which generates text.

## The problem it solves

Applying to internships means reading dozens of job posts and guessing which
ones fit. The matcher takes a resume and a pile of job posts and ranks the jobs
by fit. For each one it shows which requirements the resume covers, the resume
line that covers each, and which named skills are missing.

How a match is scored:

1. The job post is cut into lines and each line is labelled required,
   preferred, responsibility, or boilerplate (benefits, legal text). The resume
   is cut into lines too.
2. Every line becomes an embedding. A cache keyed on the text means nothing is
   embedded twice, and the cache is saved to disk.
3. Retrieve: the job lines live in a vector store. Each resume line searches it
   and the jobs that keep coming back become the candidates.
4. Rerank: each requirement of each candidate gets a score that mixes meaning
   (its best cosine similarity with any resume line) and skills (which of the
   tools it names are in the resume). Required lines count more than preferred.

The vector store is either built in (exact search, no setup) or
[Qdrant](https://qdrant.tech) over its REST API (`--qdrant`).

## What is in here

- Hand-written tokenizer (byte-pair encoding)
- CPU engine in plain C++17
- GPU engine with 10 custom CUDA kernels
- KV cache, so each new token costs one step instead of redoing the whole context
- Tokens/sec benchmark, with and without the KV cache
- MiniLM encoder (CPU, and batched on the GPU with its own CUDA kernels) and a
  WordPiece tokenizer that matches Hugging Face
- Embedding cache (LRU, saved to disk) and a Qdrant client on raw sockets
- A web server with OpenAI-style completions and embeddings APIs, and a page
- Test scripts that check every result against PyTorch

## Run the matcher

```bash
python3 -m venv venv && source venv/bin/activate
pip install torch transformers numpy regex

python export_minilm.py   # downloads MiniLM once, writes minilm.bin + minilm_vocab.txt
make gpt2
python verify_minilm.py   # compares the tokenizer and embeddings against PyTorch
./gpt2 --serve            # then open http://127.0.0.1:8080
```

Paste a resume on the left (or drop a PDF, Word or text file on the box), add
job posts on the right the same way, press Match. Jobs are
kept in `jobs.json` and embeddings in `embed_cache.bin`, so a restart starts warm.
From the terminal: `./gpt2 --match resume.txt`.

With Qdrant (optional):

```bash
docker run -p 6333:6333 qdrant/qdrant
./gpt2 --serve --qdrant http://127.0.0.1:6333
```

The server loads whichever models have their files in the folder. MiniLM alone
is enough for the matcher; GPT-2 alone still gives the text generator.

## Run GPT-2 (CPU, works on a Mac)

```bash
python3 -m venv venv && source venv/bin/activate
pip install torch transformers numpy regex

python export.py          # downloads GPT-2 once, writes gpt2_124M.bin + tokenizer.bin
make gpt2
./gpt2 "The meaning of life is" -n 60
./gpt2 "The meaning of life is" -n 60 --temp 0.8 --topk 40 --seed 7
./gpt2 --bench
python verify.py          # compares against PyTorch
```

## The server

```bash
./gpt2 --serve                 # then open http://127.0.0.1:8080
```

The page streams the text as it is generated and shows tokens/sec. The same
server speaks the OpenAI completions format, so existing clients work:

```bash
curl http://127.0.0.1:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt": "The meaning of life is", "max_tokens": 40, "temperature": 0.8}'
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
print(client.completions.create(model="gpt2", prompt="Once upon a time", max_tokens=40).choices[0].text)
```

| Route | What it does |
|---|---|
| `GET /` | The page |
| `POST /v1/match` | `resume` (plain text), `top_k`, `threshold`. Returns jobs ranked by fit |
| `GET /v1/jobs`, `POST /v1/jobs` | List the saved jobs, or add one: `title`, `company`, `url`, `text` |
| `DELETE /v1/jobs/{id}` | Remove a job |
| `POST /v1/embeddings` | `input`: a string or a list of strings. OpenAI embeddings format |
| `POST /v1/completions` | `prompt`, `max_tokens` (1 to 512), `temperature` (0 to 2), `top_k`, `seed`, `stream` |
| `GET /v1/models` | Lists the loaded models |
| `GET /stats` | Requests, tokens, matches, and embedding cache hits and misses |
| `GET /health` | `ok` |

It listens on 127.0.0.1 only. `--host 0.0.0.0` opens it to other machines and
`--port N` changes the port. `python test_server.py` checks a running server.

## Run the matcher on a GPU

```bash
make gpt2_cuda
python verify_minilm.py --bin ./gpt2_cuda --gpu   # same checks, on the GPU
./gpt2_cuda --bench-embed --gpu                   # texts/sec: CPU vs GPU
./gpt2_cuda --serve --gpu
```

Measured on a Colab Tesla T4, 512 texts of about 25 tokens each:

| | texts/sec |
|---|---|
| CPU, 1 thread (Colab's Xeon) | 15.6 |
| GPU, batched | 672.8 (43x) |

On the CPU each text goes through the model on its own. On the GPU the texts
are padded to one length and go through together as one batch
(`gpu_encoder.cu`); padding is masked out of attention and out of the average.

## Run GPT-2 on a GPU

Needs an NVIDIA GPU and the CUDA toolkit (for example on a cluster node).

```bash
make gpt2_cuda
./gpt2_cuda "The meaning of life is" -n 60 --gpu
./gpt2_cuda --bench --gpu
./gpt2_cuda --serve --gpu
python verify.py --bin ./gpt2_cuda --gpu
```

No GPU? `make gpt2_emu` builds the same kernels as plain CPU loops
(`cuda_shim.h`), so their logic can still be tested:
`python verify.py --bin ./gpt2_emu --gpu`. It is slow and is not a benchmark.

## Files

| File | What it does |
|---|---|
| `matcher.h`, `matcher.cpp` | Cuts resumes and job posts into lines, the skills list, retrieve then rerank |
| `encoder.h`, `encoder.cpp` | The MiniLM embedding model |
| `wordpiece.h`, `wordpiece.cpp` | MiniLM's tokenizer |
| `unicode_tables.h` | Generated by `tools/gen_unicode_tables.py`: lowercase, accents, punctuation |
| `embed_cache.h` | LRU cache of embeddings, saved to disk |
| `vector_store.h`, `vector_store.cpp` | Built-in search and the Qdrant client |
| `json.h`, `json.cpp` | Small JSON reader and writer |
| `ops.h` | Math shared by both models (matmul, layernorm, GELU) |
| `export_minilm.py`, `verify_minilm.py` | Export MiniLM, and check it against PyTorch |
| `export.py` | Converts the Hugging Face GPT-2 model and tokenizer into two flat binary files |
| `model.h`, `model.cpp` | Weight loader and the CPU engine |
| `tokenizer.h`, `tokenizer.cpp` | Text to token ids and back |
| `gpu.cu` | GPT-2's CUDA kernels and GPU engine |
| `gpu_encoder.cu` | MiniLM's CUDA kernels: many texts in one batch |
| `gpu_common.h` | Kernel launch macro and error checks shared by both |
| `cuda_shim.h` | Fake CUDA for running `gpu.cu` without a GPU |
| `main.cpp` | Command line and benchmark |
| `generate.h` | Sampling and the generation loop |
| `server.h`, `server.cpp` | HTTP server on raw sockets: API, streaming, limits |
| `demo.html` | The page the server shows |
| `test_server.py` | Checks a running server |
| `verify.py` | Tests against PyTorch and OpenAI's tokenizer |
| `STUDY.md` | How it all works, with interview questions |

## How a token gets generated

1. **Embed**: look up the token's vector and add its position's vector (768 numbers).
2. **12 blocks**, each one:
   - **Attention**: make a query, key and value from the token. Score the query
     against the key of every earlier token, turn the scores into weights
     (softmax), and blend the earlier tokens' values with those weights.
   - **MLP**: expand to 3072 numbers, apply GELU, shrink back to 768.
   - Both parts are added onto the vector (residual), not swapped in.
3. **Output**: compare the final vector with all 50257 token embeddings. The
   scores are the logits; pick the best one or sample from the top k.

The KV cache stores every token's key and value per layer, so step 2 never has
to recompute them for old tokens.

## Known limits

- The match score is a guide, not a verdict. It was tuned on one resume against
  three real internship posts and two unrelated control posts: the software
  posts scored 54 to 61%, the unrelated ones 19 to 30%. The 60/40 blend of
  meaning and skills, the weights per kind of line, and the 50% match bar are
  judgment calls and have not been checked against real hiring outcomes.
- Sorting job lines into required / preferred / boilerplate depends on the post
  having headings like "Requirements". Posts without them are scored on every line.
- The skills list is a fixed list of about 130 names. A tool that is not on it
  is only compared by meaning.
- PDF, Word and image files are read in the browser (PDF.js and Tesseract.js from a
  CDN, images and scanned PDFs by OCR, which can misread letters), and only
  the text goes to the server.
- The Qdrant client speaks plain HTTP with no API key, so it is for a local Qdrant.
- The WordPiece tokenizer matches Hugging Face on normal text. On a random
  Unicode fuzz test about 0.4% of strings differ, all involving rare characters
  (soft hyphens, variation selectors, private-use characters).
- On the GPU, MiniLM uses simple "one thread per output" kernels like GPT-2 does. They are
  correct and batched, but not tuned (no shared memory tricks, no half precision).
- The tokenizer treats every non-ASCII byte as a letter. Plain text and accented
  letters match OpenAI's tokenizer exactly; emoji and curly quotes may be split
  differently.
- The server has one engine, so requests generate one at a time and the rest wait.
  It has size limits and timeouts but no login or rate limiting.
- One token per step (batch size 1). The kernels are simple "one thread per
  output" kernels, not tuned ones.
