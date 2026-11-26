# Resume Matcher on a From-Scratch Inference Engine

<p align="center">
  <img src="https://img.shields.io/badge/C%2B%2B-17-00599C?style=for-the-badge&logo=cplusplus&logoColor=white" />
  <img src="https://img.shields.io/badge/CUDA-custom_kernels-76B900?style=for-the-badge&logo=nvidia&logoColor=white" />
  <img src="https://img.shields.io/badge/ML_libraries-none-black?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Checked_against-PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Qdrant-optional-DC244C?style=for-the-badge" />
</p>

## Try it in a few minutes

Paste a resume and some job posts. It ranks the jobs by fit and shows, line by line, what the resume covers and what it is missing. Runs on a laptop, no GPU needed.

```bash
git clone https://github.com/noorhusaan302-png/Resume-Matcher-Engine
cd Resume-Matcher-Engine
python3 -m venv venv && source venv/bin/activate
pip install torch transformers numpy

python export_minilm.py     # downloads the model once (90 MB)
make engine
./engine --serve            # then open http://127.0.0.1:8080
```

1. Drop a resume on the left box. PDF, Word, a screenshot, or pasted text all work.
2. Add a job post on the right: title, company, and the whole description.
3. Press **Match**. Open "line by line" on any job to see each requirement and the resume line that answers it.

Python is only used to download the model and to run the checks. The program itself is C++.

Found something wrong, or a match that makes no sense? [Open an issue](https://github.com/noorhusaan302-png/Resume-Matcher-Engine/issues). Feedback helps a lot.

---

A resume-to-job matcher that runs its own models on an inference engine written from scratch in **C++ and CUDA**. No PyTorch, no BLAS and no ML library at run time. It loads the original weights of **all-MiniLM-L6-v2** and **GPT-2**, runs them on the CPU or on an NVIDIA GPU with hand-written kernels, and scores each match with a small model that is **trained in this repo**.

No resume or job text is sent to a third-party AI API. The models run on your machine.

---

## What You Get

For each job, a fit score, the skills you have and lack, and every requirement with the resume line that answers it. An example, shortened:

```text
Software Engineering Intern                                       63% fit
Acme Avionics                                      11 of 19 lines matched

IN THE RESUME       Python  C++  Rust  CI/CD  Linux  Git  concurrency  networking
NOT IN THE RESUME   signal processing  simulation  real-time systems  observability

 98%  Familiarity with Linux, embedded systems, concurrency, networking ...   preferred
      closest line in the resume: Backend & Systems: REST/HTTP APIs, JSON, ... socket programming, Linux/Unix
 73%  Expand automated unit, integration, and hardware-in-the-loop testing    responsibility
      closest line in the resume: Verified with 18 integration tests against a mock LLM ...
 41%  Develop embedded and real-time software for sensor processing           responsibility
      nothing in the resume comes close
```

Under the resume box it also shows what it read: name, school, degree, projects, jobs and skills, so a bad PDF read is obvious before you trust a score.

---

## How It Works

In plain words: a librarian who has read a one-line summary of every line in your resume. When a job post says "experience with databases", the librarian finds the resume lines closest in meaning, even if the words differ ("stored orders in PostgreSQL"). A second, smaller model then decides whether that is close enough to count.

```text
Resume (PDF / Word / image / text)            Job posts
        │                                         │
        ▼                                         ▼
┌──────────────────────────────────────────────────────────────┐
│ 1. Split into lines                                          │
│    └── Job lines are labelled required / preferred /         │
│        responsibility. Benefits, pay, dates and legal text   │
│        are set aside.                                        │
│                                                              │
│ 2. Embed every line (all-MiniLM-L6-v2, 384 numbers each)     │
│    ├── CPU: one line per thread                              │
│    ├── GPU: all lines padded and run as one batch            │
│    └── LRU cache on disk: nothing is embedded twice          │
│                                                              │
│ 3. Retrieve candidate jobs                                   │
│    └── Vector search: built-in exact search, or Qdrant       │
│                                                              │
│ 4. Score each requirement                                    │
│    ├── Meaning: closest resume line, and the top three       │
│    ├── Skills: about 220 named tools checked word for word   │
│    └── A logistic regression trained here turns those into   │
│        the chance the requirement is met                     │
│                                                              │
│ 5. Rank the jobs                                             │
│    └── Required lines count more than preferred ones         │
└──────────────────────────────────────────────────────────────┘
        │
        ▼
Web page  +  JSON API (OpenAI-style embeddings and completions)
```

Why both meaning and skills: an embedding knows "PostgreSQL" and "MySQL" are similar, which is exactly why it cannot tell you which one is missing. So named tools are also checked literally.

---

## How Accurate Is It?

Measured, not guessed. All numbers below are from a Tesla T4 with the real model weights. The test set is small and the labels are one person's, so read the matching numbers as a sanity check, not a benchmark.

**The engine gives the same answers as PyTorch**

| Model | Check | Largest difference |
| :--- | :--- | :--- |
| MiniLM, CPU and GPU | 384 numbers per text, 66 texts, single and batched | 0.0000004 |
| GPT-2, CPU and GPU | 50,257 scores per step, and the same generated tokens | 0.0002 |
| Reranker | Relevance score for 7 text pairs | 0.00001 |

**The GPU is faster, on the same machine**

| | CPU, 1 thread | GPU | Speedup |
| :--- | :--- | :--- | :--- |
| MiniLM embeddings (texts/sec) | 15.6 | 672.8 | 43x |
| GPT-2 generation (tokens/sec) | 18.5 | 170.5 | 9.2x |

GPT-2's KV cache makes generation 24.8x faster than recomputing the context each step.

**The matching: trained beats hand-tuned**

237 requirement lines were labelled by hand as met (62) or not met (175), from four resumes against six job posts. The scorer is tested on job posts it never saw in training (hold one post out, train on the other five, repeat).

| | AUC | Lines on the right side of the 50% bar |
| :--- | :--- | :--- |
| Hand-tuned formula | 0.977 | 93.2% |
| Trained scorer, on held-out posts | 0.989 | 95.4% |

**It ranks different resumes differently**

| Resume | Best match | Everything else |
| :--- | :--- | :--- |
| Systems student | Four software internships, 59 to 66% | Marketing 6%, nursing 21% |
| Frontend developer | The two posts asking for JavaScript and React, 52% and 39% | C++ and Rust posts 25% and 23% |
| Marketing student | Marketing internship, 84% | Under 14% |
| Nursing student | Nursing externship, 97% | Under 5% |

**Three ideas that were tested and dropped**

| Idea | Result | Verdict |
| :--- | :--- | :--- |
| A cross-encoder reranker reads each requirement together with its three closest resume lines | AUC 0.887 on its own, against 0.974 for the embedding. Adding it to the scorer: 0.987 against 0.989 | Off by default. It was trained on web search questions, not resumes |
| GPT-2 as a second opinion: does the resume line make the requirement more likely? | AUC 0.67 | Dropped |
| GPT-2 flags garbled text from image uploads | Caught 43% of lightly garbled lines; a check with no model caught 26% | Not worth loading a 500 MB model |

The reranker still runs and still matches PyTorch; `--reranker` turns it on.

**Qdrant**

Tested against a real Qdrant 1.20.2 server with 48 jobs (608 vectors). Same ranking as the built-in search, deleting a job removed exactly that job's vectors, and the full server test suite passed with Qdrant as the store.

---

## Run It on a GPU

Needs an NVIDIA GPU and the CUDA toolkit.

```bash
make engine_cuda
./engine_cuda --serve --gpu
./engine_cuda --bench-embed --gpu                    # texts/sec, CPU against GPU
python verify_minilm.py --bin ./engine_cuda --gpu    # same checks, on the GPU
```

No GPU? `make engine_emu` builds the same kernels as plain CPU loops, so their logic can still be tested. It is slow and is not a benchmark.

## Use Qdrant

```bash
docker run -p 6333:6333 qdrant/qdrant
./engine --serve --qdrant http://127.0.0.1:6333
```

## Text Generation (GPT-2)

The engine's first model. It has its own tab on the page.

```bash
python export.py            # downloads GPT-2 once (500 MB)
./engine "The meaning of life is" -n 60 --temp 0.8 --topk 40
./engine --bench            # tokens/sec, with and without the KV cache
python verify.py            # compares against PyTorch
```

---

## API

```bash
curl http://127.0.0.1:8080/v1/match \
  -H "Content-Type: application/json" \
  -d '{"resume": "Languages: Python, SQL\n- Built a REST API in Java.", "top_k": 5}'
```

| Route | What it does |
| :--- | :--- |
| `POST /v1/match` | `resume`, `top_k`, `threshold`. Jobs ranked by fit, with every requirement scored |
| `GET /v1/jobs`, `POST /v1/jobs` | List the saved jobs, or add one: `title`, `company`, `url`, `text` |
| `DELETE /v1/jobs/{id}` | Remove a job |
| `POST /v1/parse` | `resume`. Returns it as fields: name, education, skills, projects, jobs |
| `POST /v1/embeddings` | `input`: a string or a list. Same format as OpenAI's embeddings API |
| `POST /v1/completions` | `prompt`, `max_tokens`, `temperature`, `top_k`, `stream`. Same format as OpenAI's completions API |
| `GET /stats`, `GET /health`, `GET /v1/models` | Counters, a liveness check, the loaded models |

The server is written on raw POSIX sockets: one thread per connection, size limits and timeouts on everything a client controls, and streaming over server-sent events. It listens on 127.0.0.1 only; `--host 0.0.0.0` opens it up.

---

## Train the Scorer

```bash
./engine --train-scorer data/scorer_train.tsv     # prints the loss and the table above, writes scorer.txt
```

Logistic regression by batch gradient descent with a small L2 penalty, written out in `scorer.cpp`. `data/scorer_train.tsv` holds the 237 labelled lines as numbers only: no resume or job text. Delete `scorer.txt` and the hand-tuned formula is used instead.

---

## Project Structure

```text
├── matcher.h / matcher.cpp            # Splits resumes and job posts, the skills list, retrieve then score
├── scorer.h / scorer.cpp              # Logistic regression: predicting, and training by gradient descent
├── scorer.txt                         # The trained weights
├── resume.h / resume.cpp              # Resume text to fields (name, education, projects, jobs)
├── encoder.h / encoder.cpp            # MiniLM and the reranker on the CPU
├── wordpiece.h / wordpiece.cpp        # MiniLM's tokenizer (matches Hugging Face)
├── gpu_encoder.cu                     # MiniLM's CUDA kernels: many texts in one batch
├── model.h / model.cpp                # GPT-2 weight loader and CPU engine
├── tokenizer.h / tokenizer.cpp        # GPT-2's tokenizer (byte-pair encoding)
├── gpu.cu                             # GPT-2's CUDA kernels and KV cache
├── gpu_common.h / cuda_shim.h         # Kernel launch macro; fake CUDA for machines with no GPU
├── ops.h                              # Math both models share: matmul, layernorm, GELU
├── embed_cache.h                      # LRU cache of embeddings, saved to disk
├── vector_store.h / vector_store.cpp  # Built-in search and the Qdrant client
├── server.h / server.cpp              # HTTP server on raw sockets
├── json.h / json.cpp                  # Small JSON reader and writer
├── main.cpp                           # Command line and benchmarks
├── demo.html                          # The page
├── export*.py / verify*.py            # Download weights; check every model against PyTorch
├── test_server.py                     # Checks a running server
├── data/                              # The labelled lines the scorer was trained on
└── STUDY.md                           # How it all works, as questions and answers
```

---

## Testing

```bash
python verify_minilm.py     # tokenizer and embeddings against Hugging Face and PyTorch
python verify.py            # GPT-2 against PyTorch
python verify_reranker.py   # reranker against PyTorch (after: python export_reranker.py)
./engine --serve &
python test_server.py       # every route, good input and bad
```

```text
ALL PASSED
```

The server tests also pass under AddressSanitizer, UndefinedBehaviorSanitizer and ThreadSanitizer with eight clients adding jobs and matching at the same time.

---

## Current Scope & Limitations

- **The score is a guide, not a verdict.** The scorer was trained on 237 lines from four resumes and six posts, labelled by one person, and many of the "not met" lines are easy ones. Nothing has been checked against real hiring outcomes.
- **Job posts need headings.** Sorting lines into required and preferred relies on headings like "Requirements". Posts without them are scored on every line.
- **Fixed skills list.** About 220 names. A tool that is not on it is only compared by meaning.
- **The resume reader is rules, not a model.** It handles the usual layout and puts what it cannot place under "other". Text copied out of a two-column PDF in the wrong order will confuse it.
- **Files are read in the browser.** PDFs and images use PDF.js and Tesseract.js from a CDN, and only the text goes to the server. Reading text out of an image can misread letters.
- **Simple GPU kernels.** One thread per output. Correct and batched, but not tuned.
- **One user.** There is one saved job list and no login. GPT-2 requests run one at a time.
- **Tokenizer edge cases.** MiniLM's tokenizer matches Hugging Face on normal text; about 0.4% of random Unicode strings differ, all on rare characters. GPT-2's may split emoji differently.
- **Qdrant over plain HTTP** with no API key, so it is for a local Qdrant.

---

## Tech Stack

- **Languages:** C++17, CUDA. Python for exporting weights and for tests
- **Models:** all-MiniLM-L6-v2, GPT-2 (124M), cross-encoder/ms-marco-MiniLM-L-6-v2, logistic regression trained in-repo
- **Systems:** POSIX sockets and threads, server-sent events, LRU cache, hand-written JSON and tokenizers
- **Search:** built-in exact vector search, Qdrant over REST
- **Verification:** PyTorch and Hugging Face as the reference, ASan, UBSan, TSan
