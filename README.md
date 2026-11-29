# Resume Matcher on a From-Scratch Inference Engine

<p align="center">
  <img src="docs/badge-cpp.svg" alt="C++ 17" />
  <img src="docs/badge-cuda.svg" alt="CUDA: custom kernels" />
  <img src="docs/badge-libs.svg" alt="ML libraries: none" />
  <img src="docs/badge-pytorch.svg" alt="Checked against PyTorch" />
  <img src="docs/badge-qdrant.svg" alt="Qdrant: optional" />
</p>

## Try it in a few minutes

Paste a resume and some job posts. It ranks the jobs by fit and shows, line by line, what the resume covers and what it is missing. Runs on a laptop, no GPU needed.

```bash
git clone https://github.com/noorhusaan302-png/Resume-Matcher-Engine
cd Resume-Matcher-Engine
python3 -m venv venv && source venv/bin/activate
pip install torch transformers numpy regex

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
Software Engineering Intern                               63% fit
Acme Avionics                              11 of 19 lines matched

IN THE RESUME       Python  C++  Rust  Linux  Git  networking
NOT IN THE RESUME   signal processing  simulation  observability

 98%  Familiarity with Linux, concurrency, networking ...
      resume: "Backend & Systems: ... socket programming, Linux"
 73%  Expand automated unit and integration testing
      resume: "Verified with 18 integration tests against ..."
 41%  Develop embedded and real-time software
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
│                                                              │
│ 6. Optional: a language model reads the top three            │
│    └── A score and one sentence each; the ranking stays      │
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

**Where the time of one match goes**

One resume of 24 lines against 400 saved job posts (8,000 lines), on the same Tesla T4 machine. Middle value of 10 matches, from `tools/bench_match.py`.

| Step | CPU (2 cores) | GPU |
| :--- | :--- | :--- |
| Embed the resume's lines | 968 ms | 21 ms |
| Search the 8,000 job vectors for candidates | 30 ms | 35 ms |
| Score the 30 candidate jobs line by line | 7 ms | 11 ms |
| **Total, a resume seen for the first time** | **1,006 ms** | **67 ms** |
| Total, the same resume again (lines come from the cache) | 49 ms | 49 ms |

Search and scoring run on the CPU in both builds, so their numbers are the same within noise. Once the model is on the GPU, search is the largest step.

The reranker stage, when turned on, adds 141 s to a first match on this machine: it reads 1,800 requirement-and-line pairs on two CPU cores. That cost, for no gain in accuracy, is the other reason it is off.

With Qdrant as the store (measured on a different 2-core machine), search took 50 ms against 20 ms for the built-in store. At 8,000 vectors the built-in search is faster because each of the 24 lookups to Qdrant is an HTTP request; Qdrant is for when there are far more vectors than this.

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
./engine_cuda --bench-embed --gpu                   # CPU against GPU
python verify_minilm.py --bin ./engine_cuda --gpu   # checks, on the GPU
```

No GPU? `make engine_emu` builds the same kernels as plain CPU loops, so their logic can still be tested. It is slow and is not a benchmark.

## Use Qdrant

```bash
docker run -p 6333:6333 qdrant/qdrant
./engine --serve --qdrant http://127.0.0.1:6333
```

## Bulk Uploads

Add hundreds of job posts, or match hundreds of resumes, in one request. The request is answered at once with an id; the work happens in the background and you ask how it is going.

```bash
curl http://127.0.0.1:8080/v1/bulk/jobs -H "Content-Type: application/json" \
  -d '{"jobs": [{"title": "Backend Intern", "company": "Acme", "text": "Requirements\n- Python\n- SQL"}, ...]}'
# {"id": "3f9a1c2b7d10", "total": 200, "status": "/v1/bulk/3f9a1c2b7d10"}

curl http://127.0.0.1:8080/v1/bulk/3f9a1c2b7d10
# {"state": "running", "total": 200, "done": 131, "failed": 1, "retrying": 2, "failed_items": [...]}
```

What keeps an item from being lost or done twice:

| | How |
| :--- | :--- |
| **Written down first** | The whole batch goes to a file in `bulk/` before any of it runs, and each finished item is added to that file. After a crash or restart the file is read back and the unfinished items go into the line again |
| **Ids from content** | An item's id is a hash of its text. The same item twice in a batch runs once, and sending the same batch again returns the batch that already exists |
| **Retries with a growing wait** | If the vector store refuses a write, the item is tried again after 1 s, then 2 s, then 4 s. An item that is wrong in itself (no text) is not retried |
| **Failed list** | An item that used up its tries is kept with the reason. `POST /v1/bulk/{id}/retry` sends the failed ones round again once the cause is fixed |

Tested by killing the server with `kill -9` in the middle of a 60-post batch: after a restart it finished the rest, and all 60 posts were in the job list exactly once. With the store made to refuse writes (`--fail-store N`), every post still went in after retries.

The same tests pass with Qdrant 1.20.2 as the store. Killing Qdrant itself in the middle of a 120-post batch put 59 posts into retry ("cannot connect"); when Qdrant came back 1.6 s later all 120 finished with none failed, and Qdrant held exactly the 600 vectors those posts should have.

Bulk speed, measured on a Tesla T4 with `tools/bench_bulk.py`: 300 posts that had never been seen (6,000 lines, nothing from the cache) in one request.

| | Answered in | Finished in | Lines per second |
| :--- | :--- | :--- | :--- |
| CPU (2 cores) | 0.02 s | 273 s | 22 |
| GPU | 0.02 s | 6.4 s | 940 |

The bulk tests also pass on the GPU build, including the `kill -9` restart.

Bulk is not faster per item than single requests on the same machine: on a 2-core CPU, 100 short posts took 2.5 s as one batch and 2.3 s as 100 requests. What changes is that the request returns in milliseconds instead of holding a connection open, and nothing is lost if something fails part way.

---

## A Second Opinion from a Language Model

Off by default. With `--llm`, the best three jobs of each match are also read by a language model running locally in [Ollama](https://ollama.com). It reads the whole resume against the job's requirements and gives a score and one sentence.

```bash
ollama pull qwen2.5:7b
./engine --serve --llm http://127.0.0.1:11434        # --llm-model, --llm-top N, --llm-timeout S
```

```text
Esri       fit 52%   second opinion 75   JavaScript and TypeScript match, but lacks GIS and DevOps experience.
Hospital   fit  1%   second opinion  0   No nursing or clinical experience; skills are tech-related.
```

The model never changes the matcher's score or the order of the jobs. If it is down, slow, or does not answer in the asked-for format, the match comes back without its opinion. An answer is remembered, so the same resume against the same job is asked once.

**Is the language model a better judge? Measured, and no.**

The same 237 labelled lines, on a Tesla T4. Each model was shown the whole resume and one requirement, and asked how sure it was that the requirement is met (`tools/eval_llm.py`).

| Judge | AUC | Lines on the right side of the bar | Time per line |
| :--- | :--- | :--- | :--- |
| The matcher (trained scorer) | 0.991 | 95.8% | under 1 ms |
| llama3.2:3b | 0.928 | 88.2% | 444 ms |
| qwen2.5:7b | 0.935 | 95.8% | 1,056 ms |
| The matcher and qwen2.5:7b, averaged | 1.000 | 95.4% | 1,056 ms |

The matcher's numbers here are on lines it was trained on, so the comparison flatters it a little. Even so, neither model ranks the lines better, and both are several hundred times slower. Averaging the matcher with the larger model did rank the lines better than either alone, which suggests the two make different mistakes. It is a small set and a lead, not a result, and at a second per line it is too slow to use on every line.

Scoring whole jobs, the larger model picked the same best job as the matcher for all four test resumes. The smaller one disagreed once, and gave a marketing post 70 out of 100 for a systems-programming resume the matcher scored 6%. That is why the default is `qwen2.5:7b`, and why the model's number is shown next to the matcher's and never replaces it.

What it costs, on the T4: about 0.9 s for one job and 2.7 s for the top three. The rest of the match takes milliseconds.

---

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
  -d '{"resume": "Languages: Python, SQL. Built a REST API.", "top_k": 5}'
```

| Route | What it does |
| :--- | :--- |
| `POST /v1/match` | `resume`, `top_k`, `threshold`. Jobs ranked by fit, with every requirement scored. With `--llm`, the top jobs also carry `llm: {score, reason}`; `"llm": false` skips it |
| `GET /v1/jobs`, `POST /v1/jobs` | List the saved jobs, or add one: `title`, `company`, `url`, `text` |
| `DELETE /v1/jobs/{id}` | Remove a job |
| `POST /v1/parse` | `resume`. Returns it as fields: name, education, skills, projects, jobs |
| `POST /v1/bulk/jobs` | `jobs`: a list of job posts. Adds them in the background, returns an id |
| `POST /v1/bulk/match` | `resumes`: a list of texts or `{name, resume}`, plus `top_k`, `threshold`. Matches each in the background |
| `GET /v1/bulk/{id}` | Progress: done, failed, retrying, and the failed list with reasons. Add `/items` for every result |
| `POST /v1/bulk/{id}/retry` | Send the failed items round again |
| `POST /v1/embeddings` | `input`: a string or a list. Same format as OpenAI's embeddings API |
| `POST /v1/completions` | `prompt`, `max_tokens`, `temperature`, `top_k`, `stream`. Same format as OpenAI's completions API |
| `GET /stats`, `GET /health`, `GET /v1/models` | Counters, a liveness check, the loaded models |

The server is written on raw POSIX sockets: one thread per connection, size limits and timeouts on everything a client controls, and streaming over server-sent events. It listens on 127.0.0.1 only; `--host 0.0.0.0` opens it up.

---

## Train the Scorer

```bash
./engine --train-scorer data/scorer_train.tsv     # writes scorer.txt
```

It prints the loss as it falls and the comparison table above. Logistic regression by batch gradient descent with a small L2 penalty, written out in `scorer.cpp`. `data/scorer_train.tsv` holds the 237 labelled lines as numbers only: no resume or job text. Delete `scorer.txt` and the hand-tuned formula is used instead.

---

## Project Structure

```text
├── matcher.*          # Splits resumes and job posts, skills list, scoring
├── scorer.*           # Logistic regression: predict, and train
├── scorer.txt         # The trained weights
├── resume.*           # Resume text to fields
├── encoder.*          # MiniLM and the reranker on the CPU
├── wordpiece.*        # MiniLM's tokenizer (matches Hugging Face)
├── gpu_encoder.cu     # MiniLM's CUDA kernels: many texts in one batch
├── model.*            # GPT-2 weight loader and CPU engine
├── tokenizer.*        # GPT-2's tokenizer (byte-pair encoding)
├── gpu.cu             # GPT-2's CUDA kernels and KV cache
├── gpu_common.h       # Kernel launch macro and error checks
├── cuda_shim.h        # Fake CUDA, for machines with no GPU
├── ops.h              # Shared math: matmul, layernorm, GELU
├── embed_cache.h      # LRU cache of embeddings, saved to disk
├── vector_store.*     # Built-in search and the Qdrant client
├── llm.*              # The optional language-model step (talks to Ollama)
├── http_client.*      # One HTTP request over a raw socket (Qdrant, Ollama)
├── bulk.*             # Bulk uploads: journal, retries, failed list
├── work_queue.h       # The waiting line the bulk workers take work from
├── server.*           # HTTP server on raw sockets
├── json.*             # Small JSON reader and writer
├── main.cpp           # Command line and benchmarks
├── demo.html          # The page
├── export*.py         # Download weights into flat binary files
├── verify*.py         # Check every model against PyTorch
├── test_server.py     # Checks a running server
├── test_bulk_server.py  # Bulk uploads against a real server, including kill -9
├── test_llm_server.py   # The language-model step against a stand-in model server
├── tools/             # Benchmarks, the language-model evaluation, the stand-in model server
├── tests/             # Bulk logic checked without a model
├── data/              # The labelled lines the scorer was trained on
├── docs/              # Badge images for this page
└── STUDY.md           # How it all works, as questions and answers
```

---

## Testing

```bash
python verify_minilm.py     # tokenizer and embeddings against PyTorch
python verify.py            # GPT-2 against PyTorch
python verify_reranker.py   # reranker (after: python export_reranker.py)
./engine --serve &
python test_server.py       # every route, good input and bad
make test_bulk              # bulk logic: retries, failed list, restart (no model needed)
python test_bulk_server.py  # bulk against a real server: refused writes, kill -9
python test_llm_server.py   # the language-model step: model down, slow, or talking nonsense
```

```text
ALL PASSED
```

The server tests also pass under AddressSanitizer, UndefinedBehaviorSanitizer and ThreadSanitizer with eight clients adding jobs and matching at the same time. So do both bulk tests and the language-model test.

---

## Current Scope & Limitations

- **The score is a guide, not a verdict.** The scorer was trained on 237 lines from four resumes and six posts, labelled by one person, and many of the "not met" lines are easy ones. Nothing has been checked against real hiring outcomes.
- **Job posts need headings.** Sorting lines into required and preferred relies on headings like "Requirements". Posts without them are scored on every line.
- **Fixed skills list.** About 220 names. A tool that is not on it is only compared by meaning.
- **The resume reader is rules, not a model.** It handles the usual layout and puts what it cannot place under "other". Text copied out of a two-column PDF in the wrong order will confuse it.
- **Files are read in the browser.** PDFs and images use PDF.js and Tesseract.js from a CDN, and only the text goes to the server. Reading text out of an image can misread letters.
- **Simple GPU kernels.** One thread per output. Correct and batched, but not tuned.
- **One user.** There is one saved job list and no login. GPT-2 requests run one at a time.
- **Bulk is an API, not yet a button.** The page has no bulk upload. A batch holds up to 500 items, a running batch cannot be cancelled, and the model work still runs one item at a time.
- **The language model is a second opinion, not a judge.** It was less accurate than the matcher line by line, a small model can be confidently wrong, and it adds seconds. With `--llm`, resume and job text is sent to the Ollama server you point it at, so keep that on your own machine. A resume could also contain text written to steer the model. The text is fenced off and the reply is forced into a score and a sentence, but the score can still be nudged, which is one more reason it never replaces the matcher's.
- **Bulk batches are kept on disk.** Resumes sent to `/v1/bulk/match` sit in the `bulk/` folder on the server until the batch is dropped (the 20 newest batches are kept).
- **Tokenizer edge cases.** MiniLM's tokenizer matches Hugging Face on normal text; about 0.4% of random Unicode strings differ, all on rare characters. GPT-2's may split emoji differently.
- **Qdrant over plain HTTP** with no API key, so it is for a local Qdrant.

---

## Tech Stack

- **Languages:** C++17, CUDA. Python for exporting weights and for tests
- **Models:** all-MiniLM-L6-v2, GPT-2 (124M), cross-encoder/ms-marco-MiniLM-L-6-v2, logistic regression trained in-repo, and optionally any Ollama model (tested: qwen2.5:7b, llama3.2:3b)
- **Systems:** POSIX sockets and threads, server-sent events, LRU cache, hand-written JSON and tokenizers, a work queue with retries and an append-only journal
- **Search:** built-in exact vector search, Qdrant over REST
- **Verification:** PyTorch and Hugging Face as the reference, ASan, UBSan, TSan
