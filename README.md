# Resume-Matcher-Engine

**Paste a resume and some job posts. It tells you which jobs fit, why, and what is missing.**

Many tools like this send your text to a large AI company's servers. This one runs
its own AI models, on an engine written from scratch for this project, on your
own computer.

---

## If you have never written code

**The problem.** Applying for jobs means reading dozens of posts and guessing
which ones you actually fit.

**What this does.** You give it your resume (paste it, or drop in a PDF, Word
file, or even a screenshot) and the job posts you are looking at. It reads every
requirement in every post and looks for the line in your resume that answers it.
Then it ranks the jobs.

For each job you get something like this:

```
Software Engineer Intern, Acme                                    63% fit
11 of 19 requirements matched

In your resume:      Python, C++, Linux, Git, networking
Not in your resume:  signal processing, simulation

  98%  "Familiarity with Linux, concurrency, or networking"
        closest line in your resume: "Backend & Systems: ... socket programming, Linux/Unix"
  41%  "Develop embedded and real-time software"
        nothing in your resume comes close
```

So instead of a vague feeling, you see which lines of the post you cover, which
line of your resume covers each one, and which skills the post asks for that
your resume never mentions.

**How it works, without the jargon.** Think of a librarian who has read a
one-sentence summary of every line in your resume. When a job post says
"experience with databases", the librarian finds the lines whose summaries are
closest in meaning, even if they use different words ("stored orders in
PostgreSQL"). A second, smaller model, trained here on examples a person marked
by hand, then decides whether that is close enough to count.

**A few words used below**

- *Model*: a program that learned a skill from examples instead of being given rules.
- *Embedding*: a list of numbers that stands for the meaning of a sentence. Sentences that mean similar things get similar numbers.
- *Engine*: the code that actually runs a model. Almost everyone uses a ready-made one. This project has its own.
- *GPU*: a graphics card. It can do thousands of small calculations at once, which is what these models need.

**A fair warning.** The score is a guide. It was tuned on a small number of
resumes and job posts. Use it to decide where to look closer, not to decide for you.

---

## If you are hiring

| | |
|---|---|
| What it is | A working resume-to-job matcher, with a web page and an API, on a custom inference engine |
| Written in | C++17 and CUDA, about 5,200 lines. Python only for exporting weights and for tests |
| ML libraries used at run time | None. No PyTorch and no BLAS. Vector search is built in, with Qdrant as an option |
| Models it runs | all-MiniLM-L6-v2 (embeddings), GPT-2 124M (text), a cross-encoder reranker, and a scorer trained in this repo |
| Is it correct? | Every model's output is compared with PyTorch. Embeddings agree to about 0.0000001, GPT-2's scores to about 0.0002 |
| Speed, measured on a Tesla T4 | Embeddings: 673 texts/sec on the GPU against 15.6 on one CPU thread (43x). GPT-2: 170 tokens/sec against 18.5 (9.2x) |
| Does the matching work? | 95.4% of 237 hand-labelled requirement lines land on the right side, on job posts the scorer never saw in training |
| Tested how | A server test suite, plus runs under AddressSanitizer, UndefinedBehaviorSanitizer and ThreadSanitizer with concurrent clients |

What it shows: systems programming (sockets, threads, caches, a GPU backend),
machine learning from the inside (attention, tokenizers, training by gradient
descent), and measuring before claiming. The section
[How well it works, and what was tried](#how-well-it-works-and-what-was-tried)
includes three ideas that were tested and dropped, with the numbers.

---

## If you write code

An inference engine in C++ and CUDA, and a retrieve-then-score matcher on top of
it. It runs these from their original weights:

- **all-MiniLM-L6-v2**: a BERT-style encoder that turns a sentence into a 384-number
  embedding. On the CPU, and batched on the GPU with its own CUDA kernels.
- **GPT-2 (124M)**: text generation with a KV cache, on the CPU and on the GPU.
- **cross-encoder/ms-marco-MiniLM-L-6-v2**: a reranker. Runs and matches PyTorch; off by default because it did not help (see below).
- **A logistic-regression scorer**: trained here, by gradient descent written out in `scorer.cpp`.

How a match is scored:

1. The job post is cut into lines and each line is labelled required,
   preferred, responsibility, or boilerplate (benefits, legal text). The resume
   is cut into lines too.
2. Every line becomes an embedding. A cache keyed on the text means nothing is
   embedded twice, and the cache is saved to disk.
3. Retrieve: the job lines live in a vector store. Each resume line searches it
   and the jobs that keep coming back become the candidates.
4. Score: for each requirement of each candidate, measure how close the best
   resume line is in meaning, how close the top three are on average, and what
   share of the tools it names are in the resume. A small logistic regression,
   **trained in this repo** on hand-labelled lines, turns those into the chance
   the requirement is met. Required lines count more than preferred.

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
- A scoring model trained here by hand-written gradient descent (`--train-scorer`)
- A rule-based resume parser: name, contact, education, skills, projects, jobs
- A cross-encoder reranker the engine can run (tested, and left off: see below)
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
| `POST /v1/parse` | `resume` (plain text). Returns it as fields: name, education, skills, projects, jobs |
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
| `scorer.h`, `scorer.cpp` | Logistic regression: predicting, and training by gradient descent |
| `scorer.txt` | The trained weights. Delete it and the hand-tuned formula is used |
| `data/scorer_train.tsv` | The labelled lines it was trained on (numbers only, no job or resume text) |
| `resume.h`, `resume.cpp` | Resume text to fields |
| `export_reranker.py`, `verify_reranker.py` | Export the reranker, and check it against PyTorch |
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

## Training the scorer

```bash
./gpt2 --train-scorer data/scorer_train.tsv     # prints the loss, the comparison below, and writes scorer.txt
```

`data/scorer_train.tsv` has 237 requirement lines, each labelled by hand as met
(62) or not met (175). They come from four resumes (a systems student, a
frontend developer, a marketing student, a nursing student) against six job
posts. Each line carries four measurements and the label; the training is
logistic regression by batch gradient descent with a small L2 penalty, written
out in `scorer.cpp`.

| | AUC | Right side of the 50% bar |
|---|---|---|
| Hand-tuned formula | 0.977 | 93.2% |
| Trained, tested on job posts it never saw | 0.989 | 95.4% |

The second row is leave-one-post-out: train on five posts, score the sixth,
repeat for each. The trained model is used whenever `scorer.txt` is present.
What it learned: the average closeness of the top three resume lines carries
more weight than the single closest line.

## How well it works, and what was tried

Measured on a Tesla T4 with the real weights. The test set is small, the labels
are mine, and many of the "not met" lines are easy ones (a nursing resume
against a software post), so read these as a sanity check, not a benchmark.

**Does it rank sensibly?** With the trained scorer, a systems student's resume
scored 59 to 66% on four software internship posts and 6 and 21% on two
unrelated ones. A marketing resume put the marketing post at 84% and every
software post under 14%. A nursing resume put the nursing post at 97% and
everything else under 5%. A frontend resume ranked the two posts that ask for
JavaScript and React (52%, 39%) above the two that ask for C++ and Rust (25%, 23%).

**Does Qdrant work?** Tested against a real Qdrant 1.20.2 server with 48 jobs
(608 vectors), enough that the vector-search stage runs. It returned the same
ranking as the built-in store, deleting a job removed exactly that job's
vectors, and the full server test suite passed with Qdrant as the store.

**Would a cross-encoder reranker help?** Tried and left off. The engine runs
`cross-encoder/ms-marco-MiniLM-L-6-v2` (it matches PyTorch, see
`verify_reranker.py`): it reads each requirement together with its three closest
resume lines. On the 237 labelled lines its score alone reached an AUC of 0.887,
below the embedding's 0.974, and adding it as a fifth feature did not improve
the held-out result (0.987 against 0.989). It was trained on web search
questions, not resumes. `--reranker` turns it on for anyone who wants to look.

**Would GPT-2 help as a second opinion?** Tried and dropped. For each
requirement, GPT-2 scored how much more likely the requirement text becomes
after reading the matching resume line (`./gpt2 --lm-score`). That signal alone
reached an AUC of 0.67 on 61 lines, and blending it in did not help at any weight.

**Could GPT-2 flag garbled uploads?** Also tried and dropped. GPT-2's
per-line likelihood caught 43% / 72% / 93% of lines with 3% / 6% / 12% of their
characters corrupted, at a bar that wrongly flags 5% of clean lines. A check
with no model at all (how many words break into pieces in the tokenizer) caught
26% / 61% / 94%. Not enough of a gain to justify loading a 500 MB model.

So GPT-2 stays what it is here: the first model the engine ran, and the proof
that the engine's kernels, KV cache and benchmarks are real.

## Known limits

- The match score is a guide, not a verdict. The scorer was trained on 237
  lines from four resumes and six posts. The weights per kind of line (required,
  preferred, responsibility) are still hand-picked, and nothing has been checked
  against real hiring outcomes.
- The resume parser is rules, not a model. It reads the usual layout (section
  headings, then entries with bullets) and puts what it cannot place under
  "other". Text copied out of a two-column PDF in the wrong order will confuse it.
- Sorting job lines into required / preferred / boilerplate depends on the post
  having headings like "Requirements". Posts without them are scored on every line.
- The skills list is a fixed list of about 220 names. A tool that is not on it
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
