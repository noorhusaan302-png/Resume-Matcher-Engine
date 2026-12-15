# Resume-Matcher-Engine

<p align="center">
  <img src="docs/badge-cpp.svg" alt="C++ 17" />
  <img src="docs/badge-cuda.svg" alt="CUDA: custom kernels" />
  <img src="docs/badge-libs.svg" alt="ML libraries: none" />
  <img src="docs/badge-pytorch.svg" alt="Checked against PyTorch" />
  <img src="docs/badge-qdrant.svg" alt="Qdrant: optional" />
</p>

Add your resume and it ranks every Summer 2027 internship that's open right now by how well you fit. For each job it shows which line of your resume answers each requirement, and what you're missing.

The models run on an inference engine I wrote from scratch in C++ and CUDA. There's no PyTorch and no ML library at run time.

Try it: [resume-matcher-engine.onrender.com](https://resume-matcher-engine.onrender.com)

It's on a free server with a tenth of a CPU core, so the first visit can take a minute to wake up and a match takes 10 to 20 seconds. On a laptop it's under a second. Your resume isn't saved.

<p align="center">
  <img src="docs/og.png" alt="A resume ranked against open internships" width="720" />
</p>

## What you get

```text
Software Engineering Intern                               63% fit
Acme Avionics                        11 of 19 requirements met

IN THE RESUME       Python  C++  Rust  Linux  Git  networking
NOT IN THE RESUME   signal processing  simulation  observability

 98%  Familiarity with Linux, concurrency, networking ...
      resume: "Backend & Systems: ... socket programming, Linux"
 41%  Develop embedded and real-time software
      nothing in the resume comes close
```

Press "View highlights" and your resume opens with the matching lines marked in yellow, right on the PDF.

## How it works

1. The resume and each job post are cut into lines. Job lines get tagged as required or preferred, and lines about pay, benefits, dates or legal stuff are dropped.
2. Every line goes through all-MiniLM-L6-v2 on my engine and comes out as 384 numbers. It runs on the CPU or the GPU, and a disk cache means no line is embedded twice.
3. Two searches pick the jobs worth a close look. BM25 catches exact words like "C#", and vector search catches lines that say the same thing in other words. The two rankings get merged with Reciprocal Rank Fusion.
4. For each requirement, the closest resume lines and a check of about 220 named tools go into a logistic regression I trained in this repo. It outputs the chance the requirement is met.
5. Required lines count more than preferred ones. If the post demands something the resume doesn't show (a license or a degree, say) or more years than you have, the score drops.

Why check tools by name too: an embedding knows PostgreSQL and MySQL are similar, which is exactly why it can't tell you which one you're missing.

The internship list comes from [SimplifyJobs](https://github.com/SimplifyJobs/Summer2027-Internships) and [vanshb03](https://github.com/vanshb03/Summer2027-Internships). A GitHub Action reads both lists every 6 hours and fetches each job's description. The engine loads the result.

## Numbers

All measured. The details are in [docs/DETAILS.md](docs/DETAILS.md).

| Check | Result |
| :--- | :--- |
| Same output as PyTorch | MiniLM within 0.0000004, GPT-2 within 0.0002 |
| GPU vs one CPU thread (Tesla T4) | embeddings 43x faster, GPT-2 9.2x faster |
| One match, 400 jobs, new resume | 1.0 s on 2 CPU cores, 67 ms on the GPU |
| Trained scorer, job posts it never saw | 95.4% of lines on the right side (hand-tuned formula: 93.2%) |
| Agreement with Claude as a judge, 1,504 resume/job pairs | Spearman 0.84 (two Claude models agree with each other at 0.96 to 0.98) |

Where it's weak: it's good at ordering a resume's jobs, but much worse at telling apart two jobs that both fit somewhat. It still misses a fit that's described in very different words. The test texts are made up, and nothing was checked against real hiring.

I also tried swapping MiniLM for Qwen3 embeddings. It ranked job families a bit better but agreed less with the judge, so I kept MiniLM. The write-up is in [docs/QWEN3_VS_MINILM.md](docs/QWEN3_VS_MINILM.md).

## Run it yourself

```bash
git clone https://github.com/noorhusaan302-png/Resume-Matcher-Engine
cd Resume-Matcher-Engine
python3 -m venv venv && source venv/bin/activate
pip install torch transformers numpy regex

python scripts/export_minilm.py     # downloads the model once (90 MB)
make engine
./engine --serve --live             # then open http://127.0.0.1:8080
```

Python is only for setup and tests. The engine is C++.

Useful flags:

- `--live` keeps the engine loaded with the open internships.
- `--public` is how the online copy runs: matching only, every write is refused.
- `make engine_cuda` and `--gpu` run on an NVIDIA GPU.
- `--qdrant http://127.0.0.1:6333` keeps the vectors in Qdrant instead of in memory.
- `--llm http://127.0.0.1:11434` asks a local Ollama model for a second opinion on the top 3 jobs. It never changes the ranking.

There's also a JSON API, including OpenAI-style embeddings and completions. It's in [docs/DETAILS.md](docs/DETAILS.md#api).

## Code tour

```text
src/engine/     the inference engine: MiniLM, GPT-2, tokenizers, math
src/gpu/        CUDA kernels
src/matching/   splitting, BM25, vector search, the scorer, the rules
src/server/     HTTP server on raw POSIX sockets, plus bulk jobs
web/            the page, in strict TypeScript
tools/          fetches and merges the internship lists
eval/, bench/   accuracy and speed measurements
tests/          C++ and Python tests, and browser checks of the page
```

A match runs top to bottom in `Matcher::match` in `src/matching/matcher.cpp`. That's the best place to start reading.

## Tests

Every push runs the build with warnings as errors, the C++ tests, the server tests against real model weights, and the PyTorch comparison (`.github/workflows/tests.yml`). The server tests also pass under ASan and UBSan, and under TSan with eight clients matching at once. The full list is in [docs/DETAILS.md](docs/DETAILS.md#testing).

If a match looks wrong, [open an issue](https://github.com/noorhusaan302-png/Resume-Matcher-Engine/issues).
