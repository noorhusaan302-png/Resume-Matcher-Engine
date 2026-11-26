# GPT-2-Engine

A GPT-2 (124M) inference engine written from scratch in C++ and CUDA. No PyTorch,
no BLAS, no ML libraries at run time. It loads the original weights, tokenizes
text, runs the transformer, and generates text.

- Hand-written tokenizer (byte-pair encoding)
- CPU engine in plain C++17
- GPU engine with 10 custom CUDA kernels
- KV cache, so each new token costs one step instead of redoing the whole context
- Tokens/sec benchmark, with and without the KV cache
- A web server with an OpenAI-style completions API and a demo page
- A test script that checks every result against PyTorch

## Run it (CPU, works on a Mac)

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

## Run it as a server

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
| `GET /` | Demo page |
| `POST /v1/completions` | `prompt`, `max_tokens` (1 to 512), `temperature` (0 to 2), `top_k`, `seed`, `stream` |
| `GET /v1/models` | Lists the model |
| `GET /stats` | Requests served and tokens generated |
| `GET /health` | `ok` |

It listens on 127.0.0.1 only. `--host 0.0.0.0` opens it to other machines and
`--port N` changes the port. `python test_server.py` checks a running server.

## Run it on a GPU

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
| `export.py` | Converts the Hugging Face model and tokenizer into two flat binary files |
| `model.h`, `model.cpp` | Weight loader and the CPU engine |
| `tokenizer.h`, `tokenizer.cpp` | Text to token ids and back |
| `gpu.cu` | The CUDA kernels and the GPU engine |
| `cuda_shim.h` | Fake CUDA for running `gpu.cu` without a GPU |
| `main.cpp` | Command line and benchmark |
| `generate.h` | Sampling and the generation loop |
| `server.h`, `server.cpp` | HTTP server on raw sockets: API, streaming, limits |
| `demo.html` | The demo page the server shows |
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

- The tokenizer treats every non-ASCII byte as a letter. Plain text and accented
  letters match OpenAI's tokenizer exactly; emoji and curly quotes may be split
  differently.
- The server has one engine, so requests generate one at a time and the rest wait.
  It has size limits and timeouts but no login or rate limiting.
- One token per step (batch size 1). The kernels are simple "one thread per
  output" kernels, not tuned ones.
