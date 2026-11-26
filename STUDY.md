# Study guide

Read the code in this order: `model.cpp` (bottom half, `CpuEngine::step`), then
`gpu.cu`, then `tokenizer.cpp`, then `generate.h` and `main.cpp`, then `server.cpp`. For the matcher: `encoder.cpp`, then `matcher.cpp`, then `vector_store.cpp`. Everything in the GPU file is a
copy of a step you already saw on the CPU.

## The numbers to know

| Symbol | Value | Meaning |
|---|---|---|
| C | 768 | numbers per token (embedding size) |
| V | 50257 | tokens in the vocabulary |
| T | 1024 | max tokens in the context |
| L | 12 | transformer blocks |
| H | 12 | attention heads per block |
| hd | 64 | numbers per head (C / H) |

Total weights: V·C + T·C + L·(12C² + 13C) + 2C = 124,439,808 floats, about 498 MB.

Where 12C² + 13C comes from, per block:
- attention qkv: C × 3C weights + 3C biases
- attention proj: C × C + C
- MLP expand: C × 4C + 4C
- MLP shrink: 4C × C + C
- two layernorms: 4C
- weights: 3C² + C² + 4C² + 4C² = 12C². Biases and layernorms: 3C + C + 4C + C + 4C = 13C.

## One token, start to finish

`step(token)` in `model.cpp`:

1. `x = wte[token] + wpe[position]`. Now x is 768 numbers.
2. For each of the 12 blocks:
   1. `h = layernorm(x)`
   2. `qkv = linear(h)`: 2304 numbers. First 768 are the query, next 768 the key, last 768 the value.
   3. Save the key and value in the KV cache at this position.
   4. For each head (its own 64 numbers): score = query · key of every token so far, divided by √64. Softmax the scores. Output = weighted sum of the cached values.
   5. `x += linear(attention output)`
   6. `h = layernorm(x)`, `fc = gelu(linear(h))` (3072 numbers), `x += linear(fc)`
3. `h = layernorm(x)`, then `logits[v] = h · wte[v]` for all 50257 tokens.

## Questions an interviewer could ask

**What is a logit?**
A raw score for one possible next token. Higher means more likely. Softmax turns the 50257 logits into probabilities.

**Why store the matrix as one flat array?**
That is how the file is laid out and how the GPU wants it: one block of memory. Element [row][col] is at `row * cols + col`.

**Why is the weight [in, out] and not [out, in]?**
Hugging Face's GPT-2 uses a layer called Conv1D that stores it that way. So output o is the input dotted with *column* o.

**Why are the loops in `linear()` swapped compared to the textbook matmul?**
With the input loop outside, the inner loop walks along a row of the weight, which is contiguous in memory. The textbook order jumps C_out floats every step, which misses the CPU cache. Same result, several times faster, and the compiler can vectorize it.

**What does layernorm do and why?**
Subtracts the mean, divides by the standard deviation, then applies a learned scale and shift. It keeps the values in a stable range through 12 blocks.

**What is the residual connection?**
`x += result` instead of `x = result`. Each block adds a correction to x. Information from early layers is never lost.

**Explain attention in one breath.**
Each token makes a query ("what am I looking for"), a key ("what I contain") and a value ("what I give"). The new token's query is dotted with every earlier key. Softmax turns those scores into weights. The output is the weighted mix of the values.

**Why divide by √hd?**
Dot products of 64 numbers grow with the size. Dividing keeps the scores small enough that softmax does not put everything on one token.

**Why 12 heads?**
Each head runs attention on its own 64-number slice, so different heads can look for different things. Together they still produce 768 numbers.

**Where is the causal mask?**
There isn't one, because the engine feeds one token at a time. When token p is processed, the cache only holds tokens 0 to p, so it cannot look at the future.

**What is the KV cache and what does it save?**
A token's key and value in each layer depend only on that token and the ones before it. They never change. So they are computed once and stored (`[L, T, C]` for keys, same for values, about 75 MB). Without the cache, generating token n means re-running all n earlier tokens. With it, one step. Total work for n tokens goes from about n² steps to n.

**What does the cache cost?**
Memory: 2 × 12 × 1024 × 768 floats ≈ 75 MB. And attention still gets slower as the context grows, because each step looks at every cached token.

**Why is the output layer the same matrix as the token embeddings?**
GPT-2 was trained with tied weights. It saves 38M parameters, and "which token's vector is my output closest to" is a natural way to score tokens.

**What is GELU?**
The activation in the MLP. Like ReLU but smooth: big positives pass through, negatives are squashed toward 0. The code uses the tanh approximation GPT-2 was trained with.

**Greedy vs temperature vs top-k?**
Greedy always takes the highest logit, so it repeats itself. Temperature divides the logits before softmax: below 1 is safer, above 1 is more random. Top-k keeps only the k best tokens before sampling, which cuts out nonsense.

**How does the tokenizer work?**
Two stages. First cut the text into chunks (a word with its leading space, a number, punctuation, whitespace). Then inside each chunk start with one token per byte and keep merging the neighbouring pair with the best priority, using the 50,000 learned merge rules, until none applies.

**What is a CUDA kernel?**
A function the GPU runs on many threads at once. Each thread gets an index from `blockIdx.x * blockDim.x + threadIdx.x` and uses it to decide which piece of work is its own.

**Why "one thread per output number"?**
Each thread writes exactly one slot, so two threads never write the same memory. No locks, no races.

**Why `if (i >= n) return;` at the top of every kernel?**
Threads come in blocks of 256. If n is 768 that is exactly 3 blocks, but for 50257 the last block has extra threads. They must do nothing.

**Why does softmax read `scores` and write `att` instead of working in place?**
Every thread in a head reads the whole row to find the max and the sum. If threads were also overwriting that row, some would read changed values.

**What is slow about these kernels, and how would you speed them up?**
- `k_linear` reads the weight column-wise, so memory access is strided. Storing the transpose would fix that.
- `k_layernorm` and `k_softmax` redo the mean or sum in every thread. A parallel reduction does it once.
- About 170 small kernel launches per token. Launch overhead matters when each kernel is tiny; fusing kernels or processing the whole prompt as a batch would help.
- Logits are copied to the CPU every token. Doing argmax on the GPU would avoid that.

**How do you know it is correct?**
`verify.py` feeds the same token ids to this engine and to PyTorch and compares all 50257 logits, and checks that greedy generation gives the same tokens. It also compares the tokenizer against OpenAI's reference implementation.

**How does the weight get onto the GPU?**
One `cudaMalloc` for all 124M floats and one `cudaMemcpy`. Each weight's GPU address is the same offset as its CPU address (`dev()` in `gpu.cu`).

## The server

**How does the server work?**
Plain POSIX sockets: `socket`, `bind`, `listen`, then `accept` in a loop. Each connection gets its own thread, which reads one HTTP request, answers it and closes.

**Two people send a prompt at the same moment. What happens?**
There is one engine with one KV cache, so a mutex (`engine_lock`) lets one request generate at a time. The second waits in line. Running both at once would mix their tokens into the same cache.

**How does streaming work?**
Server-sent events. The response has no length; after each token the server writes `data: {json}` followed by a blank line, and the browser reads them as they arrive. It ends with `data: [DONE]`, the same as OpenAI's API.

**Why is there UTF-8 handling in the server?**
A token is raw bytes and can end halfway through a character (an emoji is 4 bytes and may be split across tokens). JSON must be valid UTF-8, so `take_valid_utf8` holds back an unfinished character until the rest arrives.

**How do you protect a server that anyone can reach?**
Limits on everything a client controls: 16 KB of headers, 64 KB of body, 512 new tokens, 32 open connections, a 10 second silence timeout and a 20 second deadline for the whole request. Bad input gets a 400 with a reason. If the client disconnects, generation stops so the engine is not working for nobody.

**Why is SIGPIPE ignored?**
Writing to a socket the client already closed sends SIGPIPE, which kills the process by default. Ignoring it turns that into a failed `send`, which the code handles.

**What is missing before real production use?**
HTTPS, login or API keys, per-user rate limiting, and batching so several requests can share the GPU. In a deployment a reverse proxy such as nginx would handle HTTPS and rate limits in front of it.

## The embedding model (MiniLM)

**What is an embedding?**
A list of numbers (384 here) that stands for a text's meaning. Two texts that mean similar things get lists that point the same way. "How similar" is the cosine similarity; the vectors are scaled to length 1, so that is just a dot product.

**How is MiniLM different from GPT-2?**
Same building blocks (attention, MLP, layernorm, residuals), three differences. Attention is bidirectional: every token looks at every other token, so there is no causal mask and no KV cache. Layernorm comes after each part instead of before. And there is no next-token output: the token vectors are averaged (mean pooling) and normalized into one sentence vector. See `Encoder::embed_ids` in `encoder.cpp`.

**Why no KV cache here?**
A KV cache works because old tokens never change when a new one is added. In an encoder every token sees the whole text, so there is nothing to reuse. The saving comes from a different cache: the same text always gives the same embedding, so `embed_cache.h` stores finished embeddings by text.

**How does the embedding cache work?**
A hash map from the text's hash to its vector, plus a linked list ordered by last use. A hit moves the entry to the front; when the cache is full the entry at the back is dropped (LRU). New entries are appended to a file so a restart loads them back.

**What is WordPiece?**
MiniLM's tokenizer. Lowercase the text, strip accents, split on spaces and punctuation, then cut each word into the longest pieces found in the vocabulary, left to right ("embeddings" becomes "em", "##bed", "##ding", "##s"). `[CLS]` goes first and `[SEP]` last.

## The matcher

**Walk me through a match.**
Cut the resume and each job post into lines. Embed every line (cached). Retrieve: each resume line asks the vector store for its nearest job lines, and each hit is a vote for that job. The top-voted jobs are the candidates. Rerank: for every requirement of every candidate, find the resume line with the highest cosine similarity, check which named skills in the requirement appear in the resume, and blend the two. The job's fit is the weighted average over its requirements.

**Why two stages?**
Scoring a job exactly means comparing every requirement with every resume line. That is fine for 30 jobs and wasteful for 30,000. The vector search is a cheap way to throw out jobs that are clearly unrelated, so the exact scoring only runs on the few that might fit. With fewer than about 30 jobs the first stage is skipped.

**Why not use cosine similarity alone?**
Embeddings blur exact names. "Experience with PostgreSQL" and "used MySQL" are close in meaning, which is right for search and wrong for telling someone what is missing. So named skills are also checked literally against a list, and the result shows both.

**What does Qdrant do that the built-in search does not?**
The built-in store compares the query with every vector, which is exact and fast up to tens of thousands of vectors. Qdrant builds an index (HNSW, a graph you walk toward the nearest vectors) so a search touches a small fraction of the vectors, and it keeps the data on disk. Both sit behind the same four-method interface in `vector_store.h`.

**How does the code talk to Qdrant?**
Plain HTTP on a socket: create the collection (size 384, cosine distance), upsert points (id, vector, the job id as payload), delete by a payload filter, and query for the nearest points. No client library.

**How do you know the embeddings are right?**
`verify_minilm.py` runs the same texts through this encoder and through PyTorch and compares all 384 numbers, and compares the tokenizer's ids with Hugging Face's.

**What would you improve?**
Tune the weights and the match bar against jobs where the right answer is known. Use a cross-encoder for the rerank stage. Read PDFs directly. Run the encoder on the GPU in batches.

## MiniLM on the GPU

**How is the GPU version of MiniLM different from the GPU version of GPT-2?**
GPT-2 generates, so its GPU engine handles one token per step and keeps a KV cache. MiniLM has no steps, so its GPU code (`gpu_encoder.cu`) is built around a batch: B texts padded to T tokens each, giving B·T rows that every kernel processes at once. Same rule in both files: one thread per output number.

**What is padding and why is it needed?**
A batch has to be a rectangle, but texts have different lengths. Short texts are filled up to the longest one with a dummy token. Two things keep the dummies from changing the answer: the attention-score kernel gives padded positions a huge negative score, so softmax gives them weight 0, and the pooling kernel averages only each text's real tokens. `verify_minilm.py` checks a mixed-length batch against PyTorch run one text at a time.

**Why sort texts by length before batching?**
Padding is wasted work. Sorting puts texts of similar length in the same batch, so little padding is needed.

**Why does the GPU help more here than for GPT-2?**
GPT-2 with a KV cache does a small amount of work per token, one token at a time, so much of the time goes to launching kernels. A batch of embeddings is one big rectangle of independent work, which is exactly what a GPU is for.

**What limits the batch size?**
Memory. The attention scores are B·H·T·T numbers, which grows with the square of the text length. The code caps a batch at 8 million scores and 8192 rows and starts a new batch when the next text would not fit.

**Why is layernorm two kernels here but one in gpu.cu?**
In `gpu.cu` every thread recomputes the mean and variance itself, which is fine for one row of 768. With thousands of rows that is too wasteful, so one kernel computes each row's mean and spread once, and a second applies them.
