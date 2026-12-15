"""
embed_compare_models.py - the embedding models of the comparison, run through sentence-transformers,
with every embedding kept on disk so a line only ever goes through a model once.

The models:

  minilm   sentence-transformers/all-MiniLM-L6-v2   384 numbers, mean pooling (what the engine runs)
  qwen3    Qwen/Qwen3-Embedding-0.6B                1024 numbers, last-token pooling, left padding

Qwen3 is used the way its model card says: last-token pooling (the pooling config that ships with the
model), tokenizer padding on the left, unit-length output, and an instruction in front of the "query"
side only, written as "Instruct: <task>\\nQuery:<text>". A resume line against a job line is not a
question against a document, so three ways are compared:

  qwen3               no instruction on either side
  qwen3-inst-resume   the resume line is the query (as in retrieval, where resume lines search job lines)
  qwen3-inst-req      the job requirement is the query (as in scoring, where a requirement looks for proof)

A name can end in @N ("qwen3@256"): keep the first N numbers and scale back to unit length. Qwen3 was
trained for that (Matryoshka); MiniLM was not, so it is only offered for Qwen3.

Needs: pip install torch transformers sentence-transformers. Models are read from --models-dir, and
downloaded there from huggingface.co the first time.
"""
import hashlib, json, os, resource, sys, time

import numpy as np

HF = {"minilm": "sentence-transformers/all-MiniLM-L6-v2", "qwen3": "Qwen/Qwen3-Embedding-0.6B"}

# One sentence each, as the model card asks. Written before any result was seen and not tuned.
INST_RESUME = "Given a line from a resume, retrieve job requirements that this experience meets"
INST_REQ = "Given a job requirement, retrieve resume lines that show the candidate meets it"


def qwen_prompt(task):
    return "Instruct: %s\nQuery:" % task


# variant -> (model, prompt for resume lines, prompt for job lines)
VARIANTS = {
    "minilm": ("minilm", "", ""),
    "qwen3": ("qwen3", "", ""),
    "qwen3-inst-resume": ("qwen3", qwen_prompt(INST_RESUME), ""),
    "qwen3-inst-req": ("qwen3", "", qwen_prompt(INST_REQ)),
}


def parse_variant(name):
    """"qwen3-inst-req@256" -> ("qwen3-inst-req", 256). No @ -> the model's full size (0)."""
    base, _, dim = name.partition("@")
    if base not in VARIANTS:
        raise SystemExit("unknown model %r (choose from: %s, with @N after a qwen3 name to truncate)" % (name, ", ".join(VARIANTS)))
    if dim and not base.startswith("qwen3"):
        raise SystemExit("@N is only for qwen3: MiniLM was not trained to be truncated")
    return base, int(dim) if dim else 0


def model_dir(models_dir, model):
    return os.path.join(models_dir, HF[model].split("/")[1])


_loaded = {}                    # one model in memory at a time: Qwen3 as float32 is 2.4 GB


def load(models_dir, model, threads):
    """-> a SentenceTransformer on the CPU, float32, using `threads` threads. Loaded once per process."""
    import gc
    import torch
    if model in _loaded:
        return _loaded[model]
    _loaded.clear()
    gc.collect()
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(threads)
    path = model_dir(models_dir, model)
    if not os.path.exists(os.path.join(path, "model.safetensors")):
        from huggingface_hub import snapshot_download
        snapshot_download(HF[model], local_dir=path,
                          allow_patterns=["*.json", "*.txt", "model.safetensors", "1_Pooling/*", "2_Normalize/*", "README.md"])
    if model == "qwen3":
        kw = {"device": "cpu", "model_kwargs": {"torch_dtype": torch.float32}}
        try:
            m = SentenceTransformer(path, processor_kwargs={"padding_side": "left"}, **kw)
        except TypeError:                                         # sentence-transformers before the argument was renamed
            m = SentenceTransformer(path, tokenizer_kwargs={"padding_side": "left"}, **kw)
        if m.tokenizer.padding_side != "left":
            raise SystemExit("the Qwen3 tokenizer is not padding on the left; last-token pooling would read padding")
        m.max_seq_length = 2048                                   # lines are far shorter; a whole resume or post fits too
    else:
        m = SentenceTransformer(path, device="cpu")               # max_seq_length 256, the same cut as the engine
    _loaded[model] = m
    return m


def _key(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


class Store:
    """Embeddings of one (model, prompt) on disk: a .npy matrix and the list of text hashes next to it."""

    def __init__(self, cache_dir, model, prompt):
        tag = model + ("" if not prompt else "_" + hashlib.sha1(prompt.encode()).hexdigest()[:8])
        self.base = os.path.join(cache_dir, "emb_" + tag)
        self.keys, self.vecs = [], None
        if os.path.exists(self.base + ".json") and os.path.exists(self.base + ".npy"):
            self.keys = json.load(open(self.base + ".json"))["keys"]
            self.vecs = np.load(self.base + ".npy")[:len(self.keys)]
        self.index = {k: i for i, k in enumerate(self.keys)}
        self.prompt, self.model = prompt, model

    def missing(self, texts):
        seen, out = set(), []
        for t in texts:
            k = _key(t)
            if k not in self.index and k not in seen:
                seen.add(k)
                out.append(t)
        return out

    def add(self, texts, vecs):
        vecs = np.asarray(vecs, dtype=np.float32)
        self.vecs = vecs if self.vecs is None else np.concatenate([self.vecs, vecs])
        for t in texts:
            self.index[_key(t)] = len(self.keys)
            self.keys.append(_key(t))
        os.makedirs(os.path.dirname(self.base), exist_ok=True)
        np.save(self.base + ".tmp.npy", self.vecs)
        os.replace(self.base + ".tmp.npy", self.base + ".npy")
        with open(self.base + ".json.tmp", "w") as f:
            json.dump({"model": HF[self.model], "prompt": self.prompt, "keys": self.keys}, f)
        os.replace(self.base + ".json.tmp", self.base + ".json")

    def get(self, texts):
        return self.vecs[[self.index[_key(t)] for t in texts]]


INST_DOC = "Given a resume, retrieve job postings that fit the candidate"      # for the whole-document probe only


def embed(cache_dir, models_dir, model, prompt, texts, threads=2, batch=8, log=print):
    """Unit-length embeddings of `texts`, one row each. Only lines not on disk yet go through the model."""
    store = Store(cache_dir, model, prompt)
    todo = store.missing(texts)
    if todo:
        m = load(models_dir, model, threads)
        todo.sort(key=len)                                        # lines of like length share a batch: less padding
        t0, done, step = time.time(), 0, batch * 16
        for at in range(0, len(todo), step):
            part = todo[at:at + step]
            vecs = m.encode(part, prompt=prompt or None, batch_size=batch, normalize_embeddings=True, show_progress_bar=False)
            store.add(part, vecs)
            done += len(part)
            log("  %s%s: %d of %d new lines, %.0f s (%.2f lines/s)"
                % (model, " + instruction" if prompt else "", done, len(todo), time.time() - t0, done / (time.time() - t0)))
    return store.get(texts)


def truncate(vecs, dim):
    """The first `dim` numbers of each row, scaled back to unit length."""
    if not dim or dim >= vecs.shape[1]:
        return vecs
    v = vecs[:, :dim].astype(np.float64)
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)


# ---------------------------------------------------------------- cost

# The eight lines the engine's own --bench-embed uses, so the three numbers are about the same texts.
SAMPLES = [
    "Built a multithreaded HTTP forward proxy in C that relays requests upstream and streams responses back.",
    "Experience writing software in one or more of C++, Java, Python, or JavaScript",
    "Languages: C, Java, Python, SQL, Bash, C++, Rust, CUDA, HTML/CSS",
    "Solid understanding of data structures and algorithms",
    "Added a TTL response cache, per-client token-bucket rate limiting, domain blacklisting, and a JSON stats endpoint, protecting shared state with POSIX mutexes.",
    "Debug and fix performance and reliability problems in large-scale distributed systems",
    "Currently pursuing a Bachelor's or Master's degree in Computer Science or a related technical field",
    "Published it on the GitHub Marketplace as a GitHub Action that scans each pull request and marks findings on the exact line.",
]


def describe(models_dir, model):
    """Sizes read from the files themselves: parameters, bytes on disk, and the config."""
    import struct
    path = model_dir(models_dir, model)
    with open(os.path.join(path, "model.safetensors"), "rb") as f:
        head = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    tensors = {k: v for k, v in head.items() if k != "__metadata__"}
    count = lambda shape: int(np.prod(shape)) if shape else 1
    params = sum(count(v["shape"]) for v in tensors.values())
    emb = sum(count(v["shape"]) for k, v in tensors.items() if "embed_tokens" in k or "word_embeddings" in k)
    cfg = json.load(open(os.path.join(path, "config.json")))
    return {"hf": HF[model], "parameters": params, "parameters_token_embedding": emb, "tensors": len(tensors),
            "stored_dtypes": sorted({v["dtype"] for v in tensors.values()}),
            "weights_file_bytes": os.path.getsize(os.path.join(path, "model.safetensors")),
            "float32_bytes": params * 4, "config": cfg,
            "tensor_shapes_first_layer": {k: v["shape"] for k, v in tensors.items()
                                          if k.startswith("layers.0.") or k.startswith("encoder.layer.0.") or "layer" not in k}}


def speed(models_dir, model, n, threads, batch):
    """Run in a process of its own (see embed_compare.py --stage cost): texts/s and the peak memory of this process."""
    m = load(models_dir, model, threads)
    texts = ["%s %d" % (SAMPLES[i % 8], i) for i in range(n)]
    m.encode(texts[:batch], batch_size=batch, normalize_embeddings=True, show_progress_bar=False)      # first call pays one-time costs
    tokens = sum(len(x) for x in m.tokenizer(texts)["input_ids"])
    t0 = time.time()
    v = m.encode(texts, batch_size=batch, normalize_embeddings=True, show_progress_bar=False)
    secs = time.time() - t0
    return {"model": model, "texts": n, "threads": threads, "batch": batch, "tokens_per_text": tokens / n, "seconds": secs,
            "texts_per_second": n / secs, "dim": int(v.shape[1]),
            "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0}


if __name__ == "__main__":
    if len(sys.argv) == 7 and sys.argv[1] == "--speed":           # used by embed_compare.py, one model per process
        print(json.dumps(speed(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]))))
    else:
        sys.exit("this file is a helper of bench/embed_compare.py; run that")
