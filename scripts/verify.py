"""
verify.py - check the C++ engine against PyTorch / the official GPT-2 tokenizer.

    python scripts/verify.py                      # CPU engine, real GPT-2 weights
    python scripts/verify.py --bin ./engine_emu --gpu      # the CUDA kernels, emulated on the CPU
    python scripts/verify.py --bin ./engine_cuda --gpu     # the CUDA kernels on a real GPU
    python scripts/verify.py --random             # if you exported with --random

Three checks:
  1. tokenizer: same token ids as OpenAI's reference tokenizer
  2. logits:    same scores as PyTorch for the same input tokens
  3. generate:  same greedy continuation as PyTorch
"""
import argparse, json, subprocess, sys
import numpy as np
import regex as re
import torch
from export import load_model, bytes_to_unicode, tokenizer_files

ap = argparse.ArgumentParser()
ap.add_argument("--bin", default="./engine")
ap.add_argument("--gpu", action="store_true")
ap.add_argument("--random", action="store_true")
ap.add_argument("--tok-dir")
args = ap.parse_args()
extra = ["--gpu"] if args.gpu else []
failed = 0


def run(*a):
    r = subprocess.run([args.bin, *a], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"{args.bin} {' '.join(a)} failed:\n{r.stdout}{r.stderr}")
    return r.stdout.strip()


def check(name, ok, detail=""):
    global failed
    failed += not ok
    print(("PASS  " if ok else "FAIL  ") + name + ("  " + detail if detail else ""))


# ---- reference tokenizer (OpenAI's encoder.py, trimmed) -----------------------
vocab_path, merges_path = tokenizer_files(args.tok_dir)
ENC = json.load(open(vocab_path, encoding="utf-8"))
B2U = bytes_to_unicode()
RANKS = {tuple(l.split()): i for i, l in
         enumerate(open(merges_path, encoding="utf-8").read().split("\n")[1:-1])}
PAT = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")


def ref_bpe(token):
    word = tuple(token)
    while len(word) > 1:
        pairs = set(zip(word, word[1:]))
        best = min(pairs, key=lambda p: RANKS.get(p, float("inf")))
        if best not in RANKS:
            break
        a, b = best
        new, i = [], 0
        while i < len(word):
            if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                new.append(a + b); i += 2
            else:
                new.append(word[i]); i += 1
        word = tuple(new)
    return word


def ref_encode(text):
    ids = []
    for chunk in PAT.findall(text):
        chunk = "".join(B2U[b] for b in chunk.encode("utf-8"))
        ids += [ENC[t] for t in ref_bpe(chunk)]
    return ids


# ---- 1. tokenizer ---------------------------------------------------------------
texts = [
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "I'm sure they'll say it's fine, but I don't think we've seen what he'd do.",
    "  two  spaces   and\ttabs\nnew lines\n\n  indented",
    "trailing space ",
    "Numbers 12345 and 3.14159, prices $9.99 (50% off!!!)",
    "snake_case camelCase SCREAMING http://example.com/a?b=c&d=1",
    "for (int i = 0; i < n; i++) { sum += x[i] * w[i * C + o]; }",
    "café naïve über straße 日本語",
    "antidisestablishmentarianism supercalifragilisticexpialidocious",
    "a", " ", "\n", "'", "''s", " 's", "x'the",
]
bad = [(t, ref_encode(t), got) for t in texts
       for got in [[int(x) for x in run("--encode", t).split(",") if x]] if got != ref_encode(t)]
check(f"tokenizer ({len(texts)} strings)", not bad, repr(bad[0]) if bad else "")

# ---- 2 + 3. model ---------------------------------------------------------------
model = load_model(args.random)


def torch_logits(ids):
    with torch.no_grad():
        return model(torch.tensor([ids])).logits[0, -1].numpy()


rng = np.random.default_rng(0)
prompts = {
    "1 token": [464],
    "sentence": ref_encode("The quick brown fox jumps over the lazy dog."),
    "40 random tokens": rng.integers(0, 50257, 40).tolist(),
    "300 random tokens": rng.integers(0, 50257, 300).tolist(),
}
for name, ids in prompts.items():
    run("--ids", ",".join(map(str, ids)), "--dump-logits", "logits_tmp.bin", *extra)
    got = np.fromfile("logits_tmp.bin", dtype=np.float32)
    want = torch_logits(ids)
    diff = float(np.abs(got - want).max())
    scale = float(np.abs(want).max())
    ok = got.shape == want.shape and diff < 2e-3 * max(1.0, scale) and got.argmax() == want.argmax()
    check(f"logits, {name}", ok, f"max diff {diff:.2e} (logits up to {scale:.1f})")

ids = ref_encode("In a hole in the ground there lived")
ctx = list(ids)
for _ in range(20):
    ctx.append(int(torch_logits(ctx).argmax()))
want = ctx[len(ids):]
got = [int(x) for x in run("--ids", ",".join(map(str, ids)), "--gen-ids", "20", *extra).split(",")]
check("greedy generation, 20 tokens", got == want, "" if got == want else f"{got} vs {want}")
got = [int(x) for x in
       run("--ids", ",".join(map(str, ids)), "--gen-ids", "20", "--no-cache", *extra).split(",")]
check("same without the KV cache", got == want)

print("\nALL PASSED" if not failed else f"\n{failed} CHECK(S) FAILED")
sys.exit(1 if failed else 0)
