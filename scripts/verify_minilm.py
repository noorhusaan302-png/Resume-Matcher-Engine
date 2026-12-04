"""
verify_minilm.py - check the C++ MiniLM (tokenizer + embeddings) against Hugging Face / PyTorch.

    python scripts/verify_minilm.py               # real all-MiniLM-L6-v2 (after: python scripts/export_minilm.py)
    python scripts/verify_minilm.py --random      # if you exported with --random

Two checks:
  1. tokenizer:  same WordPiece ids as Hugging Face's BertTokenizer (slow and fast versions)
  2. embeddings: same 384 numbers as PyTorch for the same text (mean pooled, unit length)
"""
import argparse, os, subprocess, sys
import numpy as np
import torch
from transformers import BertTokenizer, BertTokenizerFast
from export_minilm import load_model

ap = argparse.ArgumentParser()
ap.add_argument("--bin", default="./engine")
ap.add_argument("--random", action="store_true")
ap.add_argument("--gpu", action="store_true")
args = ap.parse_args()
failed = 0


def run(*a):
    r = subprocess.run([args.bin, *a], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"{args.bin} {' '.join(a[:1])} failed:\n{r.stdout}{r.stderr}")
    return r.stdout.strip()


def check(name, ok, detail=""):
    global failed
    failed += not ok
    print(("PASS  " if ok else "FAIL  ") + name + ("  " + detail if detail else ""))


slow = BertTokenizer("minilm_vocab.txt", do_lower_case=True)
fast = BertTokenizerFast("minilm_vocab.txt", do_lower_case=True)

texts = [
    "Built a multithreaded HTTP proxy in C++ that sustained 12,500+ cached requests/sec.",
    "Software Engineering Intern (Summer 2027) - Backend, Distributed Systems",
    "Requirements: 3+ years of Python/Go; experience with Kubernetes, gRPC & PostgreSQL.",
    "  extra   spaces\tand\ttabs\nand new lines\r\n  ",
    "“Curly quotes”, ‘single’, em—dash, en–dash, ellipsis… and • bullets",
    "Café, naïve, résumé, über, Straße, ÉCOLE, Ñandú, Ærø",
    "Ελληνικά ΚΕΦΑΛΑΙΑ, Русский ТЕКСТ, עברית, العربية",
    "日本語のテキストと中文字符 mixed with English",
    "한국어 텍스트 테스트",
    "emoji 😀🚀 and symbols ©®™ ½ ² €100 £5 ¥",
    "snake_case camelCase kebab-case SCREAMING_CASE",
    "http://example.com/path?a=1&b=2 user@example.com",
    "unaffordable Qdrant embeddings vectorization",
    "zero​width‍space and  nbsp　ideographic space",
    "supercalifragilisticexpialidocious" * 4,
    "",
    "!!!",
    "a",
]
bad = []
for t in texts:
    got = [int(x) for x in run("--wordpiece", t).split(",")]
    want_slow = slow(t, truncation=True, max_length=512)["input_ids"]
    want_fast = fast(t, truncation=True, max_length=512)["input_ids"]
    if got != want_slow or got != want_fast:
        bad.append((t, got, want_slow, want_fast))
check(f"tokenizer ({len(texts)} strings, slow + fast)", not bad,
      "" if not bad else repr(bad[0][0]) + f"\n  ours {bad[0][1]}\n  slow {bad[0][2]}\n  fast {bad[0][3]}")

model = load_model(args.random)
GPU = ["--gpu"] if args.gpu else []


def torch_embed(text):
    enc = fast(text, truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        h = model(**enc).last_hidden_state[0]
    e = h.mean(0)
    return (e / e.norm()).numpy()


cases = {
    "short": "hello world",
    "resume line": texts[0],
    "job line": texts[2],
    "accents": texts[5],
    "long (cut at 256 tokens)": " ".join(["distributed systems engineer with caching experience"] * 80),
}
for name, t in cases.items():
    run("--embed", t, "--dump-embedding", "emb_tmp.bin", *GPU)
    got = np.fromfile("emb_tmp.bin", dtype=np.float32)
    want = torch_embed(t)
    diff = float(np.abs(got - want).max())
    cos = float(np.dot(got, want))
    check(f"embedding, {name}", got.shape == want.shape and diff < 1e-4 and cos > 0.99999,
          f"max diff {diff:.1e}, cosine {cos:.6f}")

# Many texts of different lengths in one go. On the GPU they share a batch and the
# short ones are padded, so this checks that padding changes nothing.
batch = [t for t in texts if t.strip() and "\n" not in t and "\r" not in t] + list(cases.values()) + \
        [f"line number {i} " + "about caching and sockets " * (i % 9) for i in range(40)]
with open("emb_lines.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(batch) + "\n")
run("--embed-file", "emb_lines.txt", "--dump-embedding", "emb_tmp.bin", *GPU)
got = np.fromfile("emb_tmp.bin", dtype=np.float32).reshape(len(batch), -1)
worst = max(float(np.abs(got[i] - torch_embed(t)).max()) for i, t in enumerate(batch))
check(f"batch of {len(batch)} texts, mixed lengths", worst < 1e-4, f"max diff {worst:.1e}")
os.remove("emb_lines.txt")
os.remove("emb_tmp.bin")

print("\nALL PASSED" if not failed else f"\n{failed} CHECK(S) FAILED")
sys.exit(1 if failed else 0)
