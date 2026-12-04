"""
verify_reranker.py - check the C++ reranker against PyTorch.

    python scripts/verify_reranker.py               # real model (after: python scripts/export_reranker.py)
    python scripts/verify_reranker.py --random      # if you exported with --random

For each (requirement, resume line) pair, the C++ score must equal PyTorch's.
"""
import argparse, subprocess, sys
import torch
from transformers import BertTokenizerFast
from export_reranker import load_model

ap = argparse.ArgumentParser()
ap.add_argument("--bin", default="./engine")
ap.add_argument("--random", action="store_true")
args = ap.parse_args()

tok = BertTokenizerFast("minilm_vocab.txt", do_lower_case=True)
model = load_model(args.random)
pairs = [
    ("Experience with Python, Java, or C++", "Languages: C, Java, Python, SQL, Bash, C++, Rust"),
    ("Familiarity with source control and automated testing", "Verified with 18 integration tests against a mock LLM under ASan and UBSan."),
    ("Experience in optimization mathematics such as linear programming", "Relevant Coursework: Data Structures, Linear Algebra, Discrete Mathematics"),
    ("Plan and schedule social media content", "Built a multithreaded HTTP forward proxy in C that relays requests upstream."),
    ("Café résumé naïve — accents & symbols", "Ünïcödé text with “curly quotes” and bullets •"),
    ("short", "x"),
    ("Debug problems across software, Linux, networks, electronics, test equipment, and aircraft installations",
     " ".join(["Deployed a model on a GPU and benchmarked end-to-end client-server inference."] * 6)),
]
failed = 0
for q, p in pairs:
    r = subprocess.run([args.bin, "--rerank", q, p], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"{args.bin} --rerank failed:\n{r.stdout}{r.stderr}")
    got = float(r.stdout.strip())
    enc = tok(q, p, return_tensors="pt")
    with torch.no_grad():
        want = float(model(**enc).logits[0, 0])
    ok = abs(got - want) < 2e-4 * max(1.0, abs(want))
    failed += not ok
    print(("PASS  " if ok else "FAIL  ") + f"{q[:44]:44s} ours {got:+.5f}  torch {want:+.5f}")
print("\nALL PASSED" if not failed else f"\n{failed} CHECK(S) FAILED")
sys.exit(1 if failed else 0)
