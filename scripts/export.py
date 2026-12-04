"""
export.py - turn GPT-2 small into two simple binary files the C++ engine can read.

    python scripts/export.py            # real GPT-2 (downloads ~500 MB from Hugging Face once)
    python scripts/export.py --random   # random weights, no model download (only for testing the math)

Writes:
    gpt2_124M.bin   header (6 ints) + every weight as raw float32, in a fixed order
    tokenizer.bin   the 50257 tokens as raw bytes + the 50000 BPE merge rules
"""
import argparse, json, os, struct
import numpy as np
import torch
from transformers import GPT2Config, GPT2LMHeadModel


def load_model(random=False):
    if random:
        # Same architecture, random numbers. Noise is added to EVERY parameter so
        # biases and layernorm weights are not just 0s and 1s (a better test).
        torch.manual_seed(0)
        m = GPT2LMHeadModel(GPT2Config())
        with torch.no_grad():
            for p in m.parameters():
                p.add_(0.02 * torch.randn_like(p))
    else:
        m = GPT2LMHeadModel.from_pretrained("openai-community/gpt2")   # GPT-2 small, 124M
    return m.eval()


def weight_names(n_layer):
    names = ["transformer.wte.weight", "transformer.wpe.weight"]
    for i in range(n_layer):
        p = f"transformer.h.{i}."
        names += [p + "ln_1.weight", p + "ln_1.bias",
                  p + "attn.c_attn.weight", p + "attn.c_attn.bias",
                  p + "attn.c_proj.weight", p + "attn.c_proj.bias",
                  p + "ln_2.weight", p + "ln_2.bias",
                  p + "mlp.c_fc.weight", p + "mlp.c_fc.bias",
                  p + "mlp.c_proj.weight", p + "mlp.c_proj.bias"]
    names += ["transformer.ln_f.weight", "transformer.ln_f.bias"]
    return names


def export_weights(m, out="gpt2_124M.bin"):
    sd, cfg = m.state_dict(), m.config
    total = 0
    with open(out, "wb") as f:
        # header: magic number + config
        f.write(struct.pack("6i", 12345, cfg.n_layer, cfg.n_head,
                            cfg.n_embd, cfg.vocab_size, cfg.n_positions))
        for n in weight_names(cfg.n_layer):
            t = sd[n].detach().numpy().astype(np.float32)
            f.write(t.tobytes())
            total += t.size
    print(f"wrote {out}: {total} floats")
    print("first 5 of wte:", sd["transformer.wte.weight"][0, :5].tolist())


# ---- tokenizer -------------------------------------------------------------

def bytes_to_unicode():
    """OpenAI's trick: GPT-2's vocab file stores each of the 256 byte values as a
    printable unicode character. This gives the byte -> character table."""
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(2 ** 8):
        if b not in bs:
            bs.append(b)
            cs.append(2 ** 8 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def tokenizer_files(tok_dir=None):
    """Paths of GPT-2's vocab (json) and merge rules (text)."""
    if tok_dir:
        for v, m in (("vocab.json", "merges.txt"), ("encoder.json", "vocab.bpe")):
            if os.path.exists(os.path.join(tok_dir, v)):
                return os.path.join(tok_dir, v), os.path.join(tok_dir, m)
        raise FileNotFoundError("no vocab.json / encoder.json in " + tok_dir)
    from huggingface_hub import hf_hub_download
    return hf_hub_download("openai-community/gpt2", "vocab.json"), hf_hub_download("openai-community/gpt2", "merges.txt")


def export_tokenizer(vocab_path, merges_path, out="tokenizer.bin"):
    enc = json.load(open(vocab_path, encoding="utf-8"))          # token string -> id
    char_to_byte = {c: b for b, c in bytes_to_unicode().items()}

    id_to_bytes = [None] * len(enc)
    for s, i in enc.items():
        id_to_bytes[i] = bytes(char_to_byte[c] for c in s)       # undo the unicode trick

    lines = open(merges_path, encoding="utf-8").read().split("\n")[1:-1]
    merges = []
    for line in lines:                       # line number = priority (earlier = merge first)
        a, b = line.split()
        merges.append((enc[a], enc[b], enc[a + b]))

    with open(out, "wb") as f:
        f.write(struct.pack("2i", 54321, len(id_to_bytes)))
        for b in id_to_bytes:
            f.write(struct.pack("i", len(b)))
            f.write(b)
        f.write(struct.pack("i", len(merges)))
        for a, b, c in merges:
            f.write(struct.pack("3i", a, b, c))
    print(f"wrote {out}: {len(id_to_bytes)} tokens, {len(merges)} merges")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--random", action="store_true", help="random weights (testing only)")
    ap.add_argument("--tok-dir", help="folder that already has vocab.json + merges.txt")
    args = ap.parse_args()

    export_weights(load_model(args.random))
    export_tokenizer(*tokenizer_files(args.tok_dir))
