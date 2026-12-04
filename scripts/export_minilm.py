"""
export_minilm.py - turn all-MiniLM-L6-v2 (a sentence embedding model) into a flat
binary file the C++ encoder can read, plus its vocabulary.

    python scripts/export_minilm.py              # real model (downloads ~90 MB from Hugging Face once)
    python scripts/export_minilm.py --random     # random weights, no download (only for testing the math)

Writes:
    minilm.bin          header (8 ints) + every weight as raw float32, in a fixed order
    minilm_vocab.txt    the 30522 WordPiece tokens, one per line (line number = id)
"""
import argparse, shutil, struct
import numpy as np
import torch
from transformers import BertConfig, BertModel

REPO = "sentence-transformers/all-MiniLM-L6-v2"


def load_model(random=False):
    if random:
        torch.manual_seed(0)
        cfg = BertConfig(vocab_size=30522, hidden_size=384, num_hidden_layers=6, num_attention_heads=12,
                         intermediate_size=1536, max_position_embeddings=512, type_vocab_size=2,
                         hidden_act="gelu", layer_norm_eps=1e-12)
        m = BertModel(cfg, add_pooling_layer=False)
        with torch.no_grad():                    # noise on everything, so biases and norms are not 0s and 1s
            for p in m.parameters():
                p.add_(0.02 * torch.randn_like(p))
    else:
        m = BertModel.from_pretrained(REPO, add_pooling_layer=False)
    return m.eval()


def vocab_file(vocab=None):
    if vocab:
        return vocab
    from huggingface_hub import hf_hub_download
    return hf_hub_download(REPO, "vocab.txt")


def export(m, out="minilm.bin"):
    sd, c = m.state_dict(), m.config
    assert c.hidden_act == "gelu" and abs(c.layer_norm_eps - 1e-12) < 1e-15, "encoder.cpp assumes exact GELU, eps 1e-12"
    t = lambda name: sd[name].detach().float().numpy()
    lin = lambda name: t(name).T             # torch stores Linear as [out, in]; the C++ code wants [in, out]

    parts = [t("embeddings.word_embeddings.weight"), t("embeddings.position_embeddings.weight"),
             t("embeddings.token_type_embeddings.weight"),
             t("embeddings.LayerNorm.weight"), t("embeddings.LayerNorm.bias")]
    for i in range(c.num_hidden_layers):
        p = f"encoder.layer.{i}."
        a = p + "attention.self."
        parts += [np.concatenate([lin(a + "query.weight"), lin(a + "key.weight"), lin(a + "value.weight")], axis=1),
                  np.concatenate([t(a + "query.bias"), t(a + "key.bias"), t(a + "value.bias")]),
                  lin(p + "attention.output.dense.weight"), t(p + "attention.output.dense.bias"),
                  t(p + "attention.output.LayerNorm.weight"), t(p + "attention.output.LayerNorm.bias"),
                  lin(p + "intermediate.dense.weight"), t(p + "intermediate.dense.bias"),
                  lin(p + "output.dense.weight"), t(p + "output.dense.bias"),
                  t(p + "output.LayerNorm.weight"), t(p + "output.LayerNorm.bias")]
    total = 0
    with open(out, "wb") as f:
        f.write(struct.pack("8i", 23456, c.num_hidden_layers, c.num_attention_heads, c.hidden_size,
                            c.intermediate_size, c.vocab_size, c.max_position_embeddings, c.type_vocab_size))
        for a in parts:
            a = np.ascontiguousarray(a, dtype=np.float32)
            f.write(a.tobytes())
            total += a.size
    print(f"wrote {out}: {total} floats ({total * 4 / 1e6:.1f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--random", action="store_true", help="random weights (testing only)")
    ap.add_argument("--vocab", help="use this vocab.txt instead of downloading it")
    args = ap.parse_args()
    export(load_model(args.random))
    shutil.copyfile(vocab_file(args.vocab), "minilm_vocab.txt")
    print("wrote minilm_vocab.txt")
