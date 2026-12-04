"""
export_reranker.py - turn a cross-encoder reranker into a flat binary file for the C++ engine.

    python scripts/export_reranker.py              # real model (downloads ~90 MB from Hugging Face once)
    python scripts/export_reranker.py --random     # random weights, no download (only for testing the math)

The model (cross-encoder/ms-marco-MiniLM-L-6-v2) has the same body as MiniLM, plus a
small head that turns the [CLS] token into one relevance score. It shares MiniLM's
vocabulary, so minilm_vocab.txt is reused.

Writes reranker.bin: the same layout as minilm.bin, then the head (pooler + classifier).
"""
import argparse, struct
import numpy as np
import torch
from transformers import BertConfig, BertForSequenceClassification

REPO = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def load_model(random=False):
    if random:
        torch.manual_seed(1)
        cfg = BertConfig(vocab_size=30522, hidden_size=384, num_hidden_layers=6, num_attention_heads=12,
                         intermediate_size=1536, max_position_embeddings=512, type_vocab_size=2,
                         hidden_act="gelu", layer_norm_eps=1e-12, num_labels=1)
        m = BertForSequenceClassification(cfg)
        with torch.no_grad():
            for p in m.parameters():
                p.add_(0.02 * torch.randn_like(p))
    else:
        m = BertForSequenceClassification.from_pretrained(REPO)
    return m.eval()


def export(m, out="reranker.bin"):
    sd, c = m.state_dict(), m.config
    assert c.hidden_act == "gelu" and abs(c.layer_norm_eps - 1e-12) < 1e-15 and c.num_labels == 1
    t = lambda name: sd[name].detach().float().numpy()
    lin = lambda name: t(name).T             # torch stores Linear as [out, in]; the C++ code wants [in, out]

    parts = [t("bert.embeddings.word_embeddings.weight"), t("bert.embeddings.position_embeddings.weight"),
             t("bert.embeddings.token_type_embeddings.weight"),
             t("bert.embeddings.LayerNorm.weight"), t("bert.embeddings.LayerNorm.bias")]
    for i in range(c.num_hidden_layers):
        p = f"bert.encoder.layer.{i}."
        a = p + "attention.self."
        parts += [np.concatenate([lin(a + "query.weight"), lin(a + "key.weight"), lin(a + "value.weight")], axis=1),
                  np.concatenate([t(a + "query.bias"), t(a + "key.bias"), t(a + "value.bias")]),
                  lin(p + "attention.output.dense.weight"), t(p + "attention.output.dense.bias"),
                  t(p + "attention.output.LayerNorm.weight"), t(p + "attention.output.LayerNorm.bias"),
                  lin(p + "intermediate.dense.weight"), t(p + "intermediate.dense.bias"),
                  lin(p + "output.dense.weight"), t(p + "output.dense.bias"),
                  t(p + "output.LayerNorm.weight"), t(p + "output.LayerNorm.bias")]
    # the head: pooler (dense + tanh on [CLS]), then one linear layer to a single score
    parts += [lin("bert.pooler.dense.weight"), t("bert.pooler.dense.bias"),
              t("classifier.weight").reshape(-1), t("classifier.bias")]
    total = 0
    with open(out, "wb") as f:
        f.write(struct.pack("8i", 23457, c.num_hidden_layers, c.num_attention_heads, c.hidden_size,
                            c.intermediate_size, c.vocab_size, c.max_position_embeddings, c.type_vocab_size))
        for a in parts:
            a = np.ascontiguousarray(a, dtype=np.float32)
            f.write(a.tobytes())
            total += a.size
    print(f"wrote {out}: {total} floats ({total * 4 / 1e6:.1f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--random", action="store_true", help="random weights (testing only)")
    args = ap.parse_args()
    export(load_model(args.random))
