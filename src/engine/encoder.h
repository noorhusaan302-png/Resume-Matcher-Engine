// encoder.h - a BERT-style sentence embedding model (all-MiniLM-L6-v2).
//
// GPT-2 reads text left to right to guess the next word. This model reads the
// whole text at once and turns it into 384 numbers (an "embedding") such that
// texts with similar meaning get similar numbers. That is what the resume
// matcher compares.
#pragma once
#include "wordpiece.h"
#include <cstddef>
#include <string>
#include <vector>

struct EncoderConfig {
    int n_layer;      // 6 transformer blocks
    int n_head;       // 12 attention heads
    int hidden;       // C = 384 numbers per token
    int inter;        // 1536, the MLP's inner size
    int vocab;        // 30522 WordPiece tokens
    int max_pos;      // 512 positions
    int type_vocab;   // 2 "segment" types (only type 0 is used for single sentences)
};

struct EncoderLayer {
    float *qkv_w, *qkv_b;     // [C, 3C], [3C]  query, key, value in one matmul
    float *o_w, *o_b;         // [C, C], [C]    mixes the heads back together
    float *ln1_w, *ln1_b;     // [C], [C]       layernorm after attention
    float *ff1_w, *ff1_b;     // [C, I], [I]    MLP expand
    float *ff2_w, *ff2_b;     // [I, C], [C]    MLP shrink
    float *ln2_w, *ln2_b;     // [C], [C]       layernorm after the MLP
};

class Encoder {
  public:
    EncoderConfig cfg{};
    WordPiece tok;
    int max_tokens = 256;     // MiniLM was trained on up to 256 tokens; longer text is cut

    bool load(const char *weights_path, const char *vocab_path);
    ~Encoder();

    // Text -> unit-length embedding of cfg.hidden numbers.
    // Sets *n_tokens (if given) to how many tokens the text became.
    std::vector<float> embed(const std::string &text, int *n_tokens = nullptr) const;
    std::vector<float> embed_ids(const std::vector<int> &ids) const;

    // Reranker files only (see export_reranker.py): how well does `passage` answer `query`?
    // Higher is better; the number is a raw score (a logit), not a 0..1 value.
    float relevance(const std::string &query, const std::string &passage) const;
    bool has_head() const { return pool_w != nullptr; }

    // Every token's final vector, [T, C]. `types` = segment per token, or null for all 0.
    std::vector<float> forward(const std::vector<int> &ids, const std::vector<int> *types) const;

    // The weights: one block of memory, and pointers into it. Public so the
    // GPU version (gpu_encoder.cu) can upload the block and find each piece.
    float *buf = nullptr;
    size_t total = 0;
    float *word_emb = nullptr, *pos_emb = nullptr, *type_emb = nullptr;
    float *emb_ln_w = nullptr, *emb_ln_b = nullptr;
    std::vector<EncoderLayer> layers;
    float *pool_w = nullptr, *pool_b = nullptr;       // reranker head: [C, C], [C]
    float *cls_w = nullptr, *cls_b = nullptr;         //                [C], [1]
};

// Embeds many texts at once. The GPU version pads them to one length and runs
// them through the model together, which is where a GPU earns its keep.
class BatchEmbedder {
  public:
    virtual ~BatchEmbedder() {}
    // One list of token ids per text in, one unit-length embedding per text out.
    virtual std::vector<std::vector<float>> embed_batch(const std::vector<std::vector<int>> &ids) = 0;
};
BatchEmbedder *make_gpu_embedder(const Encoder &enc);   // gpu_encoder.cu (only in GPU builds)

// Cosine similarity of two unit-length vectors is just their dot product.
float cosine(const std::vector<float> &a, const std::vector<float> &b);
