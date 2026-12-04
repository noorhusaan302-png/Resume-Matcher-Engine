// wordpiece.h - BERT's tokenizer (uncased WordPiece), used by the MiniLM embedding model.
//
// Different from GPT-2's tokenizer (tokenizer.h): GPT-2 merges bytes into
// tokens, BERT cuts words into the longest pieces it knows, marking pieces
// that continue a word with "##".  "embeddings" -> em ##bed ##ding ##s
#pragma once
#include <string>
#include <unordered_map>
#include <vector>

struct WordPiece {
    std::vector<std::string> vocab;                 // id -> token text
    std::unordered_map<std::string, int> ids;       // token text -> id
    int cls = 101, sep = 102, unk = 100;

    bool load(const char *vocab_path);              // one token per line, line number = id

    // Text -> ids, wrapped as [CLS] ... [SEP] and cut to max_len tokens in total.
    std::vector<int> encode(const std::string &text, int max_len) const;

    // The pieces before they become ids (handy for tests and debugging).
    std::vector<std::string> pieces(const std::string &text) const;
};
