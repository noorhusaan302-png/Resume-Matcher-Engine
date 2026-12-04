// scorer.h - a small model that is TRAINED here, not downloaded.
//
// For each job requirement the matcher measures a few things (the "features"):
// how close the best resume line is in meaning, how close the top three are on
// average, what share of the named skills the resume has, and so on. Something
// has to turn those numbers into one answer: is this requirement met?
//
// That something is logistic regression: score = sigmoid(w . features + bias).
// The weights w are learned from examples that a person labelled met / not met,
// by gradient descent, in train_scorer() below. No library.
#pragma once
#include <string>
#include <vector>

struct Features {
    float cos = 0;          // cosine similarity of the closest resume line (MiniLM)
    float cos3 = 0;         // average of the three closest lines
    float skill = 0;        // share of the requirement's named skills that the resume has
    float has_skills = 0;   // 1 if the requirement names any skill at all
    float ce = 0;           // the reranker's score for the best pair (0 if no reranker)
};

struct Scorer {
    bool loaded = false, uses_ce = false;
    std::vector<std::string> names;
    std::vector<double> mean, sd, w;
    double bias = 0;

    bool load(const char *path);                 // false (and stays unloaded) if the file is missing or malformed
    float predict(const Features &f) const;      // 0..1: how likely the requirement is met
};

// Train from a tab-separated file and write the weights to `out`.
// Columns: group, label (0/1), hand (the hand-tuned score, for comparison), then one column per feature.
// `group` is which job post the line came from; cross-validation holds out one whole post at a time.
int train_scorer(const char *tsv_path, const char *out_path);
