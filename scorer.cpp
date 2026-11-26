// scorer.cpp - logistic regression: predicting with it, and training it by gradient descent.
#include "scorer.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>

static double sigmoid(double z) { return 1.0 / (1.0 + exp(-z)); }

static bool feature_value(const Features &f, const std::string &name, double &v) {
    if (name == "cos") v = f.cos;
    else if (name == "cos3") v = f.cos3;
    else if (name == "skill") v = f.skill;
    else if (name == "has_skills") v = f.has_skills;
    else if (name == "ce") v = f.ce;
    else return false;
    return true;
}

float Scorer::predict(const Features &f) const {
    double z = bias;
    for (size_t i = 0; i < names.size(); i++) {
        double v = 0;
        feature_value(f, names[i], v);
        z += w[i] * (v - mean[i]) / sd[i];       // same scaling the training used
    }
    return (float)sigmoid(z);
}

bool Scorer::load(const char *path) {
    std::ifstream f(path);
    if (!f) return false;
    Scorer s;
    std::string line, key;
    while (std::getline(f, line)) {
        std::istringstream in(line);
        if (!(in >> key)) continue;
        if (key == "features") { for (std::string n; in >> n;) s.names.push_back(n); }
        else if (key == "mean") { for (double v; in >> v;) s.mean.push_back(v); }
        else if (key == "sd") { for (double v; in >> v;) s.sd.push_back(v); }
        else if (key == "weights") { for (double v; in >> v;) s.w.push_back(v); }
        else if (key == "bias") in >> s.bias;
    }
    size_t n = s.names.size();
    if (n == 0 || n > 16 || s.mean.size() != n || s.sd.size() != n || s.w.size() != n) return false;
    Features probe;
    for (size_t i = 0; i < n; i++) {
        double v;
        if (!feature_value(probe, s.names[i], v) || !(s.sd[i] > 0) || !std::isfinite(s.w[i]) || !std::isfinite(s.mean[i])) return false;
        if (s.names[i] == "ce") s.uses_ce = true;
    }
    if (!std::isfinite(s.bias)) return false;
    s.loaded = true;
    *this = s;
    return true;
}

// ---------------------------------------------------------------- training

namespace {

struct Row {
    std::string group;
    int label;
    double hand;
    std::vector<double> x;
};

struct Fit {
    std::vector<double> mean, sd, w;
    double bias = 0, first_loss = 0, last_loss = 0;
    double predict(const std::vector<double> &x) const {
        double z = bias;
        for (size_t i = 0; i < w.size(); i++) z += w[i] * (x[i] - mean[i]) / sd[i];
        return sigmoid(z);
    }
};

// Gradient descent on the average log loss, with a small L2 penalty so the
// weights stay modest when there are only a few hundred examples.
Fit fit(const std::vector<const Row *> &rows, bool verbose) {
    size_t n = rows.size(), d = rows[0]->x.size();
    Fit m;
    m.mean.assign(d, 0); m.sd.assign(d, 0); m.w.assign(d, 0);
    for (const Row *r : rows) for (size_t i = 0; i < d; i++) m.mean[i] += r->x[i] / n;
    for (const Row *r : rows) for (size_t i = 0; i < d; i++) m.sd[i] += (r->x[i] - m.mean[i]) * (r->x[i] - m.mean[i]) / n;
    for (size_t i = 0; i < d; i++) m.sd[i] = m.sd[i] > 1e-12 ? sqrt(m.sd[i]) : 1.0;

    const double lr = 0.5, l2 = 0.01;
    const int steps = 3000;
    for (int step = 0; step <= steps; step++) {
        std::vector<double> gw(d, 0);
        double gb = 0, loss = 0;
        for (const Row *r : rows) {
            double p = m.predict(r->x);
            double err = p - r->label;                           // the gradient of log loss w.r.t. z
            for (size_t i = 0; i < d; i++) gw[i] += err * (r->x[i] - m.mean[i]) / m.sd[i] / n;
            gb += err / n;
            loss += -(r->label ? log(std::max(p, 1e-12)) : log(std::max(1 - p, 1e-12))) / n;
        }
        if (step == 0) m.first_loss = loss;
        m.last_loss = loss;
        if (verbose && step % 500 == 0) printf("  step %4d  loss %.4f\n", step, loss);
        if (step == steps) break;
        for (size_t i = 0; i < d; i++) m.w[i] -= lr * (gw[i] + l2 * m.w[i]);
        m.bias -= lr * gb;
    }
    return m;
}

// AUC: the chance that a random "met" line scores above a random "not met" line. 1.0 = perfect, 0.5 = coin flip.
double auc(const std::vector<double> &score, const std::vector<int> &label) {
    double wins = 0, pairs = 0;
    for (size_t i = 0; i < score.size(); i++)
        for (size_t j = 0; j < score.size(); j++)
            if (label[i] == 1 && label[j] == 0) { pairs++; wins += score[i] > score[j] ? 1 : score[i] == score[j] ? 0.5 : 0; }
    return pairs > 0 ? wins / pairs : 0;
}
double accuracy(const std::vector<double> &score, const std::vector<int> &label) {
    int ok = 0;
    for (size_t i = 0; i < score.size(); i++) ok += (score[i] >= 0.5) == (label[i] == 1);
    return score.empty() ? 0 : (double)ok / score.size();
}

}  // namespace

int train_scorer(const char *tsv_path, const char *out_path) {
    std::ifstream f(tsv_path);
    if (!f) { printf("can't open %s\n", tsv_path); return 1; }
    std::string line;
    if (!std::getline(f, line)) { printf("%s is empty\n", tsv_path); return 1; }
    std::vector<std::string> cols;
    { std::istringstream in(line); for (std::string c; in >> c;) cols.push_back(c); }
    if (cols.size() < 4 || cols[0] != "group" || cols[1] != "label" || cols[2] != "hand") {
        printf("%s: the first line must be: group label hand <feature> ...\n", tsv_path);
        return 1;
    }
    std::vector<std::string> names(cols.begin() + 3, cols.end());
    std::vector<Row> rows;
    while (std::getline(f, line)) {
        std::istringstream in(line);
        Row r;
        if (!(in >> r.group >> r.label >> r.hand)) continue;
        for (double v; in >> v;) r.x.push_back(v);
        if (r.x.size() != names.size() || (r.label != 0 && r.label != 1)) { printf("bad line: %s\n", line.c_str()); return 1; }
        rows.push_back(r);
    }
    int pos = 0;
    for (const Row &r : rows) pos += r.label;
    if (rows.size() < 20 || pos == 0 || pos == (int)rows.size()) { printf("need at least 20 lines with both labels\n"); return 1; }

    std::vector<int> labels;
    std::vector<double> hand;
    std::vector<const Row *> all;
    std::map<std::string, int> groups;
    for (const Row &r : rows) { labels.push_back(r.label); hand.push_back(r.hand); all.push_back(&r); groups[r.group]++; }
    printf("%zu labelled lines (%d met, %d not met) from %zu job posts, %zu features:", rows.size(), pos,
           (int)rows.size() - pos, groups.size(), names.size());
    for (const std::string &n : names) printf(" %s", n.c_str());
    printf("\n\ntraining on everything:\n");
    Fit m = fit(all, true);
    std::vector<double> train_pred;
    for (const Row &r : rows) train_pred.push_back(m.predict(r.x));

    // The honest number: hold out one whole job post, train on the rest, score the held-out post. Repeat for every post.
    std::vector<double> cv_pred(rows.size(), 0);
    for (const auto &g : groups) {
        std::vector<const Row *> train;
        for (const Row &r : rows) if (r.group != g.first) train.push_back(&r);
        int tp = 0;
        for (const Row *r : train) tp += r->label;
        Fit fold = (tp == 0 || tp == (int)train.size()) ? m : fit(train, false);
        for (size_t i = 0; i < rows.size(); i++) if (rows[i].group == g.first) cv_pred[i] = fold.predict(rows[i].x);
    }

    printf("\n%-44s %8s %10s\n", "", "AUC", "accuracy");
    printf("%-44s %8.3f %10.3f\n", "hand-tuned formula", auc(hand, labels), accuracy(hand, labels));
    printf("%-44s %8.3f %10.3f\n", "trained, scored on its own training data", auc(train_pred, labels), accuracy(train_pred, labels));
    printf("%-44s %8.3f %10.3f\n", "trained, scored on held-out job posts", auc(cv_pred, labels), accuracy(cv_pred, labels));

    printf("\nlearned weights (per one standard deviation of each feature):\n");
    for (size_t i = 0; i < names.size(); i++) printf("  %-10s %+.3f\n", names[i].c_str(), m.w[i]);
    printf("  %-10s %+.3f\n", "bias", m.bias);

    FILE *o = fopen(out_path, "w");
    if (!o) { printf("can't write %s\n", out_path); return 1; }
    fprintf(o, "scorer v1 (logistic regression trained by ./engine --train-scorer on %zu labelled lines)\nfeatures", rows.size());
    for (const std::string &n : names) fprintf(o, " %s", n.c_str());
    fprintf(o, "\nmean");
    for (double v : m.mean) fprintf(o, " %.8g", v);
    fprintf(o, "\nsd");
    for (double v : m.sd) fprintf(o, " %.8g", v);
    fprintf(o, "\nweights");
    for (double v : m.w) fprintf(o, " %.8g", v);
    fprintf(o, "\nbias %.8g\n", m.bias);
    fclose(o);
    printf("\nwrote %s\n", out_path);
    return 0;
}
