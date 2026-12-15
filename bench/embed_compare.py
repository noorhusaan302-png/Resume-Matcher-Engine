"""
embed_compare.py - would a different embedding model make the matcher better? MiniLM against Qwen3.

    pip install torch transformers sentence-transformers numpy scipy
    make engine && python scripts/export_minilm.py              # the engine and minilm.bin, as for bench_recall.py
    python bench/embed_compare.py                               # everything; about 15 minutes on 2 CPU cores the
                                                                # first time, about 2 minutes after that
    python bench/embed_compare.py --model minilm,qwen3@256      # only these (minilm is always kept as the baseline)
    python bench/embed_compare.py --stage cost                  # only the speed and memory numbers

The idea: before writing a second model into the C++/CUDA engine, run it through a library and see
whether it beats the model the engine already has. Only the embedding changes. Everything else in a
match is taken from the real engine (embed_compare_engine.py): how a resume and a post are cut into
lines, each line's kind, the skills features, the keyword ranking. The parts that read the embedding
are rewritten here in Python, line for line from src/matching (the votes of the meaning search, rank
fusion, the best cosine and the mean of the top three, the scorer, the weighted fit), and are first
checked against the engine's own MiniLM numbers. If that check fails, nothing after it is to be trusted,
and the script stops.

Three measurements, the same as the README's:

  1. recall bench    bench/jobs.json, bench/resumes.json (120 posts, 48 resumes, family labels):
                     recall of the first cut (meaning only, and hybrid), and the top 10 after scoring.
  2. scorer          data/scorer_train.tsv holds the 237 hand-labelled lines as numbers only, no text,
                     so they cannot be embedded again with another model. What is done instead: the
                     training procedure of scorer.cpp is rewritten here and shown to give the README's
                     AUC 0.989 / 95.4% from that file; and both models are compared on a stand-in line
                     task built from the bench's family labels (see proxy_lines).
  3. judge           eval/: 1,504 resume/job pairs scored 0-100 by claude-sonnet-5-5. The fit of every
                     pair is worked out again with each model and compared with the judge (Spearman).
                     The scorer is trained again per model, on resumes other than the ones it is tested on.

and one about cost: size, speed and memory of each model on this machine (--stage cost).

Every interval is a 95% bootstrap interval that draws whole resumes again. Every comparison against
MiniLM is paired (the same resumes drawn for both), with a sign-flip permutation test on the per-resume
differences where there is one number per resume.

Writes bench/results/embed_compare.json and bench/results/embed_compare.md. Embeddings and the engine's
answers are kept in --cache-dir (bench/.embed_compare, about 60 MB; not for the repo).
"""
import argparse, json, math, os, re, subprocess, sys, time

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "eval"))
import embed_compare_engine as EE
import embed_compare_models as EM
from common import band, engine_scores, load_dataset, read_jsonl

DEFAULT_MODELS = ("minilm,qwen3,qwen3-inst-resume,qwen3-inst-req,"
                  "qwen3@384,qwen3@256,qwen3-inst-resume@384,qwen3-inst-resume@256,qwen3-inst-req@384,qwen3-inst-req@256")
NONTECH = {"warehouse", "driver", "nursing", "accounting"}
KS = (10, 30, 50)
TOP = 10
F32 = np.float32


def log(msg):
    print(msg, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- the engine's rules, rewritten
# Each of these mirrors a few lines of src/matching. The file and function are named so they can be read side by side.

KIND_WEIGHT = [1.0, 0.5, 0.7, 0.6]              # matcher.cpp kind_weight(): required, preferred, responsibility, other
SOFT_WEIGHT = 0.35                              # matcher.cpp SOFT_WEIGHT
SOFT = [b"returning to school", b"return to school", b"communicat", b"interpersonal", b"team player", b"self-starter",
        b"self starter", b"passion", b"eager to learn", b"willing to", b"attention to detail", b"work independently",
        b"fast-paced", b"fast paced", b"authorized to work", b"available to work", b"available for", b"must be able to",
        b"must be enrolled", b"legally", b"in english", b"english skills", b"english proficiency", b"fluent in", b"fluency",
        b"spoken and written", b"written and spoken"]
RRF_K = 60.0                                    # bm25.h
NEAREST = 24                                    # matcher.cpp: job lines asked for per resume line


def is_soft(text):
    """matcher.cpp is_soft(). The engine lowers bytes, so only ASCII letters change; bytes.lower() does the same."""
    low = text.encode("utf-8").lower()
    return any(s in low for s in SOFT)


class Scorer:
    """scorer.cpp Scorer::predict(), for the features cos, cos3, skill, has_skills in that order."""

    def __init__(self, mean, sd, w, bias):
        self.mean, self.sd, self.w, self.bias = (np.asarray(x, dtype=np.float64) for x in (mean, sd, w, [bias]))

    @staticmethod
    def load(path):
        got = {}
        for line in open(path):
            parts = line.split()
            if parts and parts[0] in ("features", "mean", "sd", "weights", "bias"):
                got[parts[0]] = parts[1:]
        if got.get("features") != ["cos", "cos3", "skill", "has_skills"]:
            raise SystemExit("%s: expected the features cos cos3 skill has_skills" % path)
        return Scorer([float(x) for x in got["mean"]], [float(x) for x in got["sd"]], [float(x) for x in got["weights"]], float(got["bias"][0]))

    def predict(self, X):
        z = self.bias[0] + ((X - self.mean) / self.sd) @ self.w
        return 1.0 / (1.0 + np.exp(-z))


def train_logistic(X, y, steps=3000, lr=0.5, l2=0.01):
    """scorer.cpp fit(): batch gradient descent on the mean log loss, features scaled by the training mean and sd, L2 0.01."""
    X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
    mean, sd = X.mean(axis=0), X.std(axis=0)
    sd = np.where(X.var(axis=0) > 1e-12, sd, 1.0)
    Z = (X - mean) / sd
    w, b, n = np.zeros(X.shape[1]), 0.0, len(y)
    for _ in range(steps):
        err = 1.0 / (1.0 + np.exp(-(Z @ w + b))) - y
        w, b = w - lr * (Z.T @ err / n + l2 * w), b - lr * err.sum() / n
    return Scorer(mean, sd, w, b)


def rrf_fuse(dense, keyword, w_dense=1.0, w_keyword=1.0):
    """bm25.cpp rrf_fuse(). The engine adds in float and, on a tie, keeps the order of a map keyed by job id."""
    score = {}
    for lst, w in ((dense, w_dense), (keyword, w_keyword)):
        if w > 0:
            for i, j in enumerate(lst):
                score[j] = F32(score.get(j, F32(0)) + F32(w) / (F32(RRF_K) + F32(i + 1)))
    ids = sorted(score)                                           # std::map order: by key
    return sorted(ids, key=lambda j: -score[j])                   # Python's sort is stable, like std::stable_sort


def auc(score, label):
    """The chance a random 1 scores above a random 0 (ties count half). The same number as scorer.cpp auc(), by ranks."""
    score, label = np.asarray(score, dtype=np.float64), np.asarray(label)
    pos = label == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((rankdata(score)[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def spearman(a, b):
    a, b = rankdata(a), rankdata(b)
    a, b = a - a.mean(), b - b.mean()
    d = math.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b) / d if d else float("nan")


# ---------------------------------------------------------------- one data set, one model

class DataSet:
    """What the engine said about one set of jobs and resumes (embed_compare_engine.extract), as arrays."""

    def __init__(self, D):
        self.D, self.texts = D, D["texts"]
        self.job_ids, self.resume_ids = D["job_order"], list(D["resumes"])
        self.resume_lines = {r: np.array(v["lines"]) for r, v in D["resumes"].items()}
        self.job_points = {}                                      # job -> text numbers of its scored lines (what the vector store holds)
        self.pairs = {}                                           # (resume, job) -> arrays, one row per requirement
        for key, p in D["pairs"].items():
            r, j = key.split("\t")
            q = np.array(p["reqs"], dtype=np.float64).reshape(-1, 7)
            tid = q[:, 0].astype(int)
            w = np.array([KIND_WEIGHT[int(k)] * (SOFT_WEIGHT if hs == 0 and self.soft(t) else 1.0) for t, k, hs in zip(tid, q[:, 1], q[:, 3])])
            self.pairs[(r, j)] = {"tid": tid, "w": w, "skill": q[:, 2], "has": q[:, 3], "e_cos": q[:, 4], "e_cos3": q[:, 5],
                                  "e_score": q[:, 6], "e_fit": p["fit"]}
            pts = sorted(tid.tolist())
            if self.job_points.setdefault(j, pts) != pts:
                raise SystemExit("job %s was cut into different lines for two resumes" % j)
        self.is_resume_text = sorted({int(i) for v in self.resume_lines.values() for i in v})
        self.is_job_text = sorted({i for v in self.job_points.values() for i in v})

    _soft = {}

    def soft(self, tid):
        t = self.texts[int(tid)]
        if t not in DataSet._soft:
            DataSet._soft[t] = is_soft(t)
        return DataSet._soft[t]


class Embedded:
    """One data set with one model's embeddings: best cosine and top-three mean of every job line, per resume."""

    def __init__(self, ds, variant, cache_dir, models_dir, threads):
        base, dim = EM.parse_variant(variant)
        model, p_resume, p_job = EM.VARIANTS[base]
        self.ds, self.variant = ds, variant
        n = len(ds.texts)
        rt, jt = [ds.texts[i] for i in ds.is_resume_text], [ds.texts[i] for i in ds.is_job_text]
        er = EM.truncate(EM.embed(cache_dir, models_dir, model, p_resume, rt, threads, log=log), dim)
        ej = EM.truncate(EM.embed(cache_dir, models_dir, model, p_job, jt, threads, log=log), dim)
        self.dim = er.shape[1]
        self.R = np.zeros((n, self.dim), dtype=F32); self.R[ds.is_resume_text] = er       # row = text number, as a resume line
        self.J = np.zeros((n, self.dim), dtype=F32); self.J[ds.is_job_text] = ej          # row = text number, as a job line
        self.jt = np.array(ds.is_job_text)
        self.col = {t: k for k, t in enumerate(ds.is_job_text)}
        self.cos, self.cos3, self.sims = {}, {}, {}
        for r, lines in ds.resume_lines.items():
            S = self.J[self.jt] @ self.R[lines].T                 # every job line against every line of this resume
            top = -np.sort(-S, axis=1)[:, :3]                     # the three closest resume lines, best first (matcher.cpp, stage 2)
            self.sims[r], self.cos[r], self.cos3[r] = S, top[:, 0], top.mean(axis=1)

    def features(self, r, j):
        """-> [cos, cos3, skill, has_skills], one row per requirement of job j, for resume r."""
        p = self.ds.pairs[(r, j)]
        k = [self.col[t] for t in p["tid"]]
        return np.column_stack([self.cos[r][k], self.cos3[r][k], p["skill"], p["has"]])

    def fit(self, r, j, scorer):
        """matcher.cpp stage 4: the weighted mean of the requirement scores."""
        p = self.ds.pairs[(r, j)]
        return float((p["w"] * scorer.predict(self.features(r, j))).sum() / p["w"].sum())

    def dense_ranking(self, r):
        """matcher.cpp stage 1, meaning: every resume line votes for the jobs of its 24 nearest job lines.
        -> (all jobs, most votes first; how many of them got any vote)."""
        ds = self.ds
        owner, cols = [], []
        for j in ds.job_ids:
            for t in ds.job_points[j]:
                owner.append(j); cols.append(self.col[t])
        S = self.sims[r][cols].T                                  # resume lines x stored job lines
        votes = {}
        for row in S:
            for k in np.argsort(-row, kind="stable")[:NEAREST]:
                votes[owner[k]] = F32(votes.get(owner[k], F32(0)) + max(F32(row[k]), F32(0)))
        ranked = sorted(ds.job_ids, key=lambda j: -votes.get(j, F32(0)))
        return ranked, sum(1 for j in ranked if votes.get(j, 0) > 0)


def grade(resume, job):
    if resume["family"] != job["family"]:
        return 0
    return 2 if resume["track"] == job["track"] else 1


def recall_at(found, grades, at_least):
    rel = [j for j, g in grades.items() if g >= at_least]
    return sum(1 for j in rel if j in found) / len(rel)


def ndcg(ranked, grades):
    dcg = sum((2 ** grades.get(j, 0) - 1) / math.log2(i + 2) for i, j in enumerate(ranked[:TOP]))
    ideal = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(sorted(grades.values(), reverse=True)[:TOP]))
    return dcg / ideal


def mrr_strong(ranked, grades):
    for i, j in enumerate(ranked[:TOP]):
        if grades.get(j, 0) == 2:
            return 1.0 / (i + 1)
    return 0.0


def bench_rows(em, scorer, jobs, resumes):
    """The recall bench for one model. -> {retrieve: [one row of numbers per resume]}, and the candidate lists."""
    ds, D = em.ds, em.ds.D
    server = {j: D["jobs"][j]["server_id"] for j in ds.job_ids}
    back = {v: k for k, v in server.items()}
    late = {j: (2 if D["jobs"][j]["title_only"] else 1 if D["jobs"][j]["incomplete"] else 0) for j in ds.job_ids}
    by_id = {j["id"]: j for j in jobs}
    rows, lists = {"dense": [], "hybrid": [], "no cut": [], "keyword": []}, {}
    for r in resumes:
        rid = r["id"]
        grades = {j: grade(r, by_id[j]) for j in ds.job_ids}
        fit = {j: em.fit(rid, j, scorer) for j in ds.job_ids}
        dense, n_voted = em.dense_ranking(rid)
        keyword = D["retrieval"][rid]["keyword"]["candidates"]   # BM25 does not read the embedding: taken from the engine
        hybrid = [back[s] for s in rrf_fuse([server[j] for j in dense[:n_voted]], [server[j] for j in keyword])]
        lists[rid] = {"dense": dense, "hybrid": hybrid}
        for how, ranked, cap in (("dense", dense, 30), ("hybrid", hybrid, 30), ("keyword", keyword, 30), ("no cut", list(ds.job_ids), len(ds.job_ids))):
            cand = ranked[:cap]
            top = sorted(cand, key=lambda j: (late[j], -fit[j]))[:TOP]         # stable, like the engine's sort
            row = {"resume": rid, "kind": r["kind"], "tech": r["family"] not in NONTECH}
            for k in KS:
                row["s1_any@%d" % k] = recall_at(set(ranked[:k]), grades, 1)
                row["s1_strong@%d" % k] = recall_at(set(ranked[:k]), grades, 2)
            row["e2e_recall@10"], row["e2e_ndcg@10"], row["e2e_mrr_strong"] = recall_at(set(top), grades, 1), ndcg(top, grades), mrr_strong(top, grades)
            row["top"] = top
            rows[how].append(row)
    return rows, lists


BENCH_METRICS = ["s1_any@10", "s1_any@30", "s1_any@50", "s1_strong@10", "s1_strong@30", "e2e_recall@10", "e2e_ndcg@10", "e2e_mrr_strong"]
GROUPS = [("all", lambda x: True), ("plain", lambda x: x["kind"] == "plain"), ("hard", lambda x: x["kind"] == "hard"),
          ("tech", lambda x: x["tech"]), ("non-tech", lambda x: not x["tech"])]


def mean_ci(values, rng, rounds):
    v = np.asarray(values, dtype=np.float64)
    means = v[rng.integers(0, len(v), size=(rounds, len(v)))].mean(axis=1)
    return {"mean": float(v.mean()), "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))], "n": len(v)}


def paired(a, b, rng, rounds):
    """b - a, one number per resume in the same order. Bootstrap interval of the mean difference and a sign-flip test."""
    d = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    boots = d[rng.integers(0, len(d), size=(rounds, len(d)))].mean(axis=1)
    flips = (rng.integers(0, 2, size=(rounds, len(d))) * 2 - 1) * d
    p = float(((np.abs(flips.mean(axis=1)) >= abs(d.mean()) - 1e-12).sum() + 1) / (rounds + 1))
    return {"diff": float(d.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))], "p_sign_flip": p,
            "better": int((d > 1e-12).sum()), "same": int((np.abs(d) <= 1e-12).sum()), "worse": int((d < -1e-12).sum())}


def bench_summary(rows, base_rows, seed, rounds):
    """Means with intervals for every group, and the paired difference against the baseline model's rows."""
    out = {}
    for how in rows:
        out[how] = {}
        for g, keep in GROUPS:
            idx = [i for i, x in enumerate(rows[how]) if keep(x)]
            out[how][g] = {}
            for m in BENCH_METRICS:
                rng = np.random.default_rng(seed)
                cell = mean_ci([rows[how][i][m] for i in idx], rng, rounds)
                if base_rows is not None:
                    cell["vs_minilm"] = paired([base_rows[how][i][m] for i in idx], [rows[how][i][m] for i in idx], np.random.default_rng(seed), rounds)
                out[how][g][m] = cell
    return out


# ---------------------------------------------------------------- 2. the scorer

def scorer_from_tsv(path, seed, rounds):
    """scorer.cpp train_scorer() on the 237 labelled lines: trained on all, and held out one job post at a time."""
    head, *lines = [l.split() for l in open(path) if l.strip()]
    if head[:3] != ["group", "label", "hand"]:
        raise SystemExit("%s: the first line must be: group label hand <feature> ..." % path)
    group = np.array([l[0] for l in lines]); y = np.array([int(l[1]) for l in lines]); hand = np.array([float(l[2]) for l in lines])
    X = np.array([[float(v) for v in l[3:]] for l in lines])
    full = train_logistic(X, y)
    cv = np.zeros(len(y))
    for g in sorted(set(group)):
        cv[group == g] = train_logistic(X[group != g], y[group != g]).predict(X[group == g])
    acc = lambda s: float(((s >= 0.5) == (y == 1)).mean())
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(y), size=(rounds, len(y)))
    ci = lambda f: [float(np.nanpercentile([f(d) for d in draws], q)) for q in (2.5, 97.5)]
    return {"lines": len(y), "met": int(y.sum()), "job_posts": len(set(group)), "features": head[3:],
            "hand_tuned": {"auc": auc(hand, y), "accuracy": acc(hand)},
            "trained_on_all": {"auc": auc(full.predict(X), y), "accuracy": acc(full.predict(X))},
            "held_out_posts": {"auc": auc(cv, y), "accuracy": acc(cv),
                               "auc_ci95": ci(lambda d: auc(cv[d], y[d])), "accuracy_ci95": ci(lambda d: float(((cv[d] >= 0.5) == (y[d] == 1)).mean())),
                               "ci_note": "bootstrap over the 237 lines; there are only 6 job posts, so an interval over posts would be wider"},
            "cos_only_auc": auc(X[:, 0], y),
            "weights": {"mean": full.mean.tolist(), "sd": full.sd.tolist(), "w": full.w.tolist(), "bias": float(full.bias[0])}}


def proxy_lines(em, jobs, resumes):
    """A stand-in for hand labels, from the bench's family labels: a requirement line of a post in the resume's own
    track counts as met (1), a line of a post in another family as not met (0). Posts of the same family but the
    other track are left out. Noisy on purpose-free lines ("Bachelor's degree"), and the same noise for every model.
    -> X (features), y, resume index of each row, family of the resume."""
    by_id = {j["id"]: j for j in jobs}
    X, y, who = [], [], []
    for n, r in enumerate(resumes):
        for j in em.ds.job_ids:
            g = grade(r, by_id[j])
            if g == 1:
                continue
            f = em.features(r["id"], j)
            X.append(f); y.append(np.full(len(f), 1 if g == 2 else 0)); who.append(np.full(len(f), n))
    return np.vstack(X), np.concatenate(y), np.concatenate(who)


def proxy_eval(em, jobs, resumes, seed, rounds):
    """Train the scorer on the stand-in labels with the repo's procedure, holding out one family's resumes at a time."""
    X, y, who = proxy_lines(em, jobs, resumes)
    fam = np.array([resumes[n]["family"] for n in who])
    pred = np.zeros(len(y))
    for f in sorted(set(fam)):
        pred[fam == f] = train_logistic(X[fam != f], y[fam != f], steps=600).predict(X[fam == f])
    return {"X": X, "y": y, "who": who, "pred": pred}


def cluster_auc(parts, n_resumes, seed, rounds):
    """AUC with an interval that draws whole resumes again. parts: {"score", "y", "who"}."""
    idx = [np.flatnonzero(parts["who"] == n) for n in range(n_resumes)]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(rounds):
        take = np.concatenate([idx[n] for n in rng.integers(0, n_resumes, size=n_resumes)])
        vals.append(auc(parts["score"][take], parts["y"][take]))
    return {"auc": auc(parts["score"], parts["y"]), "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]}, np.array(vals)


# ---------------------------------------------------------------- 3. against the judge

REFIT_L2 = 0.001


def refit_to_judge(feats, weights, target, l2=REFIT_L2):
    """Five numbers (four weights and a bias) so that the weighted mean of sigmoid(w.x + b) over a pair's requirements
    comes close to the judge's score (squared error). feats/weights: one array per pair. Features are scaled by the
    training mean and sd. The L2 penalty is lighter than scorer.cpp's 0.01 because a squared error on a 0..1 score is
    a much smaller number than a log loss; "refit_sensitivity" in the results shows that 0.01, 0.001, 0.0001 and 0,
    and other splits of the resumes, give the same order of the models."""
    X = np.vstack(feats)
    mean, sd = X.mean(axis=0), X.std(axis=0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    Z = (X - mean) / sd
    W = np.concatenate([w / w.sum() for w in weights])
    owner = np.concatenate([np.full(len(w), i) for i, w in enumerate(weights)])
    t, n = np.asarray(target, dtype=np.float64), len(feats)

    def loss(p):
        s = 1.0 / (1.0 + np.exp(-(Z @ p[:4] + p[4])))
        err = np.bincount(owner, weights=W * s, minlength=n) - t
        g = (2 * err / n)[owner] * W * s * (1 - s)
        return float((err ** 2).mean() + l2 * (p[:4] ** 2).sum()), np.append(Z.T @ g + 2 * l2 * p[:4], g.sum())

    p = minimize(loss, np.zeros(5), jac=True, method="L-BFGS-B").x
    return Scorer(mean, sd, p[:4], p[4])


def folds_by_resume(resume_ids, k, seed):
    order = sorted(resume_ids)
    np.random.default_rng(seed).shuffle(order)
    return {r: i % k for i, r in enumerate(order)}


def judge_scores(em, bench_em, bench_jobs, bench_resumes, shipped, rows, fold, k):
    """The fit of every pair under four scorers. The last three never see the resumes they are scored on.
       shipped    scorer.txt as it is in the repo (trained on MiniLM's numbers)
       refit      the scorer's five numbers fitted again to the judge's scores, on the other folds' resumes
       proxy      the repo's own logistic regression, trained on the stand-in line labels of the other folds' bench resumes
       raw        no scorer: the weighted mean of each requirement's best cosine"""
    ds = em.ds
    feats = [em.features(r["resume"], r["job"]) for r in rows]
    wts = [ds.pairs[(r["resume"], r["job"])]["w"] for r in rows]
    J = np.array([r["judge"] for r in rows], dtype=np.float64)
    f = np.array([fold[r["resume"]] for r in rows])
    wmean = lambda s, w: float((w * s).sum() / w.sum())
    out = {"shipped": np.array([100 * wmean(shipped.predict(x), w) for x, w in zip(feats, wts)]),
           "raw": np.array([100 * wmean(x[:, 0], w) for x, w in zip(feats, wts)]),
           "refit": np.zeros(len(rows)), "proxy": np.zeros(len(rows))}
    learned = {"refit": [], "proxy": []}
    PX, Py, Pwho = proxy_lines(bench_em, bench_jobs, bench_resumes)
    pfold = np.array([fold.get(bench_resumes[n]["id"], -1) for n in Pwho])
    for i in range(k):
        tr, te = np.flatnonzero(f != i), np.flatnonzero(f == i)
        s = refit_to_judge([feats[n] for n in tr], [wts[n] for n in tr], J[tr] / 100)
        learned["refit"].append({"w": s.w.tolist(), "bias": float(s.bias[0])})
        for n in te: out["refit"][n] = 100 * wmean(s.predict(feats[n]), wts[n])
        s = train_logistic(PX[pfold != i], Py[pfold != i], steps=600)
        learned["proxy"].append({"w": s.w.tolist(), "bias": float(s.bias[0])})
        for n in te: out["proxy"][n] = 100 * wmean(s.predict(feats[n]), wts[n])
    return out, learned


def judge_table(E, rows, subsets, seed, rounds, base=None):
    """Spearman against the judge on each subset, with a bootstrap over resumes; paired against `base` (MiniLM's scores)."""
    J = np.array([r["judge"] for r in rows], dtype=np.float64)
    by_resume = {}
    for n, r in enumerate(rows): by_resume.setdefault(r["resume"], []).append(n)
    keys = sorted(by_resume)
    rng = np.random.default_rng(seed)
    draws = [np.concatenate([by_resume[keys[i]] for i in rng.integers(0, len(keys), size=len(keys))]) for _ in range(rounds)]
    out = {}
    for name, mask in subsets.items():
        sp = lambda e, idx: spearman(e[idx[mask[idx]]], J[idx[mask[idx]]])
        all_idx = np.arange(len(rows))
        boot = np.array([sp(E, d) for d in draws])
        cell = {"pairs": int(mask.sum()), "spearman": sp(E, all_idx), "ci95": [float(np.nanpercentile(boot, 2.5)), float(np.nanpercentile(boot, 97.5))]}
        if base is not None:
            d = boot - np.array([sp(base, x) for x in draws])
            d = d[~np.isnan(d)]
            cell["vs_minilm"] = {"diff": cell["spearman"] - sp(base, all_idx), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                                 "p_bootstrap": float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1.0 / len(d)))}
        out[name] = cell
    inside = [spearman(E[v], J[v]) for v in by_resume.values()]
    out["_other"] = {"spearman_within_resume_mean": float(np.nanmean(inside)),
                     "same_word": float(np.mean([band(e / 100) == band(j / 100) for e, j in zip(E, J)])),
                     "mean_abs_difference": float(np.abs(E - J).mean()),
                     "auc_judge_fair_or_better": auc(E, (J >= 50).astype(int))}
    if base is not None:
        b_in = [spearman(base[v], J[v]) for v in by_resume.values()]
        out["_other"]["within_resume_vs_minilm"] = paired(b_in, inside, np.random.default_rng(seed), rounds)
    return out


# ---------------------------------------------------------------- 4. cost

def cost(models_dir, threads, cache_dir, repeats=3):
    """Each speed run is a process of its own, so its peak memory is that model's alone. The best of `repeats` runs is
    kept: on a machine that other jobs share, the fastest run is the one least disturbed."""
    out = {"machine": {"cpu_cores": os.cpu_count(), "threads_used": threads, "gpu": False}, "models": {}, "speed": [], "speed_repeats": repeats}
    for m in ("minilm", "qwen3"):
        out["models"][m] = EM.describe(models_dir, m)
    for m, n in (("minilm", 512), ("qwen3", 96)):
        for batch in (8, 1):
            cmd = [sys.executable, os.path.join(HERE, "embed_compare_models.py"), "--speed", models_dir, m, str(n if batch == 8 else n // 2), str(threads), str(batch)]
            runs = []
            for _ in range(repeats):
                r = subprocess.run(cmd, capture_output=True, text=True)
                if r.returncode != 0:
                    raise SystemExit("speed run failed: " + r.stderr[-400:])
                runs.append(json.loads(r.stdout.strip().splitlines()[-1]))
            best = max(runs, key=lambda x: x["texts_per_second"])
            best["texts_per_second_all_runs"] = [round(x["texts_per_second"], 2) for x in runs]
            out["speed"].append(best)
            log("  %s" % best)
    binary = os.path.abspath(os.environ.get("ENGINE", os.path.join(ROOT, "engine")))
    r = subprocess.run([binary, "--bench-embed"], cwd=ROOT, capture_output=True, text=True)
    out["engine_bench_embed"] = [" ".join(l.split()) for l in r.stdout.splitlines() if "texts/s" in l]
    path = os.path.join(cache_dir, "cost.json")
    json.dump(out, open(path, "w"), indent=1)
    return out


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="MiniLM against Qwen3 embeddings on the recall bench, the scorer and the judged pairs")
    ap.add_argument("--model", default=DEFAULT_MODELS, help="comma separated: %s; add @N to a qwen3 name to truncate (default: all)" % ", ".join(EM.VARIANTS))
    ap.add_argument("--stage", default="all", choices=["all", "quality", "cost"], help="quality = measurements 1 to 3, cost = speed and memory")
    ap.add_argument("--cache-dir", default=os.path.join(HERE, ".embed_compare"), help="embeddings and the engine's answers are kept here")
    ap.add_argument("--models-dir", default=os.environ.get("EMBED_MODELS", os.path.join(HERE, ".embed_compare", "models")), help="where the model files are, or are downloaded to")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=10000, help="bootstrap rounds for the recall bench (the judge tables use a fifth of it)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--folds", type=int, default=5, help="resume-level folds for the scorers trained here")
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--no-whole-documents", dest="whole_documents", action="store_false", help="skip the whole-document probe")
    ap.add_argument("--no-sensitivity", dest="sensitivity", action="store_false", help="skip the refit scorer under other penalties and splits (saves a few minutes)")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "embed_compare.json"))
    args = ap.parse_args()
    t_start = time.time()
    names = [m.strip() for m in args.model.split(",") if m.strip()]
    for m in names: EM.parse_variant(m)
    if "minilm" not in names: names.insert(0, "minilm")
    names.sort(key=lambda m: m != "minilm")                       # the baseline first
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    out = {"models": names, "seed": args.seed, "bootstrap_rounds": args.rounds, "threads": args.threads,
           "instructions": {"qwen3-inst-resume": EM.VARIANTS["qwen3-inst-resume"][1], "qwen3-inst-req": EM.VARIANTS["qwen3-inst-req"][2]}}
    if os.path.exists(args.out):                                  # --stage cost or quality alone keeps the other half
        old = json.load(open(args.out))
        for k in ("cost", "checks", "bench", "scorer", "judge", "whole_document", "wall_clock_seconds"):
            if k in old: out[k] = old[k]
    if args.stage in ("all", "cost"):
        log("cost: speed and memory, one model per process")
        t0 = time.time()
        out["cost"] = cost(args.models_dir, args.threads, args.cache_dir)
        out.setdefault("wall_clock_seconds", {})["cost"] = round(time.time() - t0, 1)
    if args.stage in ("all", "quality"):
        t0 = time.time()
        quality(args, names, out)
        out.setdefault("wall_clock_seconds", {})["quality"] = round(time.time() - t0, 1)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    md = os.path.splitext(args.out)[0] + ".md"
    with open(md, "w") as f:
        f.write(markdown(out))
    log("wrote %s and %s in %.0f s" % (os.path.relpath(args.out), os.path.relpath(md), time.time() - t_start))


def quality(args, names, out):
    # ---- what the engine says (cached)
    jobs = json.load(open(os.path.join(ROOT, "bench", "jobs.json")))
    resumes = json.load(open(os.path.join(ROOT, "bench", "resumes.json")))
    log("engine: lines, kinds, skills features and keyword ranking for the recall bench and the judged pairs")
    bench = DataSet(EE.extract(ROOT, args.cache_dir, "bench", jobs, resumes, {r["id"]: {j["id"] for j in jobs} for r in resumes}, args.port, True, log))
    R, Jb, P = load_dataset("large")
    want = {}
    for p in P: want.setdefault(p["resume"], set()).add(p["job"])
    evald = DataSet(EE.extract(ROOT, args.cache_dir, "eval", list(Jb.values()), list(R.values()), want, args.port, False, log))
    shipped = Scorer.load(os.path.join(ROOT, "scorer.txt"))
    judge = {a["pair"]: a["score"] for a in read_jsonl(os.path.join(ROOT, "eval", "results", "judge_claude-sonnet-5-5_large.jsonl")) if a["rep"] == 0}
    committed = {r["pair"]: r["fit"] for r in read_jsonl(engine_scores("large"))}
    rows = [dict(p, judge=float(judge[p["id"]])) for p in P if p["id"] in judge]

    # ---- the check: Python + library MiniLM against the engine's own numbers
    log("check: the Python reimplementation with library MiniLM against the engine")
    mb = Embedded(bench, "minilm", args.cache_dir, args.models_dir, args.threads)
    me = Embedded(evald, "minilm", args.cache_dir, args.models_dir, args.threads)
    chk = {}
    d_formula, d_cos, d_cos3, d_fit = [], [], [], []
    for ds, em in ((bench, mb), (evald, me)):
        for (r, j), p in ds.pairs.items():
            x = np.column_stack([p["e_cos"], p["e_cos3"], p["skill"], p["has"]])
            d_formula.append(abs(float((p["w"] * shipped.predict(x)).sum() / p["w"].sum()) - p["e_fit"]))
            f = em.features(r, j)
            d_cos.append(np.abs(f[:, 0] - p["e_cos"]).max()); d_cos3.append(np.abs(f[:, 1] - p["e_cos3"]).max())
            d_fit.append(abs(em.fit(r, j, shipped) - p["e_fit"]))
    chk["pairs_checked"] = len(d_fit)
    chk["fit_formula_from_engine_features_max_abs_diff"] = float(max(d_formula))
    chk["cos_max_abs_diff"], chk["cos3_max_abs_diff"] = float(max(d_cos)), float(max(d_cos3))
    chk["fit_max_abs_diff"], chk["fit_mean_abs_diff"] = float(max(d_fit)), float(np.mean(d_fit))
    mine = np.array([me.fit(r["resume"], r["job"], shipped) for r in rows])
    theirs = np.array([committed[r["id"]] for r in rows])
    chk["against_committed_engine_scores_large"] = {
        "pairs": len(rows), "max_abs_diff": float(np.abs(mine - theirs).max()), "mean_abs_diff": float(np.abs(mine - theirs).mean()),
        "pairs_differing_by_more_than_0.0005": int((np.abs(mine - theirs) > 0.0005).sum()),
        "spearman_between_them": spearman(mine, theirs), "same_word": float(np.mean([band(a) == band(b) for a, b in zip(mine, theirs)])),
        "spearman_vs_judge_python": spearman(mine, [r["judge"] for r in rows]), "spearman_vs_judge_committed": spearman(theirs, [r["judge"] for r in rows])}
    base_rows, base_lists = bench_rows(mb, shipped, jobs, resumes)
    same = {"dense_first_50": 0, "dense_first_50_as_sets": 0, "hybrid_first_50": 0, "top10_dense": 0, "top10_hybrid": 0, "top10_keyword": 0}
    for n, r in enumerate(resumes):
        e = bench.D["retrieval"][r["id"]]
        same["dense_first_50"] += e["dense"]["candidates"][:50] == base_lists[r["id"]]["dense"][:50]
        same["dense_first_50_as_sets"] += set(e["dense"]["candidates"][:50]) == set(base_lists[r["id"]]["dense"][:50])
        same["hybrid_first_50"] += e["hybrid"]["candidates"][:50] == base_lists[r["id"]]["hybrid"][:50]
        for how in ("dense", "hybrid", "keyword"):
            same["top10_" + how] += [x[0] for x in e[how]["top"]] == base_rows[how][n]["top"]
    chk["bench_lists_identical_to_engine_out_of_%d_resumes" % len(resumes)] = same
    mean = lambda how, m: float(np.mean([x[m] for x in base_rows[how]]))
    chk["bench_means_python_minilm"] = {how: {m: round(mean(how, m), 4) for m in BENCH_METRICS} for how in ("keyword", "dense", "hybrid", "no cut")}
    chk["bench_means_readme"] = {"keyword": {"s1_any@10": 0.642, "s1_any@30": 0.854, "s1_any@50": 0.925, "s1_strong@10": 0.883, "s1_strong@30": 0.967},
                                 "dense": {"s1_any@10": 0.710, "s1_any@30": 0.940, "s1_any@50": 0.977, "s1_strong@10": 0.904, "s1_strong@30": 0.996},
                                 "hybrid": {"s1_any@10": 0.700, "s1_any@30": 0.935, "s1_any@50": 0.979, "s1_strong@10": 0.938, "s1_strong@30": 0.987},
                                 "end_to_end_all": {"e2e_recall@10": 0.70, "e2e_ndcg@10": 0.84, "e2e_mrr_strong": 0.94}}
    worst = max(abs(chk["bench_means_python_minilm"][h][m] - v) for h in ("keyword", "dense", "hybrid") for m, v in chk["bench_means_readme"][h].items())
    chk["bench_largest_gap_to_readme_first_cut"] = round(worst, 4)
    out["checks"] = chk
    log("  fit: max |python - engine| = %.5f over %d pairs; cos: %.5f; bench first cut vs README: %.4f"
        % (chk["fit_max_abs_diff"], chk["pairs_checked"], chk["cos_max_abs_diff"], worst))
    if chk["fit_formula_from_engine_features_max_abs_diff"] > 0.002 or chk["fit_max_abs_diff"] > 0.01 or chk["cos_max_abs_diff"] > 0.005 or worst > 0.006:
        json.dump(out, open(args.out, "w"), indent=1)
        raise SystemExit("the Python reimplementation does not reproduce the engine closely enough; see \"checks\" in " + args.out)

    # ---- 2. the scorer, from the labelled numbers
    out["scorer"] = {"from_labelled_tsv": scorer_from_tsv(os.path.join(ROOT, "data", "scorer_train.tsv"), args.seed, args.rounds),
                     "readme": {"held_out_auc": 0.989, "held_out_accuracy": 0.954, "hand_auc": 0.977, "hand_accuracy": 0.932},
                     "proxy_lines": {}}

    # ---- every model
    fold = folds_by_resume(sorted({r["resume"] for r in rows}), args.folds, args.seed)
    J = np.array([r["judge"] for r in rows])
    com = np.array([100 * committed[r["id"]] for r in rows])
    subsets = {"all": np.ones(len(rows), dtype=bool),
               "non_trivial_readme": (com >= 35) | (J >= 35),     # the README's 515 pairs: the shipped engine or the judge gives 35 or more
               "judge_35_or_more": J >= 35}
    for s in ("same", "adjacent", "far"):
        subsets["stratum_" + s] = np.array([r["stratum"] == s for r in rows])
    out["bench"], out["judge"] = {"resume_order": [r["id"] for r in resumes]}, {"pairs": len(rows), "resumes": len(fold), "folds": args.folds, "refit_l2": REFIT_L2, "models": {}}
    base_judge, base_proxy, base_cos = None, None, None
    jr = max(200, args.rounds // 5)
    for name in names:
        t0 = time.time()
        eb = mb if name == "minilm" else Embedded(bench, name, args.cache_dir, args.models_dir, args.threads)
        ee = me if name == "minilm" else Embedded(evald, name, args.cache_dir, args.models_dir, args.threads)
        # 1. recall bench. The scorer for the end-to-end rows: the shipped one for MiniLM (what the engine does);
        #    for another model the shipped weights were fitted to MiniLM's cosines, so its end-to-end rows are also
        #    given with the scorer trained again on the judged pairs of resumes outside the bench fold ("refit").
        rws, _ = (base_rows, None) if name == "minilm" else bench_rows(eb, shipped, jobs, resumes)
        out["bench"][name] = {"dim": eb.dim, "summary": bench_summary(rws, None if name == "minilm" else base_rows, args.seed, args.rounds),
                              "per_resume": {how: {m: [round(x[m], 4) for x in rws[how]] for m in BENCH_METRICS} for how in ("dense", "hybrid")}}
        # 2. the stand-in line task
        pr = proxy_eval(eb, jobs, resumes, args.seed, jr)
        cell, boots = cluster_auc({"score": pr["pred"], "y": pr["y"], "who": pr["who"]}, len(resumes), args.seed, jr)
        cos_cell, cos_boots = cluster_auc({"score": pr["X"][:, 0], "y": pr["y"], "who": pr["who"]}, len(resumes), args.seed, jr)
        px = {"lines": int(len(pr["y"])), "met": int(pr["y"].sum()), "trained_scorer_held_out_families": cell, "best_cosine_alone": cos_cell,
              "accuracy_at_50": float(((pr["pred"] >= 0.5) == (pr["y"] == 1)).mean())}
        if name == "minilm": base_proxy, base_cos = boots, cos_boots
        else:
            for key, b, bb in (("trained_scorer_held_out_families", boots, base_proxy), ("best_cosine_alone", cos_boots, base_cos)):
                d = b - bb
                px[key]["vs_minilm"] = {"diff": px[key]["auc"] - out["scorer"]["proxy_lines"]["minilm"][key]["auc"],
                                        "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                                        "p_bootstrap": float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1.0 / len(d)))}
        out["scorer"]["proxy_lines"][name] = px
        # 3. the judge
        E, learned = judge_scores(ee, eb, jobs, resumes, shipped, rows, fold, args.folds)
        if name == "minilm": base_judge = E
        out["judge"]["models"][name] = {s: judge_table(E[s], rows, subsets, args.seed, jr, None if name == "minilm" else base_judge[s]) for s in E}
        out["judge"]["models"][name]["learned"] = learned
        if args.sensitivity:                                      # the refit scorer under other penalties and other splits of the resumes
            feats = [ee.features(r["resume"], r["job"]) for r in rows]
            wts = [evald.pairs[(r["resume"], r["job"])]["w"] for r in rows]
            sens = {}
            for sd in (args.seed, args.seed + 1, args.seed + 2):
                fo = folds_by_resume(sorted({r["resume"] for r in rows}), args.folds, sd)
                fv = np.array([fo[r["resume"]] for r in rows])
                for l2 in (0.01, 0.001, 0.0001, 0.0):
                    Ev = np.zeros(len(rows))
                    for i in range(args.folds):
                        tr = np.flatnonzero(fv != i)
                        sc = refit_to_judge([feats[n] for n in tr], [wts[n] for n in tr], J[tr] / 100, l2)
                        for n in np.flatnonzero(fv == i): Ev[n] = float((wts[n] * sc.predict(feats[n])).sum() / wts[n].sum())
                    sens["split %d, l2 %g" % (sd, l2)] = round(spearman(Ev, J), 4)
            out["judge"]["models"][name]["refit_sensitivity_spearman_all"] = sens
        # end to end on the bench with the refit scorer (trained on all judged pairs of resumes that are not in the bench: the 18 of eval/data)
        outside = [n for n, r in enumerate(rows) if r["resume"] not in bench.resume_lines]
        s18 = refit_to_judge([ee.features(rows[n]["resume"], rows[n]["job"]) for n in outside], [evald.pairs[(rows[n]["resume"], rows[n]["job"])]["w"] for n in outside], J[outside] / 100)
        r2, _ = bench_rows(eb, s18, jobs, resumes)
        if name == "minilm": base_refit_rows = r2
        out["bench"][name]["summary_refit_scorer"] = bench_summary(r2, None if name == "minilm" else base_refit_rows, args.seed, args.rounds)
        log("  %-26s dim %4d  any@30 dense %.3f hybrid %.3f | proxy AUC %.4f | judge Spearman shipped %.3f refit %.3f raw %.3f  (%.0f s)"
            % (name, eb.dim, out["bench"][name]["summary"]["dense"]["all"]["s1_any@30"]["mean"], out["bench"][name]["summary"]["hybrid"]["all"]["s1_any@30"]["mean"],
               cell["auc"], out["judge"]["models"][name]["shipped"]["all"]["spearman"], out["judge"]["models"][name]["refit"]["all"]["spearman"],
               out["judge"]["models"][name]["raw"]["all"]["spearman"], time.time() - t0))
        json.dump(out, open(args.out, "w"), indent=1)             # keep what is done so far
    if args.whole_documents:
        log("probe: one embedding per whole resume and whole post")
        out["whole_document"] = whole_documents(args, bench, jobs, resumes, list(Jb.values()), list(R.values()), rows, base_rows, subsets, jr)


# ---------------------------------------------------------------- 5b. whole documents (outside the engine's pipeline)

def whole_documents(args, bench, jobs, resumes, eval_jobs, eval_resumes, rows, base_rows, subsets, rounds):
    """A probe, not the engine's method: one embedding for the whole resume and one for the whole post, jobs ranked by
    their cosine. Qwen3 reads up to 2,048 tokens here; MiniLM stops at 256, so it sees only the top of a long text.
    Compared with the engine's own first cut (MiniLM, line by line), on the same 48 resumes."""
    variants = {"minilm, whole text (first 256 tokens)": ("minilm", ""), "qwen3, whole text": ("qwen3", ""),
                "qwen3, whole text, instruction on the resume": ("qwen3", EM.qwen_prompt(EM.INST_DOC))}
    jtext = lambda j: j["title"] + "\n" + j["text"]
    by_id = {j["id"]: j for j in jobs}
    server = {j: bench.D["jobs"][j]["server_id"] for j in bench.job_ids}
    back = {v: k for k, v in server.items()}
    out = {}
    for label, (model, prompt) in variants.items():
        ej = dict(zip([j["id"] for j in eval_jobs], EM.embed(args.cache_dir, args.models_dir, model, "", [jtext(j) for j in eval_jobs], args.threads, batch=2, log=log)))
        er = dict(zip([r["id"] for r in eval_resumes], EM.embed(args.cache_dir, args.models_dir, model, prompt, [r["text"] for r in eval_resumes], args.threads, batch=2, log=log)))
        rws = {"dense": [], "hybrid": []}
        for r in resumes:
            grades = {j: grade(r, by_id[j]) for j in bench.job_ids}
            cos = {j: float(er[r["id"]] @ ej[j]) for j in bench.job_ids}
            dense = sorted(bench.job_ids, key=lambda j: -cos[j])
            hybrid = [back[x] for x in rrf_fuse([server[j] for j in dense], [server[j] for j in bench.D["retrieval"][r["id"]]["keyword"]["candidates"]])]
            for how, ranked in (("dense", dense), ("hybrid", hybrid)):
                row = {"resume": r["id"], "kind": r["kind"], "tech": r["family"] not in NONTECH}
                for k in KS:
                    row["s1_any@%d" % k] = recall_at(set(ranked[:k]), grades, 1)
                    row["s1_strong@%d" % k] = recall_at(set(ranked[:k]), grades, 2)
                # "end to end" here is the ranking itself: no line-by-line scoring follows
                row["e2e_recall@10"], row["e2e_ndcg@10"], row["e2e_mrr_strong"] = recall_at(set(ranked[:TOP]), grades, 1), ndcg(ranked, grades), mrr_strong(ranked, grades)
                rws[how].append(row)
        E = np.array([100 * float(er[r["resume"]] @ ej[r["job"]]) for r in rows])
        out[label] = {"bench": bench_summary(rws, {k: base_rows[k] for k in rws}, args.seed, args.rounds),
                      "judge": judge_table(E, rows, subsets, args.seed, rounds)}
        log("  whole documents, %-45s any@30 %.3f  strong@10 %.3f  nDCG@10 of the ranking %.3f  judge Spearman %.3f"
            % (label, out[label]["bench"]["dense"]["all"]["s1_any@30"]["mean"], out[label]["bench"]["dense"]["all"]["s1_strong@10"]["mean"],
               out[label]["bench"]["dense"]["all"]["e2e_ndcg@10"]["mean"], out[label]["judge"]["all"]["spearman"]))
    return out


# ---------------------------------------------------------------- the markdown tables

def markdown(out):
    L = ["# MiniLM against Qwen3 embeddings: the numbers", "",
         "Written by `python bench/embed_compare.py`. The write-up is in [docs/QWEN3_VS_MINILM.md](../../docs/QWEN3_VS_MINILM.md).", "",
         "- Intervals are 95% bootstrap intervals that draw whole resumes again.",
         "- \"vs MiniLM\" is the paired difference (the same resumes for both models) with its interval. p is a sign-flip test on the",
         "  per-resume differences (recall bench) or a paired bootstrap (the rest). An interval that holds 0 is not a difference.",
         "- Nine Qwen3 set-ups are each compared with MiniLM on many measures. No p value here is corrected for that, so one or two",
         "  below 0.05 are expected by chance alone.",
         "- qwen3 = no instruction. qwen3-inst-resume = instruction on the resume line. qwen3-inst-req = instruction on the job line.",
         "  @N = the first N numbers of the embedding, scaled back to unit length.", ""]
    f3 = lambda v: "%.3f" % v
    ci = lambda c, k="mean": "%.3f (%.3f to %.3f)" % (c[k], c["ci95"][0], c["ci95"][1])
    pf = lambda p: "p<0.001" if p < 0.001 else "p=%.3f" % p
    dv = lambda c: "-" if "vs_minilm" not in c else "%+.3f (%+.3f to %+.3f), %s" % (c["vs_minilm"]["diff"], c["vs_minilm"]["ci95"][0], c["vs_minilm"]["ci95"][1],
                                                                             pf(c["vs_minilm"].get("p_sign_flip", c["vs_minilm"].get("p_bootstrap"))))
    names = [n for n in out.get("models", []) if n in out.get("bench", {})]
    full = [n for n in names if "@" not in n]                    # the long tables keep to the full-size models; section 5 has the truncated ones
    if "checks" in out:
        c = out["checks"]; a = c["against_committed_engine_scores_large"]; s = [v for k, v in c.items() if k.startswith("bench_lists")][0]
        L += ["## 0. Does the Python version reproduce the engine? (library MiniLM against the engine's MiniLM)", "",
              "| Check | Result |", "| :--- | :--- |",
              "| Fit worked out in Python from the engine's own features, largest difference from the engine's fit | %.5f |" % c["fit_formula_from_engine_features_max_abs_diff"],
              "| Best cosine per requirement, library MiniLM against the engine, largest difference (%d resume/job pairs) | %.5f |" % (c["pairs_checked"], c["cos_max_abs_diff"]),
              "| Fit, library MiniLM in Python against the engine run here, largest / mean difference | %.5f / %.6f |" % (c["fit_max_abs_diff"], c["fit_mean_abs_diff"]),
              "| Fit against the committed eval/results/engine_scores_large.jsonl, %d pairs: largest / mean difference | %.5f / %.6f |" % (a["pairs"], a["max_abs_diff"], a["mean_abs_diff"]),
              "| Same, pairs differing by more than 0.0005 | %d |" % a["pairs_differing_by_more_than_0.0005"],
              "| Spearman against the judge: Python / committed engine scores | %.4f / %.4f |" % (a["spearman_vs_judge_python"], a["spearman_vs_judge_committed"]),
              "| Recall bench, first 50 candidates in the same order as the engine's: meaning-only / hybrid | %d / %d of 48 resumes |" % (s["dense_first_50"], s["hybrid_first_50"]),
              "| Recall bench, top 10 after scoring identical to the engine's: keyword / meaning-only / hybrid | %d / %d / %d of 48 |" % (s["top10_keyword"], s["top10_dense"], s["top10_hybrid"]),
              "| Recall bench first-cut means, largest gap to the README's table | %.4f |" % c["bench_largest_gap_to_readme_first_cut"], "",
              "The engine prints four decimals, which is the 0.00005. Where a candidate list differs from the engine's, two jobs with almost the same",
              "votes swapped places, or jobs with no vote at all came out in another order; the means are the same to four decimals. The gap to the",
              "README's table is the engine itself: built from the current code it gives the numbers in the minilm rows below, a few thousandths",
              "from the README's (keyword any@10 0.644 against 0.642, hybrid strong@10 0.933 against 0.938).", ""]
    if names:
        L += ["## 1. Recall bench (120 posts, 48 resumes)", ""]
        for how, title in (("dense", "First cut, meaning only"), ("hybrid", "First cut, hybrid 1:1 (the engine's default)")):
            L += ["**%s**" % title, "", "| Model | any@10 | any@30 | any@50 | strong@10 | strong@30 | any@30 vs MiniLM | strong@10 vs MiniLM |",
                  "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |"]
            for n in full:
                a = out["bench"][n]["summary"][how]["all"]
                L.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (n, f3(a["s1_any@10"]["mean"]), ci(a["s1_any@30"]), f3(a["s1_any@50"]["mean"]),
                                                                  ci(a["s1_strong@10"]), f3(a["s1_strong@30"]["mean"]), dv(a["s1_any@30"]), dv(a["s1_strong@10"])))
            L.append("")
        L += ["**Plain against hard resumes (24 each), first cut**", "",
              "| Model | Retrieve | any@30 plain | any@30 hard | hard vs MiniLM | strong@10 plain | strong@10 hard | hard vs MiniLM |", "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |"]
        for n in full:
            for how in ("dense", "hybrid"):
                s = out["bench"][n]["summary"][how]
                L.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (n, how, f3(s["plain"]["s1_any@30"]["mean"]), ci(s["hard"]["s1_any@30"]), dv(s["hard"]["s1_any@30"]),
                                                                  f3(s["plain"]["s1_strong@10"]["mean"]), ci(s["hard"]["s1_strong@10"]), dv(s["hard"]["s1_strong@10"])))
        L.append("")
        for key, title in (("summary", "End to end: top 10 after scoring, hybrid first cut, the shipped scorer.txt (its weights were fitted to MiniLM's cosines, so this row is not fair to another model)"),
                           ("summary_refit_scorer", "End to end, hybrid first cut, the scorer fitted again for each model (on the judged pairs of the 18 resumes that are not in the bench)")):
            L += ["**%s**" % title, "", "| Model | recall@10 | nDCG@10 | MRR strong | nDCG@10 vs MiniLM | nDCG@10 plain | nDCG@10 hard | hard vs MiniLM |", "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |"]
            for n in full:
                s = out["bench"][n][key]["hybrid"]; a = s["all"]
                L.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (n, ci(a["e2e_recall@10"]), ci(a["e2e_ndcg@10"]), f3(a["e2e_mrr_strong"]["mean"]), dv(a["e2e_ndcg@10"]),
                                                                  f3(s["plain"]["e2e_ndcg@10"]["mean"]), f3(s["hard"]["e2e_ndcg@10"]["mean"]), dv(s["hard"]["e2e_ndcg@10"])))
            L.append("")
    if "scorer" in out:
        t = out["scorer"]["from_labelled_tsv"]; h = t["held_out_posts"]
        L += ["## 2. The scorer", "",
              "The 237 hand-labelled lines are in the repo as numbers only (`data/scorer_train.tsv`), without their text, so they cannot be",
              "embedded with another model. The README's test therefore exists for MiniLM only:", "",
              "| 237 labelled lines, MiniLM | AUC | Right side of the 50% bar |", "| :--- | :--- | :--- |",
              "| Hand-tuned formula | %.3f | %.1f%% |" % (t["hand_tuned"]["auc"], 100 * t["hand_tuned"]["accuracy"]),
              "| Trained scorer, held-out posts (training rewritten in Python) | %.3f (%.3f to %.3f) | %.1f%% (%.1f to %.1f) |"
              % (h["auc"], h["auc_ci95"][0], h["auc_ci95"][1], 100 * h["accuracy"], 100 * h["accuracy_ci95"][0], 100 * h["accuracy_ci95"][1]),
              "| README | 0.989 | 95.4% |", "",
              "The interval draws the 237 lines again; with six job posts, one over posts would be wider.", ""]
        if names:
            L += ["A stand-in, **not** the README's test: requirement lines of the recall bench, counted as met when the post is in the resume's own",
                  "track and not met when it is in another family (%d lines, %d met). It asks \"is this line from the right kind of job\", which is"
                  % (out["scorer"]["proxy_lines"]["minilm"]["lines"], out["scorer"]["proxy_lines"]["minilm"]["met"]),
                  "easier and noisier than \"is this requirement met\". Scorer trained with the repo's procedure, one family's resumes held out at a time.", "",
                  "| Model | AUC, trained scorer | vs MiniLM | AUC, best cosine alone | vs MiniLM |", "| :--- | :--- | :--- | :--- | :--- |"]
            for n in full:
                p = out["scorer"]["proxy_lines"][n]
                L.append("| %s | %s | %s | %s | %s |" % (n, ci(p["trained_scorer_held_out_families"], "auc"), dv(p["trained_scorer_held_out_families"]),
                                                     ci(p["best_cosine_alone"], "auc"), dv(p["best_cosine_alone"])))
            L.append("")
    if "judge" in out and names:
        L += ["## 3. Agreement with the judge (%d pairs, %d resumes, claude-sonnet-5-5)" % (out["judge"]["pairs"], out["judge"]["resumes"]), "",
              "Spearman of the fit against the judge's score. Four scorers:", "",
              "- **refit**: the scorer's five numbers fitted again for each model to the judge's scores, in %d folds of whole resumes, so every resume is" % out["judge"]["folds"],
              "  scored by a scorer that never saw it. This is the fair row.",
              "- **shipped**: scorer.txt as it is. Its weights were fitted to MiniLM's cosines, so it is not fair to another model.",
              "- **proxy**: the repo's logistic regression, trained for each model on the stand-in line labels of the other folds' resumes.",
              "- **raw**: no scorer at all, the weighted mean of each requirement's best cosine.", "",
              "\"Non-trivial\" is the README's 515 pairs (the shipped engine or the judge gives 35 or more), the same pairs for every model.", ""]
        for sc in ("refit", "shipped", "proxy", "raw"):
            L += ["**Scorer: %s**" % sc, "", "| Model | All 1,504 | vs MiniLM | Non-trivial (515) | vs MiniLM | Judge >= 35 | Same family | Adjacent | Far | Inside a resume, mean |",
                  "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |"]
            for n in full:
                t = out["judge"]["models"][n][sc]
                L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %.3f |" % (
                    n, ci(t["all"], "spearman"), dv(t["all"]), ci(t["non_trivial_readme"], "spearman"), dv(t["non_trivial_readme"]), ci(t["judge_35_or_more"], "spearman"),
                    ci(t["stratum_same"], "spearman"), ci(t["stratum_adjacent"], "spearman"), ci(t["stratum_far"], "spearman"), t["_other"]["spearman_within_resume_mean"]))
            L.append("")
        if "refit_sensitivity_spearman_all" in out["judge"]["models"][names[0]]:
            keys = list(out["judge"]["models"][names[0]]["refit_sensitivity_spearman_all"])
            L += ["**Does the refit row depend on how it was fitted?** Spearman on all pairs, lowest to highest over %d fits (three splits of the resumes, L2 penalty 0.01, 0.001, 0.0001 and 0):" % len(keys), "",
                  "| Model | Lowest | Highest |", "| :--- | ---: | ---: |"]
            for n in names:
                v = list(out["judge"]["models"][n]["refit_sensitivity_spearman_all"].values())
                L.append("| %s | %.3f | %.3f |" % (n, min(v), max(v)))
            L.append("")
    if "cost" in out:
        c = out["cost"]
        L += ["## 4. Cost on this machine (%d CPU cores, %d threads, no GPU)" % (c["machine"]["cpu_cores"], c["machine"]["threads_used"]), "",
              "| | all-MiniLM-L6-v2 | Qwen3-Embedding-0.6B |", "| :--- | ---: | ---: |"]
        a, b = c["models"]["minilm"], c["models"]["qwen3"]
        sp = lambda m, batch, key: [x[key] for x in c["speed"] if x["model"] == m and x["batch"] == batch][0]
        L += ["| Numbers per embedding | %d | %d |" % (sp("minilm", 8, "dim"), sp("qwen3", 8, "dim")),
              "| Parameters | %.1f M | %.1f M (%.1f M of them the token table) |" % (a["parameters"] / 1e6, b["parameters"] / 1e6, b["parameters_token_embedding"] / 1e6),
              "| Layers / hidden size / heads | %d / %d / %d | %d / %d / %d (%d key-value heads) |" % (
                  a["config"]["num_hidden_layers"], a["config"]["hidden_size"], a["config"]["num_attention_heads"],
                  b["config"]["num_hidden_layers"], b["config"]["hidden_size"], b["config"]["num_attention_heads"], b["config"]["num_key_value_heads"]),
              "| Weights file as downloaded | %.0f MB (%s) | %.0f MB (%s) |" % (a["weights_file_bytes"] / 1e6, "/".join(a["stored_dtypes"]), b["weights_file_bytes"] / 1e6, "/".join(b["stored_dtypes"])),
              "| As float32, the format the engine's .bin files use | %.0f MB | %.0f MB |" % (a["float32_bytes"] / 1e6, b["float32_bytes"] / 1e6),
              "| Texts per second, batches of 8 (%.0f / %.0f tokens per text) | %.1f | %.1f |" % (sp("minilm", 8, "tokens_per_text"), sp("qwen3", 8, "tokens_per_text"), sp("minilm", 8, "texts_per_second"), sp("qwen3", 8, "texts_per_second")),
              "| Texts per second, one at a time | %.1f | %.1f |" % (sp("minilm", 1, "texts_per_second"), sp("qwen3", 1, "texts_per_second")),
              "| Peak memory of the process (PyTorch included) | %.0f MB | %.0f MB |" % (sp("minilm", 8, "peak_rss_mb"), sp("qwen3", 8, "peak_rss_mb")),
              "| One vector in Qdrant as float32 | %d bytes | %d bytes |" % (4 * sp("minilm", 8, "dim"), 4 * sp("qwen3", 8, "dim")), "",
              "Both models through sentence-transformers and PyTorch, float32, the eight sample lines of `./engine --bench-embed`. Best of %d runs each; other jobs were" % c.get("speed_repeats", 1),
              "running on the machine, so read the speeds as a ratio, not as absolute numbers.", "",
              "The engine's own MiniLM on the same lines (`./engine --bench-embed`): " + "; ".join(c.get("engine_bench_embed", [])) + ".", ""]
    if names and len(names) > len(full):
        L += ["## 5. Shorter Qwen3 vectors (Matryoshka)", "",
              "The first N numbers of the 1,024, scaled back to unit length. Hybrid first cut; end to end and judge with the scorer fitted again for each row.", "",
              "| Model | dim | any@30 | strong@10 | nDCG@10 end to end | vs MiniLM | Line stand-in AUC | Judge, all pairs | vs MiniLM | Judge, non-trivial | vs MiniLM |",
              "| :--- | ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |"]
        for n in names:
            b = out["bench"][n]; j = out["judge"]["models"][n]["refit"]
            L.append("| %s | %d | %.3f | %.3f | %.3f | %s | %.3f | %.3f | %s | %.3f | %s |" % (
                n, b["dim"], b["summary"]["hybrid"]["all"]["s1_any@30"]["mean"], b["summary"]["hybrid"]["all"]["s1_strong@10"]["mean"],
                b["summary_refit_scorer"]["hybrid"]["all"]["e2e_ndcg@10"]["mean"], dv(b["summary_refit_scorer"]["hybrid"]["all"]["e2e_ndcg@10"]),
                out["scorer"]["proxy_lines"][n]["trained_scorer_held_out_families"]["auc"], j["all"]["spearman"], dv(j["all"]), j["non_trivial_readme"]["spearman"], dv(j["non_trivial_readme"])))
        L.append("")
    if "whole_document" in out:
        L += ["## 6. A probe outside the engine's method: one embedding per whole resume and per whole post", "",
              "Jobs ranked by the cosine of the two whole-text embeddings. No lines, no votes, no scorer. \"vs the engine\" is against the engine's own first cut",
              "(MiniLM, line by line, the minilm rows of section 1). MiniLM stops reading at 256 tokens; Qwen3 reads the whole text.", "",
              "| Whole-text model | any@30 | vs the engine (meaning only) | strong@10 | vs the engine | any@30 hard | vs the engine | nDCG@10 of this ranking | Judge Spearman, all | Judge, non-trivial |",
              "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |"]
        for label, w in out["whole_document"].items():
            d = w["bench"]["dense"]
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                label, ci(d["all"]["s1_any@30"]), dv(d["all"]["s1_any@30"]), ci(d["all"]["s1_strong@10"]), dv(d["all"]["s1_strong@10"]),
                ci(d["hard"]["s1_any@30"]), dv(d["hard"]["s1_any@30"]), ci(d["all"]["e2e_ndcg@10"]), ci(w["judge"]["all"], "spearman"), ci(w["judge"]["non_trivial_readme"], "spearman")))
        L += ["", "For reference, the engine's top 10 after line-by-line scoring has nDCG@10 %s and its fit has Spearman %.3f (shipped scorer) with the judge."
              % (f3(out["bench"]["minilm"]["summary"]["hybrid"]["all"]["e2e_ndcg@10"]["mean"]), out["judge"]["models"]["minilm"]["shipped"]["all"]["spearman"]), ""]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
