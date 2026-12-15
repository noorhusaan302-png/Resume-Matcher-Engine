"""
halves.py - one engine against another on the tuning half or the held-out half of the large set.

    python eval/halves.py --half tuning  --after eval/results/engine_scores_large_v2.jsonl
    python eval/halves.py --half heldout --after eval/results/engine_scores_large_v2.jsonl --note "why this look"
    python eval/halves.py --half heldout --posts heldout ...      # only the posts of the held-out half as well
    python eval/halves.py --half tuning --judge claude-opus-5-5 ...   # another judge, on the pairs it read

--before is the engine the comparison starts from (default: the published scores, engine_scores_large.jsonl).
The split is eval/data/split_large.json (python eval/split.py); the rules are in eval/IMPROVEMENT_PROTOCOL.md.

Every run on the held-out half is written to eval/results/heldout_looks.jsonl, with the time, the files
and the numbers it showed. That file is the count of how often the held-out half was looked at.

Measures, each with a 95% interval from a bootstrap that draws whole resumes again, and the difference
after - before from the same draws (a paired bootstrap):

  spearman_nontrivial   Spearman on the pairs where the judge or the BEFORE engine gives 35 or more.
                        The set does not depend on the engine being tested, so both are measured on the same pairs.
  spearman_all          Spearman on every pair of the half
  spearman_within       Spearman inside one resume's jobs, mean over resumes
  band_accuracy         same word next to the score (weak / partial / fair / strong)
  strong_precision      of the pairs the engine calls strong (70+), the share the judge calls strong
  strong_recall         of the pairs the judge calls strong, the share the engine calls strong
  ndcg10                nDCG@10 over a resume's jobs, the judge's scores as the truth, mean over resumes
  top1, top3            the engine's best job is the judge's best / in the judge's top three
  mean_abs_diff         mean difference between the two scores, in points (lower is better)

Only Python's standard library.
"""
import argparse, hashlib, json, math, os, random, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, RESULTS, band, engine_scores, load_dataset, read_jsonl
from metrics import spearman

MEASURES = ["spearman_nontrivial", "spearman_all", "spearman_within", "band_accuracy", "strong_precision", "strong_recall",
            "ndcg10", "top1", "top3", "mean_abs_diff"]
LOWER_IS_BETTER = {"mean_abs_diff"}
DISC = [1 / math.log2(i + 2) for i in range(10)]


def per_resume(rows):
    """rows: (engine, judge, in the non-trivial set) of one resume. -> the numbers that are means over resumes."""
    e, j = [r[0] for r in rows], [r[1] for r in rows]
    out = {"spearman_within": spearman(e, j)}
    js = [x / 100 for _, x in sorted(zip(e, j), key=lambda t: -t[0])]
    ideal = sum(g * w for g, w in zip(sorted(js, reverse=True), DISC))
    out["ndcg10"] = sum(g * w for g, w in zip(js, DISC)) / ideal if ideal > 0 else float("nan")
    j_of_best = max(rows, key=lambda r: r[0])[1]
    place = 1 + sum(x > j_of_best for x in j)                    # a tie in the judge's scores counts for the engine, as in metrics.py
    out["top1"], out["top3"] = float(place == 1), float(place <= 3)
    return out


def measure(by_resume, drawn, cache):
    """by_resume: resume -> rows. drawn: the resumes of this round (with repeats). -> {measure: value}."""
    rows = [r for k in drawn for r in by_resume[k]]
    e, j = [r[0] for r in rows], [r[1] for r in rows]
    hard = [r for r in rows if r[2]]
    out = {"spearman_all": spearman(e, j), "spearman_nontrivial": spearman([r[0] for r in hard], [r[1] for r in hard]) if len(hard) > 2 else float("nan")}
    eb, jb = [band(x / 100) for x in e], [band(x / 100) for x in j]
    out["band_accuracy"] = sum(a == b for a, b in zip(eb, jb)) / len(rows)
    es, js = sum(a == "strong" for a in eb), sum(b == "strong" for b in jb)
    both = sum(a == "strong" and b == "strong" for a, b in zip(eb, jb))
    out["strong_precision"] = both / es if es else float("nan")
    out["strong_recall"] = both / js if js else float("nan")
    out["mean_abs_diff"] = sum(abs(a - b) for a, b in zip(e, j)) / len(rows)
    for name in ("spearman_within", "ndcg10", "top1", "top3"):
        vals = [cache[k][name] for k in drawn]
        vals = [v for v in vals if v == v]
        out[name] = sum(vals) / len(vals) if vals else float("nan")
    return out


def interval(vals):
    vals = sorted(v for v in vals if v == v)
    if not vals: return [float("nan"), float("nan")]
    return [vals[int(0.025 * (len(vals) - 1))], vals[int(math.ceil(0.975 * (len(vals) - 1)))]]


def compare(pairs, before, after, judge, rounds, seed):
    """pairs: the pairs to use. before, after: pair id -> fit (0..1). judge: pair id -> score. -> the table as a dict."""
    by = {"before": {}, "after": {}}
    for p in pairs:
        hard = judge[p["id"]] >= 35 or 100 * before[p["id"]] >= 35
        by["before"].setdefault(p["resume"], []).append((100 * before[p["id"]], float(judge[p["id"]]), hard))
        by["after"].setdefault(p["resume"], []).append((100 * after[p["id"]], float(judge[p["id"]]), hard))
    keys = sorted(by["before"])
    cache = {s: {k: per_resume(by[s][k]) for k in keys} for s in by}
    point = {s: measure(by[s], keys, cache[s]) for s in by}
    rng, draws = random.Random(seed), {"before": [], "after": []}
    for _ in range(rounds):
        drawn = [rng.choice(keys) for _ in keys]
        for s in by: draws[s].append(measure(by[s], drawn, cache[s]))
    out = {"pairs": len(pairs), "resumes": len(keys), "nontrivial_pairs": sum(r[2] for k in keys for r in by["before"][k]), "rounds": rounds, "seed": seed, "measures": {}}
    for m in MEASURES:
        diffs = [a[m] - b[m] for a, b in zip(draws["after"], draws["before"]) if a[m] == a[m] and b[m] == b[m]]
        worse = sum((d >= 0) if m in LOWER_IS_BETTER else (d <= 0) for d in diffs) / len(diffs) if diffs else float("nan")
        out["measures"][m] = {"before": point["before"][m], "before_ci95": interval([d[m] for d in draws["before"]]),
                              "after": point["after"][m], "after_ci95": interval([d[m] for d in draws["after"]]),
                              "difference": point["after"][m] - point["before"][m], "difference_ci95": interval(diffs),
                              "share_of_draws_not_better": worse}
    return out


def table(res):
    f = lambda x: "n/a" if x != x else "%.3f" % x if abs(x) < 5 else "%.1f" % x
    L = ["| Measure | Before (95% interval) | After (95% interval) | After - before (95% interval) | Draws where it is not better |",
         "| :--- | :--- | :--- | :--- | ---: |"]
    for m in MEASURES:
        v = res["measures"][m]
        L.append("| %s | %s (%s to %s) | %s (%s to %s) | %s%s (%s to %s) | %s |" % (
            m, f(v["before"]), f(v["before_ci95"][0]), f(v["before_ci95"][1]), f(v["after"]), f(v["after_ci95"][0]), f(v["after_ci95"][1]),
            "+" if v["difference"] >= 0 else "", f(v["difference"]), f(v["difference_ci95"][0]), f(v["difference_ci95"][1]),
            "n/a" if v["share_of_draws_not_better"] != v["share_of_draws_not_better"] else "%.1f%%" % (100 * v["share_of_draws_not_better"])))
    return "\n".join(L)


def clean(o):
    """NaN is not JSON: written as null."""
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list): return [clean(v) for v in o]
    return None if isinstance(o, float) and o != o else o


def sha(path):
    with open(path, "rb") as f: return hashlib.sha256(f.read()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser(description="Two engines against the judge, on one half of the large set.")
    ap.add_argument("--half", required=True, choices=["tuning", "heldout", "all"], help="which resumes")
    ap.add_argument("--posts", default="all", choices=["tuning", "heldout", "all"], help="which job posts (default: all)")
    ap.add_argument("--before", default=engine_scores("large"))
    ap.add_argument("--after", default=engine_scores("large"))
    ap.add_argument("--judge", default="claude-sonnet-5-5")
    ap.add_argument("--rounds", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--note", default="", help="why the held-out half is being looked at (required for it)")
    ap.add_argument("--out", default="", help="also write the numbers to this JSON file")
    args = ap.parse_args()
    if args.half != "tuning" and not args.note:
        raise SystemExit("looking at held-out resumes needs --note: every look is written down")
    with open(os.path.join(DATA, "split_large.json")) as f: split = json.load(f)
    _, _, pairs = load_dataset("large")
    judge_path = os.path.join(RESULTS, "judge_%s_large.jsonl" % args.judge)
    judge = {a["pair"]: a["score"] for a in read_jsonl(judge_path) if a["rep"] == 0 and not a["mock"]}
    before = {r["pair"]: r["fit"] for r in read_jsonl(args.before)}
    after = {r["pair"]: r["fit"] for r in read_jsonl(args.after)}
    use = [p for p in pairs if (args.half == "all" or split["resumes"][p["resume"]] == args.half)
           and (args.posts == "all" or split["jobs"][p["job"]] == args.posts) and p["id"] in judge]
    res = compare(use, before, after, judge, args.rounds, args.seed)
    res.update({"half": args.half, "posts": args.posts, "judge": args.judge, "before": os.path.relpath(args.before), "after": os.path.relpath(args.after),
                "before_sha256": sha(args.before), "after_sha256": sha(args.after)})
    print("%s resumes, %s posts, judge %s: %d pairs of %d resumes (%d of them non-trivial)" % (args.half, args.posts, args.judge, res["pairs"], res["resumes"], res["nontrivial_pairs"]))
    print("before: %s\nafter:  %s\n" % (res["before"], res["after"]))
    print(table(res))
    if args.half != "tuning":
        log = os.path.join(RESULTS, "heldout_looks.jsonl")
        with open(log, "a") as f:
            f.write(json.dumps(clean(dict(res, at=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), note=args.note))) + "\n")
        print("\nlook %d at held-out resumes, written to %s" % (sum(1 for _ in open(log)), os.path.relpath(log)))
    if args.out:
        with open(args.out, "w") as f: json.dump(clean(res), f, indent=1)


if __name__ == "__main__":
    main()
