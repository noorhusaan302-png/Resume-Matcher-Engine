"""
metrics.py - how far the engine's scores agree with the judge's.

    python eval/metrics.py                 # the real judge's answers (eval/results/judge_<model>.jsonl)
    python eval/metrics.py --mock          # the stand-in judge's: tests the pipeline, the numbers mean nothing

Reads eval/results/engine_scores.jsonl (python eval/run_engine.py) and the judge's answers
(python eval/judge.py) and reports:

  - rank agreement over all pairs: Spearman's rho and Kendall's tau-b, each with a 95% interval from a
    bootstrap that draws whole resumes again (a resume's pairs are not independent of each other)
  - the word next to the score (weak / partial / fair / strong, the page's own bars at 35, 50 and 70):
    how often engine and judge agree, and the table of where they do not
  - "best job for each resume": is the engine's first choice the judge's first, or in the judge's top three
  - the "missing keywords" row against the judge's missing requirements, compared as plain strings
  - what the judge cost, and how far it agrees with itself on the pairs it read twice

Writes eval/results/results_<judge>.json and .md. Only Python's standard library.
"""
import argparse, json, math, os, random, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BANDS, RESULTS, band, engine_scores, load_dataset, read_jsonl, tag
from judge import DEFAULT_MODEL, MOCK, MODEL_SOURCE, PRICE_SOURCE, PRICES


def ranks(xs):
    """1-based ranks, ties share the mean of their places."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out, i = [0.0] * len(xs), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]: j += 1
        for k in range(i, j + 1): out[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return out


def pearson(a, b):
    n = len(a)
    if n < 2: return float("nan")
    ma, mb = sum(a) / n, sum(b) / n
    va, vb = sum((x - ma) ** 2 for x in a), sum((y - mb) ** 2 for y in b)
    if va == 0 or vb == 0: return float("nan")
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(va * vb)


def spearman(a, b):
    return pearson(ranks(a), ranks(b))


def kendall(a, b):
    """tau-b: pairs in the same order minus pairs in the opposite order, corrected for ties. Knight's method, n log n."""
    n = len(a)
    pts = sorted(zip(a, b))
    tied = lambda keys: sum(c * (c - 1) // 2 for c in _runs(keys))
    n0, n1, n3 = n * (n - 1) // 2, tied([x for x, _ in pts]), tied(pts)
    ys = [y for _, y in pts]
    swaps, width = 0, 1                                           # pairs out of order in y: counted while merge sorting
    while width < n:
        merged = []
        for lo in range(0, n, 2 * width):
            left, right = ys[lo:lo + width], ys[lo + width:lo + 2 * width]
            i = k = 0
            while i < len(left) and k < len(right):
                if right[k] < left[i]: merged.append(right[k]); k += 1; swaps += len(left) - i
                else: merged.append(left[i]); i += 1
            merged += left[i:] + right[k:]
        ys, width = merged, 2 * width
    n2 = tied(ys)
    d = math.sqrt((n0 - n1) * (n0 - n2))
    return (n0 - n1 - n2 + n3 - 2 * swaps) / d if d else float("nan")


def _runs(sorted_keys):
    out, run = [], 1
    for i in range(1, len(sorted_keys)):
        if sorted_keys[i] == sorted_keys[i - 1]: run += 1
        else: out.append(run); run = 1
    return out + [run] if sorted_keys else out


def bootstrap(groups, stat, rounds, seed):
    """95% interval of stat(a, b). groups: one list of (a, b) per resume; whole resumes are drawn again."""
    rng, keys, vals = random.Random(seed), sorted(groups), []
    for _ in range(rounds):
        drawn = [xy for _ in keys for xy in groups[rng.choice(keys)]]
        v = stat([x for x, _ in drawn], [y for _, y in drawn])
        if v == v: vals.append(v)
    vals.sort()
    if not vals: return [float("nan"), float("nan")]
    return [vals[int(0.025 * (len(vals) - 1))], vals[int(math.ceil(0.975 * (len(vals) - 1)))]]


def agreement(pairs_ej, rounds=0, seed=1):
    """pairs_ej: (resume, a, b) with two scores of 0..100. -> how far a and b agree, as a dict."""
    a, b = [x for _, x, _ in pairs_ej], [y for _, _, y in pairs_ej]
    out = {"pairs": len(a), "spearman": spearman(a, b), "kendall_tau_b": kendall(a, b),
           "band_accuracy": sum(band(x / 100) == band(y / 100) for x, y in zip(a, b)) / len(a),
           "within_one_band": sum(abs(BANDS.index(band(x / 100)) - BANDS.index(band(y / 100))) <= 1 for x, y in zip(a, b)) / len(a),
           "mean_abs_difference": sum(abs(x - y) for x, y in zip(a, b)) / len(a), "mean_a": sum(a) / len(a), "mean_b": sum(b) / len(b)}
    if rounds:
        groups = {}
        for r, x, y in pairs_ej: groups.setdefault(r, []).append((x, y))
        out["spearman_ci95"] = bootstrap(groups, spearman, rounds, seed)
    return out


def mean_ci(values, rounds, seed):
    """Mean of one number per resume, and its 95% interval from drawing the resumes again."""
    rng, n = random.Random(seed), len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(rounds))
    return {"value": sum(values) / n, "ci95": [means[int(0.025 * (rounds - 1))], means[int(math.ceil(0.975 * (rounds - 1)))]]}


def norm(s):
    return " ".join(re.sub(r"[^a-z0-9+#]+", " ", s.lower()).split())


def same_thing(a, b):
    """Two phrases name the same thing when one, as whole words, is inside the other ("kafka" in "experience with kafka")."""
    a, b = norm(a), norm(b)
    return bool(a) and bool(b) and ((" " + a + " ") in (" " + b + " ") or (" " + b + " ") in (" " + a + " "))


def main():
    ap = argparse.ArgumentParser(description="Compare the engine's scores with the judge's.")
    ap.add_argument("--set", default="small", help="which pairs: small (96) or large (default %(default)s)")
    ap.add_argument("--judge", default=DEFAULT_MODEL, help="whose answers to read (default %(default)s)")
    ap.add_argument("--mock", action="store_true", help="read the stand-in judge's answers")
    ap.add_argument("--rounds", type=int, default=2000, help="bootstrap rounds (default %(default)s)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--run", default="", help="the engine run to read, as named for run_engine.py (\"v2\": engine_scores_large_v2.jsonl). "
                                              "The result files carry the name too")
    args = ap.parse_args()
    judge = MOCK if args.mock else args.judge
    run = "_" + args.run if args.run else ""
    ENGINE_SCORES = engine_scores(args.set)[:-len(".jsonl")] + run + ".jsonl"
    path = os.path.join(RESULTS, "judge_%s%s.jsonl" % (judge, tag(args.set)))
    for f, how in ((ENGINE_SCORES, "python eval/run_engine.py"), (path, "python eval/judge.py" + (" --mock" if args.mock else ""))):
        if not os.path.exists(f): raise SystemExit("no %s (run: %s)" % (os.path.relpath(f), how))
    _, _, pairs = load_dataset(args.set)
    engine = {r["pair"]: r for r in read_jsonl(ENGINE_SCORES)}
    answers = read_jsonl(path)
    # Stand-in answers and real ones never go into one result.
    if any(a["judge"] != judge or bool(a["mock"]) != (judge == MOCK) for a in answers):
        raise SystemExit("%s holds answers that are not from %s" % (os.path.relpath(path), judge))
    first = {a["pair"]: a for a in answers if a["rep"] == 0}
    second = {a["pair"]: a for a in answers if a["rep"] == 1}
    rows = [dict(p, e=engine[p["id"]], j=first[p["id"]]) for p in pairs if p["id"] in engine and p["id"] in first]
    if len(rows) < 3: raise SystemExit("fewer than three pairs have both an engine score and a judge score")
    E = [100 * r["e"]["fit"] for r in rows]
    J = [float(r["j"]["score"]) for r in rows]

    by_resume = {}
    for r, e, j in zip(rows, E, J): by_resume.setdefault(r["resume"], []).append((e, j, r))
    groups = {k: [(e, j) for e, j, _ in v] for k, v in by_resume.items()}
    out = {"judge": judge, "set": args.set, "mock": judge == MOCK, "pairs": len(rows), "pairs_in_set": len(pairs), "resumes": len(by_resume),
           "jobs": len({r["job"] for r in rows}), "bootstrap": {"rounds": args.rounds, "seed": args.seed, "drawn": "whole resumes"}}
    out["spearman"] = {"value": spearman(E, J), "ci95": bootstrap(groups, spearman, args.rounds, args.seed)}
    out["kendall_tau_b"] = {"value": kendall(E, J), "ci95": bootstrap(groups, kendall, args.rounds, args.seed)}
    inside = [spearman([e for e, _, _ in v], [j for _, j, _ in v]) for v in by_resume.values()]
    inside = [x for x in inside if x == x]
    out["spearman_within_resume_mean"] = sum(inside) / len(inside) if inside else float("nan")
    out["mean_abs_score_difference"] = sum(abs(e - j) for e, j in zip(E, J)) / len(rows)
    out["mean_score"] = {"engine": sum(E) / len(E), "judge": sum(J) / len(J)}

    # The word next to the score. conf[judge's word][engine's word].
    eb, jb = [band(e / 100) for e in E], [band(j / 100) for j in J]
    conf = {a: {b: 0 for b in BANDS} for a in BANDS}
    for a, b in zip(jb, eb): conf[a][b] += 1
    out["bands"] = {"accuracy": sum(a == b for a, b in zip(eb, jb)) / len(rows),
                    "within_one_band": sum(abs(BANDS.index(a) - BANDS.index(b)) <= 1 for a, b in zip(eb, jb)) / len(rows),
                    "confusion_rows_judge_cols_engine": conf}
    # The two bars the page words: is it at least a fair match (50), is it a strong match (70).
    for name, bar in (("fair_or_better", 50), ("strong", 70)):
        at = BANDS.index("fair" if bar == 50 else "strong")
        eo, jo = [BANDS.index(x) >= at for x in eb], [BANDS.index(x) >= at for x in jb]
        tp = sum(e and j for e, j in zip(eo, jo)); fp = sum(e and not j for e, j in zip(eo, jo)); fn = sum(j and not e for e, j in zip(eo, jo))
        out["bands"][name] = {"engine_says": tp + fp, "judge_says": tp + fn, "both": tp,
                              "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None}

    # Best job for each resume. A tie in the judge's scores counts for the engine.
    top1 = top3 = 0
    for v in by_resume.values():
        _, j_best, _ = max(v, key=lambda x: x[0])
        place = 1 + sum(j > j_best for _, j, _ in v)
        top1 += place == 1; top3 += place <= 3
    out["best_job"] = {"resumes": len(by_resume), "jobs_per_resume": len(rows) / len(by_resume),
                       "top1": top1 / len(by_resume), "engine_first_in_judge_top3": top3 / len(by_resume)}

    # Missing keywords: the engine's named skills and phrases against the judge's list, as strings.
    e_all = e_hit = j_all = j_hit = both = 0
    for r in rows:
        em = r["e"]["skills_missing"] + r["e"]["keywords_missing"]
        jm = r["j"]["missing"]
        if em and jm: both += 1
        e_all += len(em); e_hit += sum(any(same_thing(x, y) for y in jm) for x in em)
        j_all += len(jm); j_hit += sum(any(same_thing(x, y) for x in em) for y in jm)
    out["missing"] = {"engine_items": e_all, "judge_items": j_all, "pairs_where_both_list_something": both,
                      "precision": e_hit / e_all if e_all else None, "recall": j_hit / j_all if j_all else None}

    # How each pair was meant to come out when the set was written, against what the two gave it.
    out["by_design"] = {}
    for d in ("strong", "fair", "poor"):
        idx = [i for i, r in enumerate(rows) if r.get("design") == d]
        if idx: out["by_design"][d] = {"pairs": len(idx), "engine_mean": sum(E[i] for i in idx) / len(idx), "judge_mean": sum(J[i] for i in idx) / len(idx)}

    trip = lambda rs: [(r["resume"], 100 * r["e"]["fit"], float(r["j"]["score"])) for r in rs]
    # The pairs where it is not obvious: either side gives 35 or more.
    hard = [r for r in rows if 100 * r["e"]["fit"] >= 35 or r["j"]["score"] >= 35]
    if len(hard) >= 3: out["non_trivial"] = agreement(trip(hard), args.rounds, args.seed)
    # By how the pair was drawn (same / adjacent / far family), by the job's level, by the kind of resume.
    for key in ("stratum", "job_level", "resume_kind"):
        if key not in rows[0]: continue
        out["by_" + key] = {}
        for v in sorted({r[key] for r in rows}):
            sub = [r for r in rows if r[key] == v]
            if len(sub) >= 3: out["by_" + key][v] = agreement(trip(sub), args.rounds if key == "stratum" else 0, args.seed)

    # Calibration: the pairs in ten equal groups by the engine's score, and what the judge gave each group.
    if len(rows) >= 200:
        order = sorted(range(len(rows)), key=lambda i: E[i])
        out["calibration"] = []
        for d in range(10):
            idx = order[d * len(order) // 10:(d + 1) * len(order) // 10]
            out["calibration"].append({"pairs": len(idx), "engine_from": E[idx[0]], "engine_to": E[idx[-1]], "engine_mean": sum(E[i] for i in idx) / len(idx),
                                       "judge_mean": sum(J[i] for i in idx) / len(idx), "judge_says_fair_or_better": sum(J[i] >= 50 for i in idx) / len(idx)})

    # Ranking a resume's jobs, with the judge's scores as the truth. Only resumes with enough jobs to rank.
    ranked = {k: v for k, v in by_resume.items() if len(v) >= 15}
    if ranked:
        disc = [1 / math.log2(i + 2) for i in range(10)]
        ndcg, ndcg_rand, rec, rec_rand = [], [], [], []
        for v in ranked.values():
            js = [j / 100 for _, j, _ in sorted(v, key=lambda x: -x[0])]              # the judge's scores, in the engine's order
            ideal = sum(g * w for g, w in zip(sorted(js, reverse=True), disc))
            if ideal > 0:
                ndcg.append(sum(g * w for g, w in zip(js, disc)) / ideal)
                ndcg_rand.append(sum(js) / len(js) * sum(disc) / ideal)               # what a random order gets on average
            bar = sorted(js, reverse=True)[4]
            top = [i for i, g in enumerate(js) if g >= bar]                           # the judge's five best, ties at the bar included
            rec.append(sum(i < 10 for i in top) / len(top)); rec_rand.append(10 / len(js))
        out["ranking"] = {"resumes": len(ranked), "jobs_per_resume": sum(len(v) for v in ranked.values()) / len(ranked),
                          "ndcg_at_10": mean_ci(ndcg, args.rounds, args.seed), "ndcg_at_10_random_order": sum(ndcg_rand) / len(ndcg_rand),
                          "recall_of_judge_top5_in_engine_top10": mean_ci(rec, args.rounds, args.seed), "recall_random_order": sum(rec_rand) / len(rec_rand)}

    # Other judges that read pairs of this set: how far two judges agree is the most the engine could be asked for.
    others = {}
    if judge != MOCK:
        for name in sorted(os.listdir(RESULTS)):
            m = re.fullmatch(r"judge_(.+?)%s\.jsonl" % re.escape(tag(args.set)), name)
            if not m or m.group(1) in (judge, MOCK) or (args.set == "small" and "_" in m.group(1)): continue
            others[m.group(1)] = {a["pair"]: a for a in read_jsonl(os.path.join(RESULTS, name)) if a["rep"] == 0 and not a["mock"]}
    if others:
        by_id = {r["id"]: r for r in rows}
        scores = dict(others, **{judge: first})
        common = [k for k in by_id if all(k in v for v in scores.values())]
        names = [judge] + sorted(others)
        ij = {"pairs_all_judges_read": len(common), "judges": names, "judge_vs_judge": {}, "engine_vs_judge": {}}
        for x in range(len(names)):
            for y in range(x + 1, len(names)):
                ij["judge_vs_judge"]["%s vs %s" % (names[x], names[y])] = agreement(
                    [(by_id[k]["resume"], float(scores[names[x]][k]["score"]), float(scores[names[y]][k]["score"])) for k in common], args.rounds, args.seed)
        for nme in names:
            ij["engine_vs_judge"][nme] = agreement([(by_id[k]["resume"], 100 * by_id[k]["e"]["fit"], float(scores[nme][k]["score"])) for k in common], args.rounds, args.seed)
        ij["engine_vs_judge"]["mean of the judges"] = agreement(
            [(by_id[k]["resume"], 100 * by_id[k]["e"]["fit"], sum(scores[n][k]["score"] for n in names) / len(names)) for k in common], args.rounds, args.seed)
        ij["other_judges_cost_usd"] = {n: sum(a["cost_usd"] for a in others[n].values()) for n in others}
        out["inter_judge"] = ij

    # The pairs the two disagree on most, for reading by hand.
    far = sorted(rows, key=lambda r: -abs(100 * r["e"]["fit"] - r["j"]["score"]))[:30]
    out["largest_disagreements"] = [{"pair": r["id"], "engine": round(100 * r["e"]["fit"], 1), "judge": r["j"]["score"], "stratum": r.get("stratum", r.get("design")),
                                     "engine_met": "%d of %d" % (r["e"]["matched"], r["e"]["total"]), "judge_summary": r["j"]["summary"], "judge_missing": r["j"]["missing"],
                                     "engine_missing": (r["e"]["skills_missing"] + r["e"]["keywords_missing"])[:8]} for r in far]

    p_in, p_out = PRICES.get(judge, PRICES[DEFAULT_MODEL])
    tin, tout = sum(a["usage"]["input_tokens"] for a in answers), sum(a["usage"]["output_tokens"] for a in answers)
    out["judge_cost"] = {"answers": len(answers), "requests": sum(a["tries"] for a in answers), "input_tokens": tin, "output_tokens": tout,
                         "usd": sum(a["cost_usd"] for a in answers), "usd_per_million_input": p_in, "usd_per_million_output": p_out,
                         "price_source": PRICE_SOURCE, "model_source": MODEL_SOURCE, "api_version": answers[0].get("api_version")}
    diffs = [abs(first[k]["score"] - second[k]["score"]) for k in second if k in first]
    if diffs:
        out["judge_self_consistency"] = {"pairs_read_twice": len(diffs), "mean_abs_difference": sum(diffs) / len(diffs), "max_difference": max(diffs),
                                         "same_score": sum(d == 0 for d in diffs) / len(diffs),
                                         "same_band": sum(band(first[k]["score"] / 100) == band(second[k]["score"] / 100) for k in second if k in first) / len(diffs)}

    f3 = lambda x: "n/a" if x is None or x != x else "%.3f" % x
    pct = lambda x: "n/a" if x is None else "%.0f%%" % (100 * x)
    L = []
    if out["mock"]:
        L += ["**STAND-IN JUDGE. These numbers test the pipeline and say nothing about the engine.**", ""]
    L += ["Engine against judge `%s`: %d pairs (%d resumes, %d jobs)%s." % (judge, len(rows), out["resumes"], out["jobs"],
          "" if len(rows) == len(pairs) else ". %d pairs of the set have no judge answer" % (len(pairs) - len(rows))), "",
          "| Measure | Value | 95% interval |", "| :--- | ---: | :--- |",
          "| Spearman rank correlation | %s | %s to %s |" % (f3(out["spearman"]["value"]), f3(out["spearman"]["ci95"][0]), f3(out["spearman"]["ci95"][1])),
          "| Kendall tau-b | %s | %s to %s |" % (f3(out["kendall_tau_b"]["value"]), f3(out["kendall_tau_b"]["ci95"][0]), f3(out["kendall_tau_b"]["ci95"][1])),
          "| Spearman inside one resume's jobs, mean | %s | |" % f3(out["spearman_within_resume_mean"]),
          "| Same word next to the score (weak / partial / fair / strong) | %s | |" % pct(out["bands"]["accuracy"]),
          "| Same word or the one next to it | %s | |" % pct(out["bands"]["within_one_band"]),
          "| Engine's best job is the judge's best | %s | of %d resumes |" % (pct(out["best_job"]["top1"]), out["resumes"]),
          "| Engine's best job is in the judge's top three | %s | |" % pct(out["best_job"]["engine_first_in_judge_top3"]),
          "| Missing keywords the judge also lists (precision) | %s | %d engine keywords |" % (pct(out["missing"]["precision"]), e_all),
          "| Judge's missing requirements the engine lists (recall) | %s | %d judge items |" % (pct(out["missing"]["recall"]), j_all),
          "| Mean difference between the two scores, in points | %.1f | engine mean %.1f, judge mean %.1f |" % (out["mean_abs_score_difference"], out["mean_score"]["engine"], out["mean_score"]["judge"]), ""]
    L += ["Where the words differ (rows: judge, columns: engine):", "", "| judge \\ engine | " + " | ".join(BANDS) + " |", "| :--- |" + " ---: |" * len(BANDS)]
    L += ["| %s | %s |" % (a, " | ".join(str(conf[a][b]) for b in BANDS)) for a in BANDS]
    L += ["", "| Bar | Engine says so | Judge says so | Both | Precision | Recall |", "| :--- | ---: | ---: | ---: | ---: | ---: |"]
    for name, label in (("fair_or_better", "Fair match or better (50+)"), ("strong", "Strong match (70+)")):
        b = out["bands"][name]
        L.append("| %s | %d | %d | %d | %s | %s |" % (label, b["engine_says"], b["judge_says"], b["both"], pct(b["precision"]), pct(b["recall"])))
    if out["by_design"]:
        L += ["", "| Written to be | Pairs | Engine, mean score | Judge, mean score |", "| :--- | ---: | ---: | ---: |"]
        L += ["| %s | %d | %.1f | %.1f |" % (d, v["pairs"], v["engine_mean"], v["judge_mean"]) for d, v in out["by_design"].items()]
    row = lambda name, a: "| %s | %d | %s%s | %s | %s | %s | %.1f |" % (
        name, a["pairs"], f3(a["spearman"]), " (%s to %s)" % (f3(a["spearman_ci95"][0]), f3(a["spearman_ci95"][1])) if "spearman_ci95" in a else "",
        f3(a["kendall_tau_b"]), pct(a["band_accuracy"]), pct(a["within_one_band"]), a["mean_abs_difference"])
    head = ["| %s | Pairs | Spearman (95%% interval) | Kendall | Same word | Same or next | Mean difference |", "| :--- | ---: | :--- | ---: | ---: | ---: | ---: |"]
    if "non_trivial" in out or "by_stratum" in out:
        L += ["", head[0] % "Engine against the judge, on", head[1], row("All pairs", dict(agreement(trip(rows)), spearman_ci95=out["spearman"]["ci95"]))]
        if "non_trivial" in out: L.append(row("Either side gives 35 or more", out["non_trivial"]))
        for key, label in (("by_stratum", "Drawn from: %s family"), ("by_job_level", "Job level: %s"), ("by_resume_kind", "Resume: %s")):
            L += [row(label % v, a) for v, a in out.get(key, {}).items()]
    if "calibration" in out:
        L += ["", "| Engine score, tenth | Pairs | Engine, mean | Judge, mean | Judge says fair or better |", "| :--- | ---: | ---: | ---: | ---: |"]
        L += ["| %.0f to %.0f | %d | %.1f | %.1f | %s |" % (c["engine_from"], c["engine_to"], c["pairs"], c["engine_mean"], c["judge_mean"], pct(c["judge_says_fair_or_better"])) for c in out["calibration"]]
    if "ranking" in out:
        k = out["ranking"]
        L += ["", "Ranking each resume's jobs, the judge's scores as the truth (%d resumes, %.0f jobs each):" % (k["resumes"], k["jobs_per_resume"]), "",
              "| Measure | Engine | 95% interval | A random order |", "| :--- | ---: | :--- | ---: |",
              "| nDCG@10 | %s | %s to %s | %s |" % (f3(k["ndcg_at_10"]["value"]), f3(k["ndcg_at_10"]["ci95"][0]), f3(k["ndcg_at_10"]["ci95"][1]), f3(k["ndcg_at_10_random_order"])),
              "| Judge's five best jobs found in the engine's first ten | %s | %s to %s | %s |" % (pct(k["recall_of_judge_top5_in_engine_top10"]["value"]),
               pct(k["recall_of_judge_top5_in_engine_top10"]["ci95"][0]), pct(k["recall_of_judge_top5_in_engine_top10"]["ci95"][1]), pct(k["recall_random_order"]))]
    if "inter_judge" in out:
        ij = out["inter_judge"]
        L += ["", "Two judges against each other, and the engine against each, on the %d pairs every judge read:" % ij["pairs_all_judges_read"], "", head[0] % "", head[1]]
        L += [row(n, a) for n, a in ij["judge_vs_judge"].items()]
        L += [row("engine vs " + n, a) for n, a in ij["engine_vs_judge"].items()]
    c = out["judge_cost"]
    L += ["", ("Made-up token counts, nothing was spent. " if out["mock"] else "") + "Judge cost: $%.3f for %d answers in %d requests (%d input and %d output tokens, at $%.2f and $%.2f per million; prices from %s)."
          % (c["usd"], c["answers"], c["requests"], tin, tout, p_in, p_out, PRICE_SOURCE)]
    if diffs:
        s = out["judge_self_consistency"]
        L += ["", "The judge against itself, %d pairs read twice: mean difference %.1f points, largest %d, same score %s, same word %s."
              % (s["pairs_read_twice"], s["mean_abs_difference"], s["max_difference"], pct(s["same_score"]), pct(s["same_band"]))]
    if out["mock"]:
        L += ["", "**STAND-IN JUDGE. Not a result.**"]
    text = "\n".join(L) + "\n"

    base = os.path.join(RESULTS, "results_%s%s%s" % (judge, tag(args.set), run))
    clean = lambda o: {k: clean(v) for k, v in o.items()} if isinstance(o, dict) else [clean(v) for v in o] if isinstance(o, list) else None if isinstance(o, float) and o != o else o
    with open(base + ".json", "w") as f: json.dump(clean(out), f, indent=1)
    with open(base + ".md", "w") as f: f.write(text)
    print(text)
    print("wrote %s.json and .md" % os.path.relpath(base))


if __name__ == "__main__":
    main()
