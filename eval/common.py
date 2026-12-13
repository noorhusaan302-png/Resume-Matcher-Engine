"""
common.py - what the three evaluation scripts share: where the files are, how the test pairs are read,
and the word the page puts next to a score.
"""
import json, math, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")
CACHE = os.path.join(HERE, "cache")
ENGINE_SCORES = os.path.join(RESULTS, "engine_scores.jsonl")


def tag(name):
    """The two sets: "small" (96 pairs, pairs.jsonl) and "large" (pairs_large.jsonl). Files of the large one carry its name."""
    return "" if name == "small" else "_" + name


def engine_scores(name):
    return os.path.join(RESULTS, "engine_scores%s.jsonl" % tag(name))

# The same bars as demo.html (MATCH_AT, STRONG_AT, NEAR), on the score as the page shows it.
BANDS = ["weak", "partial", "fair", "strong"]


def band(fit):
    """fit is 0..1. -> "strong" from 70%, "fair" from 50%, "partial" from 35%, else "weak"."""
    f = math.floor(fit * 100 + 0.5) / 100                       # Math.round, as the page does it
    return "strong" if f >= 0.70 else "fair" if f >= 0.50 else "partial" if f >= 0.35 else "weak"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(path + ".tmp", path)


def load_dataset(name="small"):
    """-> (resumes by id, jobs by id, pairs). An id that is not in eval/data is looked up in the recall bench."""
    resumes = {r["id"]: r for r in read_jsonl(os.path.join(DATA, "resumes.jsonl"))}
    jobs = {j["id"]: j for j in read_jsonl(os.path.join(DATA, "jobs.jsonl"))}
    pairs = read_jsonl(os.path.join(DATA, "pairs%s.jsonl" % tag(name)))
    bench_r = bench_j = None
    for p in pairs:
        if p["resume"] not in resumes:
            if bench_r is None:
                with open(os.path.join(ROOT, "bench", "resumes.json"), encoding="utf-8") as f:
                    bench_r = {r["id"]: r for r in json.load(f)}
            resumes[p["resume"]] = bench_r[p["resume"]]
        if p["job"] not in jobs:
            if bench_j is None:
                with open(os.path.join(ROOT, "bench", "jobs.json"), encoding="utf-8") as f:
                    bench_j = {j["id"]: j for j in json.load(f)}
            jobs[p["job"]] = bench_j[p["job"]]
    used_r, used_j = {p["resume"] for p in pairs}, {p["job"] for p in pairs}
    if len({p["id"] for p in pairs}) != len(pairs):
        raise SystemExit("the pairs file has the same pair id twice")
    return {k: v for k, v in resumes.items() if k in used_r}, {k: v for k, v in jobs.items() if k in used_j}, pairs
