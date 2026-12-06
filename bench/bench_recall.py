"""
bench_recall.py - does retrieval find the right jobs? Keywords vs meaning vs both.

    python bench/bench_recall.py --jobs bench/jobs.json --resumes bench/resumes.json --out bench/recall.json
    python bench/bench_recall.py ... --weights "1:1,3:1"         # also try hybrid with other dense:keyword weights
    python bench/bench_recall.py ... --qdrant http://127.0.0.1:6333    # job vectors in Qdrant
    ENGINE=./engine_cuda ENGINE_FLAGS=--gpu python bench/bench_recall.py ...

jobs.json:    [{"id", "family", "track", "title", "company", "text"}, ...]
resumes.json: [{"id", "family", "track", "kind": "plain" | "hard", "text"}, ...]

The right answers come from the labels, not from a person reading results:
a job is a strong fit (grade 2) for a resume of the same family and track,
a partial fit (grade 1) for the same family and another track, else no fit (0).

For each way of retrieving it measures
  stage 1 (retrieval only): of the jobs that fit, how many are among the first
      K candidates (recall@K, K = 10, 30, 50), for any fit and for strong fits;
  end to end (after scoring, top 10, the usual candidate cap): recall@10 for any
      fit, nDCG@10 (gain 2^grade - 1) and the reciprocal rank of the first strong fit;
  seconds per match and searches sent to the vector store.
Means over all resumes, and split by plain / hard resumes and tech / non-tech families.

Starts its own engine in a temp folder (model files linked in), on --port, and
cleans up. The embedding cache is kept in --cache-dir, so a second run is fast.
Uses only the standard library.
"""
import argparse, json, math, os, shutil, subprocess, sys, tempfile, time, urllib.error, urllib.request

KS = (10, 30, 50)
TOP = 10

ap = argparse.ArgumentParser(description="Recall of keyword, dense and hybrid retrieval on a labelled set of jobs and resumes")
ap.add_argument("--jobs", default="bench/jobs.json")
ap.add_argument("--resumes", default="bench/resumes.json")
ap.add_argument("--out", default="", help="write every number to this JSON file")
ap.add_argument("--port", type=int, default=8094)
ap.add_argument("--weights", default="", help='extra hybrid runs with dense:keyword weights, e.g. "1:1,3:1"')
ap.add_argument("--score-all", action="store_true", help="also score every job with no retrieval cut (the ceiling for the top 10)")
ap.add_argument("--nontech", default="warehouse,driver,nursing,accounting", help="families counted as non-tech")
ap.add_argument("--cache-dir", default=".", help="folder that holds embed_cache.bin between runs (and the model files)")
ap.add_argument("--qdrant", default=os.environ.get("QDRANT", ""), help="keep job vectors in this Qdrant server")
args = ap.parse_args()

ENGINE = os.path.abspath(os.environ.get("ENGINE", "./engine"))
FLAGS = os.environ.get("ENGINE_FLAGS", "").split()
BASE = "http://127.0.0.1:%d" % args.port
NONTECH = set(f.strip() for f in args.nontech.split(",") if f.strip())


def die(msg):
    print("bench_recall: " + msg, file=sys.stderr)
    sys.exit(1)


def call(path, body=None):
    """One request. Any error the server reports stops the run: a number measured after one would be wrong."""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            reply = json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        die("%s answered %d: %s" % (path, e.code, e.read().decode(errors="replace")[:300]))
    except (OSError, ValueError) as e:
        die("%s failed: %s" % (path, e))
    if isinstance(reply, dict) and (reply.get("error") or reply.get("warning")):
        die("%s reported: %s" % (path, reply.get("error") or reply.get("warning")))
    return reply


def grade(resume, job):
    if resume["family"] != job["family"]:
        return 0
    return 2 if resume["track"] == job["track"] else 1


def recall(found_ids, grades, at_least):
    relevant = [j for j, g in grades.items() if g >= at_least]
    if not relevant:
        return None                                               # nothing to find: left out of the mean
    return sum(1 for j in relevant if j in found_ids) / len(relevant)


def ndcg(ranked_ids, grades):
    dcg = sum((2 ** grades.get(j, 0) - 1) / math.log2(i + 2) for i, j in enumerate(ranked_ids[:TOP]))
    best = sorted(grades.values(), reverse=True)[:TOP]
    ideal = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(best))
    return dcg / ideal if ideal > 0 else None


def mrr_strong(ranked_ids, grades):
    for i, j in enumerate(ranked_ids[:TOP]):
        if grades.get(j, 0) == 2:
            return 1.0 / (i + 1)
    return 0.0


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


for f in (args.jobs, args.resumes):
    if not os.path.exists(f):
        die("no such file: " + f)
jobs, resumes = json.load(open(args.jobs)), json.load(open(args.resumes))
for j in jobs:
    if not all(k in j for k in ("id", "family", "track", "title", "text")):
        die("a job needs id, family, track, title and text: " + json.dumps(j)[:120])
for r in resumes:
    if not all(k in r for k in ("id", "family", "track", "kind", "text")):
        die("a resume needs id, family, track, kind and text: " + json.dumps(r)[:120])
if not os.path.exists(ENGINE):
    die("no engine at %s (run: make engine)" % ENGINE)

# The ways of retrieving to compare: (label, fields added to the match request).
variants = [(m, {"retrieve": m}) for m in ("keyword", "dense", "hybrid")]
for pair in [p for p in args.weights.split(",") if p.strip()]:
    try:
        d, k = (float(x) for x in pair.split(":"))
    except ValueError:
        die('--weights takes pairs like "1:1,3:1", not ' + pair)
    variants.append(("hybrid %g:%g" % (d, k), {"retrieve": "hybrid", "dense_weight": d, "keyword_weight": k, "debug": True}))
# The ceiling of the scoring stage: no cut at all, every job goes on to scoring.
if args.score_all:
    variants.append(("no cut, every job scored", {"retrieve": "keyword", "candidates": len(jobs)}))

# The engine reads its model files and the embedding cache from the folder it runs in.
cache_dir = os.path.abspath(args.cache_dir)
work = tempfile.mkdtemp(prefix="recall_bench_")
for name in ("minilm.bin", "minilm_vocab.txt", "scorer.txt", "reranker.bin"):
    if os.path.exists(os.path.join(cache_dir, name)):
        os.symlink(os.path.realpath(os.path.join(cache_dir, name)), os.path.join(work, name))
os.symlink(os.path.join(cache_dir, "embed_cache.bin"), os.path.join(work, "embed_cache.bin"))   # written through the link
if not os.path.exists(os.path.join(work, "minilm.bin")):
    shutil.rmtree(work, ignore_errors=True)
    die("no minilm.bin in %s (run export_minilm.py there, or point --cache-dir at the folder that has it)" % cache_dir)

collection = "recall_bench_%d" % os.getpid()
store = ["--qdrant", args.qdrant, "--collection", collection] if args.qdrant else []
proc = subprocess.Popen([ENGINE, *FLAGS, "--serve", "--port", str(args.port), "--jobs", work + "/jobs.json", "--bulk-dir", work + "/bulk", *store],
                        cwd=work, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(600):
        if proc.poll() is not None:
            die("the engine stopped right after starting (is port %d taken? is Qdrant up?)" % args.port)
        try:
            urllib.request.urlopen(BASE + "/health", timeout=1)
            break
        except OSError:
            time.sleep(0.1)
    else:
        die("the engine did not answer on port %d" % args.port)
    stats = call("/stats")

    # Add the jobs. The server gives each its own id, so remember which is which.
    t0 = time.time()
    by_server_id = {}
    for j in jobs:
        made = call("/v1/jobs", {"title": j["title"], "company": j.get("company", ""), "text": j["text"]})
        if made["id"] in by_server_id:
            die("jobs %s and %s are the same post (same title, company and text)" % (by_server_id[made["id"]]["id"], j["id"]))
        by_server_id[made["id"]] = j
    print("%s %s | store %s | scoring %s | %d jobs added in %.0f s, %d resumes"
          % (os.path.basename(ENGINE), " ".join(FLAGS), stats["vector_store"], stats.get("scoring", "?"), len(jobs), time.time() - t0, len(resumes)),
          file=sys.stderr)

    for r in resumes:                                             # embed every resume once, so no variant pays for the model
        call("/v1/match", {"resume": r["text"], "top_k": 1, "llm": False})

    rows = {}                                                     # variant -> one row of measurements per resume
    for label, extra in variants:
        rows[label] = []
        for r in resumes:
            grades = {sid: grade(r, j) for sid, j in by_server_id.items()}
            row = {"resume": r["id"], "kind": r["kind"], "family": r["family"], "tech": r["family"] not in NONTECH}
            # Stage 1. The ranking does not depend on how many candidates are asked for,
            # so one request for the largest K gives the first 10 and 30 as well.
            s1 = call("/v1/match", dict(extra, resume=r["text"], candidates=max(KS), debug=True, top_k=1, llm=False))
            ids = s1["candidate_ids"]
            for k in KS:
                row["s1_any@%d" % k] = recall(set(ids[:k]), grades, 1)
                row["s1_strong@%d" % k] = recall(set(ids[:k]), grades, 2)
            row["candidates"] = [by_server_id[i]["id"] for i in ids if i in by_server_id]
            # End to end: what a normal request returns.
            e2e = call("/v1/match", dict(extra, resume=r["text"], top_k=TOP, llm=False))
            top = [m["id"] for m in e2e["jobs"]]
            row["e2e_recall@10"] = recall(set(top), grades, 1)
            row["e2e_ndcg@10"] = ndcg(top, grades)
            row["e2e_mrr_strong"] = mrr_strong(top, grades)
            row["seconds"] = e2e["seconds"]
            row["store_calls"] = e2e["store_calls"]
            row["jobs_scored"] = e2e["jobs_scored"]
            row["top"] = [by_server_id[i]["id"] for i in top if i in by_server_id]
            rows[label].append(row)
finally:
    proc.terminate()
    proc.wait()
    if args.qdrant:
        try:
            urllib.request.urlopen(urllib.request.Request(args.qdrant + "/collections/" + collection, method="DELETE"))
        except OSError:
            pass
    shutil.rmtree(work, ignore_errors=True)

METRICS = ["s1_any@%d" % k for k in KS] + ["s1_strong@%d" % k for k in KS] + \
          ["e2e_recall@10", "e2e_ndcg@10", "e2e_mrr_strong", "seconds", "store_calls", "jobs_scored"]
GROUPS = [("all", lambda x: True), ("plain", lambda x: x["kind"] == "plain"), ("hard", lambda x: x["kind"] == "hard"),
          ("tech", lambda x: x["tech"]), ("non-tech", lambda x: not x["tech"])]
summary = {}
for label, _ in variants:
    summary[label] = {}
    for group, keep in GROUPS:
        part = [x for x in rows[label] if keep(x)]
        summary[label][group] = dict({m: mean(x[m] for x in part) for m in METRICS}, resumes=len(part))


def cell(v, fmt="%.3f"):
    return "-" if v is None else fmt % v


print("\n%d jobs, %d resumes. Stage 1 = recall of the first K candidates; end to end = top %d after scoring.\n" % (len(jobs), len(resumes), TOP))
print("| retrieve | any@10 | any@30 | any@50 | strong@10 | strong@30 | strong@50 | e2e recall@10 | nDCG@10 | MRR strong | ms/match | store calls |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for label, _ in variants:
    a = summary[label]["all"]
    print("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
        label, cell(a["s1_any@10"]), cell(a["s1_any@30"]), cell(a["s1_any@50"]), cell(a["s1_strong@10"]), cell(a["s1_strong@30"]),
        cell(a["s1_strong@50"]), cell(a["e2e_recall@10"]), cell(a["e2e_ndcg@10"]), cell(a["e2e_mrr_strong"]),
        cell(a["seconds"] and a["seconds"] * 1000, "%.1f"), cell(a["store_calls"], "%.1f")))
print("\n| retrieve | resumes | n | any@10 | any@30 | strong@10 | strong@30 | e2e recall@10 | nDCG@10 | MRR strong |")
print("|---|---|---|---|---|---|---|---|---|---|")
for label, _ in variants:
    for group, _ in GROUPS[1:]:
        a = summary[label][group]
        if a["resumes"]:
            print("| %s | %s | %d | %s | %s | %s | %s | %s | %s | %s |" % (
                label, group, a["resumes"], cell(a["s1_any@10"]), cell(a["s1_any@30"]), cell(a["s1_strong@10"]), cell(a["s1_strong@30"]),
                cell(a["e2e_recall@10"]), cell(a["e2e_ndcg@10"]), cell(a["e2e_mrr_strong"])))

if args.out:
    with open(args.out, "w") as f:
        json.dump({"jobs": len(jobs), "resumes": len(resumes), "ks": list(KS), "top": TOP, "nontech_families": sorted(NONTECH),
                   "engine": {"vector_store": stats["vector_store"], "scoring": stats.get("scoring"), "embed_backend": stats.get("embed_backend")},
                   "variants": [label for label, _ in variants], "summary": summary, "per_resume": rows}, f, indent=1)
    print("\nwrote " + args.out, file=sys.stderr)
