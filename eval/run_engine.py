"""
run_engine.py - the engine's own score for every pair of the evaluation set.

    make engine
    python eval/run_engine.py                                    # CPU engine, the small set (96 pairs)
    python eval/run_engine.py large                              # the large set (eval/data/pairs_large.jsonl)
    python eval/run_engine.py large v2                           # the same, written to engine_scores_large_v2.jsonl
    ENGINE=./engine_cuda ENGINE_FLAGS=--gpu python eval/run_engine.py
    ENGINE_FLAGS=--no-rules python eval/run_engine.py large norules   # without the must-have and years rules

Starts its own engine in an empty folder, adds the jobs, matches every resume against all of them and
writes one line per pair to eval/results/engine_scores.jsonl: the fit, the word the page would put next
to it, and the "missing keywords" row. A resume is only matched against the jobs it is paired with (the
others are left out with "exclude") and nothing is cut before scoring (candidates = every job), so a
pair's score does not depend on the other jobs. Also writes eval/results/engine_run.json: what was run
and how long it took on this machine, with nothing in the embedding cache.

Needs minilm.bin (python scripts/export_minilm.py). Only Python's standard library.
"""
import json, os, platform, shutil, statistics, subprocess, sys, tempfile, time, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, ROOT, band, engine_scores, load_dataset, tag, write_jsonl

ENGINE = os.path.abspath(os.environ.get("ENGINE", os.path.join(ROOT, "engine")))
FLAGS = os.environ.get("ENGINE_FLAGS", "").split()
PORT = int(os.environ.get("PORT", "8102"))
BASE = "http://127.0.0.1:%d" % PORT
TODAY = 202612


def call(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read().decode())


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "small"
    run_tag = "_" + sys.argv[2] if len(sys.argv) > 2 else ""          # a second word names this run: the published files stay as they are
    ENGINE_SCORES = engine_scores(which)[:-len(".jsonl")] + run_tag + ".jsonl"
    resumes, jobs, pairs = load_dataset(which)
    if not os.path.exists(ENGINE):
        raise SystemExit("no engine at %s (run: make engine)" % ENGINE)
    if not os.path.exists(os.path.join(ROOT, "minilm.bin")):
        raise SystemExit("no minilm.bin in the repo folder (run: python scripts/export_minilm.py)")
    # The engine reads its model files from the folder it runs in. An empty folder also means an empty
    # embedding cache, so the times below are for texts seen for the first time.
    work = tempfile.mkdtemp(prefix="eval_engine_")
    for name in ("minilm.bin", "minilm_vocab.txt", "scorer.txt"):
        if os.path.exists(os.path.join(ROOT, name)):
            os.symlink(os.path.join(ROOT, name), os.path.join(work, name))
    proc = subprocess.Popen([ENGINE, *FLAGS, "--serve", "--port", str(PORT), "--jobs", work + "/jobs.json", "--bulk-dir", work + "/bulk"],
                            cwd=work, stdout=open(work + "/server.log", "w"), stderr=subprocess.STDOUT)
    try:
        for _ in range(600):
            if proc.poll() is not None:
                raise SystemExit("the engine stopped right after starting: " + open(work + "/server.log").read()[-400:])
            try:
                urllib.request.urlopen(BASE + "/health", timeout=1)
                break
            except OSError:
                time.sleep(0.1)
        else:
            raise SystemExit("the engine did not answer on port %d" % PORT)
        stats = call("/stats")

        t0 = time.time()
        ours = {}                                                 # the server's job id -> our id
        for j in jobs.values():
            ours[call("/v1/jobs", {"title": j["title"], "company": j.get("company", ""), "text": j["text"]})["id"]] = j["id"]
        t_jobs = time.time() - t0
        if len(ours) != len(jobs):
            raise SystemExit("two jobs of the set are the same post")

        scored, first, again = {}, [], []
        theirs = {v: k for k, v in ours.items()}
        for r in resumes.values():
            wanted = {p["job"] for p in pairs if p["resume"] == r["id"]}
            if len(wanted) > 50: raise SystemExit("%s is paired with more than 50 jobs, the most one match returns" % r["id"])
            # "today": what "present" means in a resume's dates. Fixed to the month the set was written and judged,
            # so the scores come out the same in any later month. An engine from before the years rule ignores it.
            body = {"resume": r["text"], "top_k": 50, "candidates": len(jobs), "llm": False, "today": TODAY,
                    "exclude": [theirs[j] for j in jobs if j not in wanted]}
            m = call("/v1/match", body)
            first.append(m["timing_ms"])
            again.append(call("/v1/match", body)["timing_ms"])        # the same resume again: its lines come from the cache
            for job in m["jobs"]:
                scored[(r["id"], ours[job["id"]])] = job
    finally:
        proc.terminate()
        proc.wait()
        shutil.rmtree(work, ignore_errors=True)

    rows = []
    for p in pairs:
        job = scored.get((p["resume"], p["job"]))
        if job is None:
            raise SystemExit("the engine gave no score for " + p["id"])
        rows.append({"pair": p["id"], "resume": p["resume"], "job": p["job"], "fit": job["fit"], "band": band(job["fit"]),
                     "matched": job["matched"], "total": job["total"], "skills_missing": job["skills_missing"],
                     "keywords_missing": job["keywords_missing"], "keywords_weak": job["keywords_weak"]})
        if "fit_lines" in job:                                    # what the must-have and years rules did (fit_rules.h)
            rows[-1].update({"fit_lines": job["fit_lines"], "must_have_missing": job["must_have_missing"],
                             "years_asked": job["years_asked"], "years_shown": job["years_shown"]})
    write_jsonl(ENGINE_SCORES, rows)

    total = lambda t: sum(v for k, v in t.items() if k != "llm")
    mid = lambda xs: round(statistics.median(xs), 1)
    run = {"engine": os.path.basename(ENGINE) + (" " + " ".join(FLAGS) if FLAGS else ""), "backend": stats.get("backend"),
           "scoring": stats.get("scoring"), "vector_store": stats.get("vector_store"),
           "machine": "%s, %d cores" % (platform.machine(), os.cpu_count() or 0),
           "jobs": len(jobs), "resumes": len(resumes), "pairs": len(rows),
           "add_jobs_seconds": round(t_jobs, 1),
           "match_ms_new_resume_median": mid([total(t) for t in first]), "embed_ms_new_resume_median": mid([t["embed"] for t in first]),
           "match_ms_same_resume_again_median": mid([total(t) for t in again])}
    with open(os.path.join(RESULTS, "engine_run%s%s.json" % (tag(which), run_tag)), "w") as f:
        json.dump(run, f, indent=1)
    print("%d pairs scored (%d resumes, %d jobs), scoring %s, backend %s" % (len(rows), len(resumes), len(jobs), run["scoring"], run["backend"]))
    print("bands: " + ", ".join("%s %d" % (b, sum(r["band"] == b for r in rows)) for b in ("strong", "fair", "partial", "weak")))
    print("adding the %d jobs: %.1f s.  One match, middle value: %.0f ms for a new resume (%.0f ms of it the model), %.0f ms for the same resume again"
          % (len(jobs), t_jobs, run["match_ms_new_resume_median"], run["embed_ms_new_resume_median"], run["match_ms_same_resume_again_median"]))
    print("wrote " + os.path.relpath(ENGINE_SCORES, ROOT))


if __name__ == "__main__":
    main()
