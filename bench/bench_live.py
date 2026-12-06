"""
bench_live.py - how long does the live job list take: to load, and to match against?

    python tools/fetch_jobs.py                                   # writes data/live_jobs.json
    python bench/bench_live.py                                   # CPU build
    ENGINE=./engine_cuda ENGINE_FLAGS=--gpu python bench/bench_live.py

Starts its own engine with an empty job list and an empty embedding cache (the saved one is
moved aside for the run and put back), loads every job of
data/live_jobs.json (the way tools/fetch_jobs.py --push does), then matches 10 resumes from
bench/resumes.json with no filter and with the page's usual filters. Prints the load time and
the middle value of a match in milliseconds. OUT=file.json writes the numbers.
Needs minilm.bin. Only Python's standard library.
"""
import json, os, shutil, statistics, subprocess, sys, tempfile, time, urllib.request

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import fetch_jobs as fj

ENGINE = os.environ.get("ENGINE", "./engine")
FLAGS = os.environ.get("ENGINE_FLAGS", "").split()
LIVE = os.environ.get("LIVE", os.path.join(ROOT, "data", "live_jobs.json"))
PORT = 8102
BASE = "http://127.0.0.1:%d" % PORT
work = tempfile.mkdtemp(prefix="live_bench_")


def call(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode())


def main():
    jobs, at = fj.load_file(LIVE)
    with open(os.path.join(ROOT, "bench", "resumes.json")) as f:
        resumes = [r["text"] for r in json.load(f) if r["family"] in ("backend", "frontend", "mobile", "devops", "data", "ml", "security", "embedded")][:10]
    # The engine keeps embeddings in embed_cache.bin in the folder it runs in. It is moved aside for the
    # run, so every line really goes through the model, and put back afterwards.
    kept = os.path.exists("embed_cache.bin")
    if kept: os.replace("embed_cache.bin", "embed_cache.bin.before_bench")
    server = subprocess.Popen([ENGINE, *FLAGS, "--serve", "--port", str(PORT), "--jobs", work + "/jobs.json", "--bulk-dir", work + "/bulk"],
                              stdout=open(work + "/server.log", "w"), stderr=subprocess.STDOUT)
    try:
        for _ in range(600):
            try:
                urllib.request.urlopen(BASE + "/health", timeout=1)
                break
            except OSError:
                time.sleep(0.1)
        before = call("/stats")
        t0 = time.time()
        r = fj.push(BASE, jobs, at, log=lambda *a: None)
        load_s = time.time() - t0
        after = call("/stats")
        lines = after["texts_embedded"] - before["texts_embedded"] if "texts_embedded" in after else 0
        misses = after["embedding_cache"]["misses"] - before["embedding_cache"]["misses"]
        out = {"engine": (ENGINE + " " + " ".join(FLAGS)).strip(), "backend": after.get("embed_backend"), "jobs_in_file": len(jobs), "jobs_loaded": r["added"],
               "refused": r["failed"], "title_only": sum(1 for j in jobs if j.get("title_only")), "load_seconds": round(load_s, 1),
               "jobs_per_second": round(r["added"] / load_s, 1) if load_s else 0, "lines_embedded": misses or lines}
        modes = {"no filter": {}, "posted within 7 days, hide no-sponsorship": {"posted_within_hours": 168, "hide_no_sponsorship": True},
                 "software only, posted within 30 days": {"category": "software", "posted_within_hours": 720}}
        out["match_ms"] = {}
        for name, flt in modes.items():
            first, again, shown, hidden = [], [], [], []
            for text in resumes:
                body = dict({"resume": text, "top_k": 50, "llm": False}, **flt)
                m = call("/v1/match", body)
                first.append(m["seconds"] * 1000)
                m = call("/v1/match", body)                       # the resume's lines now come from the cache
                again.append(m["seconds"] * 1000)
                shown.append(len(m["jobs"])); hidden.append(m["jobs_hidden"])
            out["match_ms"][name] = {"first": round(statistics.median(first), 1), "again": round(statistics.median(again), 1),
                                     "jobs_shown": int(statistics.median(shown)), "jobs_hidden": int(statistics.median(hidden))}
        print(json.dumps(out, indent=1))
        if os.environ.get("OUT"):
            with open(os.environ["OUT"], "w") as f:
                json.dump(out, f, indent=1)
    finally:
        server.terminate()
        server.wait()
        if kept: os.replace("embed_cache.bin.before_bench", "embed_cache.bin")
        elif os.path.exists("embed_cache.bin"): os.remove("embed_cache.bin")
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
