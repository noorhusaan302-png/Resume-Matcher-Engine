"""
bench_rag.py - does the language model judge better when it reads only what the matcher retrieved?

Runs the second-opinion step twice on the same resumes and jobs with a real model in Ollama:
once the default way (the model reads the whole resume) and once with --llm-rag (the model reads
each requirement next to the one resume line the matcher found for it). Reports, for each way:

  - AUC: how well the model's score tells a job of the resume's own track from a job of another
    field (1.0 = always ranks the right job higher, 0.5 = a coin). The matcher's own fit is
    scored the same way, as the line to beat.
  - seconds per job, and how many answers failed or timed out
  - with --llm-rag: how many resume lines it cited and how many requirements it called not covered

    ollama serve &  ;  ollama pull qwen2.5:7b
    python bench/bench_rag.py                                        # CPU engine
    ENGINE=./engine_cuda ENGINE_FLAGS=--gpu MODELS=qwen2.5:7b,llama3.2:3b python bench/bench_rag.py

Data: bench/jobs.json and bench/resumes.json (made-up, in the repo). For every resume it loads six
jobs: two of the resume's own track (should score high) and four from two other fields (should
score low). The labels come from those families, not from a person reading the answers.
Needs minilm.bin. Only Python's standard library.  RESUMES=N limits how many resumes are used,
OUT=file.json writes every number.
"""
import json, os, shutil, statistics, subprocess, sys, tempfile, time, urllib.error, urllib.request

ENGINE = os.environ.get("ENGINE", "./engine")
FLAGS = os.environ.get("ENGINE_FLAGS", "").split()
OLLAMA = os.environ.get("OLLAMA", "http://127.0.0.1:11434")
MODELS = [m for m in os.environ.get("MODELS", "qwen2.5:7b").split(",") if m]
N_RESUMES = int(os.environ.get("RESUMES", "16"))
TIMEOUT = os.environ.get("LLM_TIMEOUT", "120")
PORT = 8101
BASE = "http://127.0.0.1:%d" % PORT
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SOFTWARE = ["backend", "frontend", "mobile", "devops", "data", "ml", "security", "embedded"]
work = tempfile.mkdtemp(prefix="rag_bench_")


def call(path, body=None, method=None, timeout=900):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method or ("POST" if data else "GET"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def start(*extra):
    p = subprocess.Popen([ENGINE, *FLAGS, "--serve", "--port", str(PORT), "--jobs", work + "/jobs.json", "--bulk-dir", work + "/bulk", *extra],
                         stdout=open(work + "/server.log", "a"), stderr=subprocess.STDOUT)
    for _ in range(600):
        if p.poll() is not None:
            raise SystemExit("the server stopped: " + open(work + "/server.log").read()[-400:])
        try:
            urllib.request.urlopen(BASE + "/health", timeout=1)
            return p
        except OSError:
            time.sleep(0.1)
    raise SystemExit("the server did not start")


def stop(p):
    p.terminate()
    p.wait()


def auc(pairs):
    """pairs: (score, label 0/1). The chance that a positive scores above a negative; ties count half."""
    pos = [s for s, y in pairs if y == 1]
    neg = [s for s, y in pairs if y == 0]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def pick_cases(jobs, resumes, n):
    """For each chosen resume: two jobs of its own track (label 1) and four from the next two software fields (label 0)."""
    by_track, by_family = {}, {}
    for j in jobs:
        by_track.setdefault((j["family"], j["track"]), []).append(j)
        by_family.setdefault(j["family"], []).append(j)
    soft = [r for r in resumes if r["family"] in SOFTWARE]
    # spread over the fields and over plain and hard resumes: one resume per track first, plain for one
    # track and hard for the next, then the rest
    tracks, order = [], []
    for r in soft:
        if (r["family"], r["track"]) not in tracks: tracks.append((r["family"], r["track"]))
    for i, t in enumerate(tracks):
        mine = [r for r in soft if (r["family"], r["track"]) == t]
        want = "plain" if i % 2 == 0 else "hard"
        order.append(next((r for r in mine if r["kind"] == want), mine[0]))
    order += [r for r in soft if r not in order]
    cases = []
    for r in order[:n]:
        i = SOFTWARE.index(r["family"])
        others = [SOFTWARE[(i + 3) % len(SOFTWARE)], SOFTWARE[(i + 5) % len(SOFTWARE)]]
        chosen = [(j, 1) for j in by_track[(r["family"], r["track"])][:2]] + [(j, 0) for f in others for j in by_family[f][:2]]
        cases.append((r, chosen))
    return cases


def run_mode(model, rag, cases):
    """One server, one mode. -> rows (one per resume and job) and the seconds the model took."""
    flags = ["--llm", OLLAMA, "--llm-model", model, "--llm-top", "6", "--llm-timeout", TIMEOUT] + (["--llm-rag"] if rag else [])
    server = start(*flags)
    rows, t_llm = [], 0.0
    try:
        for r, chosen in cases:
            for j in call("/v1/jobs")["data"]:
                call("/v1/jobs/" + j["id"], method="DELETE")
            label = {}
            for j, y in chosen:
                label[call("/v1/jobs", {"title": j["title"], "company": j["company"], "text": j["text"]})["id"]] = y
            m = call("/v1/match", {"resume": r["text"], "top_k": 6})
            t_llm += m["timing_ms"]["llm"] / 1000
            for job in m["jobs"]:
                v = job.get("llm") or {}
                rows.append({"resume": r["id"], "kind": r["kind"], "label": label[job["id"]], "fit": job["fit"], "ok": "score" in v and "error" not in v,
                             "score": v.get("score"), "cites": len(v.get("cites") or []), "gaps": len(v.get("gaps") or []), "error": v.get("error", "")})
            done = len(rows)
            print("    %-9s %3d of %d answers   %.0f s so far" % ("rag" if rag else "whole", done, len(cases) * 6, t_llm), flush=True)
    finally:
        stop(server)
    return rows, t_llm


def summarise(rows, t_llm):
    good = [x for x in rows if x["ok"]]
    out = {"answers": len(rows), "failed": len(rows) - len(good), "seconds_per_job": round(t_llm / max(1, len(rows)), 2),
           "auc_model": round(auc([(x["score"], x["label"]) for x in good]), 3), "auc_matcher": round(auc([(x["fit"], x["label"]) for x in rows]), 3),
           "auc_model_plain": round(auc([(x["score"], x["label"]) for x in good if x["kind"] == "plain"]), 3),
           "auc_model_hard": round(auc([(x["score"], x["label"]) for x in good if x["kind"] == "hard"]), 3),
           "mean_score_right_job": round(statistics.mean([x["score"] for x in good if x["label"] == 1] or [0]), 1),
           "mean_score_wrong_job": round(statistics.mean([x["score"] for x in good if x["label"] == 0] or [0]), 1),
           "cites_per_answer": round(statistics.mean([x["cites"] for x in good] or [0]), 2), "gaps_per_answer": round(statistics.mean([x["gaps"] for x in good] or [0]), 2)}
    return out


def main():
    with open(os.path.join(ROOT, "bench", "jobs.json")) as f: jobs = json.load(f)
    with open(os.path.join(ROOT, "bench", "resumes.json")) as f: resumes = json.load(f)
    cases = pick_cases(jobs, resumes, N_RESUMES)
    try:
        with urllib.request.urlopen(OLLAMA + "/api/tags", timeout=5) as r:
            have = [m["name"] for m in json.loads(r.read().decode()).get("models", [])]
    except (OSError, ValueError) as e:
        raise SystemExit("no Ollama server at %s (%s). Start one: ollama serve" % (OLLAMA, e))
    results = {"resumes": len(cases), "jobs_per_resume": 6, "engine": ENGINE + " " + " ".join(FLAGS), "models": {}}
    for model in MODELS:
        if model not in have and model + ":latest" not in have:
            print("skipping %s: Ollama does not have it (ollama pull %s)" % (model, model))
            continue
        print("%s: %d resumes x 6 jobs, twice" % (model, len(cases)), flush=True)
        whole_rows, whole_t = run_mode(model, False, cases)
        rag_rows, rag_t = run_mode(model, True, cases)
        results["models"][model] = {"whole_resume": summarise(whole_rows, whole_t), "rag": summarise(rag_rows, rag_t)}
    print()
    print("%-14s %-13s %9s %11s %9s %9s %8s %7s %7s" % ("model", "the model reads", "AUC", "matcher AUC", "plain", "hard", "s / job", "failed", "cites"))
    for model, r in results["models"].items():
        for name, key in (("whole resume", "whole_resume"), ("retrieved lines", "rag")):
            s = r[key]
            print("%-14s %-15s %9.3f %11.3f %9.3f %9.3f %8.2f %7d %7.2f" % (model, name, s["auc_model"], s["auc_matcher"], s["auc_model_plain"],
                                                                         s["auc_model_hard"], s["seconds_per_job"], s["failed"], s["cites_per_answer"]))
    if os.environ.get("OUT"):
        with open(os.environ["OUT"], "w") as f:
            json.dump(results, f, indent=1)
        print("\nwritten to " + os.environ["OUT"])
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
