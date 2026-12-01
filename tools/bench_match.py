"""
bench_match.py - where does the time of one match go?

    python tools/bench_match.py                                          # CPU build
    ENGINE=./engine_cuda ENGINE_FLAGS=--gpu python tools/bench_match.py  # GPU build
    QDRANT=http://127.0.0.1:6333 python tools/bench_match.py             # job vectors in Qdrant
    ENGINE_FLAGS=--reranker python tools/bench_match.py                  # with the reranker stage

Loads 400 job posts (8,000 lines), then matches 10 resumes of 25 lines each,
twice: once new (every line goes through the model) and once again (every line
comes from the cache). Prints the middle value of each step in milliseconds.
"""
import json, os, random, shutil, statistics, subprocess, tempfile, time, urllib.request

ENGINE = os.environ.get("ENGINE", "./engine")
FLAGS = os.environ.get("ENGINE_FLAGS", "").split()
QDRANT = os.environ.get("QDRANT", "")
N_JOBS = int(os.environ.get("JOBS", "400"))
N_RESUMES = int(os.environ.get("RESUMES", "10"))
PORT = 8098
BASE = "http://127.0.0.1:%d" % PORT
work = tempfile.mkdtemp(prefix="match_bench_")
WORDS = ("python java rust linux docker kubernetes sql postgres react typescript aws kafka redis testing services "
         "pipelines dashboards compilers networks storage security payments search mobile firmware models").split()
jobs_rnd = random.Random(7)                                       # the same posts every run, so a second run loads from the cache
resume_rnd = random.Random(time.time())                           # new resumes every run


def post(i):
    req = "\n".join("- Experience building %s %s systems for team %d-%d" % (jobs_rnd.choice(WORDS), jobs_rnd.choice(WORDS), i, k) for k in range(12))
    resp = "\n".join("- Design and test %s for %s in group %d-%d" % (jobs_rnd.choice(WORDS), jobs_rnd.choice(WORDS), i, k) for k in range(8))
    return {"title": "Engineer Intern %d" % i, "company": "Company %d" % i, "text": "Responsibilities\n%s\nRequirements\n%s\n" % (resp, req)}


def resume(i):
    tag = resume_rnd.randrange(10 ** 9)
    skills = ", ".join(resume_rnd.sample(WORDS, 8))
    lines = "\n".join("- Built %s %s used by %d people, version %d" % (resume_rnd.choice(WORDS), resume_rnd.choice(WORDS), tag % 997 + k, tag + k) for k in range(23))
    return "Student %d\nSkills: %s\n%s\n" % (tag, skills, lines)


def call(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    with urllib.request.urlopen(urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"}), timeout=900) as r:
        return json.loads(r.read().decode())


store = ["--qdrant", QDRANT, "--collection", "match_bench_%d" % os.getpid()] if QDRANT else []
proc = subprocess.Popen([ENGINE, *FLAGS, "--serve", "--port", str(PORT), "--jobs", work + "/jobs.json", "--bulk-dir", work + "/bulk", *store],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(300):
        try:
            urllib.request.urlopen(BASE + "/health", timeout=1)
            break
        except OSError:
            time.sleep(0.1)
    stats = call("/stats")
    t0 = time.time()
    r = call("/v1/bulk/jobs", {"jobs": [post(i) for i in range(N_JOBS)]})
    while call("/v1/bulk/" + r["id"])["state"] != "finished":
        time.sleep(0.2)
    print("%s %s | embeddings on %s | store %s | reranker %s | %d jobs loaded in %.0f s"
          % (ENGINE, " ".join(FLAGS), stats["embed_backend"], stats["vector_store"], "on" if stats["reranker"] else "off", N_JOBS, time.time() - t0))

    resumes = [resume(i) for i in range(N_RESUMES)]
    rows = {"new": [], "again": []}
    for text in resumes:
        rows["new"].append(call("/v1/match", {"resume": text, "top_k": 10}))
    for text in resumes:
        rows["again"].append(call("/v1/match", {"resume": text, "top_k": 10}))
    m = rows["new"][0]
    print("each match: %d resume lines, %d of %d jobs scored after search" % (m["resume_lines"], m["jobs_scored"], m["jobs_total"]))
    print("%-22s %9s %9s %9s %9s %9s %9s" % ("middle value, ms", "embed", "keywords", "search", "rerank", "score", "total"))
    for name, label in (("new", "new resume"), ("again", "same resume again")):
        mid = lambda key: statistics.median(x["timing_ms"][key] for x in rows[name])
        total = statistics.median(x["seconds"] * 1000 for x in rows[name])
        print("%-22s %9.1f %9.1f %9.1f %9.1f %9.1f %9.1f" % (label, mid("embed"), mid("keyword"), mid("search"), mid("rerank"), mid("score"), total))
finally:
    proc.terminate()
    proc.wait()
    if QDRANT:
        try:
            urllib.request.urlopen(urllib.request.Request(QDRANT + "/collections/match_bench_%d" % os.getpid(), method="DELETE"))
        except OSError:
            pass
    shutil.rmtree(work, ignore_errors=True)
