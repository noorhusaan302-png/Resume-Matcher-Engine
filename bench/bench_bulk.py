"""
bench_bulk.py - how fast does a bulk upload go?

    python bench/bench_bulk.py                                   # CPU build
    ENGINE=./engine_cuda ENGINE_FLAGS=--gpu python bench/bench_bulk.py   # GPU build

Adds 300 job posts that have never been seen (so nothing comes from the cache),
20 lines each, in one bulk request, and reports posts and lines per second.
"""
import json, os, random, shutil, subprocess, tempfile, time, urllib.request

ENGINE = os.environ.get("ENGINE", "./engine")
FLAGS = os.environ.get("ENGINE_FLAGS", "").split()
N = int(os.environ.get("POSTS", "300"))
PORT = 8097
BASE = "http://127.0.0.1:%d" % PORT
work = tempfile.mkdtemp(prefix="bulk_bench_")
rnd = random.Random(time.time())
WORDS = ("python java rust linux docker kubernetes sql postgres react typescript aws kafka redis testing services "
         "pipelines dashboards compilers networks storage security payments search mobile firmware models").split()


def post(i):
    tag = rnd.randrange(10 ** 9)                                  # makes every line new, so the cache cannot help
    req = "\n".join("- Experience building %s %s systems, project %d-%d" % (rnd.choice(WORDS), rnd.choice(WORDS), tag, k) for k in range(12))
    resp = "\n".join("- Design and test %s for %s, release %d-%d" % (rnd.choice(WORDS), rnd.choice(WORDS), tag, k) for k in range(8))
    return {"title": "Engineer Intern %d" % tag, "company": "Company %d" % i, "text": "Responsibilities\n%s\nRequirements\n%s\n" % (resp, req)}


def call(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    with urllib.request.urlopen(urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"}), timeout=600) as r:
        return json.loads(r.read().decode())


proc = subprocess.Popen([ENGINE, *FLAGS, "--serve", "--port", str(PORT), "--jobs", work + "/jobs.json", "--bulk-dir", work + "/bulk"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(300):
        try:
            urllib.request.urlopen(BASE + "/health", timeout=1)
            break
        except OSError:
            time.sleep(0.1)
    stats = call("/stats")
    posts = [post(i) for i in range(N)]
    t0 = time.time()
    r = call("/v1/bulk/jobs", {"jobs": posts})
    answered = time.time() - t0
    while True:
        s = call("/v1/bulk/" + r["id"])
        if s["state"] == "finished":
            break
        time.sleep(0.05)
    took = time.time() - t0
    print("%s %s | embeddings on: %s | %d posts, %d lines" % (ENGINE, " ".join(FLAGS), stats.get("embed_backend"), N, N * 20))
    print("answered in %.3f s | finished in %.2f s | %.1f posts/s | %.0f lines/s | done %d, failed %d"
          % (answered, took, N / took, N * 20 / took, s["done"], s["failed"]))
finally:
    proc.terminate()
    proc.wait()
    shutil.rmtree(work, ignore_errors=True)
