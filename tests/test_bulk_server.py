"""
test_bulk_server.py - check bulk uploads against a real server.

    make engine
    python tests/test_bulk_server.py        # starts ./engine itself, on a spare port
    QDRANT=http://127.0.0.1:6333 python tests/test_bulk_server.py     # the same, with job vectors in Qdrant
    ENGINE=./engine_cuda ENGINE_FLAGS=--gpu python tests/test_bulk_server.py   # the GPU build

It adds 40 job posts in one request, matches 6 resumes in one request, makes the
vector store refuse writes to watch the retries, fills the failed list and sends
it round again, and kills the server in the middle of a batch to see it finish
after a restart. Uses only the standard library. Needs minilm.bin (export_minilm.py).
"""
import json, os, shutil, signal, subprocess, sys, tempfile, time, urllib.error, urllib.request

PORT = 8093
BASE = "http://127.0.0.1:%d" % PORT
failed = 0
work = tempfile.mkdtemp(prefix="bulk_e2e_")
proc = None
QDRANT = os.environ.get("QDRANT", "")
ENGINE = os.environ.get("ENGINE", "./engine")
FLAGS = os.environ.get("ENGINE_FLAGS", "").split()
STORE = ["--qdrant", QDRANT, "--collection", "bulk_test_%d" % os.getpid()] if QDRANT else []


def start(*extra):
    """Start the server with its job list and bulk journal in a scratch folder."""
    global proc
    proc = subprocess.Popen([ENGINE, *FLAGS, "--serve", "--port", str(PORT), "--jobs", work + "/jobs.json",
                             "--bulk-dir", work + "/bulk", "--bulk-backoff-ms", "150", *STORE, *extra],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(200):
        try:
            if urllib.request.urlopen(BASE + "/health", timeout=1).status == 200:
                return
        except OSError:
            time.sleep(0.1)
    raise SystemExit("the server did not start (is minilm.bin here? run: python scripts/export_minilm.py)")


def stop(hard=False):
    """hard=True is kill -9: the program gets no chance to tidy up."""
    global proc
    if proc:
        proc.send_signal(signal.SIGKILL if hard else signal.SIGTERM)
        proc.wait()
        proc = None


def call(path, body=None, method=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode() or "{}")


def check(name, ok, detail=""):
    global failed
    failed += not ok
    print(("PASS  " if ok else "FAIL  ") + name + ("  (" + str(detail) + ")" if detail else ""))


def wait_done(bid, timeout=300):
    t0 = time.time()
    s = {}
    while time.time() - t0 < timeout:
        code, s = call("/v1/bulk/" + bid)
        if code == 200 and s["state"] == "finished":
            return s
        time.sleep(0.1)
    return s


def fresh_journal():
    shutil.rmtree(work + "/bulk", ignore_errors=True)


ROLES = ["Backend", "Frontend", "Data", "Platform", "Security", "Mobile", "Embedded", "Machine Learning"]
SKILLS = ["Python", "Java", "C++", "Rust", "SQL", "PostgreSQL", "Docker", "Kubernetes", "React", "TypeScript",
          "AWS", "Linux", "Git", "Go", "Kafka", "Redis"]


def job(i):
    a, b, c = SKILLS[i % 16], SKILLS[(i * 3 + 1) % 16], SKILLS[(i * 5 + 2) % 16]
    return {"title": "%s Engineer Intern %d" % (ROLES[i % 8], i), "company": "Company %d" % i,
            "url": "https://example.com/jobs/%d" % i,
            "text": "About us\nCompany %d builds software for team %d.\nResponsibilities\n- Build and test services in %s\n"
                    "- Review code and write documentation for release %d\nRequirements\n- Experience with %s or %s\n"
                    "- Knowledge of %s and version control\nNice to have\n- Familiarity with %s in production\n"
                    "Benefits\n- Health insurance\n" % (i, i, a, i, a, b, c, b)}


RESUMES = [
    {"name": "Systems student", "resume": "Sam Systems\nLanguages: C++, Rust, Python, Linux, Git\n- Built a multithreaded HTTP proxy in C++ with caching.\n- Wrote integration tests and documentation."},
    {"name": "Web student", "resume": "Wendy Web\nSkills: React, TypeScript, SQL, Git\n- Built a React dashboard in TypeScript backed by PostgreSQL.\n- Reviewed code for a team of four."},
    {"name": "Data student", "resume": "Dana Data\nSkills: Python, SQL, PostgreSQL, Kafka\n- Built data pipelines in Python and SQL.\n- Tuned slow PostgreSQL queries."},
    {"name": "Cloud student", "resume": "Chris Cloud\nSkills: Go, Docker, Kubernetes, AWS, Linux\n- Deployed services on Kubernetes in AWS.\n- Wrote Go services and Docker images."},
    {"name": "Java student", "resume": "Jo Java\nSkills: Java, SQL, Redis, Git\n- Built REST services in Java with a Redis cache.\n- Wrote unit tests for every change."},
    "Pat Plain\nSkills: Python, Git\n- Wrote Python scripts and documentation.",
]

print("engine: %s %s   vector store: %s" % (ENGINE, " ".join(FLAGS), QDRANT or "built-in"))
try:
    # ------------------------------------------------------------ many job posts in one request
    start()
    jobs = [job(i) for i in range(40)]
    t0 = time.time()
    code, r = call("/v1/bulk/jobs", {"jobs": jobs})
    answered = time.time() - t0
    bid = r.get("id", "")
    check("POST /v1/bulk/jobs is accepted at once (202) with an id", code == 202 and r["total"] == 40 and not r["existing"],
          "answered in %.3f s" % answered)
    s = wait_done(bid)
    check("40 of 40 job posts added, none failed", s["done"] == 40 and s["failed"] == 0 and s["retries"] == 0,
          "%.1f s, %.1f posts/s" % (s["seconds"], s["per_second"]))
    code, lst = call("/v1/jobs")
    check("all 40 are in the job list", len(lst["data"]) == 40, len(lst["data"]))

    code, r2 = call("/v1/bulk/jobs", {"jobs": jobs})
    check("the same batch again: same id, nothing started twice", code == 202 and r2["id"] == bid and r2["existing"])
    code, lst = call("/v1/jobs")
    check("still 40 jobs", len(lst["data"]) == 40)

    # ------------------------------------------------------------ bad items fail on their own, with a reason
    mixed = [job(100), {"title": "No text here"}, job(101), "just a string",
             {"title": "Bad link", "text": "Requirements\n- Python", "url": "ftp://x"}, job(100)]
    code, r = call("/v1/bulk/jobs", {"jobs": mixed})
    s = wait_done(r["id"])
    why = {f["label"]: f["error"] for f in s["failed_items"]}
    check("good items go in, bad ones are listed with the reason, a repeat runs once",
          s["done"] == 2 and s["failed"] == 3 and s["duplicates"] == 1 and s["retries"] == 0, why)
    check("a bad item is not retried (trying again cannot help)", all(f["attempts"] == 1 for f in s["failed_items"]))

    # ------------------------------------------------------------ many resumes in one request
    code, r = call("/v1/bulk/match", {"resumes": RESUMES, "top_k": 3})
    mid = r.get("id", "")
    s = wait_done(mid)
    check("POST /v1/bulk/match: 6 of 6 resumes matched", code == 202 and s["done"] == 6 and s["failed"] == 0,
          "%.1f s" % s["seconds"])
    code, full = call("/v1/bulk/%s/items" % mid)
    by = {it["label"]: it["result"]["jobs"] for it in full["items"]}
    ok = all(len(v) == 3 and v[0]["fit"] >= v[1]["fit"] >= v[2]["fit"] for v in by.values())
    check("each resume gets its top 3 jobs, best first", ok)
    check("different resumes get different best jobs", by["Web student"][0]["id"] != by["Cloud student"][0]["id"],
          "web: %s / cloud: %s" % (by["Web student"][0]["title"], by["Cloud student"][0]["title"]))
    check("a resume sent as plain text is named by its first line", "Pat Plain" in by)

    code, lst = call("/v1/bulk")
    check("GET /v1/bulk lists the batches", code == 200 and len(lst["data"]) == 3)
    code, _ = call("/v1/bulk/000000000000")
    check("an unknown batch is a 404", code == 404)
    code, _ = call("/v1/bulk/jobs", {"jobs": []})
    check("an empty batch is refused", code == 400)
    code, _ = call("/v1/bulk/jobs", {"jobs": [job(i) for i in range(501)]})
    check("more than 500 items in one batch is refused", code == 400)
    stop()

    # ------------------------------------------------------------ the store refuses writes: retries
    fresh_journal()
    start("--fail-store", "5")
    code, r = call("/v1/bulk/jobs", {"jobs": [job(i) for i in range(200, 210)]})
    s = wait_done(r["id"])
    check("store refused 5 writes: all 10 posts still went in, after 5 retries",
          s["done"] == 10 and s["failed"] == 0 and s["retries"] == 5, "retries=%d" % s["retries"])
    code, full = call("/v1/bulk/%s/items" % r["id"])
    check("the items that were retried show 2 tries", sorted(it["attempts"] for it in full["items"]).count(2) == 5)
    stop()

    # ------------------------------------------------------------ the store stays down: failed list, then round again
    fresh_journal()
    start("--fail-store", "12", "--bulk-tries", "3")
    code, r = call("/v1/bulk/jobs", {"jobs": [job(i) for i in range(300, 304)]})
    fid = r["id"]
    s = wait_done(fid)
    check("store down for the whole batch: 4 items on the failed list after 3 tries each",
          s["done"] == 0 and s["failed"] == 4 and all(f["attempts"] == 3 for f in s["failed_items"]),
          s["failed_items"][0]["error"] if s["failed_items"] else "")
    code, lst = call("/v1/jobs")
    check("none of them were half added", not any(j["title"].endswith((" 300", " 301", " 302", " 303")) for j in lst["data"]))
    code, rr = call("/v1/bulk/%s/retry" % fid, {})               # the store is back by now (12 refusals used up)
    s = wait_done(fid)
    check("POST /v1/bulk/{id}/retry sends the failed ones round again: 4 of 4 done",
          rr.get("requeued") == 4 and s["done"] == 4 and s["failed"] == 0)
    stop()

    # ------------------------------------------------------------ killed in the middle of a batch
    fresh_journal()
    start()
    big = [job(i) for i in range(400, 460)]
    code, r = call("/v1/bulk/jobs", {"jobs": big})
    kid = r["id"]
    while True:
        code, s = call("/v1/bulk/" + kid)
        if s["done"] >= 15:
            break
        time.sleep(0.02)
    stop(hard=True)                                              # kill -9, mid-batch
    before = s["done"]
    start()                                                      # same folders
    code, s = call("/v1/bulk/" + kid)
    check("after kill -9 and a restart the batch is still known", code == 200 and s["total"] == 60,
          "%d were done when it was killed" % before)
    s = wait_done(kid)
    check("it finished the rest: 60 of 60 done, none lost", s["done"] == 60 and s["failed"] == 0)
    code, lst = call("/v1/jobs")
    titles = [j["title"] for j in lst["data"]]
    check("every one of the 60 posts is in the job list exactly once", all(titles.count(j["title"]) == 1 for j in big))
    stop()
finally:
    stop()
    shutil.rmtree(work, ignore_errors=True)

print("\n%s" % ("all passed" if not failed else "%d FAILED" % failed))
sys.exit(1 if failed else 0)
