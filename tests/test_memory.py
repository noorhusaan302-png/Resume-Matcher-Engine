"""
Memory: a job that is already loaded is not built a second time, and loading the same list again
does not grow the process.

    make engine
    python tests/test_memory.py

The online copy loads the whole internship list again every few hours. Most of it has not changed.
Checks that such a job is left alone (the model and the cache are not asked again), that a change
to the facts around a job (its location) still arrives, that matching gives the same numbers before
and after, that all of it survives a restart, and (on Linux) that sending a list three times costs
no more memory than sending it once. Needs minilm.bin. Only Python's standard library.
"""
import json, os, shutil, signal, subprocess, sys, tempfile, time, urllib.request

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ENGINE = os.environ.get("ENGINE", "./engine")
PORT = 8094
BASE = "http://127.0.0.1:%d" % PORT
failed = 0
work = tempfile.mkdtemp(prefix="memory_")
state = os.path.join(work, "state")
proc = None


def check(name, ok, detail=""):
    global failed
    print("%-4s %s%s" % ("ok" if ok else "FAIL", name, ("   [" + str(detail)[:300] + "]") if not ok else ""))
    if not ok:
        failed += 1


def start(*extra):
    global proc
    proc = subprocess.Popen([ENGINE, "--serve", "--port", str(PORT), "--state", state, *extra],
                            stdout=open(os.path.join(work, "log"), "a"), stderr=subprocess.STDOUT, cwd=ROOT)
    for _ in range(300):
        try:
            if urllib.request.urlopen(BASE + "/health", timeout=1).status == 200:
                return
        except OSError:
            time.sleep(0.1)
    raise SystemExit("the server did not start (is minilm.bin here? run: python scripts/export_minilm.py)")


def stop():
    global proc
    if proc:
        proc.send_signal(signal.SIGTERM)
        proc.wait()
        proc = None


def call(path, body=None):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode() or "{}")


def cache():
    c = call("/stats")[1]["embedding_cache"]
    return c["hits"], c["misses"]


def rss_kb():
    """Resident memory of the server, or None where /proc is not there (a Mac)."""
    try:
        for line in open("/proc/%d/status" % proc.pid):
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def fits():
    code, r = call("/v1/match", dict(resume=RESUME, top_k=10, threshold=0))
    return [(j["id"], j["fit"], j["matched"], j["total"]) for j in r.get("jobs", [])] if code == 200 else code


def wait_for(batch):
    for _ in range(3000):
        st = call("/v1/bulk/" + batch)[1]
        if st.get("state") == "finished":
            return st
        time.sleep(0.1)
    return {}


RESUME = "Alex Kim\n\nSkills\nPython, SQL, Linux, Docker\n\nProjects\n- Built a Flask API with PostgreSQL\n- Wrote a C log parser\n"
JOB = dict(title="Backend Intern", company="Acme", url="https://example.com/a", location="Austin, TX",
           text="Requirements\n- Python and SQL\n- Experience with REST APIs\n- Familiar with Linux and Docker\n"
                "Responsibilities\n- Build backend services\n- Write tests for new features\n")
OTHER = dict(title="Data Intern", company="Birch", url="https://example.com/b",
             text="Requirements\n- SQL and Excel\n- Statistics coursework\nResponsibilities\n- Build weekly reports\n")
WORDS = ["Python", "SQL", "Linux", "Docker", "REST APIs", "Java", "C++", "Kubernetes", "PostgreSQL", "Git", "testing", "React"]


def many(n):
    """n different job posts, each with a dozen lines no other has."""
    jobs = []
    for i in range(n):
        lines = ["- Team %d needs %s and %s for project number %d" % (i, WORDS[(i + k) % 12], WORDS[(i + 2 * k + 1) % 12], k) for k in range(12)]
        jobs.append(dict(title="Engineer Intern %d" % i, company="Company %d" % i, url="https://example.com/%d" % i,
                         text="Requirements\n" + "\n".join(lines[:6]) + "\nResponsibilities\n" + "\n".join(lines[6:]) + "\n"))
    return jobs


try:
    start()
    code, first = call("/v1/jobs", JOB)
    call("/v1/jobs", OTHER)
    before = cache()
    n_jobs = call("/stats")[1]["jobs"]
    fit0 = fits()
    after_match = cache()                               # the match looks the resume's lines up; a job must not
    check("a job is added and matched", code == 200 and n_jobs == 2 and isinstance(fit0, list) and len(fit0) == 2, (code, n_jobs, fit0))
    check("its first load asked the model for every line", before[1] >= 5, before)

    code, again = call("/v1/jobs", JOB)
    check("the same job again is accepted and is the same job", code == 200 and again.get("id") == first.get("id"), again)
    check("...without asking the model or the cache for its lines a second time", cache() == after_match, (after_match, cache()))
    check("...and without becoming a second job", call("/stats")[1]["jobs"] == 2)
    check("...and it reports the same requirement lines", again.get("requirements") == first.get("requirements"))

    moved = dict(JOB, location="Denver, CO", url="https://example.com/a2")
    code, m = call("/v1/jobs", moved)
    listed = [j for j in call("/v1/jobs")[1]["data"] if j["id"] == first["id"]]
    check("the same text with a new location and link keeps its id and takes the new facts",
          code == 200 and m.get("id") == first["id"] and len(listed) == 1 and listed[0].get("location") == "Denver, CO"
          and listed[0].get("url") == "https://example.com/a2", listed)
    check("...still without embedding anything again", cache() == after_match, (after_match, cache()))
    check("matching gives the same numbers as before", fits() == fit0, (fit0, fits()))
    saved = json.load(open(os.path.join(state, "jobs.json")))
    check("the new facts are in the saved file", any(j.get("location") == "Denver, CO" for j in saved), [j.get("location") for j in saved])

    changed = dict(JOB, text=JOB["text"] + "- Comfortable with Git\n")
    code, c = call("/v1/jobs", changed)
    check("a job whose text changed is a new job and is embedded", code == 200 and c.get("id") != first["id"] and cache()[1] > after_match[1], (c.get("id"), cache()))
    stop()

    start()
    check("after a restart the jobs are back", call("/stats")[1]["jobs"] == 3)
    back = [f for f in fits() if f[0] != c["id"]]
    check("...and score the same (the saved embeddings are the ones in use)", sorted(back) == sorted(fit0), (fit0, back))

    # The same list three times. The second and third must cost nothing to speak of.
    jobs = many(150)
    ids = []
    for i in range(0, len(jobs), 50):
        code, r = call("/v1/bulk/jobs", dict(jobs=jobs[i:i + 50]))
        ids.append(r.get("id"))
    done = [wait_for(b) for b in ids]
    check("150 jobs load in batches", all(d.get("done") == 50 for d in done), done)
    fits()                                              # one match, so what a match builds is counted in "once"
    once_cache, once_rss = cache(), rss_kb()
    fit1 = fits()
    for n in range(2):
        # One fact differs each time, so the batch is a new one and every job in it is offered again: what is
        # measured is jobs arriving at a server that already holds them, as on the online copy every few hours.
        ids = [call("/v1/bulk/jobs", dict(jobs=[dict(j, source="again %d" % n) for j in jobs[i:i + 50]]))[1].get("id") for i in range(0, 150, 50)]
        done = [wait_for(b) for b in ids]
    check("the same 150 again (with one fact changed) are all accepted", all(d.get("done") == 50 for d in done), done)
    check("...and not one of their lines went to the model again", cache()[1] == once_cache[1], (once_cache, cache()))
    check("...and there are still 153 jobs", call("/stats")[1]["jobs"] == 153)
    check("...and matching is unchanged", fits() == fit1)
    rss = rss_kb()
    if once_rss is None:
        print("skip the server's memory after loading the list again (no /proc here)")
    else:
        check("the server is no bigger after the list was sent three times than after once (within 8 MB)",
              rss - once_rss < 8 * 1024, "%d kB -> %d kB" % (once_rss, rss))
finally:
    stop()
    shutil.rmtree(work, ignore_errors=True)

print("\n%s" % ("all passed" if not failed else "%d FAILED" % failed))
sys.exit(1 if failed else 0)
