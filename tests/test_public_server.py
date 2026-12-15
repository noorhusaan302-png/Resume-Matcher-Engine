"""
Checks --public, the mode for a server anyone on the internet can reach: matching works for every visitor,
and nothing a visitor sends can change what the next visitor sees or leave a resume on the server.

    make engine
    python tests/test_public_server.py

Starts ./engine on its own port with its own job file. Needs minilm.bin (python scripts/export_minilm.py).
Only Python's standard library.
"""
import json, os, shutil, signal, subprocess, sys, tempfile, time, urllib.error, urllib.request

ENGINE = os.environ.get("ENGINE", "./engine")
PORT = 8099
BASE = "http://127.0.0.1:%d" % PORT
TOKEN = "test-token-0123456789abcdef"
failed = 0
work = tempfile.mkdtemp(prefix="public_e2e_")
proc = None


def call(path, body=None, method=None, token=None):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["X-Admin-Token"] = token
    req = urllib.request.Request(BASE + path, data=data, method=method or ("POST" if data else "GET"), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            raw = r.read().decode()
            return r.status, (json.loads(raw) if raw.startswith(("{", "[")) else raw)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode() or "{}")


def check(name, ok, detail=""):
    global failed
    print("%-4s %s%s" % ("ok" if ok else "FAIL", name, ("   [" + str(detail) + "]") if detail and not ok else ""))
    if not ok:
        failed += 1


def start(public, token=TOKEN):
    global proc
    env = dict(os.environ)
    env.pop("RME_ADMIN_TOKEN", None)
    if token:
        env["RME_ADMIN_TOKEN"] = token
    args = [ENGINE, "--serve", "--port", str(PORT), "--jobs", work + "/jobs.json", "--bulk-dir", work + "/bulk"]
    if public:
        args.append("--public")
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    for _ in range(300):
        if proc.poll() is not None:
            raise SystemExit("the server stopped: " + proc.stdout.read()[-300:])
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
        out = proc.communicate()[0] if proc.stdout else (proc.wait() and "") or ""
        proc = None
        return out
    return ""


RESUME = """Sam Rivera
Skills
C++, Python, CUDA, Linux, SQL
Projects
- Wrote a transformer inference engine in C++ with CUDA kernels
- Built an HTTP caching proxy in C with a thread pool and an LRU cache
"""
JOB = {"title": "Systems Intern", "company": "Acme", "url": "https://example.com/job",
       "text": "Requirements\n- Experience with C++ and Linux\n- Comfortable with CUDA or GPU programming\n- Python for tests"}


try:
    # ---- an ordinary server first: the same requests all work, so a refusal later is --public's doing
    start(public=False)
    st, s = call("/stats")
    check("without --public, /stats says public false", st == 200 and s.get("public") is False, s)
    st, j = call("/v1/jobs", JOB)
    check("without --public, anyone can add a job", st == 200 and j.get("id"), (st, j))
    stop()

    # ---- the public server, on the same job file (one job saved)
    start(public=True)
    st, s = call("/stats")
    check("/stats says public true", st == 200 and s.get("public") is True, s)
    st, page = call("/")
    check("the page loads", st == 200 and "<html" in page.lower())

    st, r = call("/v1/match", {"resume": RESUME, "top_k": 5})
    check("matching works", st == 200 and len(r.get("jobs", [])) == 1 and r["jobs"][0]["title"] == "Systems Intern", (st, r))
    st, r = call("/v1/parse", {"resume": RESUME})
    check("reading a resume works", st == 200 and r.get("name") == "Sam Rivera", (st, r))
    st, r = call("/v1/jobs")
    check("listing the jobs works", st == 200 and len(r.get("data", [])) == 1, (st, r))
    job_id = r["data"][0]["id"]
    st, r = call("/v1/bulk")
    check("the batch list can be read (the page shows the job list loading)", st == 200 and "data" in r, (st, r))

    refused = [
        ("adding a job", "/v1/jobs", JOB, None),
        ("removing a job", "/v1/jobs/" + job_id, None, "DELETE"),
        ("a bulk job upload", "/v1/bulk/jobs", {"jobs": [JOB]}, None),
        ("a bulk resume upload (resumes would be kept on the server)", "/v1/bulk/match", {"resumes": [{"name": "a", "resume": RESUME}]}, None),
        ("a batch's items", "/v1/bulk/abc/items", None, "GET"),
        ("a retry", "/v1/bulk/abc/retry", {}, None),
        ("GPT-2", "/v1/completions", {"prompt": "hi"}, None),
    ]
    for name, path, body, method in refused:
        st, r = call(path, body, method)
        check("refused: " + name, st == 403 and "public demo" in r.get("error", {}).get("message", ""), (st, r))
        st, r = call(path, body, method, token="wrong-token-0123456789abcdef")
        check("refused with a wrong token: " + name, st == 403, (st, r))
        st, r = call(path, body, method, token="")
        check("refused with an empty token: " + name, st == 403, (st, r))

    st, r = call("/v1/jobs")
    check("after all that, the job list is unchanged", st == 200 and [j["id"] for j in r.get("data", [])] == [job_id], (st, r))

    # the helper's secret still writes (this is how --live keeps the list full on a public server)
    st, j = call("/v1/jobs", dict(JOB, title="Second Intern"), token=TOKEN)
    check("the right token can add a job", st == 200 and j.get("id"), (st, j))
    st, r = call("/v1/jobs/" + j["id"], method="DELETE", token=TOKEN)
    check("the right token can remove it again", st == 200, (st, r))
    st, r = call("/v1/bulk/jobs", {"jobs": [dict(JOB, title="Third Intern")]}, token=" " + TOKEN + " ")
    check("the right token, with spaces around it, can start a bulk job upload", st in (200, 202), (st, r))
    out = stop()
    check("the startup lines say public is on", "public:         on" in out, out[-400:])

    # ---- no token given: the server makes one up, and nobody outside knows it
    start(public=True, token=None)
    st, r = call("/v1/jobs", JOB, token=TOKEN)
    check("with a made-up token, an old token does not work", st == 403, (st, r))
    stop()

    # ---- --public --live: the helper is let in with the made-up token, visitors still are not.
    # The "ready-made list" is a small file served from here, standing in for the one the repo publishes.
    import functools, http.server, threading
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
    import fetch_jobs as fj
    now = int(time.time())
    ready = [dict(JOB, title="Listed Intern %d" % i, company="Listed Co %d" % i, url="https://example.com/%d" % i,
                  location="Fairfax, VA", source="SimplifyJobs", category="software", posted=now - 3600, fetched=now,
                  no_sponsorship=False, citizen_only=False, title_only=False) for i in range(12)]
    site = os.path.join(work, "site")
    fj.write_file(os.path.join(site, "live_jobs.json"), ready, {"jobs": len(ready)}, now)
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a): pass
    web = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=site))
    threading.Thread(target=web.serve_forever, daemon=True).start()
    os.remove(work + "/jobs.json")
    env = dict(os.environ)
    env.pop("RME_ADMIN_TOKEN", None)
    proc = subprocess.Popen([ENGINE, "--serve", "--public", "--port", str(PORT), "--jobs", work + "/jobs.json", "--bulk-dir", work + "/bulk2",
                             "--live", "--live-url", "http://127.0.0.1:%d/live_jobs.json" % web.server_address[1]],
                            stdout=open(work + "/live.log", "w"), stderr=subprocess.STDOUT, env=env,   # a file, not a pipe: the helper inherits it
                            cwd=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    loaded = 0
    for _ in range(600):
        try:
            st, r = call("/v1/jobs")
            loaded = sum(1 for j in r.get("data", []) if j.get("source")) if st == 200 else 0
            if loaded == len(ready):
                break
        except OSError:
            pass
        time.sleep(0.2)
    check("--public --live: the helper loads the list by itself", loaded == len(ready), loaded)
    st, r = call("/v1/jobs", JOB)
    check("--public --live: a visitor still cannot add a job", st == 403, (st, r))
    st, r = call("/v1/match", {"resume": RESUME, "top_k": 5})
    check("--public --live: matching against the list works", st == 200 and len(r.get("jobs", [])) == 5, (st, len(r.get("jobs", []))))
    stop()
    web.shutdown()
finally:
    stop()
    shutil.rmtree(work, ignore_errors=True)

print("\n%s" % ("all passed" if not failed else "%d FAILED" % failed))
sys.exit(1 if failed else 0)
