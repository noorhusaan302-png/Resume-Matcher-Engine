"""
The usage count: how many matches the server answered and from how many browsers, kept in --state.

    make engine
    python tests/test_usage.py

Checks that matches are counted, that a browser is counted once however often it matches, that a bad
browser id is not counted, that nothing of the resume is written down, and that the numbers survive a
restart. Needs minilm.bin. Only Python's standard library.
"""
import json, os, shutil, signal, subprocess, sys, tempfile, time, urllib.request

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ENGINE = os.environ.get("ENGINE", "./engine")
PORT = 8095
BASE = "http://127.0.0.1:%d" % PORT
failed = 0
work = tempfile.mkdtemp(prefix="usage_")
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
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode() or "{}")


RESUME = "Alex Kim\n\nSkills\nPython, SQL, Linux\n\nProjects\n- Built a Flask API with PostgreSQL\n- Wrote a C log parser\n"

try:
    start()
    u = call("/stats")[1].get("usage")
    check("/stats has a usage block that starts at zero", u is not None and u["matches"] == 0 and u["browsers"] == 0 and u["since"] > 0, u)
    a, b = "a1b2c3d4e5f6a7b8", "zzzz-yyyy_1234"
    codes = [call("/v1/match", dict(resume=RESUME, top_k=3, browser=x))[0] for x in (a, a, b)]
    codes.append(call("/v1/match", dict(resume=RESUME, top_k=3))[0])                       # an API user, no browser
    codes.append(call("/v1/match", dict(resume=RESUME, top_k=3, browser="bad id!"))[0])    # not a valid id
    codes.append(call("/v1/match", dict(resume=RESUME, top_k=3, browser=12345678))[0])     # not a string
    u = call("/stats")[1]["usage"]
    check("a match with a browser id is answered like any other", all(c == 200 for c in codes), codes)
    check("every match is counted", u["matches"] == 6, u)
    check("a browser is counted once however often it matches, and a bad id is not counted",
          u["browsers"] == 2 and u["page_matches"] == 3, u)
    saved = open(os.path.join(state, "usage.json")).read()
    check("usage.json holds the counts and the ids, and nothing of the resume",
          json.loads(saved)["matches"] == 6 and a in saved and "Flask" not in saved and "Alex" not in saved, saved[:200])
    since = u["since"]
    stop()
    start()
    u = call("/stats")[1]["usage"]
    check("after a restart the numbers carry on from where they were", u["matches"] == 6 and u["browsers"] == 2 and u["since"] == since, u)
    call("/v1/match", dict(resume=RESUME, top_k=3, browser=a))
    u = call("/stats")[1]["usage"]
    check("...and keep counting: a known browser again is one more match, not one more browser", u["matches"] == 7 and u["browsers"] == 2, u)
    stop()
    with open(os.path.join(state, "usage.json"), "w") as f:
        f.write("{not json")
    start()
    u = call("/stats")[1]["usage"]
    check("a broken usage.json does not stop the server: it counts from zero", u["matches"] == 0, u)
finally:
    stop()
    shutil.rmtree(work, ignore_errors=True)

print("\n%s" % ("all passed" if not failed else "%d FAILED" % failed))
sys.exit(1 if failed else 0)
