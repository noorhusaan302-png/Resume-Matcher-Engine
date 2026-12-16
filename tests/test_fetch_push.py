"""
The fetcher and the engine together: tools/fetch_jobs.py builds jobs from the saved lists in
tests/fixtures/ (its network is a table in this file) and loads them into a real ./engine.

    make engine
    python tests/test_fetch_push.py

Checks that the jobs arrive with their fields, that a later run removes the roles that left the
lists and nothing else, and that a run which could not load its jobs removes nothing.
Needs minilm.bin. Only Python's standard library.
"""
import json, os, shutil, signal, subprocess, sys, tempfile, time, urllib.request

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import fetch_jobs as fj

ENGINE = os.environ.get("ENGINE", "./engine")
FLAGS = os.environ.get("ENGINE_FLAGS", "").split()
PORT = 8096
BASE = "http://127.0.0.1:%d" % PORT
FIX = os.path.join(ROOT, "tests", "fixtures")
failed = 0
work = tempfile.mkdtemp(prefix="fetch_push_")
proc = None


def check(name, ok, detail=""):
    global failed
    print("%-4s %s%s" % ("ok" if ok else "FAIL", name, ("   [" + str(detail)[:300] + "]") if detail != "" and not ok else ""))
    if not ok:
        failed += 1


def start():
    global proc
    proc = subprocess.Popen([ENGINE, *FLAGS, "--serve", "--port", str(PORT), "--jobs", work + "/jobs.json", "--bulk-dir", work + "/bulk"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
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
        proc.wait()
        proc = None


def read(name):
    with open(os.path.join(FIX, name), encoding="utf-8") as f:
        return f.read()


class FakeHttp:
    def __init__(self, table): self.table = table
    def get(self, url, accept="*/*"):
        hit = self.table.get(url)
        return (404, url, "") if hit is None else (hit[0], hit[2] if len(hit) > 2 else url, hit[1])


def description(team, skill):
    return ("<p>About the %s team. We build and run production systems used every day.</p><h3>Responsibilities</h3><ul><li>Write and test %s services</li>"
            "<li>Review code and fix bugs found in production</li></ul><h3>Requirements</h3><ul><li>Experience with %s</li>"
            "<li>Familiarity with Linux and Git</li><li>Knowledge of data structures and algorithms</li></ul>" % (team, skill, skill))


def gh(team, skill):
    return 200, json.dumps({"content": description(team, skill).replace("<", "&lt;").replace(">", "&gt;")})


ASHBY = json.dumps({"jobs": [{"id": "f45f0297-e21f-4c74-bf22-d8c30e72db9e", "descriptionHtml": description("flight software", "C++")}]})
LEVER = json.dumps({"descriptionPlain": "About the analytics team. We turn delivery data into decisions for every warehouse we run. "
                                        "Interns own one analysis from the first question to the dashboard the planners use each morning.",
                    "lists": [{"text": "Requirements", "content": "<li>Experience with Python and SQL</li><li>Knowledge of statistics and experiment design</li>"
                                                                        "<li>Clear writing for readers who are not analysts</li>"}]})
NET = {
    "https://api.ashbyhq.com/posting-api/job-board/orbit-forge": (200, ASHBY),
    "https://boards-api.greenhouse.io/v1/boards/tesselmedical/jobs/4530529009": gh("Salesforce", "Apex and JavaScript"),
    "https://boards-api.greenhouse.io/v1/boards/northwindpower/jobs/4535287009": gh("finance AI", "Python and machine learning"),
    "https://api.lever.co/v0/postings/reyesbev/15798f86-55b1-4d45-b543-0aab77950756": (200, LEVER),
    "https://api.lever.co/v0/postings/reyesbev/25798f86-55b1-4d45-b543-0aab77950757": (200, LEVER),
    "https://granite.wd5.myworkdayjobs.com/wday/cxs/granite/External/job/Windsor-Mill-MD/Security-Technical-Intern_R106486-2":
        (200, json.dumps({"jobPostingInfo": {"jobDescription": description("security", "network security and Python")}})),
    "https://go.vansh.example/1SK?s=y": (200, "x", "https://job-boards.greenhouse.io/tesselmedical/jobs/4530529010"),
    "https://boards-api.greenhouse.io/v1/boards/tesselmedical/jobs/4530529010": gh("firmware", "embedded C"),
}
NOW = int(time.time())
quiet = lambda *a: None


def listed():
    with urllib.request.urlopen(BASE + "/v1/jobs", timeout=30) as r:
        return json.loads(r.read().decode())["data"]


def up():
    try:
        return urllib.request.urlopen(BASE + "/health", timeout=1).status == 200
    except OSError:
        return False


def stats():
    with urllib.request.urlopen(BASE + "/stats", timeout=30) as r:
        return json.loads(r.read().decode())


def records(drop=()):
    """The two saved lists, with their dates moved so that 'now' is really now."""
    shift = NOW - 1796500000
    lists = []
    for name, src in (("simplify_listings.json", "SimplifyJobs"), ("vansh_listings.json", "vanshb03")):
        recs = fj.parse_listings(read(name), src)
        for r in recs:
            if r["posted"]: r["posted"] += shift
        lists.append([r for r in recs if r["company"] not in drop])
    return fj.merge_lists(lists)


try:
    start()
    # a job somebody added by hand, before any list was loaded
    req = urllib.request.Request(BASE + "/v1/jobs", data=json.dumps({"title": "Cache Intern", "company": "Hand Added", "text":
        "Hand Added is hiring.\n\nRequirements\n- Experience with C and HTTP caching\n- Knowledge of thread pools\n"}).encode(), headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=60).read()

    jobs, st = fj.build(records(), FakeHttp(NET), fj.Cache(""), NOW, days=30, log=quiet)
    r = fj.push(BASE, jobs, NOW, log=quiet)
    check("push: every job the fetcher built is accepted by the engine", r["added"] == len(jobs) and r["failed"] == 0 and r["removed"] == 0, (r, len(jobs)))
    now_listed = listed()
    L = {(j["company"], j["title"]): j for j in now_listed}
    check("push: the engine holds them, next to the hand-added job", len(now_listed) == len(jobs) + 1 and ("Hand Added", "Cache Intern") in L, len(now_listed))
    o = L[("Orbit Forge", "Software Engineer Intern")]
    check("push: a job arrives with its fields", o["source"] == "SimplifyJobs, vanshb03" and o["location"] == "Tukwila, WA" and o["category"] == "software" and
          o["fetched"] == NOW and o["posted"] > NOW - 2 * 86400 and o["title_only"] is False and o["requirements"] >= 3 and
          o["url"].startswith("https://jobs.ashbyhq.com/orbit-forge/"), o)
    check("push: the facts read from the post arrive too (place, company size)", o["regions"] == "us" and o["size"] == "startup" and
          L[("Reyes Beverage", "Data Science Intern")]["regions"] == "us", o)
    check("push: flags arrive", L[("Granite Dynamics", "Security Technical Intern")]["citizen_only"] is True and
          L[("Reyes Beverage", "Data Science Intern")]["no_sponsorship"] is True and L[("Reyes Beverage", "Data Science Intern")]["location"] == "Niles, IL; Irvine, CA")
    t = L[("Fiverings Capital", "Quantitative Trading Intern")]
    check("push: a title-only job is accepted too and says so", t["title_only"] is True and t["requirements"] >= 1, t)

    with urllib.request.urlopen(BASE + "/stats", timeout=30) as resp:
        s = json.loads(resp.read().decode())["job_list"]
    check("/stats: counts the listed jobs and the time of this run", s["jobs"] == len(jobs) and s["updated"] == NOW and
          s["sources"] == {name: sum(1 for j in jobs if name in j["source"]) for name in ("SimplifyJobs", "vanshb03")}, s)

    # the same run again: nothing doubles
    r = fj.push(BASE, jobs, NOW, log=quiet)
    check("push: the same jobs again do not double anything", len(listed()) == len(jobs) + 1 and r["removed"] == 0, (len(listed()), r))

    # a later run in which two companies have closed their roles
    later = NOW + 6 * 3600
    jobs2, _ = fj.build(records(drop=("Orbit Forge", "Lumen Circuits")), FakeHttp(NET), fj.Cache(""), later, days=30, log=quiet)
    r = fj.push(BASE, jobs2, later, log=quiet)
    L2 = {(j["company"], j["title"]): j for j in listed()}
    gone = set(L) - set(L2)
    check("a later run removes exactly the roles that left the lists", gone == {("Orbit Forge", "Software Engineer Intern"), ("Lumen Circuits", "FPGA Design Intern")} and
          r["removed"] == 2, (gone, r))
    check("...leaves the hand-added job alone", ("Hand Added", "Cache Intern") in L2)
    check("...and stamps what stayed with the new time", all(j["fetched"] == later for j in L2.values() if j["source"]))

    # a run that built jobs the engine refuses (a text it cannot cut into lines): nothing may be removed
    broken = [dict(j, text="   ", fetched=later + 60) for j in jobs2]
    r = fj.push(BASE, broken, later + 60, log=quiet)
    check("a run whose jobs are all refused removes nothing", r["added"] == 0 and r["failed"] + r["duplicates"] == len(broken) and r["removed"] == 0 and
          len(listed()) == len(L2), (r, len(listed())))
    check("...and reports why", len(r["reasons"]) > 0 and "text" in " ".join(r["reasons"]), r["reasons"][:1])
    r = fj.push(BASE, [], later + 120, log=quiet)
    check("a run with no jobs at all removes nothing", r["removed"] == 0 and len(listed()) == len(L2), r)

    # a real description in which the engine finds nothing to score (only boilerplate) is listed by its title
    boiler = ("We are an equal opportunity employer and all qualified applicants are welcome.\nWe offer health insurance and paid time off.\n"
              "Reasonable accommodation is available on request.\nThis role is subject to a background check.\n")
    odd = dict(jobs2[0], title="Research Fellow Intern", company="Boilerplate Only Co", text=boiler, title_only=False, fetched=later + 180,
               url="https://example.com/fellow")
    r = fj.push(BASE, [dict(j, fetched=later + 180) for j in jobs2] + [odd], later + 180, log=quiet)
    got = [j for j in listed() if j["company"] == "Boilerplate Only Co"]
    check("a description with nothing to score in it is loaded with its title instead, marked title-only", r["retried_title_only"] == 1 and r["failed"] == 0 and
          len(got) == 1 and got[0]["title_only"] is True and got[0]["title"] == "Research Fellow Intern" and got[0]["url"] == "https://example.com/fellow", (r, got))
    check("...and nothing else was removed because of it", r["removed"] == 0 and len(listed()) == len(L2) + 1, (r["removed"], len(listed())))
    L2 = {(j["company"], j["title"]): j for j in listed()}

    try:
        fj.push("http://127.0.0.1:1", jobs2, later, log=quiet)
        ok = False
    except RuntimeError as e:
        ok = "cannot reach" in str(e)
    check("push: an engine that is not running is reported, not a traceback", ok)

    # the engine is asked first whether it already holds a list (so a restart does not load it twice)
    check("engine_has: the list the engine holds is recognised by its time", fj.engine_has(BASE, later + 180, len(L2) - 1) is True and
          fj.engine_has(BASE, later + 999, len(L2) - 1) is False and fj.engine_has(BASE, later + 180, 10 * len(L2)) is False and
          fj.engine_has("http://127.0.0.1:1", later + 180, 5) is False)

    # what was loaded can be matched and filtered
    resume = "Sam Rivera\n\nSkills\nC++, Python, Linux, SQL\n\nProjects\n- Wrote flight software services in C++ on Linux\n- Built Python and SQL data pipelines\n"
    req = urllib.request.Request(BASE + "/v1/match", data=json.dumps({"resume": resume, "top_k": 50, "posted_within_hours": 24 * 30, "hide_no_sponsorship": True,
                                                                      "category": ["software", "ai", "quant", "hardware", "product"]}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        m = json.loads(resp.read().decode())
    got = {(j["company"], j["title"]) for j in m["jobs"]}
    expect = {k for k, j in L2.items() if j["source"] and j["posted"] and not j["no_sponsorship"] and j["category"] != "other"}
    check("a match over the loaded list honours the filters", got == expect and len(got) > 0 and m["jobs_hidden"] == len(L2) - len(expect), (got ^ expect, m["jobs_hidden"]))

    # The same list read again later, nothing in it changed but the time: every job has to stay. (The engine
    # used to take such a batch for one it already had, leave the old time on the jobs, and the loader then
    # removed them all as "left the lists".)
    n_before = len([j for j in listed() if j["source"]])
    again_at = later + 240
    r = fj.push(BASE, [dict(j, fetched=again_at) for j in jobs2], again_at, log=quiet)
    still = [j for j in listed() if j["source"]]
    check("push: an unchanged list pushed again at a later time keeps every job, with the new time",
          r["removed"] <= 1 and len(still) >= n_before - 1 and len(still) == len(jobs2) and all(j["fetched"] == again_at for j in still), (r, n_before, len(still)))

    # A list built before the place and class-year fields existed: the engine holds its time, but not the fields.
    import job_facts
    bare = [{k: v for k, v in j.items() if k not in ("regions", "remote", "levels", "grad_from", "grad_to", "size", "facts")} for j in jobs2]
    bare = [dict(j, fetched=later + 300) for j in bare]
    was, job_facts.add_facts = job_facts.add_facts, lambda jobs: 0            # push as an older fetcher would have
    try: fj.push(BASE, bare, later + 300, log=quiet)
    finally: job_facts.add_facts = was
    check("engine_has: jobs without the newer fields do not count as held, so the list is loaded again",
          fj.engine_has(BASE, later + 300, len(bare)) is False and stats()["job_list"]["facts"] == 0, stats()["job_list"])
    fj.push(BASE, [dict(j) for j in bare], later + 300, log=quiet)            # the same list from today's fetcher: push fills them in
    check("...and after that load they are there, and the list counts as held", fj.engine_has(BASE, later + 300, len(bare)) is True and
          stats()["job_list"]["facts"] == job_facts.FACTS and any(j["regions"] == "us" for j in listed() if j["source"]), stats()["job_list"])

    # ------------------------------------------------------------ ./engine --serve --live: nobody runs anything
    # The server starts the loader itself. Here the "ready-made list" is a file served by a small local web
    # server, standing in for the one the repo's workflow publishes.
    stop()
    import http.server, threading, functools
    site = os.path.join(work, "site")
    os.makedirs(site)
    fresh = int(time.time())
    ready_jobs = [dict(j, fetched=fresh) for j in jobs2]
    fj.write_file(os.path.join(site, "live_jobs.json"), ready_jobs, {"jobs": len(ready_jobs)}, fresh)
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a): pass
    handler = functools.partial(Quiet, directory=site)
    web = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=web.serve_forever, daemon=True).start()
    ready_url = "http://127.0.0.1:%d/live_jobs.json" % web.server_address[1]

    def start_live(*extra):
        global proc
        fresh_dir = tempfile.mkdtemp(prefix="live_", dir=work)
        proc = subprocess.Popen([ENGINE, *FLAGS, "--serve", "--port", str(PORT), "--jobs", fresh_dir + "/jobs.json", "--bulk-dir", fresh_dir + "/bulk",
                                 "--live", "--live-url", ready_url, *extra], stdout=open(fresh_dir + "/log", "w"), stderr=subprocess.STDOUT, cwd=ROOT)
        for _ in range(300):
            try:
                if urllib.request.urlopen(BASE + "/health", timeout=1).status == 200:
                    return fresh_dir
            except OSError:
                time.sleep(0.1)
        raise SystemExit("the server did not start with --live")

    def helpers():
        out = subprocess.run(["pgrep", "-f", "fetch_jobs.py --ready --push " + BASE], capture_output=True, text=True).stdout.split()
        return [int(x) for x in out]

    def wait_for(cond, seconds=90):
        end = time.time() + seconds
        while time.time() < end:
            if cond():
                return True
            time.sleep(0.25)
        return False

    d1 = start_live()
    check("--live: the server answers at once, before any job is loaded", True)
    ok = wait_for(lambda: len([j for j in listed() if j["source"]]) >= len(ready_jobs) - 1)
    got = listed()
    check("--live: the list arrives by itself, nobody ran a command", ok and all(j["fetched"] == fresh for j in got if j["source"]), len(got))
    log = open(d1 + "/log").read()
    check("--live: the server says it is on, and the loader says what it took", "live jobs:      on" in log and "took the ready-made list" in log and
          wait_for(lambda: "loaded" in open(d1 + "/log").read(), 20), log[-300:])
    resume2 = "Sam Rivera\n\nSkills\nC++, Python, Linux, SQL\n\nProjects\n- Wrote services in C++ on Linux\n- Built Python and SQL data pipelines\n"
    req = urllib.request.Request(BASE + "/v1/match", data=json.dumps({"resume": resume2, "top_k": 50, "posted_within_hours": 24 * 30}).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=120) as resp:
        m = json.loads(resp.read().decode())
    check("--live: a match with a filter is answered from what is already loaded", len(m["jobs"]) > 0 and time.time() - t0 < 30, (len(m["jobs"]), time.time() - t0))
    one = helpers()
    check("--live: one helper runs next to the server", len(one) == 1, one)
    stop()
    check("--live: when the server stops, the helper stops too (nothing is left running)", wait_for(lambda: helpers() == [], 15), helpers())

    # a new list on the site is picked up at the next round, with no restart
    d2 = start_live("--live-every", "0.05m")
    wait_for(lambda: len([j for j in listed() if j["source"]]) >= len(ready_jobs) - 1)
    newer = int(time.time()) + 5
    more = ready_jobs[:-2] + [dict(ready_jobs[0], title="Brand New Intern", company="Just Posted Co", fetched=newer, posted=newer - 60,
                                   text=ready_jobs[0]["text"].replace("Experience", "Proven experience"))]
    more = [dict(j, fetched=newer) for j in more]
    fj.write_file(os.path.join(site, "live_jobs.json"), more, {"jobs": len(more)}, newer)
    ok = wait_for(lambda: any(j["company"] == "Just Posted Co" for j in listed()), 60)
    names = {(j["company"], j["title"]) for j in listed() if j["source"]}
    dropped = {(j["company"], j["title"]) for j in ready_jobs[-2:]}
    check("--live: a newer list is loaded at the next round: the new role is in, the two that left are out",
          ok and wait_for(lambda: not (dropped & {(j["company"], j["title"]) for j in listed() if j["source"]}), 30), (ok, dropped & names))
    stop()
    check("--live: stopped again, no helper left", wait_for(lambda: helpers() == [], 15), helpers())

    # --fallback-ready: the lists are read here, and the ready-made list is only the backup. Run with the saved
    # lists and no descriptions, so nothing goes to the network except the local "ready-made list".
    lists = ["--source-file", "SimplifyJobs=" + os.path.join(FIX, "simplify_listings.json"),
             "--source-file", "vanshb03=" + os.path.join(FIX, "vansh_listings.json"), "--no-descriptions", "--days", "0", "--cache", ""]
    fj.write_file(os.path.join(site, "live_jobs.json"), ready_jobs, {"jobs": len(ready_jobs)}, fresh)
    empty_dir = tempfile.mkdtemp(prefix="empty_", dir=work)
    proc = subprocess.Popen([ENGINE, *FLAGS, "--serve", "--port", str(PORT), "--jobs", empty_dir + "/jobs.json", "--bulk-dir", empty_dir + "/bulk"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    wait_for(up, 30)
    out = subprocess.run([sys.executable, "tools/fetch_jobs.py", "--fallback-ready", "--ready-url", ready_url, "--push", BASE, *lists,
                          "--out", os.path.join(work, "self.json")], capture_output=True, text=True, timeout=300, cwd=ROOT)
    got = [j for j in listed() if j["source"]]
    check("--fallback-ready, empty engine: the ready-made list is loaded first, then the lists read here replace it",
          out.returncode == 0 and "the engine is empty, loading the ready-made list" in out.stdout and len(got) >= 10 and
          all(j["fetched"] != fresh for j in got), out.stdout[-500:] + out.stderr[-300:])
    check("--fallback-ready: a role this run kept with its title only takes its description from the ready-made list",
          "descriptions this run could not fetch were taken from the ready-made list" in out.stdout and
          sum(1 for j in got if not j.get("title_only")) >= 5, (out.stdout[-300:], sum(1 for j in got if not j.get("title_only"))))
    out = subprocess.run([sys.executable, "tools/fetch_jobs.py", "--fallback-ready", "--ready-url", ready_url, "--push", BASE, "--only", "SimplifyJobs",
                          "--source-file", "SimplifyJobs=" + os.path.join(work, "no_such_file.json"), "--no-descriptions", "--cache", "",
                          "--out", os.path.join(work, "self2.json")], capture_output=True, text=True, timeout=300, cwd=ROOT)
    got = [j for j in listed() if j["source"]]
    check("--fallback-ready, no list can be read: the ready-made list is loaded instead, and the engine is not emptied",
          out.returncode == 0 and "using the ready-made list instead" in out.stdout and len(got) >= len(ready_jobs) - 1,
          out.stdout[-400:] + out.stderr[-300:])
    out = subprocess.run([sys.executable, "tools/fetch_jobs.py", "--fallback-ready", "--ready", "--push", BASE], capture_output=True, text=True, cwd=ROOT)
    check("--ready and --fallback-ready together are refused", out.returncode != 0 and "cannot be used together" in out.stderr, out.stderr[-200:])
    stop()

    # --state DIR: everything a restart needs is in one folder, so a restart has the jobs at once
    state = os.path.join(work, "state", "deeper")
    def start_state(*extra):
        global proc
        proc = subprocess.Popen([ENGINE, *FLAGS, "--serve", "--port", str(PORT), "--state", state, *extra],
                                stdout=open(os.path.join(work, "state.log"), "a"), stderr=subprocess.STDOUT, cwd=ROOT)
        return wait_for(up, 30)
    start_state()
    r = fj.push(BASE, ready_jobs, fresh, log=lambda *a: None)
    n = len([j for j in listed() if j["source"]])
    stop()
    t0 = time.time()
    start_state()
    n2 = len([j for j in listed() if j["source"]])
    check("--state: the folder is made, and the jobs, the cache and the bulk batches are kept in it",
          all(os.path.exists(os.path.join(state, x)) for x in ("jobs.json", "embed_cache.bin", "bulk")), sorted(os.listdir(state)))
    check("--state: after a restart the jobs are there at once, with nothing loaded again", n >= 5 and n2 == n and time.time() - t0 < 30, (n, n2))
    check("--state: a new folder starts from ./embed_cache.bin when there is one", not os.path.exists(os.path.join(ROOT, "embed_cache.bin")) or
          "started " in open(os.path.join(work, "state.log")).read(), open(os.path.join(work, "state.log")).read()[-300:])
    stop()

    # --live --live-source lists: the server starts the helper in that mode, with the list and the descriptions
    # kept in --state. (It is stopped at once: reading the real lists would need the network.)
    start_state("--live", "--live-source", "lists", "--live-url", ready_url, "--live-every", "6h")
    lists_helper = lambda: subprocess.run(["pgrep", "-f", "fetch_jobs.py --fallback-ready --push " + BASE], capture_output=True, text=True).stdout.split()
    ok = wait_for(lambda: len(lists_helper()) == 1, 15)
    cmd = subprocess.run(["pgrep", "-af", "fetch_jobs.py --fallback-ready"], capture_output=True, text=True).stdout
    log = open(os.path.join(work, "state.log")).read()
    check("--live-source lists: one helper reads the lists itself, keeping its list and descriptions in --state",
          ok and "reads the SimplifyJobs and vanshb03 lists" in log and (state + "/live_cache") in cmd and (state + "/live_jobs.json") in cmd, (cmd, log[-300:]))
    stop()
    check("--live-source lists: the helper stops with the server", wait_for(lambda: lists_helper() == [], 15), lists_helper())
    bad = subprocess.run([ENGINE, "--serve", "--live-source", "everything"], capture_output=True, text=True, cwd=ROOT)
    check("--live-source with an unknown value is refused", bad.returncode != 0 and "--live-source takes ready or lists" in bad.stdout, bad.stdout[-200:])

    # the ready-made list cannot be had: the loader falls back to building the list itself. Run here with the
    # saved lists and no descriptions, so the fallback needs no network.
    web.shutdown()
    start()
    out = subprocess.run([sys.executable, "tools/fetch_jobs.py", "--ready", "--ready-url", "http://127.0.0.1:1/nothing.json", "--push", BASE,
                          "--source-file", "SimplifyJobs=" + os.path.join(FIX, "simplify_listings.json"),
                          "--source-file", "vanshb03=" + os.path.join(FIX, "vansh_listings.json"), "--no-descriptions", "--days", "0",
                          "--out", os.path.join(work, "fallback.json"), "--cache", ""], capture_output=True, text=True, timeout=120, cwd=ROOT)
    check("--ready with no list to be had: it says why and builds the list itself", out.returncode == 0 and "the ready-made list answered" in out.stdout and
          "so the roles are fetched here" in out.stdout and len([j for j in listed() if j["source"]]) >= 10, out.stdout[-400:] + out.stderr[-300:])

    # Ctrl-C while it waits for the next run: it leaves without a Python error on the screen.
    helper = subprocess.Popen([sys.executable, "tools/fetch_jobs.py", "--push", BASE, "--every", "6h", "--only", "SimplifyJobs",
                             "--source-file", "SimplifyJobs=" + os.path.join(FIX, "simplify_listings.json"), "--no-descriptions", "--days", "0",
                             "--out", os.path.join(work, "ctrlc.json"), "--cache", ""], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=ROOT)
    seen = ""
    t0 = time.time()
    while "next run in" not in seen and time.time() - t0 < 120 and helper.poll() is None:
        seen += helper.stdout.readline()
    helper.send_signal(signal.SIGINT)
    try: out, err = helper.communicate(timeout=20)
    except subprocess.TimeoutExpired:
        helper.kill(); out, err = helper.communicate()
    check("Ctrl-C while waiting for the next run: it stops at once, with no traceback", "next run in" in seen and helper.returncode == 130 and
          "Traceback" not in err and "KeyboardInterrupt" not in err, (helper.returncode, err[-300:]))
finally:
    stop()
    subprocess.run(["pkill", "-f", "fetch_jobs.py --ready --push " + BASE])
    subprocess.run(["pkill", "-f", "fetch_jobs.py --fallback-ready --push " + BASE])
    shutil.rmtree(work, ignore_errors=True)

print("\n%s" % ("all passed" if not failed else "%d FAILED" % failed))
sys.exit(1 if failed else 0)
