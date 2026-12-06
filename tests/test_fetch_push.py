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
finally:
    stop()
    shutil.rmtree(work, ignore_errors=True)

print("\n%s" % ("all passed" if not failed else "%d FAILED" % failed))
sys.exit(1 if failed else 0)
