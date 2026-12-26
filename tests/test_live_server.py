"""
End-to-end check of what a job list adds: the extra fields on a job (posted date, location,
source, the two flags), the filters on a match, min_fit, and the job_list block of /stats.

    make engine
    python tests/test_live_server.py

Starts ./engine on its own port with its own job file, so it does not touch a running server.
Needs minilm.bin (python scripts/export_minilm.py). Only Python's standard library.
"""
import json, os, shutil, signal, subprocess, sys, tempfile, time, urllib.error, urllib.request

ENGINE = os.environ.get("ENGINE", "./engine")
FLAGS = os.environ.get("ENGINE_FLAGS", "").split()
PORT = 8098
BASE = "http://127.0.0.1:%d" % PORT
failed = 0
work = tempfile.mkdtemp(prefix="live_e2e_")
proc = None
NOW = int(time.time())
HOUR, DAY = 3600, 86400


def call(path, body=None, method=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method or ("POST" if data else "GET"),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode() or "{}")


def check(name, ok, detail=""):
    global failed
    print("%-4s %s%s" % ("ok" if ok else "FAIL", name, ("   [" + str(detail) + "]") if detail and not ok else ""))
    if not ok:
        failed += 1


def start():
    global proc
    proc = subprocess.Popen([ENGINE, *FLAGS, "--serve", "--port", str(PORT), "--jobs", work + "/jobs.json",
                             "--bulk-dir", work + "/bulk"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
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


RESUME = """Sam Rivera
sam@example.com

Skills
C++, Python, CUDA, Linux, SQL, Docker

Projects
Inference engine
- Wrote a transformer inference engine in C++ with CUDA kernels for matrix multiply and attention
- Cut latency with a key-value cache and batched requests on an NVIDIA GPU
Caching proxy
- Built an HTTP caching proxy in C with a thread pool and an LRU cache
- Wrote SQL queries and a Python test suite for the request log
"""


def job(title, company, extra_line, **meta):
    text = ("%s is hiring an intern.\n\nRequirements\n- Experience with C++ and Python on Linux\n"
            "- Familiarity with GPU programming in CUDA\n- Knowledge of caching, HTTP and SQL\n- %s\n" % (company, extra_line))
    d = {"title": title, "company": company, "url": "https://example.com/" + company.lower().replace(" ", "-"), "text": text}
    d.update(meta)
    return d


JOBS = {
    "fresh":   job("Inference Intern", "Fresh Labs", "Interest in transformer inference", posted=NOW - 5 * HOUR, fetched=NOW - 60,
                   location="San Francisco, CA", source="SimplifyJobs", category="software",
                   regions="us", levels="sophomore,junior", grad_from=202712, grad_to=202812, size="startup", facts=1),
    "week":    job("Systems Intern", "Week Systems", "Interest in thread pools", posted=NOW - 4 * DAY, fetched=NOW - 120,
                   location="Austin, TX", source="vanshb03", category="AI",
                   regions="us,canada", remote=True, levels="grad", size="big", facts=1),
    "old":     job("Backend Intern", "Old Networks", "Interest in request logs", posted=NOW - 20 * DAY, fetched=NOW - 120,
                   location="New York, NY", source="SimplifyJobs", category="hardware",
                   regions="canada", grad_from=202905, size="mid", facts=1),
    "nospons": job("GPU Intern", "Nospons Compute", "Interest in matrix multiply", posted=NOW - 6 * HOUR, fetched=NOW - 60,
                   source="SimplifyJobs", no_sponsorship=True, regions="other", facts=1),
    "citizen": job("Kernel Intern", "Citizen Defense", "Interest in attention kernels", posted=NOW - 7 * HOUR, fetched=NOW - 60,
                   source="vanshb03", citizen_only=True),
    "hand":    job("Cache Intern", "Hand Added", "Interest in LRU caches"),            # added by hand: no list fields
    "titled":  dict(job("Software Engineer Intern", "Title Only Co", "x", posted=NOW - 2 * HOUR, source="vanshb03", title_only=True, remote=True),
                    text="Software Engineer Intern at Title Only Co. Software engineering internship."),
    "weak":    dict(job("Pastry Intern", "Bakery Co", "x", posted=NOW - 3 * HOUR, source="SimplifyJobs"),
                    text="Bakery Co is hiring.\n\nRequirements\n- Laminate croissant dough by hand\n- Decorate wedding cakes\n- Work the 4 am oven shift\n"),
}

try:
    start()
    ids = {}
    for key, body in JOBS.items():
        code, r = call("/v1/jobs", body)
        check("job '%s' is accepted" % key, code == 200 and "id" in r, r)
        ids[key] = r.get("id")
    name_of = {v: k for k, v in ids.items()}

    # ------------------------------------------------------------ the fields come back
    code, r = call("/v1/jobs")
    by = {name_of.get(j["id"]): j for j in r["data"]}
    f = by["fresh"]
    check("list fields are stored and returned", f["posted"] == NOW - 5 * HOUR and f["fetched"] == NOW - 60 and
          f["location"] == "San Francisco, CA" and f["source"] == "SimplifyJobs" and f["no_sponsorship"] is False and
          f["citizen_only"] is False and f["title_only"] is False and f["category"] == "software", f)
    check("a category is stored in lower case", by["week"]["category"] == "ai", by["week"])
    check("flags are stored", by["nospons"]["no_sponsorship"] is True and by["citizen"]["citizen_only"] is True and by["titled"]["title_only"] is True)
    h = by["hand"]
    check("a job added by hand has empty list fields", h["posted"] == 0 and h["fetched"] == 0 and h["location"] == "" and
          h["source"] == "" and h["no_sponsorship"] is False, h)

    # ------------------------------------------------------------ wrong types are refused, nothing half-stored
    before = len(r["data"])
    bad = [("posted as text", {"posted": "yesterday"}), ("posted in milliseconds", {"posted": NOW * 1000}),
           ("a negative date", {"posted": -5}), ("a fractional date", {"posted": NOW + 0.5}),
           ("a flag as text", {"no_sponsorship": "yes"}), ("location as a number", {"location": 7}),
           ("a location that is too long", {"location": "x" * 400}), ("category as a list", {"category": ["software"]})]
    for what, extra in bad:
        code, r = call("/v1/jobs", job("Bad Intern", "Bad Co " + what, "x", **extra))
        check("refused: " + what, code == 400 and "error" in r, (code, r))
    code, r = call("/v1/jobs")
    check("refused jobs were not stored", len(r["data"]) == before, len(r["data"]))

    # ------------------------------------------------------------ no filter: every job can show
    def match(**kw):
        body = {"resume": RESUME, "top_k": 50}
        body.update(kw)
        code, m = call("/v1/match", body)
        assert code == 200, m
        return m, [name_of.get(j["id"]) for j in m["jobs"]]

    base, names = match()
    check("no filter: all jobs are scored and none hidden", set(names) == set(JOBS) and base["jobs_hidden"] == 0 and base["below_min_fit"] == 0, names)
    check("a match carries the list fields", all("posted" in j and "source" in j and "no_sponsorship" in j for j in base["jobs"]))
    fit = {name_of[j["id"]]: j["fit"] for j in base["jobs"]}
    order = lambda jobs: [(bool(j.get("title_only")), -j["fit"]) for j in jobs]      # jobs with a description first, each group best first
    check("jobs come best first, the ones scored on a title alone after the rest", order(base["jobs"]) == sorted(order(base["jobs"])))

    # ------------------------------------------------------------ posted within
    m, names = match(posted_within_hours=48)
    check("posted within 48 hours keeps only the new posts", set(names) == {"fresh", "nospons", "citizen", "titled", "weak"}, names)
    check("...and says how many it hid", m["jobs_hidden"] == 3 and m["jobs_total"] == len(JOBS), (m["jobs_hidden"], m["jobs_total"]))
    m, names = match(posted_within_hours=24 * 7)
    check("posted within 7 days adds the 4-day-old post", set(names) == {"fresh", "nospons", "citizen", "titled", "weak", "week"}, names)
    m, names = match(posted_within_hours=24 * 30)
    check("posted within 30 days adds the 20-day-old post, never the undated one", set(names) == set(JOBS) - {"hand"}, names)
    m, names = match(posted_within_hours=1)
    check("a window with nothing in it gives an empty list, not an error", names == [] and m["jobs_hidden"] == len(JOBS), names)

    # ------------------------------------------------------------ the two flags
    m, names = match(hide_no_sponsorship=True)
    check("hide no-sponsorship drops only that job", set(names) == set(JOBS) - {"nospons"} and m["jobs_hidden"] == 1, names)
    m, names = match(hide_citizen_only=True)
    check("hide citizen-only drops only that job", set(names) == set(JOBS) - {"citizen"} and m["jobs_hidden"] == 1, names)
    m, names = match(hide_title_only=True)
    check("hide roles with no description drops only the title-only job", set(names) == set(JOBS) - {"titled"} and m["jobs_hidden"] == 1, names)
    m, names = match()
    check("a job scored on its title alone is ranked after every job with a real description", names[-1] == "titled", names)
    # ------------------------------------------------------------ place, class year, graduation, company size
    everyone = set(JOBS)
    m, names = match(location="us")
    check("location us: only jobs with a place in the United States", set(names) == {"fresh", "week"} and m["jobs_hidden"] == len(JOBS) - 2, names)
    m, names = match(location="canada")
    check("location canada: a job in both countries counts for both", set(names) == {"week", "old"}, names)
    m, names = match(location="remote")
    check("location remote: the remote jobs, with or without a region", set(names) == {"week", "titled"}, names)
    m, names = match(level="sophomore")
    check("level: a job that names years without yours is hidden, one that names none stays", set(names) == everyone - {"week"}, names)
    m, names = match(level="grad")
    check("level grad: the job for sophomores and juniors goes, the grad job stays", set(names) == everyone - {"fresh"}, names)
    m, names = match(graduating=202812)
    check("graduating: inside a job's window (its last month counts) stays, before another job's start goes", set(names) == everyone - {"old"}, names)
    m, names = match(graduating=202705)
    check("graduating: before the window", set(names) == everyone - {"fresh", "old"}, names)
    m, names = match(graduating=203005)
    check("graduating: after the window, and an open-ended window takes it", set(names) == everyone - {"fresh"}, names)
    m, names = match(jobs_from="own")
    check("jobs_from own: only the job added by hand", names == ["hand"] and m["jobs_hidden"] == len(JOBS) - 1, names)
    m, names = match(jobs_from="lists")
    check("jobs_from lists: every job from a list, not the one added by hand", set(names) == everyone - {"hand"}, names)
    m, names = match(jobs_from="lists", location="us")
    check("...together with another filter", set(names) == {"fresh", "week"}, names)
    check("refused: jobs_from that is neither", call("/v1/match", {"resume": RESUME, "jobs_from": "mine"})[0] == 400)
    m, names = match(company_size="startup")
    check("company size: only the jobs estimated that size", set(names) == {"fresh"}, names)
    m, names = match(company_size="big", location="us", level="grad", graduating=202812)
    check("the four together", set(names) == {"week"} and m["jobs_hidden"] == len(JOBS) - 1, names)
    m, names = match(location="us", level="sophomore", company_size="startup", posted_within_hours=48, hide_no_sponsorship=True)
    check("...and together with the older filters", set(names) == {"fresh"}, names)
    j0 = next(j for j in base["jobs"] if name_of[j["id"]] == "fresh")
    check("a match carries what the post says: place, years, graduation window, size", j0["regions"] == "us" and j0["remote"] is False and
          j0["levels"] == "sophomore,junior" and j0["grad_from"] == 202712 and j0["grad_to"] == 202812 and j0["size"] == "startup", j0)
    j0 = next(j for j in base["jobs"] if name_of[j["id"]] == "hand")
    check("a job added by hand has them empty", j0["regions"] == "" and j0["levels"] == "" and j0["grad_from"] == 0 and j0["size"] == "", j0)
    for what, body in (("a place that is not one", {"location": "mars"}), ("location as a list", {"location": ["us"]}), ("an empty location", {"location": ""}),
                       ("a level that is not one", {"level": "sophmore"}), ("two levels", {"level": "junior,senior"}),
                       ("graduating as a year", {"graduating": 2028}), ("graduating with month 13", {"graduating": 202813}),
                       ("graduating as text", {"graduating": "202812"}), ("a size that is not one", {"company_size": "huge"})):
        b = {"resume": RESUME}
        b.update(body)
        check("refused: " + what, call("/v1/match", b)[0] == 400)
    for what, extra in (("regions with an unknown word", {"regions": "us,moon"}), ("levels with an unknown word", {"levels": "junior,wizard"}),
                        ("two sizes", {"size": "mid,big"}), ("grad_from that is not a month", {"grad_from": 2028}), ("remote as text", {"remote": "yes"}),
                        ("facts as text", {"facts": "1"})):
        b = dict(job("Odd Intern", "Odd Co", "Interest in odd things", source="SimplifyJobs"))
        b.update(extra)
        check("a job is refused with " + what, call("/v1/jobs", b)[0] == 400)

    m, names = match(hide_no_sponsorship=True, hide_citizen_only=True, posted_within_hours=48)
    check("all three filters together", set(names) == {"fresh", "titled", "weak"} and m["jobs_hidden"] == 5, names)
    m, names = match(hide_no_sponsorship=False, hide_citizen_only=False)
    check("a filter set to false is off", set(names) == set(JOBS) and m["jobs_hidden"] == 0, names)

    # ------------------------------------------------------------ category
    m, names = match(category="software")
    check("category as one name", set(names) == {"fresh"} and m["jobs_hidden"] == len(JOBS) - 1, names)
    m, names = match(category=["software", "AI"])
    check("category as a list, any case", set(names) == {"fresh", "week"}, names)
    m, names = match(category=["hardware"], posted_within_hours=48)
    check("category together with posted within", names == [], names)
    m, names = match(category="marketing")
    check("a category no job has gives an empty list", names == [] and m["jobs_hidden"] == len(JOBS), names)

    # ------------------------------------------------------------ exclude (the page's "hide roles I applied to")
    m, names = match(exclude=[ids["fresh"], ids["hand"]])
    check("exclude leaves out exactly those jobs", set(names) == set(JOBS) - {"fresh", "hand"} and m["jobs_hidden"] == 2, names)
    m, names = match(exclude=[ids["fresh"], "000000000000", ids["fresh"]])
    check("exclude: an id nobody has, and the same id twice, do no harm", set(names) == set(JOBS) - {"fresh"} and m["jobs_hidden"] == 1, names)
    m, names = match(exclude=[])
    check("an empty exclude list changes nothing", set(names) == set(JOBS))
    m, names = match(top_k=1, candidates=1, exclude=[i for k, i in ids.items() if k != "week"], debug=True)
    check("exclude is applied before the candidate cut", names == ["week"] and m["candidate_ids"] == [ids["week"]], (names, m.get("candidate_ids")))

    # ------------------------------------------------------------ filters do not change a score
    m, names = match(hide_no_sponsorship=True, posted_within_hours=24 * 30)
    same = all(abs(j["fit"] - fit[name_of[j["id"]]]) < 1e-6 for j in m["jobs"])
    check("a job that passes the filter keeps exactly the score it had", same)

    # ------------------------------------------------------------ a filter is applied before the candidate cut
    m, names = match(top_k=1, candidates=1, hide_no_sponsorship=True, hide_citizen_only=True, debug=True)
    check("with room for one candidate, a hidden job never takes it", len(names) == 1 and names[0] not in ("nospons", "citizen") and
          all(name_of.get(i) not in ("nospons", "citizen") for i in m["candidate_ids"]), (names, m.get("candidate_ids")))
    for how in ("dense", "keyword", "hybrid"):
        m, names = match(top_k=3, candidates=3, retrieve=how, posted_within_hours=48, hide_no_sponsorship=True, hide_citizen_only=True, debug=True)
        cands = [name_of.get(i) for i in m["candidate_ids"]]
        check("retrieve=%s: candidates are only jobs the filter allows" % how, set(cands) <= {"fresh", "titled", "weak"} and set(names) <= {"fresh", "titled", "weak"}, cands)

    # ------------------------------------------------------------ min_fit
    # The bar is put between two real scores when the scores differ (real weights), and just under
    # the lowest one otherwise, so the check never rests on a score that sits exactly on the bar.
    lo, hi = min(fit.values()), max(fit.values())
    if hi - lo > 0.02:
        bar = (lo + hi) / 2
        m, names = match(min_fit=bar)
        expect = {k for k, v in fit.items() if v >= bar}
        check("min_fit keeps the jobs at or over the bar", set(names) == expect and 0 < len(expect) < len(JOBS), (names, bar))
        check("...and counts the ones under it", m["below_min_fit"] == len(JOBS) - len(expect), m["below_min_fit"])
        check("...and what is left is still best first", order(m["jobs"]) == sorted(order(m["jobs"])))
    m, names = match(min_fit=max(0.0, lo - 0.01))
    check("a bar under every score keeps every job", set(names) == set(JOBS) and m["below_min_fit"] == 0, names)
    if hi < 0.98:
        m, names = match(min_fit=hi + 0.01)
        check("a bar over every score leaves nothing and counts them all", names == [] and m["below_min_fit"] == len(JOBS), names)
    m, names = match(min_fit=0)
    check("min_fit of 0 changes nothing", set(names) == set(JOBS))

    # ------------------------------------------------------------ bad filter values
    for what, extra in [("posted_within_hours as text", {"posted_within_hours": "2d"}), ("posted_within_hours of zero", {"posted_within_hours": 0}),
                        ("a negative window", {"posted_within_hours": -3}), ("a window over a year", {"posted_within_hours": 99999}),
                        ("hide_no_sponsorship as text", {"hide_no_sponsorship": "true"}), ("hide_citizen_only as a number", {"hide_citizen_only": 1}), ("hide_title_only as text", {"hide_title_only": "yes"}),
                        ("min_fit over 1", {"min_fit": 70}), ("min_fit as text", {"min_fit": "0.7"}),
                        ("exclude as text", {"exclude": "abc"}), ("exclude with a number in it", {"exclude": ["abc", 5]}),
                        ("exclude with an id that is too long", {"exclude": ["x" * 40]}),
                        ("category as a number", {"category": 3}), ("an empty category list", {"category": []}),
                        ("a category list with a number in it", {"category": ["software", 4]})]:
        body = {"resume": RESUME}
        body.update(extra)
        code, r = call("/v1/match", body)
        check("refused: " + what, code == 400 and "error" in r, (code, r))

    # ------------------------------------------------------------ /stats
    code, s = call("/stats")
    jl = s.get("job_list", {})
    check("/stats counts the listed jobs by source", jl.get("jobs") == 7 and jl.get("sources") == {"SimplifyJobs": 4, "vanshb03": 3}, jl)
    code, both = call("/v1/jobs", job("Both Intern", "Both Lists Co", "Interest in queues", posted=NOW - HOUR, fetched=NOW - 60, source="SimplifyJobs, vanshb03"))
    code, s2 = call("/stats")
    check("/stats: a job on both lists counts once in the total and once for each list", s2["job_list"]["jobs"] == 8 and
          s2["job_list"]["sources"] == {"SimplifyJobs": 5, "vanshb03": 4}, s2["job_list"])
    call("/v1/jobs/" + both["id"], method="DELETE")
    check("/stats: 'facts' is the oldest version among the listed jobs (one here has none)", jl.get("facts") == 0, jl)
    check("/stats says when the list was last read and the newest post", jl.get("updated") == NOW - 60 and jl.get("newest_posted") == NOW - 2 * HOUR, jl)

    # ------------------------------------------------------------ bulk upload takes the same fields
    code, r = call("/v1/bulk/jobs", {"jobs": [job("Bulk Intern", "Bulk One", "Interest in schedulers", posted=NOW - HOUR, source="vanshb03", location="Remote"),
                                              job("Bulk Intern", "Bulk Bad", "x", posted="soon")]})
    check("bulk upload is accepted", code in (200, 202) and "id" in r, r)
    bid = r["id"]
    for _ in range(300):
        code, st = call("/v1/bulk/" + bid)
        if st.get("done", 0) + st.get("failed", 0) >= 2:
            break
        time.sleep(0.1)
    check("bulk: the good job is stored, the one with a bad date fails with the reason", st.get("done") == 1 and st.get("failed") == 1 and
          "unix seconds" in json.dumps(st), st)
    code, r = call("/v1/jobs")
    b = [j for j in r["data"] if j["company"] == "Bulk One"]
    check("bulk: the fields arrive", len(b) == 1 and b[0]["posted"] == NOW - HOUR and b[0]["source"] == "vanshb03" and b[0]["location"] == "Remote", b)

    # ------------------------------------------------------------ the fields survive a restart
    stop()
    start()
    code, r = call("/v1/jobs")
    by2 = {j["company"]: j for j in r["data"]}
    keep = all(by2[JOBS[k]["company"]][fld] == by[k][fld] for k in JOBS for fld in
               ("posted", "fetched", "location", "source", "category", "no_sponsorship", "citizen_only", "title_only",
                "regions", "remote", "levels", "grad_from", "grad_to", "size"))
    check("after a restart every job still has its fields", len(r["data"]) == len(JOBS) + 1 and keep, len(r["data"]))
    m, names = match(location="us", level="sophomore", graduating=202812)
    check("...the new filters work on what was saved", {name_of.get(j["id"]) for j in m["jobs"]} - {None} == {"fresh"}, names)
    m, names = match(posted_within_hours=48, hide_no_sponsorship=True, hide_citizen_only=True)
    check("...and the filters still work", {name_of.get(j["id"]) for j in m["jobs"]} - {None} == {"fresh", "titled", "weak"}, names)

    # ------------------------------------------------------------ honest scores: filler, thin descriptions, missing keywords
    def add(title, text, **meta):
        d = {"title": title, "company": "Probe Co", "text": text}
        d.update(meta)
        code, r = call("/v1/jobs", d)
        assert code == 200, r
        return r["id"]
    def only(job_id, **kw):
        others = [j["id"] for j in call("/v1/jobs")[1]["data"] if j["id"] != job_id]
        body = {"resume": RESUME, "top_k": 5, "exclude": others}
        body.update(kw)
        code, m = call("/v1/match", body)
        assert code == 200 and len(m["jobs"]) == 1, m
        return m["jobs"][0]

    mixed = add("Cloud Alternatives", "Requirements\n- Experience with Python and AWS or Azure\n")
    python_only = "Jane Example\nSkills: Python\nExperience\n- Built production applications in Python."
    cloud_only = "Jane Example\nSkills: AWS\nExperience\n- Built production applications using AWS."
    python_cloud = "Jane Example\nSkills: Python, AWS\nExperience\n- Built production applications in Python and AWS."
    j = only(mixed, resume=python_only)
    check("mixed and/or: Python alone still lacks the AWS or Azure requirement",
          {"AWS", "Azure"} <= set(j["skills_missing"]), j["skills_missing"])
    check("mixed and/or: missing a required clause cannot appear met or receive a strong fit",
          not j["requirements"][0]["matched"] and j["fit"] < 0.5, j["requirements"])
    j = only(mixed, resume=cloud_only)
    check("mixed and/or: AWS alone still lacks Python, and Azure is an alternative",
          "Python" in j["skills_missing"] and "Azure" not in j["skills_missing"], j["skills_missing"])
    j = only(mixed, resume=python_cloud)
    check("mixed and/or: Python and AWS meet the requirement without listing Azure as missing",
          not ({"Python", "AWS", "Azure"} & set(j["skills_missing"])), j["skills_missing"])
    j = only(mixed, resume=python_only, threshold=0.1)
    check("mixed and/or: lowering the score threshold does not mark a missing clause met",
          not j["requirements"][0]["matched"], j["requirements"])
    listed = add("Cloud List", "Requirements\n- Experience with Python and at least one of AWS, Azure and GCP\n")
    j = only(listed, resume=python_cloud)
    check("mixed and/or: an explicit list joined by 'and' still accepts one cloud platform",
          not ({"Python", "AWS", "Azure", "GCP"} & set(j["skills_missing"])), j["skills_missing"])

    # Lines every posting of a company carries are not requirements.
    filler = [
        "This posting is for an existing vacancy.",
        "You will also be eligible for Intern benefits.",
        "What we need to see:",
        "Our internship hourly rates are a standard pay determined based on the position and your location.",
        "The expected wage range for a new hire into this position is $22 to $41.",
        "NVIDIA uses AI tools in its recruiting processes.",
        "Probe Co's mission is to give people the power to build community.",
        "It is unlawful in Massachusetts to require a lie detector test as a condition of employment.",
        "Cumulative 3.0/4.0 GPA or higher",
        "Other duties as assigned.",
        "Prior SAP or manufacturing experience is not required.",
        "After you submit your application, a request for letters may be sent to your references.",
        "Applications for this job will be accepted at least until November 29, 2026.",
        "Learn more at www.example.com and on LinkedIn.",
        "Attach resume or Paste resume",
        "Please apply to only one of our graduate roles, candidates are not permitted to participate in more than one process.",
        "And because wins deserve celebrating, we bring the team together for monthly drinks and festivities.",
        "Note to Recruiters: Probe Co does not accept unsolicited resumes from any source.",
        "Salaries will vary based on location and may include a commission structure.",
    ]
    real = ["Experience with C++ and Python on Linux", "Familiarity with GPU programming in CUDA",
            "Coursework in data processing or software engineering. Prior industry experience is not required."]
    jid = add("Filler Intern", "Probe Co builds things.\n\nRequirements\n" + "\n".join("- " + l for l in real[:2] + filler + real[2:]) + "\n")
    got = only(jid)
    texts = [q["text"] for q in got["requirements"]]
    check("filler: legal notices, pay, benefits, how-to-apply, mission statements and headings are not requirements",
          texts and not any(any(f[:25] in t for f in filler) for t in texts), texts)
    check("...and the real requirements around them still are, including one that only ends with 'is not required'",
          got["total"] == 3 and all(any(r[:30] in t for t in texts) for r in real), texts)
    check("...a line that says something is NOT required names no missing keyword", "SAP" not in got["skills_missing"], got["skills_missing"])

    # A scrap of a description: no qualifications section and a few lines.
    thin = add("Research Scientist Intern - Thin", "We are seeking candidates to improve transformer inference on GPUs.\n"
               "The team builds a C++ engine with CUDA kernels.\nYou will write Python test tooling.\n", source="SimplifyJobs", posted=NOW - HOUR)
    full = add("Full Intern", "Requirements\n- Experience with Kubernetes\n- Knowledge of Terraform\n", source="SimplifyJobs", posted=NOW - HOUR)
    listing = {j["id"]: j for j in call("/v1/jobs")[1]["data"]}
    check("incomplete: a post with no qualifications section and a few lines is marked", listing[thin]["incomplete"] is True)
    check("...a short post that has a real requirements section is not, nor is a title-only job",
          listing[full]["incomplete"] is False and listing[ids["titled"]]["incomplete"] is False and listing[ids["fresh"]]["incomplete"] is False)
    m, names = match(top_k=50)
    order = [(2 if j.get("title_only") else 1 if j.get("incomplete") else 0, -j["fit"]) for j in m["jobs"]]
    check("ranking: full descriptions first, then incomplete ones, then title-only, each group best first",
          order == sorted(order) and {g for g, _ in order} == {0, 1, 2}, order)
    check("...a match says so on the job", next(j for j in m["jobs"] if j["id"] == thin)["incomplete"] is True)
    m2, _ = match(top_k=50, hide_title_only=True)
    shown = {j["id"] for j in m2["jobs"]}
    check("'hide roles with no full description' hides the incomplete one and the title-only one", thin not in shown and ids["titled"] not in shown and full in shown)

    # Missing keywords have to explain a score under 100%.
    gap = add("Gap Intern", "Requirements\n- Understanding of vulnerability management and threat modeling\n"
              "- Experience with C++ and Python on Linux\n- Familiarity with consumer protection regulations\n")
    j = only(gap, threshold=1.0)                       # at this bar nothing is "met": every line has to say what it lacks
    kw = j["keywords_missing"]
    check("missing keywords: for an unmet line that names no skill, its phrases the resume does not have",
          any("vulnerability" in k or "threat model" in k for k in kw) and any("consumer protection" in k or "regulation" in k for k in kw), kw)
    check("...as short phrases, not single filler words, and nothing the resume has",
          all(2 <= len(k) <= 40 for k in kw) and not any(k in ("experience", "understanding", "familiarity", "c++", "python", "linux") for k in kw), kw)
    check("...and no more than six", len(kw) <= 6, kw)
    for mm in (m, match(top_k=50, threshold=0.99)[0], match(top_k=50, threshold=1.0)[0]):
        bad = [x["title"] for x in mm["jobs"] if not x.get("title_only") and round(x["fit"] * 100) < 100 and x["matched"] < x["total"]
               and not (x["skills_missing"] or x["keywords_missing"] or x["keywords_weak"])]
        check("every job with an unmet requirement shows what is missing (%d jobs)" % len(mm["jobs"]), bad == [], bad)
    check("a title-only job gets no derived keywords", all(not x["keywords_missing"] and not x["keywords_weak"] for x in m["jobs"] if x.get("title_only")))

    # Fixed mistakes in the named keywords.
    lex = add("Lexicon Intern", "Requirements\n- Join networking events and networking with leadership\n- Use the Visual Studio compiler and debugger\n"
              "- Reports in Adobe Analytics\n- Experience with deep learning and algorithms\n- Statistical inference for experiments\n"
              "- Use GitHub Copilot daily\n- Posix system calls in C\n")
    sk = set(next(x for x in call("/v1/jobs")[1]["data"] if x["id"] == lex)["skills"])
    check("keywords: 'networking events', a 'compiler' in passing, 'Adobe Analytics', 'statistical inference' and 'GitHub Copilot' are not skills",
          not ({"networking", "compilers", "Adobe Creative Suite", "inference", "Git"} & sk), sk)
    check("...'posix system calls' counts as operating systems", "operating systems" in sk, sk)
    r2 = RESUME + "\nCoursework: Data Structures\nBuilt models in PyTorch\n"
    others = [x["id"] for x in call("/v1/jobs")[1]["data"] if x["id"] != lex]
    code, m3 = call("/v1/match", {"resume": r2, "top_k": 5, "exclude": others})
    j3 = m3["jobs"][0]
    check("keywords: PyTorch on a resume covers 'deep learning', Data Structures covers 'algorithms'",
          "deep learning" in j3["skills_have"] and "algorithms" in j3["skills_have"] and not ({"deep learning", "algorithms"} & set(j3["skills_missing"])),
          (j3["skills_have"], j3["skills_missing"]))
    check("...and a keyword is never listed twice", len(j3["skills_have"]) == len(set(j3["skills_have"])) and len(j3["skills_missing"]) == len(set(j3["skills_missing"])))

    # What the page showed as "missing keywords" in December 2026 and should not have.
    soft = add("Language Intern", "Requirements\n- Fluent in English, both written and verbal\n- An entrepreneurial mindset\n"
               "- Understanding of Python tooling and vulnerability scanning\n")
    j = only(soft, threshold=1.0)
    kw = j["keywords_missing"] + j["keywords_weak"]
    check("keywords: a language, a mindset and a phrase around a skill the resume has are not missing keywords",
          not any(w in k for k in kw for w in ("english", "fluent", "entrepreneurial", "mindset", "python")), kw)
    check("...the real phrase on the same line still is", any("vulnerability" in k for k in kw), kw)

    # With enough jobs to count, wording only one company uses is not a keyword.
    for i in range(50):
        add("Filler role %d" % i, "Requirements\n- Experience with C++ on Linux\n- Knowledge of Python\n", company="Crowd %d" % i)
    add("Second voice", "Responsibilities\n- Run widget calibration for the lab\n- Review turbine telemetry dashboards\n", company="Other Co")
    own = add("One of a kind", "Responsibilities\n- Maintain the zebra migration ledger\n- Run widget calibration every week\n"
              "Requirements\n- Background in orbital debris mitigation\n", company="Lonely Co")
    j = only(own, threshold=1.0)
    kw = j["keywords_missing"]
    check("keywords: a phrase from a duty line that a second company also uses is kept", "widget calibration" in kw, kw)
    check("...one that only this post uses is dropped", not any("zebra" in k or "ledger" in k for k in kw), kw)
    check("...a qualification's own phrase is kept even when no other company says it", any("orbital debris" in k for k in kw), kw)
    plain = add("No headings", "The intern will review turbine telemetry dashboards every morning.\nThe intern runs widget calibration.\n"
                "The intern keeps the purple heron register.\nThe team ships firmware.\nThe group writes reports.\nThe lab meets weekly.\n"
                "The office is quiet.\nThe work is varied.\n", company="Plain Co")
    j = only(plain, threshold=1.0)
    kw = j["keywords_missing"]
    check("keywords: a post with no headings still says what is missing, from what other companies also ask for",
          ("widget calibration" in kw or "turbine telemetry dashboards" in kw) and not any("heron" in k for k in kw), kw)
    # ---- "GitHub Actions" is not Git. A post that asks for CI with GitHub Actions is not met by a resume that only lists Git.
    code, j = call("/v1/jobs", {"title": "CI Intern", "company": "Pipeline Co", "text":
                   "Requirements\n- Exposure to CI/CD pipelines (e.g., GitHub Actions) or static analysis tools\n- Comfortable with Git and code review"})
    ci_id = j.get("id")
    code, r = call("/v1/match", {"resume": "Sam Rivera\nSkills\nTools: VS Code, Git, Debugging\nProjects\n- Built a calculator app in Python", "top_k": 50, "jobs_from": "own"})
    ci = next((x for x in r.get("jobs", []) if x["id"] == ci_id), None)
    line = lambda words: next(q for q in ci["requirements"] if words in q["text"])
    check("a line about GitHub Actions does not count Git as shown", ci is not None and "Git" not in line("GitHub Actions")["skills_have"], ci and line("GitHub Actions"))
    check("...and a line that asks for Git still does", ci is not None and "Git" in line("Comfortable with Git")["skills_have"], ci and line("Comfortable with Git"))
    code, r = call("/v1/match", {"resume": "Sam Rivera\nProjects\n- Set up a GitHub Actions pipeline that builds and tests every push", "top_k": 50, "jobs_from": "own"})
    ci = next((x for x in r.get("jobs", []) if x["id"] == ci_id), None)
    check("a resume that uses GitHub Actions has it", ci is not None and "GitHub Actions" in line("GitHub Actions")["skills_have"], ci and line("GitHub Actions"))
    call("/v1/jobs/" + str(ci_id), method="DELETE")
finally:
    stop()
    shutil.rmtree(work, ignore_errors=True)

print("\n%s" % ("all passed" if not failed else "%d FAILED" % failed))
sys.exit(1 if failed else 0)
