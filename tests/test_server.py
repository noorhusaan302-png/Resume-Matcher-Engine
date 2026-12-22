"""
test_server.py - check a running server.

    ./engine --serve &            # start it first
    python tests/test_server.py       # or: python tests/test_server.py http://host:port

Uses only the standard library.
"""
import json, sys, urllib.error, urllib.request

BASE = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://127.0.0.1:8080"
failed = 0


def call(path, body=None, raw=None, method=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(BASE + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        try:
            return e.code, e.read().decode()
        except OSError:
            return e.code, ""


def check(name, ok, detail=""):
    global failed
    failed += not ok
    print(("PASS  " if ok else "FAIL  ") + name + ("  " + str(detail) if detail and not ok else ""))


code, text = call("/health")
check("GET /health", code == 200 and text.strip() == "ok", (code, text))

code, text = call("/")
check("GET / serves the demo page", code == 200 and "<html" in text.lower(), code)

code, text = call("/stats")
stats = json.loads(text) if code == 200 else {}
check("GET /stats", code == 200 and "requests" in stats, (code, text))
HAVE_GPT2, HAVE_MATCHER = stats.get("gpt2", False), stats.get("matcher", False)

code, text = call("/v1/models")
ids = [m["id"] for m in json.loads(text)["data"]] if code == 200 else []
check("GET /v1/models lists what is loaded",
      ("gpt2" in ids) == HAVE_GPT2 and ("all-MiniLM-L6-v2" in ids) == HAVE_MATCHER, (code, text))

# ---------------------------------------------------------------- GPT-2
if not HAVE_GPT2:
    code, text = call("/v1/completions", {"prompt": "hi"})
    check("503 for completions when GPT-2 is not loaded", code == 503, code)
else:

    body = {"model": "gpt2", "prompt": "The capital of France is", "max_tokens": 8, "temperature": 0}
    code, text = call("/v1/completions", body)
    first = json.loads(text) if code == 200 else {}
    ok = code == 200 and first["object"] == "text_completion" and first["usage"]["completion_tokens"] <= 8 \
         and isinstance(first["choices"][0]["text"], str) and first["choices"][0]["finish_reason"] in ("length", "stop")
    check("POST /v1/completions", ok, (code, text[:200]))

    code, text = call("/v1/completions", body)
    check("temperature 0 gives the same text twice",
          code == 200 and json.loads(text)["choices"][0]["text"] == first["choices"][0]["text"])

    code, text = call("/v1/completions", dict(body, stream=True))
    events = [l[6:] for l in text.split("\n") if l.startswith("data: ")]
    pieces = "".join(json.loads(e)["choices"][0]["text"] for e in events if e != "[DONE]")
    check("streaming gives the same text and ends with [DONE]",
          code == 200 and events and events[-1] == "[DONE]" and pieces == first["choices"][0]["text"], text[:200])

    code, text = call("/v1/completions", {"prompt": "café 日本 \U0001F600", "max_tokens": 6})
    check("non-English prompt returns valid JSON", code == 200 and "choices" in json.loads(text), (code, text[:200]))

    for name, kwargs in [("missing prompt", {"body": {"max_tokens": 5}}),
                         ("prompt is not a string", {"body": {"prompt": 5}}),
                         ("max_tokens too large", {"body": {"prompt": "hi", "max_tokens": 100000}}),
                         ("temperature out of range", {"body": {"prompt": "hi", "temperature": 50}}),
                         ("prompt longer than the context", {"body": {"prompt": "word " * 1200}}),
                         ("body is not JSON", {"raw": b"hello"})]:
        code, text = call("/v1/completions", **kwargs)
        check("400 when " + name, code == 400 and "error" in json.loads(text), (code, text[:200]))

    code, _ = call("/v1/completions", raw=b"x" * 70000)
    check("413 when the body is over 64 KB", code == 413, code)
    code, text = call("/stats")
    check("GET /stats counts completions", code == 200 and json.loads(text)["completions"] >= 4, (code, text))

# ---------------------------------------------------------------- resume matcher
JOB = """Backend Intern
About us
We build payment software.
What you'll do
- Build REST APIs in Java and Spring Boot
- Write unit tests for every change
Requirements
- Experience with Java or Python
- Knowledge of SQL databases such as PostgreSQL
Nice to have
- Familiarity with Docker and Kubernetes
Benefits
- Health insurance and paid time off
"""
RESUME = """Jane Doe
Languages: Java, Python, SQL
- Built a REST API in Java with Spring Boot and wrote 40 JUnit tests for it.
- Stored orders in a PostgreSQL database and tuned slow queries.
"""
if not HAVE_MATCHER:
    code, text = call("/v1/match", {"resume": RESUME})
    check("503 for match when the embedding model is not loaded", code == 503, code)
else:
    code, text = call("/v1/embeddings", {"input": ["hello world", "hello world", "something else"]})
    e = json.loads(text) if code == 200 else {}
    vecs = [d["embedding"] for d in e.get("data", [])]
    ok = code == 200 and len(vecs) == 3 and len(vecs[0]) == 384 and vecs[0] == vecs[1] and vecs[0] != vecs[2] \
         and abs(sum(x * x for x in vecs[0]) - 1) < 1e-3
    check("POST /v1/embeddings: 384 numbers, unit length, same text gives the same vector", ok, (code, text[:200]))
    code, text = call("/v1/embeddings", {"input": "one string"})
    check("POST /v1/embeddings accepts a single string", code == 200 and len(json.loads(text)["data"]) == 1, code)

    code, text = call("/v1/jobs", {"title": "Backend Intern (test)", "company": "TestCo", "text": JOB})
    job = json.loads(text) if code == 200 else {}
    kinds = {l["text"]: l["kind"] for l in job.get("lines", [])}
    ok = code == 200 and kinds.get("Experience with Java or Python") == "required" \
         and kinds.get("Familiarity with Docker and Kubernetes") == "preferred" \
         and kinds.get("Write unit tests for every change") == "responsibility" \
         and kinds.get("We build payment software.") == "boilerplate" and "Docker" in job["skills"]
    check("POST /v1/jobs sorts the lines into required / preferred / responsibility", ok, (code, text[:400]))
    jid = job.get("id", "")

    code, text = call("/v1/jobs")
    check("GET /v1/jobs lists it", code == 200 and any(j["id"] == jid for j in json.loads(text)["data"]), code)

    before = json.loads(call("/stats")[1])["embedding_cache"]
    code, text = call("/v1/match", {"resume": RESUME, "top_k": 50})
    m = json.loads(text) if code == 200 else {}
    mine = next((j for j in m.get("jobs", []) if j["id"] == jid), None)
    ok = code == 200 and mine is not None and 0 <= mine["fit"] <= 1 and mine["total"] == 5 \
         and {"Java", "Python", "SQL", "PostgreSQL", "REST", "Spring Boot"} <= set(mine["skills_have"]) \
         and set(mine["skills_missing"]) == {"Docker", "Kubernetes"} \
         and all(r["resume_line"] for r in mine["requirements"])
    check("POST /v1/match scores the job and finds the skills it has and lacks", ok, (code, text[:400]))
    # The page highlights resume lines: every requirement must point at the line it names.
    lines = m.get("resume_text_lines", [])
    ok = (code == 200 and len(lines) == m["resume_lines"] and mine is not None
          and all(0 <= r["resume_line_index"] < len(lines) and lines[r["resume_line_index"]] == r["resume_line"]
                  for r in mine["requirements"]))
    check("POST /v1/match returns the resume lines and which one each requirement landed on", ok, (code, text[:400]))
    fits = [j["fit"] for j in m.get("jobs", [])]
    check("matches come back best first", fits == sorted(fits, reverse=True))

    code, text = call("/v1/match", {"resume": RESUME, "top_k": 50})
    m2 = json.loads(text) if code == 200 else {}
    check("a second match is answered from the cache (nothing embedded twice)",
          code == 200 and m2["cache"]["misses"] == 0 and m2["cache"]["hits"] == m2["resume_lines"]
          and [j["fit"] for j in m2["jobs"]] == fits, m2.get("cache"))
    after = json.loads(call("/stats")[1])["embedding_cache"]
    check("GET /stats shows the cache hits", after["hits"] > before["hits"], (before, after))

    # The must-have and years rules (src/matching/fit_rules.h). "today" fixes what "present" means, so the numbers hold in any month.
    check("a skill only in the skills list is reported as listed, one in a line of work is not",
          mine is not None and "Python" in mine["skills_listed_only"] and "Java" not in mine["skills_listed_only"]
          and set(mine["skills_listed_only"]) <= set(mine["skills_have"]), mine and mine.get("skills_listed_only"))
    WARD = """Ward nurse wanted for a surgical floor.
Requirements
- Active RN license in this state
- 5+ years of bedside nursing in a hospital
- Experience charting in an electronic record
Nice to have
- PALS certification
"""
    LPN = """Ana Ruiz
Licensed Practical Nurse, Elder Care Home, 2024 to present
- Give medications and chart every visit in the electronic record
Practical Nursing diploma, 2024
State LPN license, CPR card
"""
    RN = """Kim Tate, RN
Registered Nurse, City Hospital, 2018 to present
- Bedside nursing on a surgical ward, charting every shift in the electronic record
Bachelor of Science in Nursing, 2018
"""
    code, text = call("/v1/jobs", {"title": "Ward Nurse (test)", "company": "TestCo", "text": WARD})
    ward = json.loads(text).get("id", "") if code == 200 else ""
    def ward_match(resume, **more):
        code, text = call("/v1/match", dict({"resume": resume, "top_k": 50, "today": 202612}, **more))
        m = json.loads(text) if code == 200 else {}
        return m, next((j for j in m.get("jobs", []) if j["id"] == ward), None)
    m, lpn = ward_match(LPN)
    line = next((r for r in (lpn or {}).get("requirements", []) if r["text"].startswith("Active RN")), None)
    gap = (5 - 29 / 12) / 5                                       # mid 2024 to December 2026 is 29 months of the 5 years asked
    want = 0.65 * (1 - 0.40 * gap ** 0.5)
    ok = lpn is not None and lpn["must_have_missing"] == ["RN"] and lpn["years_asked"] == 5 and abs(lpn["years_shown"] - 29 / 12) < 0.01 \
         and abs(lpn["fit"] - lpn["fit_lines"] * want) < 0.002 and m["rules"] is True and abs(m["resume_years"] - 29 / 12) < 0.01
    check("a required licence the resume lacks and too few years cut the fit: fit = fit_lines x 0.65 x the years factor", ok, lpn and (lpn["fit"], lpn["fit_lines"], want))
    check("...and the licence line is not met, however close the wording",
          line is not None and line["must_have"] == "RN" and line["must_have_shown"] is False and line["score"] <= 0.2 and line["matched"] is False, line)
    pals = next((r for r in (lpn or {}).get("requirements", []) if r["text"].startswith("PALS")), None)
    check("...a nice-to-have certification is not met either, but is not counted as a missing must-have",
          pals is not None and pals["must_have_shown"] is False and pals["score"] <= 0.2 and "PALS" not in lpn["must_have_missing"], pals)
    m, rn = ward_match(RN)
    check("a resume with the licence and the years keeps its line-by-line score",
          rn is not None and rn["must_have_missing"] == [] and rn["fit"] == rn["fit_lines"] and m["resume_degree"] == 2
          and lpn is not None and rn["fit"] > lpn["fit"], rn and (rn["fit"], rn["fit_lines"], rn["must_have_missing"]))
    m, off = ward_match(LPN, rules=False)
    check('"rules": false gives the line-by-line score alone', off is not None and m["rules"] is False and off["fit"] == off["fit_lines"]
          and off["must_have_missing"] == [] and lpn is not None and off["fit"] > lpn["fit"], off and (off["fit"], off["fit_lines"]))
    check("a two-word qualification that names a must-have is a line of its own, but only for the rules",
          lpn is not None and off is not None and lpn["total"] == 4 and off["total"] == 3 and all(not r["text"].startswith("PALS") for r in off["requirements"]),
          lpn and off and (lpn["total"], off["total"]))
    m, early = ward_match(LPN, today=202412)
    check('"today" says what "present" means: mid 2024 to December 2024 is 5 months', early is not None and abs(early["years_shown"] - 5 / 12) < 0.01, early and early["years_shown"])
    for name, body in [("rules is not true or false", {"resume": RESUME, "rules": "no"}), ("today is not a month", {"resume": RESUME, "today": 20261})]:
        code, text = call("/v1/match", body)
        check("400 when " + name, code == 400 and "error" in json.loads(text), (code, text[:200]))
    call("/v1/jobs/" + ward, method="DELETE")

    for name, body in [("resume is missing", {"top_k": 3}), ("resume is not a string", {"resume": 5}),
                       ("top_k is out of range", {"resume": RESUME, "top_k": 9999}),
                       ("threshold is out of range", {"resume": RESUME, "threshold": 7})]:
        code, text = call("/v1/match", body)
        check("400 when " + name, code == 400 and "error" in json.loads(text), (code, text[:200]))
    for name, body in [("job has no title", {"text": JOB}), ("job has no text", {"title": "x"}),
                       ("job link is not a web link", {"title": "x", "text": JOB, "url": "javascript:alert(1)"}),
                       ("job is only boilerplate", {"title": "x", "text": "Benefits\n- Health insurance and paid time off"})]:
        code, text = call("/v1/jobs", body)
        check("400 when " + name, code == 400 and "error" in json.loads(text), (code, text[:200]))
    code, text = call("/v1/embeddings", {"input": ["x"] * 65})
    check("400 when too many texts are embedded at once", code == 400, code)
    code, _ = call("/v1/match", raw=b"x" * 300000)
    check("413 when a match body is over 256 KB", code == 413, code)

    code, text = call("/v1/jobs/" + jid, method="DELETE")
    check("DELETE /v1/jobs/{id}", code == 200 and json.loads(text)["deleted"] is True, (code, text))
    code, text = call("/v1/jobs/" + jid, method="DELETE")
    check("404 when deleting it again", code == 404, code)

# ---------------------------------------------------------------- resume parsing (no model needed)
FULL = """JANE Q. DOE
jane.doe@example.com | 555-123-4567 | github.com/janedoe

EDUCATION
University of Maryland College Park, MD
B.S. in Computer Science | Expected May 2027

SKILLS
Languages: Python, Go, C++
Tools: Docker, Git

PROJECTS
Chess Engine - C++, SDL | GitHub Jan - Mar 2026
- Wrote a minimax search with alpha-beta pruning.
- Added an opening book of 2,000 positions.

EXPERIENCE
Acme Corp Reston, VA
Software Engineering Intern Jun 2025 - Aug 2025
- Built a REST API in Go used by 3 teams.
"""
code, text = call("/v1/parse", {"resume": FULL})
p = json.loads(text) if code == 200 else {}
ok = code == 200 and p["name"] == "Jane Q. Doe" and p["email"] == "jane.doe@example.com" and p["phone"] == "555-123-4567" \
     and p["education"]["school"] == "University of Maryland" and p["education"]["degree"] == "B.S. in Computer Science" \
     and p["education"]["graduation"] == "Expected May 2027" \
     and [s["category"] for s in p["skills"]] == ["Languages", "Tools"] and p["skills"][0]["items"] == ["Python", "Go", "C++"] \
     and len(p["projects"]) == 1 and p["projects"][0]["title"] == "Chess Engine" and p["projects"][0]["tech"] == "C++, SDL" \
     and p["projects"][0]["dates"] == "Jan - Mar 2026" and len(p["projects"][0]["bullets"]) == 2 \
     and len(p["experience"]) == 1 and p["experience"][0]["title"] == "Software Engineering Intern" \
     and p["experience"][0]["org"] == "Acme Corp" and p["experience"][0]["dates"] == "Jun 2025 - Aug 2025" \
     and "Docker" in p["recognised_skills"]
check("POST /v1/parse reads name, contact, education, skills, projects and jobs", ok, (code, text[:500]))
# A company's pitch is not a list of requirements, and a year of college is not a year of work.
PITCH = """What you'll do
Build REST services in Python for the billing team.
Why Acme
Publish work used by the broader AI community.
Own meaningful problems from day one with a small group of founders.
You may be a good fit if you have
Must have completed at least one year of education.
Experience with Python and SQL.
Genuine curiosity and a willingness to work hard.
Perks
A monthly stipend and catered lunch every day.
"""
code, text = call("/v1/jobs", {"title": "Pitch Test Intern", "company": "Acme", "text": PITCH})
pitch_id = json.loads(text).get("id") if code in (200, 201) else None
code, text = call("/v1/match", {"resume": "SKILLS\nPython, SQL\nPROJECTS\n- Built a REST API in Python with a SQL database.\n", "top_k": 50, "llm": False})
got = next((j for j in json.loads(text)["jobs"] if j["id"] == pitch_id), None) if code == 200 else None
lines = [r["text"] for r in got["requirements"]] if got else []
check("a \"Why <company>\" section and perks are not scored", got is not None and len(lines) == 4
      and not any("broader" in l or "founders" in l or "stipend" in l for l in lines), lines)
check("what comes after the pitch is read as required",
      got is not None and all(r["kind"] == "required" for r in got["requirements"] if "SQL" in r["text"] or "education" in r["text"]), got)
check("a year of education is not a year of work", got is not None and got["years_asked"] == 0, got and got["years_asked"])
check("no keyword from the pitch", got is not None and not any("broader" in k for k in got["keywords_missing"] + got["keywords_weak"]), got)
long_line = "Experience with Python " + "x" * 976 + "\u2014" * 20      # a dash sits on the 1,000th byte
code, text = call("/v1/jobs", {"title": "Long Line Intern", "company": "Acme", "text": "Requirements\n" + long_line})
long_id = json.loads(text).get("id") if code in (200, 201) else None
raw = urllib.request.urlopen(urllib.request.Request(BASE + "/v1/match", data=json.dumps({"resume": "Python", "top_k": 50, "llm": False}).encode(),
                                                    headers={"Content-Type": "application/json"})).read()
try: raw.decode("utf-8"); whole = True
except UnicodeDecodeError: whole = False
check("a long line is not cut in the middle of a character", whole)
for i in (pitch_id, long_id):
    if i: call("/v1/jobs/%s" % i, method="DELETE")

code, text = call("/v1/parse", {"resume": 7})
check("400 when a resume to parse is not a string", code == 400, code)

code, _ = call("/nope")
check("404 for an unknown path", code == 404, code)

print("\nALL PASSED" if not failed else f"\n{failed} CHECK(S) FAILED")
sys.exit(1 if failed else 0)
