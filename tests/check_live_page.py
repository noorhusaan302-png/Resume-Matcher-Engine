#!/usr/bin/env python3
"""check_live_page.py - drives the live-job part of demo.html in a real browser against a
real server: the "open internships" line with its credit, the filters, what a listed job
adds to a card, and the "Mark applied" tracker that lives in the browser.

Needs Python Playwright with Chromium. Start a server with an EMPTY job list first:

    ./engine --serve --port 8093 --jobs /tmp/check_live_jobs.json --bulk-dir /tmp/check_live_bulk
    python3 tests/check_live_page.py http://127.0.0.1:8093

Options:  --shots DIR   where the screenshots go (default: a new temp folder)
Exit code 0 = every check passed.
"""
import argparse, json, os, sys, tempfile, time, urllib.request

from playwright.sync_api import sync_playwright

DESKTOP = {"width": 1280, "height": 900}
PHONE = {"width": 390, "height": 844}
NOW = int(time.time())
H, D = 3600, 86400
checks = []


def check(name, ok, detail=""):
    checks.append(ok)
    print("%-4s %s%s" % ("ok" if ok else "FAIL", name, ("   [" + str(detail)[:240] + "]") if detail != "" and not ok else ""))


def post(base, path, body):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode())


def job(title, company, skill, **meta):
    text = ("%s is hiring an intern.\n\nRequirements\n- Experience with %s on Linux\n- Familiarity with testing and code review\n"
            "- Knowledge of data structures\n" % (company, skill))
    d = {"title": title, "company": company, "url": "https://example.com/apply/" + company.lower().replace(" ", "-"), "text": text}
    d.update(meta)
    return d


JOBS = [
    job("Inference Intern", "Fresh Labs", "C++ and CUDA", posted=NOW - 5 * H, fetched=NOW - 600, location="San Francisco, CA", source="SimplifyJobs, vanshb03", category="software",
        regions="us", levels="sophomore,junior", grad_from=202712, grad_to=202812, size="startup", facts=1),
    job("ML Intern", "Week AI", "Python and PyTorch", posted=NOW - 4 * D, fetched=NOW - 600, location="Austin, TX", source="vanshb03", category="ai", regions="us", levels="grad", size="big", facts=1),
    job("Backend Intern", "Old Networks", "Java and SQL", posted=NOW - 20 * D, fetched=NOW - 600, location="New York, NY; Remote", source="SimplifyJobs", category="software",
        regions="us", remote=True, grad_from=202905, size="mid", facts=1),
    job("GPU Intern", "Nospons Compute", "CUDA kernels", posted=NOW - 6 * H, fetched=NOW - 600, location="Vancouver, BC, Canada", source="SimplifyJobs", category="hardware", no_sponsorship=True,
        regions="canada", size="big", facts=1),
    job("Kernel Intern", "Citizen Defense", "C and Linux drivers", posted=NOW - 7 * H, fetched=NOW - 600, location="Laurel, MD", source="vanshb03", category="software",
        no_sponsorship=True, citizen_only=True),
    dict(job("Software Engineer Intern", "Title Only Co", "x", posted=NOW - 2 * H, fetched=NOW - 600, location="Remote", source="vanshb03", category="software", title_only=True, remote=True),
         text="Software Engineer Intern at Title Only Co. Software engineering internship in Remote."),
    job("Cache Intern", "Hand Added", "C and HTTP caching"),
]
RESUME = ("Sam Rivera\nsam@example.com\n\nSkills\nC++, Python, CUDA, Linux, SQL\n\nProjects\nInference engine\n"
          "- Wrote a transformer inference engine in C++ with CUDA kernels on Linux\n- Built an HTTP caching proxy in C with tests and code review\n")


def titles(page):
    return page.eval_on_selector_all("#cards .card:not(.own) h2", "els => els.map(e => e.textContent)")     # the listed jobs; a person's own are apart


def own_titles(page):
    return page.eval_on_selector_all("#cards .card.own h2", "els => els.map(e => e.textContent)")


def run_match(page):
    page.click("#mgo")
    page.wait_for_function("!document.getElementById('mgo').disabled && !document.getElementById('results').hidden", timeout=60000)
    page.wait_for_timeout(150)
    return titles(page)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--shots")
    a = ap.parse_args()
    base = a.base.rstrip("/")
    shots = a.shots or tempfile.mkdtemp(prefix="live_page_")
    os.makedirs(shots, exist_ok=True)

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        ctx = browser.new_context(viewport=DESKTOP)
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))

        # ---------------------------------------------------------------- no list loaded: nothing new shows
        page.goto(base + "/")
        page.wait_for_function("document.getElementById('backend').textContent.includes('live')", timeout=20000)
        check("with no job list loaded the live bar stays hidden", page.is_hidden("#live"))

        for j in JOBS:
            post(base, "/v1/jobs", j)
        page.reload()
        page.wait_for_selector("#live:not([hidden])", timeout=20000)

        # ---------------------------------------------------------------- the line above the filters
        check("the bar says how many internships are open", page.inner_text("#livecount") == "6 open internships", page.inner_text("#livecount"))
        check("...and when the list was last read", page.inner_text("#liveupd") == "updated 10 min ago", page.inner_text("#liveupd"))
        links = page.eval_on_selector_all("#live .credit a", "els => els.map(e => [e.textContent, e.href, e.target, e.rel])")
        check("the credit names both lists and links to them in a new tab",
              links == [["SimplifyJobs", "https://github.com/SimplifyJobs/Summer2027-Internships", "_blank", "noopener noreferrer"],
                        ["vanshb03", "https://github.com/vanshb03/Summer2027-Internships", "_blank", "noopener noreferrer"]], links)
        check("'Powered by' is written out", "Powered by SimplifyJobs and vanshb03" in " ".join(page.inner_text("#live .credit").split()))
        check("the jobs panel counts the listed jobs but lists only the hand-added one",
              page.inner_text("#jobcount").strip() == "1 saved · 6 from the lists" and page.locator("#joblist li").count() == 1, page.inner_text("#jobcount"))

        check("the note by the Match button counts every job that will be matched", page.inner_text("#mnote") == "against 7 saved jobs", page.inner_text("#mnote"))

        # ---------------------------------------------------------------- matching, and what a card shows
        page.fill("#resume", RESUME)
        got = run_match(page)
        check("no filter: every listed job is ranked", len(got) == 6, got)
        heads = page.locator("#cards .grouphead").all_inner_texts()
        check("the job added by hand comes first, in a group of its own, above the listed ones",
              own_titles(page) == ["Cache Intern"] and [h.lower() for h in heads] == ["your job", "from the internship lists"] and
              page.evaluate("document.querySelector('#cards .card').classList.contains('own')"), (own_titles(page), heads))
        check("no card carries a 'not met' list any more", page.locator("#cards .notmet").count() == 0)
        card = page.locator("#cards .card", has_text="Fresh Labs")
        check("a listed job shows where it is and how old the post is", card.locator(".where").inner_text() == "San Francisco, CA · posted 5 h ago", card.locator(".where").inner_text())
        tags = card.locator(".tags").first.locator(".tag").all_inner_texts()
        check("...a 'new' tag under 48 hours, and both lists it came from", tags[0] == "new" and tags[-1] == "from SimplifyJobs and vanshb03", tags)
        check("...and what the post says about who it is for: class years, graduation dates, and the company's estimated size",
              tags[1:-1] == ["for sophomores, juniors", "graduating Dec 2027 to Dec 2028", "startup or small company"], tags)
        t2 = page.locator("#cards .card", has_text="Old Networks").locator(".tags").first.locator(".tag").all_inner_texts()
        check("...an open-ended graduation window reads 'or later'", "graduating May 2029 or later" in t2 and "mid-size company" in t2, t2)
        apply = card.locator("a.applybtn")
        check("...an Apply link to the post, opened in a new tab", apply.get_attribute("href") == "https://example.com/apply/fresh-labs" and
              apply.get_attribute("target") == "_blank" and "noopener" in apply.get_attribute("rel"))
        t = page.locator("#cards .card", has_text="Citizen Defense").locator(".tags").first.locator(".tag").all_inner_texts()
        check("a citizen-only job says so (and not also 'no sponsorship')", "U.S. citizens only" in t and "no sponsorship" not in t, t)
        t = page.locator("#cards .card", has_text="Nospons Compute").locator(".tags").first.locator(".tag").all_inner_texts()
        check("a no-sponsorship job says so", "no sponsorship" in t, t)
        t = page.locator("#cards .card", has_text="Title Only Co").locator(".tags").first.locator(".tag").all_inner_texts()
        check("a job with no fetched description is marked", "description not available" in t, t)
        tcard = page.locator("#cards .card", has_text="Title Only Co")
        fit = " ".join(tcard.locator(".fit").inner_text().split()).lower()
        check("...it does not count 'requirements met' or call itself a strong match: it says the score is from the title",
              "from the title only" in fit and "title match" in fit and "requirements met" not in fit and "strong" not in fit, fit)
        check("...it is listed after every job that has a description", got[-1] == "Software Engineer Intern", got)
        tcard.locator("summary").click()
        check("...and opened up, it says these are not the job's requirements",
              tcard.locator("summary").inner_text() == "what this score is from" and "not its requirements" in tcard.locator(".titlenote").inner_text()
              and {t.lower() for t in tcard.locator(".reqs .kind").all_inner_texts()} == {"from the title"}, tcard.locator(".reqs .kind").all_inner_texts())
        check("a job with a description still counts its requirements", "requirements met" in card.locator(".fit").inner_text())
        tcard.screenshot(path=os.path.join(shots, "title_only_card.png"))
        page.check("#fdesc")
        g2 = run_match(page)
        check("'Hide roles with no full description' takes it out", len(g2) == 5 and page.locator("#cards .card", has_text="Title Only Co").count() == 0, g2)
        page.uncheck("#fdesc")
        run_match(page)
        t = page.locator("#cards .card", has_text="Old Networks")
        check("an old post has no 'new' tag", "new" not in t.locator(".tags").first.locator(".tag").all_inner_texts() and "posted 20 days ago" in t.locator(".where").inner_text())
        hand = page.locator("#cards .card", has_text="Hand Added")
        check("a hand-added job gets none of it: no Apply button, no Mark applied, no where line",
              hand.locator(".applybtn").count() == 0 and hand.locator(".markbtn").count() == 0 and hand.locator(".where").count() == 0)
        page.screenshot(path=os.path.join(shots, "live_desktop.png"), full_page=True)

        check("with no filter there is no 'showing N of M' notice", page.is_hidden("#narrow"))

        # ---------------------------------------------------------------- filters
        page.select_option("#fwithin", "48")
        got = run_match(page)
        note = page.inner_text("#narrowtext")
        check("a filter that hides jobs says so in plain sight: how many are shown, of how many, and why",
              page.is_visible("#narrow") and note.startswith("Showing %d of 6 listed jobs: " % len(got)) and "hidden by your filters" in note, note)
        page.click("#narrowclear")
        page.wait_for_function("document.getElementById('narrow').hidden && document.querySelectorAll('#cards .card').length === 7", timeout=60000)
        check("'Show everything' clears the filters, matches again and forgets them",
              page.input_value("#fwithin") == "" and json.loads(page.evaluate("localStorage.getItem('live-filters')"))["within"] == "")
        # place, company size, class year, graduation
        def only(sel, value):
            for other in ("#floc", "#fsize", "#flevel", "#fgrad"):
                page.select_option(other, value if other == sel else "")
            return set(run_match(page))
        everyone = {"Inference Intern", "ML Intern", "Backend Intern", "GPU Intern", "Kernel Intern", "Software Engineer Intern"}
        check("location: United States", only("#floc", "us") == {"Inference Intern", "ML Intern", "Backend Intern"})
        check("location: Canada", only("#floc", "canada") == {"GPU Intern"})
        check("location: remote", only("#floc", "remote") == {"Backend Intern", "Software Engineer Intern"})
        check("company: startups and small", only("#fsize", "startup") == {"Inference Intern"})
        check("company: large", only("#fsize", "big") == {"ML Intern", "GPU Intern"})
        check("I am a sophomore: the grad-only role goes, roles that name no year stay", only("#flevel", "sophomore") == everyone - {"ML Intern"})
        check("I am a grad student: the role for sophomores and juniors goes", only("#flevel", "grad") == everyone - {"Inference Intern"})
        opts = page.eval_on_selector_all("#fgrad option", "els => els.map(e => e.textContent)")
        check("I graduate: May, August and December of this year and the next five", opts[0] == "any time" and len(opts) == 19 and "December 2028" in opts, opts[:5])
        check("I graduate December 2028: inside one role's dates, before another's", only("#fgrad", "202812") == everyone - {"Backend Intern"})
        check("I graduate May 2030: after the first role's dates, inside the open-ended one", only("#fgrad", "203005") == everyone - {"Inference Intern"})
        page.select_option("#fgrad", ""); page.select_option("#floc", "us"); page.select_option("#flevel", "sophomore"); page.select_option("#fsize", "startup")
        check("the new filters together", set(run_match(page)) == {"Inference Intern"})
        page.reload()
        page.wait_for_selector("#live:not([hidden])", timeout=20000)
        check("...and they are remembered after a reload", page.input_value("#floc") == "us" and page.input_value("#flevel") == "sophomore" and page.input_value("#fsize") == "startup")
        page.fill("#resume", RESUME)
        run_match(page)
        page.click("#narrowclear")
        page.wait_for_function("document.getElementById('narrow').hidden && document.querySelectorAll('#cards .card').length === 7", timeout=60000)
        check("'Show everything' clears them too", [page.input_value(x) for x in ("#floc", "#fsize", "#flevel", "#fgrad")] == ["", "", "", ""])

        page.select_option("#fwithin", "48")
        got = run_match(page)
        check("posted within 48 hours", set(got) == {"Inference Intern", "GPU Intern", "Kernel Intern", "Software Engineer Intern"}, got)
        check("...the summary says how many listed jobs the filters hid, and the job added by hand is still shown", "2 hidden by your filters" in page.inner_text("#meta") and own_titles(page) == ["Cache Intern"], page.inner_text("#meta"))
        page.check("#fspons")
        got = run_match(page)
        check("hide no-sponsorship (which covers citizen-only roles too)", set(got) == {"Inference Intern", "Software Engineer Intern"}, got)
        page.uncheck("#fspons"); page.check("#fcit")
        got = run_match(page)
        check("hide citizen-only", set(got) == {"Inference Intern", "GPU Intern", "Software Engineer Intern"}, got)
        page.uncheck("#fcit"); page.select_option("#fwithin", "168"); page.select_option("#fcat", "ai")
        got = run_match(page)
        check("kind of role, with posted within 7 days", got == ["ML Intern"], got)
        page.select_option("#fcat", "quant")
        got = run_match(page)
        check("filters that leave nothing say so plainly", got == [] and page.inner_text("#narrowtext").startswith("Showing 0 of 6 listed jobs: 6 hidden by your filters") and
              own_titles(page) == ["Cache Intern"], page.inner_text("#narrowtext"))
        page.select_option("#fcat", ""); page.select_option("#fwithin", "")
        page.eval_on_selector("#fmin", "e => { e.value = 0.95; e.dispatchEvent(new Event('input')); e.dispatchEvent(new Event('change')); }")
        check("the minimum-match slider shows its value", page.inner_text("#fminv") == "95%", page.inner_text("#fminv"))
        page.eval_on_selector("#fmin", "e => { e.value = 0; e.dispatchEvent(new Event('input')); e.dispatchEvent(new Event('change')); }")
        check("...and 'off' at zero", page.inner_text("#fminv") == "off")

        # ---------------------------------------------------------------- the applied tracker
        got = run_match(page)
        card = page.locator("#cards .card", has_text="Fresh Labs")
        btn = card.locator(".markbtn")
        check("Mark applied starts unpressed", btn.inner_text().lower() == "mark applied" and btn.get_attribute("aria-pressed") == "false")
        btn.click()
        check("pressing it marks the card", btn.get_attribute("aria-pressed") == "true" and "applied" in btn.inner_text().lower() and
              "applied" in (card.get_attribute("class") or ""), btn.inner_text())
        check("...and the count next to the filter goes up", page.inner_text("#appliedn") == "(1)", page.inner_text("#appliedn"))
        stored = page.evaluate("JSON.parse(localStorage.getItem('applied-jobs'))")
        check("the mark is kept in this browser, with the job's name", len(stored) == 1 and list(stored.values())[0]["title"] == "Inference Intern" and
              list(stored.values())[0]["company"] == "Fresh Labs", stored)
        page.check("#fapplied")
        got = run_match(page)
        check("hide roles I marked applied", "Inference Intern" not in got and len(got) == 5, got)
        page.reload()
        page.wait_for_selector("#live:not([hidden])", timeout=20000)
        check("after a reload the mark and the filter choice are still there", page.inner_text("#appliedn") == "(1)" and page.is_checked("#fapplied"))
        page.uncheck("#fapplied")
        page.fill("#resume", RESUME)
        got = run_match(page)
        btn = page.locator("#cards .card", has_text="Fresh Labs").locator(".markbtn")
        check("the card comes back marked", len(got) == 6 and btn.get_attribute("aria-pressed") == "true")
        btn.click()
        check("pressing again takes the mark off", btn.get_attribute("aria-pressed") == "false" and page.inner_text("#appliedn") == "" and
              page.evaluate("localStorage.getItem('applied-jobs')") == "{}")

        # a second visitor (another browser profile) sees no marks: nothing went to the server
        page.locator("#cards .card", has_text="Week AI").locator(".markbtn").click()
        other = browser.new_context(viewport=DESKTOP)
        p2 = other.new_page()
        p2.goto(base + "/")
        p2.wait_for_selector("#live:not([hidden])", timeout=20000)
        check("another visitor has their own, empty, list of marks", p2.inner_text("#appliedn") == "" and p2.evaluate("localStorage.getItem('applied-jobs')") is None)
        other.close()

        # storage that holds rubbish must not break the page
        page.evaluate("localStorage.setItem('applied-jobs', 'not json'); localStorage.setItem('live-filters', '[1,2')")
        page.reload()
        page.wait_for_selector("#live:not([hidden])", timeout=20000)
        page.fill("#resume", RESUME)
        got = run_match(page)
        check("rubbish in the browser's storage is ignored", len(got) == 6 and page.inner_text("#appliedn") == "")

        # ---------------------------------------------------------------- phone width
        phone = browser.new_context(viewport=PHONE)
        p3 = phone.new_page()
        p3.goto(base + "/")
        p3.wait_for_selector("#live:not([hidden])", timeout=20000)
        p3.fill("#resume", RESUME)
        run_match(p3)
        wide = p3.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
        check("on a phone nothing sticks out sideways", wide <= 1, wide)
        p3.screenshot(path=os.path.join(shots, "live_phone.png"), full_page=True)
        phone.close()

        # ---------------------------------------------------------------- a load this browser did not start (--live)
        slow = [job("Loader Job %d" % i, "Loader Co %d" % i, "tool number %d" % i, posted=NOW - 3600, fetched=NOW - 600, source="SimplifyJobs") for i in range(40)]
        made = [post(base, "/v1/bulk/jobs", {"jobs": slow[i:i + 10]}) for i in (0, 10, 20, 30)]
        page.reload()
        page.wait_for_selector("#live:not([hidden])", timeout=20000)
        page.wait_for_timeout(1200)
        check("batches this browser did not start get no card, however many there are", page.locator(".bwrap").count() == 0, page.locator(".bwrap").count())
        check("...and the 'Batches' heading stays away", page.is_hidden("#beyebrow"))
        page.wait_for_function("document.getElementById('livecount').textContent === '46 open internships' && document.getElementById('liveupd').textContent.startsWith('updated')", timeout=120000)
        check("the one line counts the jobs as they arrive and goes back to 'updated' when the load is over", True)

        # ---------------------------------------------------------------- missing keywords explain a score under 100%
        info = page.evaluate("""() => {
          const req = (text, matched) => ({ text, kind: "required", matched, score: matched ? 0.9 : 0.2, resume_line: matched ? "a line" : "" });
          const base = { id: "x", title: "Made Up Intern", company: "Nowhere", url: "", fit: 0.4, matched: 1, total: 3, skills_have: ["C++"],
                         requirements: [req("Experience with C++", true), req("Understanding of threat modeling", false), req("Docker in production", false)] };
          const rows = c => [...c.querySelectorAll(".tags.gap")].map(r => [r.querySelector(".lab").textContent, [...r.querySelectorAll(".tag")].map(t => t.textContent)]);
          document.getElementById("results").hidden = false;
          const both = card(Object.assign({}, base, { skills_missing: ["Docker"], keywords_missing: ["threat modeling", "Docker"], keywords_weak: [] }), 0, [], null);
          document.getElementById("cards").append(both);
          const derived = card(Object.assign({}, base, { skills_missing: [], keywords_missing: ["threat modeling"], keywords_weak: [] }), 0, [], null);
          const weak = card(Object.assign({}, base, { fit: 0.9, skills_missing: [], keywords_missing: [], keywords_weak: ["threat modeling"] }), 0, [], null);
          const full = card(Object.assign({}, base, { fit: 1, matched: 3, skills_missing: [], keywords_missing: [], keywords_weak: [] }), 0, [], null);
          const old = card(Object.assign({}, base, { skills_missing: ["Docker"] }), 0, [], null);            // an answer without the new fields
          const inc = card(Object.assign({}, base, { incomplete: true, source: "SimplifyJobs", skills_missing: [], keywords_missing: ["threat modeling"] }), 0, [], null);
          return { both: rows(both), derived: rows(derived), weak: rows(weak), full: rows(full), old: rows(old), notmet: both.querySelector(".notmet") === null,
                   incFit: inc.querySelector(".fit").innerText, incTags: [...inc.querySelector(".tags").querySelectorAll(".tag")].map(t => t.textContent),
                   incNote: (inc.querySelector(".titlenote") || {}).textContent || "", incClass: inc.classList.contains("incomplete") };
        }""")
        check("missing keywords: named skills first, then the words of unmet requirements, nothing twice",
              info["both"] == [["missing keywords", ["Docker", "threat modeling"]]], info["both"])
        check("...a job that names no missing skill still says what is missing", info["derived"] == [["missing keywords", ["threat modeling"]]], info["derived"])
        check("...when the resume has every word, the row reads 'weakest on'", info["weak"] == [["weakest on", ["threat modeling"]]], info["weak"])
        check("...a full match has no such row, and an answer without the new fields still works",
              info["full"] == [] and info["old"] == [["missing keywords", ["Docker"]]], (info["full"], info["old"]))
        check("...and the card has no 'not met' list", info["notmet"])
        fit = " ".join(info["incFit"].split()).lower()
        check("an incomplete description says so: no 'requirements met', no verdict, a tag and a note",
              "from 3 lines of the post" in fit and "partial description" in fit and "requirements met" not in fit and "match" not in fit.replace("partial description", "")
              and "description incomplete" in info["incTags"] and "says little" in info["incNote"] and info["incClass"], (fit, info["incTags"]))
        check("the filter is worded for both kinds", "no full description" in page.inner_text("label:has(#fdesc)"))
        page.locator("#cards .card", has_text="Made Up Intern").screenshot(path=os.path.join(shots, "missing_keywords_card.png"))

        # ---------------------------------------------------------------- small things found by clicking through the page
        words = page.evaluate("() => [0.95, 0.7, 0.69, 0.51, 0.5, 0.49, 0.35, 0.2].map(f => verdictOf(f)[1])")
        check("the word next to a score: strong from 70%, fair from 50%, partial to 35%, weak under that",
              words == ["Strong match", "Strong match", "Fair match", "Fair match", "Fair match", "Partial match", "Partial match", "Weak match"], words)
        check("...so a job that meets half of what it asks for is not called a strong match",
              "fair" in page.evaluate("() => verdict(0.51).className"))
        page.set_viewport_size(DESKTOP)
        bar = page.evaluate("""() => { const b = document.getElementById("jmode"), f = document.getElementById("jfile");
          return { hidden: b.hidden, lines: [b, f].map(n => n.getClientRects().length), tall: [b, f].map(n => Math.round(n.getBoundingClientRect().height)),
                   count: document.getElementById("jobcount").textContent }; }""")
        check("the jobs bar keeps 'add as text' and 'add a file' on one line next to the job count",
              not bar["hidden"] and bar["lines"] == [1, 1] and max(bar["tall"]) <= 34 and "saved" in bar["count"], bar)
        text = page.evaluate("""() => { const r = chosen(), t = document.getElementById("resume");
          const had = r.bytes; r.bytes = new Uint8Array([1]); R.asText = false;
          t.value = Array.from({ length: 80 }, (_, i) => "line " + i).join("\\n"); t.setSelectionRange(t.value.length, t.value.length); t.scrollTop = 9999;
          document.getElementById("rmode").hidden = false; window.scrollTo(0, 0);
          document.getElementById("rmode").click();
          const out = { asText: R.asText, focus: document.activeElement === t, caret: t.selectionStart, top: t.scrollTop, page: window.scrollY };
          r.bytes = had; R.asText = false; t.value = r.text; drawResumes(); return out; }""")
        check("'show as text' opens the text at its first line and does not move the page",
              text["asText"] and text["focus"] and text["caret"] == 0 and text["top"] == 0 and text["page"] == 0, text)
        run_match(page)
        page.locator("#cards .card .hlbtn").first.click()
        page.wait_for_selector(".viewer.on")
        page.evaluate("() => document.activeElement && document.activeElement.blur()")
        page.keyboard.press("Escape")
        check("Esc closes the highlighted resume even when the focus is on nothing inside it", page.locator(".viewer.on").count() == 0)

        pdf_columns = page.evaluate("""async () => {
          const previous = pdfjsReady;
          const item = (str, x, width) => ({ str, transform: [1, 0, 0, 1, x, 700], width, height: 10 });
          const fakePage = {
            getViewport: () => ({ width: 600, height: 800, convertToViewportPoint: (x, y) => [x, 800 - y] }),
            getTextContent: async () => ({ items: [item("Skills:", 40, 30), item("Python", 74, 30),
                                                    item("Education: Biology", 340, 90)] }),
          };
          pdfjsReady = Promise.resolve({ getDocument: () => ({ promise: Promise.resolve({ numPages: 1, getPage: async () => fakePage }) }) });
          try {
            const info = {}, text = await pdfText(new ArrayBuffer(1), info);
            return { text, rows: info.pdf.rows };
          } finally { pdfjsReady = previous; }
        }""")
        check("PDF columns: separate text at the same height while keeping words together",
              pdf_columns["text"] == "Skills: Python\nEducation: Biology", pdf_columns["text"])
        check("PDF columns: highlight boxes cover each column separately",
              len(pdf_columns["rows"]) == 2 and pdf_columns["rows"][0]["l"] + pdf_columns["rows"][0]["w"] < pdf_columns["rows"][1]["l"], pdf_columns["rows"])

        check("the page threw no script errors", errors == [], errors[:2])
        browser.close()

    print("\nscreenshots in %s" % shots)
    bad = checks.count(False)
    print("all passed" if not bad else "%d FAILED" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
