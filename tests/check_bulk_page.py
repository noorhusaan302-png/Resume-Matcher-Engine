#!/usr/bin/env python3
"""check_bulk_page.py - drives the bulk upload area of demo.html in a real browser
against a real server, and fails loudly if anything is off.

Needs Python Playwright with Chromium. The server must be started by you first.

Part 1, the normal run (server with an EMPTY job list and its own bulk folder):

    ./engine --serve --port 8091 --jobs /tmp/check_jobs.json --bulk-dir /tmp/check_bulk
    python3 tests/check_bulk_page.py http://127.0.0.1:8091

  It adds 6 job posts from one .json file (and reloads the page half way to see the
  batch picked up again), matches 4 resumes from .txt files, checks the results
  table, the progress bars, the plain error messages, and the single-resume flow.

Part 2, the failed list and the Retry button (a FRESH server whose vector store
refuses its first 6 writes, with 2 tries per item, so 3 job posts all fail once):

    ./engine --serve --port 8091 --jobs /tmp/check_jobs2.json --bulk-dir /tmp/check_bulk2 \
             --fail-store 6 --bulk-tries 2 --bulk-backoff-ms 3000
    python3 tests/check_bulk_page.py http://127.0.0.1:8091 --failures

  It uploads 3 job posts, expects to see "retrying", then 3 failed items with their
  reasons, presses "Retry failed" and expects all 3 to finish.

Options:  --shots DIR   where the screenshots go (default: a new temp folder)
Exit code 0 = every check passed.
"""
import argparse
import json
import os
import re
import sys
import tempfile

from playwright.sync_api import sync_playwright

DESKTOP = {"width": 1280, "height": 900}
PHONE = {"width": 390, "height": 844}

JOBS = [
    ("Backend Engineer Intern", "Northwind", "Build REST services in Java and Spring Boot.\nWrite SQL queries against PostgreSQL.\nExperience with Docker and Linux is required.\nWrite unit tests and review code."),
    ("Systems Software Intern", "Kestrel Labs", "Write C++ for low level systems.\nProfile and speed up code on Linux.\nKnowledge of multithreading and memory management.\nExperience with CUDA or GPU programming is a plus."),
    ("Frontend Developer Intern", "Brightside", "Build web pages with React and TypeScript.\nStrong HTML and CSS skills.\nWork with designers on accessible interfaces.\nExperience with testing in the browser."),
    ("Data Analyst Intern", "Lumen Retail", "Analyse sales data with Python and pandas.\nBuild dashboards in Tableau.\nWrite SQL to pull data from the warehouse.\nPresent findings to the business team."),
    ("Machine Learning Intern", "Orbit AI", "Train neural networks with PyTorch.\nPrepare datasets and run experiments.\nKnowledge of linear algebra and statistics.\nExperience with transformers is a plus."),
    ("DevOps Intern", "Harbor Cloud", "Maintain CI pipelines with GitHub Actions.\nDeploy services on AWS with Kubernetes.\nWrite Bash and Python scripts.\nMonitor systems and respond to alerts."),
]
# Short posts are embedded in a blink. Pad each one with its own extra lines so a batch
# takes a few seconds and the progress bar can be watched part way.
TOPICS = ["code review", "testing", "documentation", "debugging", "performance", "security", "monitoring", "planning",
          "data modelling", "deployment", "on-call support", "customer feedback", "accessibility", "team meetings"]


def long_text(title, company, text, lines=28):
    extra = ["You will take part in %s for the %s team at %s, week %d." % (TOPICS[i % len(TOPICS)], title.lower(), company, i + 1)
             for i in range(lines)]
    return text + "\n" + "\n".join(extra)


RESUMES = {
    "maya_okafor": "Maya Okafor\nmaya@example.com\nEducation\nB.S. Computer Science, Example University, 2028\nSkills\nJava, Spring Boot, SQL, PostgreSQL, Docker, Linux\nProjects\nOrder Service\n- Built a REST service in Java and Spring Boot with a PostgreSQL database\n- Wrote unit tests and packaged it with Docker\n",
    "liam_chen": "Liam Chen\nliam@example.com\nEducation\nB.S. Computer Engineering, Example University, 2027\nSkills\nC++, CUDA, Linux, multithreading\nProjects\nInference Engine\n- Wrote a GPU inference engine in C++ and CUDA\n- Profiled and sped up matrix kernels on Linux\n",
    "sara_haddad": "Sara Haddad\nsara@example.com\nEducation\nB.S. Mathematics, Example University, 2028\nSkills\nPython, PyTorch, pandas, statistics, linear algebra\nProjects\nDigit Classifier\n- Trained neural networks with PyTorch on image datasets\n- Ran experiments and compared transformers with CNNs\n",
    "noah_berg": "Noah Berg\nnoah@example.com\nEducation\nB.S. Information Systems, Example University, 2028\nSkills\nReact, TypeScript, HTML, CSS\nProjects\nCampus Events Site\n- Built accessible web pages with React and TypeScript\n- Tested the interface in the browser with Playwright\n",
}

checks = []


def check(ok, what, detail=""):
    checks.append((bool(ok), what))
    print(("PASS  " if ok else "FAIL  ") + what + ("   [" + str(detail) + "]" if detail and not ok else ""), flush=True)
    return bool(ok)


def bar_state(card):
    bar = card.locator('[role="progressbar"]')
    return int(bar.get_attribute("aria-valuenow")), int(bar.get_attribute("aria-valuemax")), bar.get_attribute("aria-valuetext")


def wait_finished(page, card, timeout=120000):
    card.locator(".bstate b", has_text=re.compile("^(Finished|Successfully)")).wait_for(timeout=timeout)


def watch_console(page, base, errors):
    def on_console(msg):
        if msg.type != "error":
            return
        url = (msg.location or {}).get("url", "")
        if url and not url.startswith(base):
            return                      # a font or CDN script that could not be fetched here: not the page's fault
        errors.append(msg.text + (" @ " + url if url else ""))
    page.on("console", on_console)
    page.on("pageerror", lambda e: errors.append("uncaught: " + str(e)))


def shot(page, shots, name):
    path = os.path.join(shots, name + ".png")
    page.screenshot(path=path, full_page=False)
    print("      screenshot " + path, flush=True)


def open_page(page, base):
    page.goto(base + "/", wait_until="domcontentloaded")
    page.locator("#status.on").wait_for(timeout=30000)


def normal_run(page, base, tmp, shots):
    open_page(page, base)
    check(page.locator("#h1m").inner_text().strip() == "Resume-Matcher-Engine", "headline is Resume-Matcher-Engine")
    check(page.locator("#rpanel #bmgo").is_visible() and page.locator("#jpanel #bjgo").is_visible(),
          "the resume box and the jobs box each have their 'many at once' action")
    check(page.locator("#bpanel").count() == 0 and not page.locator("#beyebrow").is_visible() and page.locator("#thr").count() == 0,
          "no separate bulk panel, no 'Batches' heading before there is a batch, and no second slider")
    saved = page.evaluate("fetch('/v1/jobs').then(r => r.json()).then(j => j.data.length)")
    if saved:
        print("note: the server already has %d saved jobs; start it with an empty --jobs file for a clean run" % saved)

    # ---- errors are said plainly, and nothing is sent
    bad = os.path.join(tmp, "broken.json")
    open(bad, "w").write("{not json")
    page.set_input_files("#bjpick", bad)
    page.wait_for_function("document.getElementById('bjerr').textContent.length > 0")
    check("not a valid .json" in page.locator("#bjerr").inner_text(), "a broken .json file gets a plain message", page.locator("#bjerr").inner_text())

    big = os.path.join(tmp, "too_many.json")
    json.dump([{"name": "r%d" % i, "resume": "Skills\nPython %d" % i} for i in range(501)], open(big, "w"))
    page.set_input_files("#bmpick", big)
    page.wait_for_function("document.getElementById('bmerr').textContent.length > 0")
    msg = page.locator("#bmerr").inner_text()
    check("501" in msg and "500" in msg, "501 resumes are refused with the limit named", msg)

    empty = os.path.join(tmp, "empty.txt")
    open(empty, "w").write("   \n")
    page.set_input_files("#bmpick", empty)
    page.wait_for_function("document.getElementById('bmerr').textContent.includes('left out')")
    check("empty.txt" in page.locator("#bmerr").inner_text(), "an empty file is named, not dropped silently", page.locator("#bmerr").inner_text())
    check(page.locator(".bwrap").count() == 0, "none of those started a batch")

    hostile = os.path.join(tmp, "hostile.json")
    json.dump([{"title": "<img src=x onerror=window.__xss=1>", "company": "<b>co</b>", "text": ""}], open(hostile, "w"))

    # ---- add 6 job posts from one .json file
    jobs_file = os.path.join(tmp, "jobs.json")
    json.dump([{"title": t, "company": c, "url": "https://example.com/" + str(i), "text": long_text(t, c, x)} for i, (t, c, x) in enumerate(JOBS)], open(jobs_file, "w"))
    page.set_input_files("#bjpick", jobs_file)
    card = page.locator(".bwrap").first
    card.wait_for(timeout=15000)
    bar = card.locator('[role="progressbar"]')
    check(bar.get_attribute("aria-valuemin") == "0" and bar.get_attribute("aria-valuemax") == "6" and bar.get_attribute("aria-valuenow") is not None
          and bar.get_attribute("aria-label"), "jobs batch has an accessible progress bar (0..6)")
    progress = None
    try:
        page.wait_for_function("(() => { const b = document.querySelector('.bwrap [role=progressbar]'); return b && +b.getAttribute('aria-valuenow') >= 1; })()", timeout=60000)
        progress = int(bar.get_attribute("aria-valuenow"))
    except Exception:
        pass
    check(progress is not None and 1 <= progress <= 6, "progress was seen, or the batch finished before the first poll", progress)
    shot(page, shots, "desktop_progress")

    # ---- reload while it runs: the batch is picked up again
    page.reload(wait_until="domcontentloaded")
    card = page.locator(".bwrap").first
    try:
        card.wait_for(timeout=15000)
        picked = True
    except Exception:
        picked = False
    check(picked, "after a reload the batch is shown again")
    wait_finished(page, card)
    now, top, text = bar_state(card)
    check(now == top == 6, "jobs progress bar reached 100%", text)
    check(card.locator(".bstate b").inner_text() == "Successfully added 6 job posts", "jobs batch shows a clear finished state", text)
    page.wait_for_function("document.querySelectorAll('#joblist li .t').length >= 6", timeout=15000)
    check(page.locator("#joblist li .t").count() >= 6, "the job list on the page was refreshed (6 jobs)")

    # ---- text from a file never becomes markup
    page.set_input_files("#bjpick", hostile)
    hcard = page.locator(".bwrap").first
    hcard.locator(".bfail li").first.wait_for(timeout=30000)
    check(page.evaluate("window.__xss === undefined") and hcard.locator(".bfail img").count() == 0
          and "<img" in hcard.locator(".bfail li").first.inner_text(), "a title with HTML in it is shown as text")
    check("required" in hcard.locator(".bfail .why").first.inner_text(), "the failed item shows the server's reason", hcard.locator(".bfail .why").first.inner_text())
    hcard.locator("button", has_text="hide").click()
    check(page.locator(".bwrap").count() == 1, "hide removes a finished batch")

    # ---- match 4 resumes from .txt files
    files = []
    for name, text in RESUMES.items():
        path = os.path.join(tmp, name + ".txt")
        open(path, "w").write(text)
        files.append(path)
    page.set_input_files("#bmpick", files)
    page.wait_for_function("document.querySelectorAll('.bwrap').length === 2", timeout=15000)
    mcard = page.locator(".bwrap").first
    wait_finished(page, mcard)
    now, top, text = bar_state(mcard)
    check(now == top == 4, "match progress bar reached 100%", text)
    mcard.locator("tr.brow").first.wait_for(timeout=15000)
    rows = mcard.locator("tr.brow")
    check(rows.count() == 4, "results table has 4 rows", rows.count())
    titles = [t for t, _, _ in JOBS]
    good = True
    for i in range(rows.count()):
        cells = rows.nth(i).locator("td")
        name, job, fit = cells.nth(0).inner_text().strip(), cells.nth(1).locator(".jt").inner_text().strip(), cells.nth(2).inner_text().strip()
        print("      %-14s -> %-26s %s" % (name, job, fit))
        good = good and bool(name) and job in titles and re.fullmatch(r"\d{1,3}%", fit) is not None
    check(good, "every row has a resume name, a job title and a fit %")
    names = sorted(rows.nth(i).locator("td").nth(0).inner_text().strip() for i in range(rows.count()))
    check(names == sorted(n.replace("_", " ") for n in RESUMES), "resume names come from the file names", names)
    btn = rows.first.locator("button")
    btn.click()
    more = mcard.locator("tr.more").first
    check(more.is_visible() and btn.get_attribute("aria-expanded") == "true" and more.locator("li").count() == 5,
          "a row opens to show the top 5 jobs", more.locator("li").count())
    mcard.scroll_into_view_if_needed()
    shot(page, shots, "desktop_finished")
    page.set_viewport_size(PHONE)
    mcard.scroll_into_view_if_needed()
    shot(page, shots, "phone_finished")
    wide = page.evaluate("document.documentElement.scrollWidth > document.documentElement.clientWidth")
    check(not wide, "no sideways scrolling at 390px")
    page.evaluate("document.getElementById('bulk').scrollIntoView({block: 'start'})")
    shot(page, shots, "phone_pickers")
    page.set_viewport_size(DESKTOP)
    btn.click()
    check(not more.is_visible() and btn.get_attribute("aria-expanded") == "false", "the row closes again")

    # ---- the same files again: the server knows the batch, nothing is started twice
    page.set_input_files("#bmpick", files)
    page.wait_for_function("document.getElementById('bmerr').textContent.includes('sent before')", timeout=15000)
    check(page.locator(".bwrap").count() == 2, "sending the same resumes again does not start a second batch")

    # ---- finished batches this browser started are still there after a reload
    page.reload(wait_until="domcontentloaded")
    page.locator(".bwrap tr.brow").first.wait_for(timeout=15000)
    check(page.locator(".bwrap").count() == 2 and page.locator(".bwrap tr.brow").count() == 4, "results are shown again after a reload")

    # ---- the single-resume flow still works
    page.fill("#resume", RESUMES["liam_chen"])
    page.click("#mgo")
    page.locator("#cards .card").first.wait_for(timeout=60000)
    n = page.locator("#cards .card").count()
    top_job = page.locator("#cards .card h2").first.inner_text().strip()
    fit = page.locator("#cards .card .fit b").first.inner_text().strip()
    print("      single match: %d cards, top = %s %s" % (n, top_job, fit))
    check(n == 6 and top_job in titles and re.fullmatch(r"\d{1,3}%", fit) and page.locator("#merr").inner_text() == "",
          "single-resume Match still returns ranked jobs", "%d cards" % n)
    try:
        page.locator("#readas").wait_for(state="visible", timeout=10000)      # the page asks /v1/parse a moment after typing
    except Exception:
        pass
    check(page.locator("#readas").is_visible(), "single-resume 'read as' summary still appears")


def failure_run(page, base, tmp, shots):
    page.set_viewport_size(PHONE)
    page.emulate_media(color_scheme="dark")          # this part is looked at in the dark theme
    open_page(page, base)
    jobs_file = os.path.join(tmp, "jobs3.json")
    json.dump([{"title": t, "company": c, "url": "", "text": long_text(t, c, x, 6)} for t, c, x in JOBS[:3]], open(jobs_file, "w"))
    page.locator("#bjgo").scroll_into_view_if_needed()
    page.set_input_files("#bjpick", jobs_file)
    card = page.locator(".bwrap").first
    card.wait_for(timeout=15000)
    retrying = False
    try:
        page.wait_for_function("/ [1-9]\\d* retrying/.test(document.querySelector('.bwrap [role=progressbar]').getAttribute('aria-valuetext'))", timeout=60000)
        retrying = True
    except Exception:
        pass
    check(retrying, "the progress line shows items retrying",
          "start the server with --fail-store 6 --bulk-tries 2 --bulk-backoff-ms 3000 (see the top of this file)")
    if retrying:
        check("Trying" in card.locator(".bnote").inner_text() and "vector store" in card.locator(".bnote").inner_text(),
              "the reason for the retry is shown", card.locator(".bnote").inner_text())
        card.scroll_into_view_if_needed()
        shot(page, shots, "phone_retrying")
    wait_finished(page, card)
    now, top, text = bar_state(card)
    state = card.locator(".bstate b").inner_text()
    check(state == "Finished, 3 failed" and "3 failed" in text and now == top == 3, "finished state says 3 failed", state + " / " + text)
    items = card.locator(".bfail li")
    reasons = [items.nth(i).locator(".why").inner_text() for i in range(items.count())]
    check(items.count() == 3 and all("vector store" in r for r in reasons), "failed list has 3 items, each with its reason", reasons)
    card.scroll_into_view_if_needed()
    shot(page, shots, "phone_failed")
    page.set_viewport_size(DESKTOP)
    card.scroll_into_view_if_needed()
    shot(page, shots, "desktop_failed")
    retry = card.locator("button", has_text="Retry failed")
    check(retry.is_visible() and retry.is_enabled(), "Retry failed button is there")
    retry.click()
    card.locator(".bstate b", has_text=re.compile("^Successfully")).wait_for(timeout=120000)
    now, top, text = bar_state(card)
    check(now == top == 3 and card.locator(".bstate b").inner_text().startswith("Successfully"), "after Retry failed all 3 finish", text)
    check(not card.locator(".bfail").is_visible(), "the failed list is gone after the retry")
    page.wait_for_function("document.querySelectorAll('#joblist li .t').length >= 3", timeout=15000)
    check(page.locator("#joblist li .t").count() >= 3, "the job list shows the 3 retried jobs")
    card.scroll_into_view_if_needed()
    shot(page, shots, "desktop_retried")


def main():
    ap = argparse.ArgumentParser(description="Browser check of the bulk upload area of demo.html")
    ap.add_argument("base", help="where the server is, for example http://127.0.0.1:8091")
    ap.add_argument("--failures", action="store_true", help="run part 2 (needs a server started with --fail-store, see the top of this file)")
    ap.add_argument("--shots", help="folder for the screenshots")
    a = ap.parse_args()
    base = a.base.rstrip("/")
    shots = a.shots or tempfile.mkdtemp(prefix="bulk_shots_")
    os.makedirs(shots, exist_ok=True)
    errors = []
    with tempfile.TemporaryDirectory(prefix="bulk_check_") as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_context(viewport=DESKTOP, device_scale_factor=1).new_page()
        watch_console(page, base, errors)
        try:
            (failure_run if a.failures else normal_run)(page, base, tmp, shots)
        except Exception as e:
            check(False, "the run got to the end", repr(e)[:400])
            try:
                shot(page, shots, "where_it_stopped")
            except Exception:
                pass
        check(not errors, "no console errors", errors[:5])
        browser.close()
    failed = [w for ok, w in checks if not ok]
    print("\n%d checks, %d passed, %d failed%s" % (len(checks), len(checks) - len(failed), len(failed), "" if not failed else ": " + "; ".join(failed)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
