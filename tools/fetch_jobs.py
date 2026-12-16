"""
fetch_jobs.py - reads the two public internship lists on GitHub, gets each role's
description from the company's hiring system, and loads the result into the engine.

    python tools/fetch_jobs.py                                  # write data/live_jobs.json
    python tools/fetch_jobs.py --push http://127.0.0.1:8080     # ...and load it into a running engine
    python tools/fetch_jobs.py --push http://127.0.0.1:8080 --every 6h   # keep doing that
    python tools/fetch_jobs.py --load data/live_jobs.json --push http://127.0.0.1:8080   # load a file written earlier
    python tools/fetch_jobs.py --ready --push http://127.0.0.1:8080 --every 6h   # what ./engine --serve --live runs:
                                                # take the list the repo's workflow already built (seconds, not an hour)

Powered by the lists kept by SimplifyJobs (github.com/SimplifyJobs/Summer2027-Internships)
and vanshb03 (github.com/vanshb03/Summer2027-Internships). This script only reads them.

What it does, in order:
  1. reads each list (its listings.json; the README table if that file cannot be read)
  2. keeps the open Summer roles posted within --days, drops what both lists share
  3. gets each description: the hiring system's own feed where there is one (Greenhouse,
     Lever, Ashby, Workday, Oracle, SmartRecruiters), the page's JobPosting data otherwise, a headless
     browser with --browser, and failing all of that the role is kept with its title only
  4. writes data/live_jobs.json, and with --push uploads it and removes roles that left the lists

A description is fetched once and kept in --cache, so a second run only asks for what is new.
Requests to one site are spaced --delay seconds apart. Only Python's standard library is needed
(--browser needs the playwright package).
"""
import argparse, hashlib, html, http.client, json, os, re, sys, threading, time, urllib.error, urllib.parse, urllib.request
from html.parser import HTMLParser

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import job_facts                                 # what a post says about place, class year, graduation and company size

SOURCES = {
    "SimplifyJobs": {
        "listings": "https://raw.githubusercontent.com/SimplifyJobs/Summer2027-Internships/dev/.github/scripts/listings.json",
        "readme": "https://raw.githubusercontent.com/SimplifyJobs/Summer2027-Internships/dev/README.md",
        "page": "https://github.com/SimplifyJobs/Summer2027-Internships",
    },
    "vanshb03": {
        "listings": "https://raw.githubusercontent.com/vanshb03/Summer2027-Internships/dev/.github/scripts/listings.json",
        "readme": "https://raw.githubusercontent.com/vanshb03/Summer2027-Internships/dev/README.md",
        "page": "https://github.com/vanshb03/Summer2027-Internships",
    },
}
# The finished list that .github/workflows/fetch-jobs.yml publishes every 6 hours. Taking it costs one download;
# building the same list here costs a request to every job's site.
READY_URL = "https://raw.githubusercontent.com/noorhusaan302-png/Resume-Matcher-Engine/live-jobs/data/live_jobs.json"
RETRY_AFTER = 300                 # seconds before a load that failed is tried again (with --every)
READY_MAX_AGE = 24 * 3600         # an older ready-made list is not trusted: the roles are fetched here instead
USER_AGENT = "Resume-Matcher-Engine job fetcher (+https://github.com/noorhusaan302-png/Resume-Matcher-Engine)"
CATEGORIES = ("software", "ai", "quant", "hardware", "product", "other")
MAX_TEXT = 58000                 # the engine refuses a job text over 60,000 bytes
MIN_DESCRIPTION = 200            # shorter than this is a stub or an error page, not a description
NEGATIVE_TTL = 3 * 86400         # a description that could not be fetched is tried again after this


# ---------------------------------------------------------------------------- small helpers

def norm(s):
    """Lower case, '&' as 'and', punctuation as spaces. For comparing names, not for showing."""
    s = s.lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9+#]+", " ", s)
    return " ".join(w for w in s.split() if w not in ("and", "the", "inc", "llc", "corp", "corporation", "co", "ltd"))


_CITY = {"nyc": "new york", "new york city": "new york", "sf": "san francisco", "la": "los angeles", "dc": "washington",
         "washington dc": "washington", "remote in usa": "remote", "remote usa": "remote", "remote us": "remote"}


def loc_key(s):
    """A location's city, for comparing: 'New York, NY', 'NYC' and 'New York City, New York' are one place."""
    city = norm(s.split(",")[0])
    return _CITY.get(city, city)


def clean_url(url):
    """The apply link without tracking parameters (utm_*, ref, source...). Anything else is kept."""
    try:
        p = urllib.parse.urlsplit(url.strip())
    except ValueError:
        return ""
    if p.scheme not in ("http", "https") or not p.netloc:
        return ""
    drop = ("utm_", "ref", "source", "src", "gh_src", "lever-source", "lever-origin")
    q = [(k, v) for k, v in urllib.parse.parse_qsl(p.query, keep_blank_values=True)
         if not any(k.lower() == d or (d.endswith("_") and k.lower().startswith(d)) for d in drop)]
    return urllib.parse.urlunsplit((p.scheme, p.netloc, p.path, urllib.parse.urlencode(q), ""))


def url_key(url):
    """What two links to the same posting have in common: host and path, without /apply and the like."""
    p = urllib.parse.urlsplit(url)
    path = re.sub(r"/(apply|application|job_app)/?$", "", p.path.rstrip("/"))
    host = p.netloc.lower().replace("www.", "").replace("job-boards.", "boards.")
    q = urllib.parse.parse_qs(p.query)
    keep = "&".join("%s=%s" % (k, q[k][0]) for k in sorted(q) if k in ("gh_jid", "token", "for", "jobId", "id", "jid"))
    return host + path.lower() + ("?" + keep if keep else "")


def guess_category(title, given=""):
    """One of CATEGORIES. SimplifyJobs names the category; for the other list it is read off the title."""
    g = given.lower()
    if "software" in g: return "software"
    if "ai" in g.split("/") or "ml" in g or "data" in g: return "ai"
    if "quant" in g: return "quant"
    if "hardware" in g: return "hardware"
    if "product" in g: return "product"
    t = " " + norm(title) + " "
    def has(*words): return any((" " + w + " ") in t or (w.endswith("*") and (" " + w[:-1]) in t) for w in words)
    if has("quant*", "trading", "trader"): return "quant"
    if has("machine learning", "ml", "ai", "aiml", "llm", "data scien*", "data engineer*", "data analy*", "deep learning", "nlp", "computer vision",
           "research scientist", "applied scien*", "analytics", "business intelligence", "inference"): return "ai"
    if has("hardware", "firmware", "embedded", "fpga", "asic", "rtl", "electrical", "circuit*", "silicon", "mechanical", "robotics", "verification"):
        return "hardware"
    if has("product manag*", "program manag*", "product management", "apm"): return "product"
    if has("software", "swe", "sde", "developer", "backend", "frontend", "front end", "back end", "full stack", "fullstack", "devops", "sre",
           "infrastructure", "platform", "systems", "security", "cyber*", "cloud", "mobile", "ios", "android", "web", "engineer*", "programmer",
           "technology", "it", "development", "computer science", "hpc", "vulnerability", "quality assurance", "qa", "automation", "sw",
           "application*"): return "software"
    return "other"


class _Text(HTMLParser):
    """HTML to plain text the engine's splitter can read: one block per line, list items as '- '."""
    BLOCK = {"p", "div", "br", "li", "ul", "ol", "tr", "table", "section", "article", "h1", "h2", "h3", "h4", "h5", "h6", "hr", "dd", "dt"}
    SKIP = {"script", "style", "noscript", "svg", "head", "template", "iframe", "form", "button", "nav", "footer"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP: self.skip += 1
        if tag in self.BLOCK: self.out.append("\n")
        if tag == "li": self.out.append("- ")
        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"): self.out.append("\n")

    def handle_startendtag(self, tag, attrs):
        if tag in self.BLOCK: self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip: self.skip -= 1
        if tag in self.BLOCK: self.out.append("\n")

    def handle_data(self, data):
        if not self.skip: self.out.append(data)


def html_to_text(s):
    """Tags out, entities decoded, blank runs collapsed. Text with no tags comes back as it was."""
    if not s:
        return ""
    if "&lt;" in s and "<" not in s:                 # Greenhouse sends its HTML escaped once more
        s = html.unescape(s)
    p = _Text()
    try:
        p.feed(s)
        p.close()
    except Exception:
        return ""
    lines = []
    for raw in "".join(p.out).replace("\r", "\n").replace("\xa0", " ").split("\n"):
        line = re.sub(r"[ \t​]+", " ", raw).strip()
        if line == "-":                              # an empty list item
            continue
        if line.startswith("- - "): line = line[2:]
        if line or (lines and lines[-1]):
            lines.append(line)
    return "\n".join(lines).strip()


# ---------------------------------------------------------------------------- reading the lists

def _sponsorship(s):
    s = (s or "").lower()
    citizen = "citizen" in s
    return ("not offer" in s or "no sponsor" in s or citizen), citizen


def _term_fits(term, want):
    """'Summer 2027' fits a wanted 'Summer 2027' or 'Summer'; a bare 'Summer' (no year given) fits 'Summer 2027';
    'Summer 2026' and 'Fall 2027' do not."""
    term, want = " ".join(term.lower().split()), " ".join(want.lower().split())
    return want in term or (not any(ch.isdigit() for ch in term) and term in want)


def is_summer(e, season):
    """A role for the term we want. A listing that names no term or season is kept."""
    terms = e.get("terms")
    if isinstance(terms, list) and terms:
        named = [t for t in terms if isinstance(t, str) and t.strip() and t.strip().upper() != "N/A"]
        if named:
            return any(_term_fits(t, season) for t in named)
    s = e.get("season")
    if isinstance(s, str) and s.strip():
        return _term_fits(s, season)
    return True


def parse_listings(text, source, season="Summer 2027"):
    """The list's own listings.json -> our records. Skips what is closed, hidden, malformed or another season.
    Raises ValueError when the file is not a JSON list at all."""
    data = json.loads(text)
    if not isinstance(data, list):
        raise ValueError("listings.json is not a list")
    out = []
    for e in data:
        if not isinstance(e, dict):
            continue
        if e.get("active") is not True or e.get("is_visible") is False:
            continue
        title, company, url = e.get("title"), e.get("company_name"), e.get("url")
        if not (isinstance(title, str) and isinstance(company, str) and isinstance(url, str)):
            continue
        title, company, url = " ".join(title.split()), " ".join(company.split()), clean_url(url)
        if not title or not company or not url or not is_summer(e, season):
            continue
        posted = e.get("date_posted")
        posted = int(posted) if isinstance(posted, (int, float)) and not isinstance(posted, bool) and 946684800 <= posted <= 4102444800 else 0
        locs = e.get("locations") if isinstance(e.get("locations"), list) else []
        locs = [" ".join(l.split()) for l in locs if isinstance(l, str) and l.strip()]
        nospons, citizen = _sponsorship(e.get("sponsorship") if isinstance(e.get("sponsorship"), str) else "")
        out.append({"title": title[:300], "company": company[:300], "url": url[:1000], "locations": locs, "posted": posted,
                    "no_sponsorship": nospons, "citizen_only": citizen, "sources": [source],
                    "category": guess_category(title, e.get("category") if isinstance(e.get("category"), str) else "")})
    return out


_MONTHS = {m: i + 1 for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}


def _age_to_posted(age, now):
    """'1d', '3w', '2mo' (SimplifyJobs) or 'Dec 04' (vanshb03) -> unix seconds, 0 when it cannot be read."""
    age = age.strip().lower()
    m = re.fullmatch(r"(\d+)\s*(h|d|w|mo|m|y)", age)
    if m:
        n, unit = int(m.group(1)), m.group(2)
        return int(now - n * {"h": 3600, "d": 86400, "w": 7 * 86400, "mo": 30 * 86400, "m": 30 * 86400, "y": 365 * 86400}[unit])
    m = re.fullmatch(r"([a-z]{3})[a-z]*\.?\s+(\d{1,2})", age)
    if m and m.group(1) in _MONTHS:
        t = time.gmtime(now)
        month, day, year = _MONTHS[m.group(1)], int(m.group(2)), t.tm_year
        if (month, day) > (t.tm_mon, t.tm_mday):       # a date later in the year than today means last year
            year -= 1
        try:
            import calendar
            return int(calendar.timegm((year, month, day, 12, 0, 0)))
        except (ValueError, OverflowError):
            return 0
    return 0


def _cell_text(cell):
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", cell)).split())


def parse_readme(text, source, now=None):
    """The table in a list's README -> our records. Used when listings.json cannot be read.
    Reads both shapes: SimplifyJobs writes HTML rows (<tr><td>), vanshb03 writes markdown rows (| a | b |)."""
    now = time.time() if now is None else now
    rows, section = [], ""
    if "<tr>" in text and "<td>" in text:                    # HTML rows, under '## ... Roles' headings
        for part in re.split(r"(?m)^(## .*)$", text):
            if part.startswith("## "):
                section = part
                continue
            for tr in re.findall(r"<tr>(.*?)</tr>", part, flags=re.S):
                cells = re.findall(r"<td[^>]*>(.*?)</td>", tr, flags=re.S)
                if len(cells) >= 5:
                    rows.append((cells[:5], section))
    else:                                                    # markdown rows
        for line in text.split("\n"):
            if line.startswith("|") and not re.match(r"^\|\s*-+", line) and not re.match(r"^\|\s*Company\s*\|", line, flags=re.I):
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                if len(cells) >= 5:
                    rows.append((cells[:5], ""))
    out, last_company = [], ""
    for (c_company, c_role, c_loc, c_link, c_age), section in rows:
        whole = c_company + c_role
        if "\U0001F512" in whole or "\U0001F512" in c_link:    # the lock: applications are closed
            company = _cell_text(c_company)
            if company and "↳" not in company: last_company = re.sub(r"[\U0001F525\U0001F512]", "", company).strip()
            continue
        company = _cell_text(c_company)
        company = re.sub(r"[\U0001F525\U0001F6C2\U0001F512\U0001F393]|\U0001F1FA\U0001F1F8", "", company).strip()
        if "↳" in company or not company:               # the arrow: same company as the row above
            company = last_company
        else:
            last_company = company
        title = _cell_text(c_role)
        nospons, citizen = "\U0001F6C2" in whole, "\U0001F1FA\U0001F1F8" in whole
        title = re.sub(r"[\U0001F525\U0001F6C2\U0001F512\U0001F393]|\U0001F1FA\U0001F1F8", "", title).strip()
        links = re.findall(r'href="([^"]+)"', c_link) or re.findall(r"\]\((https?://[^)\s]+)\)", c_link)
        links = [html.unescape(l) for l in links if "simplify.jobs/p/" not in l and "simplify.jobs/c/" not in l]
        url = clean_url(links[0]) if links else ""
        if not company or not title or not url:
            continue
        locs = [l for l in (_cell_text(x) for x in re.split(r"</?br\s*/?>|<details>|</summary>|</details>", c_loc)) if l and "location" not in l.lower()]
        out.append({"title": title[:300], "company": company[:300], "url": url[:1000], "locations": locs,
                    "posted": _age_to_posted(_cell_text(c_age), now), "no_sponsorship": nospons or citizen, "citizen_only": citizen,
                    "sources": [source], "category": guess_category(title, section if "Roles" in section else "")})
    return out


def merge_lists(lists):
    """Records from every list -> one record per role. Two records are the same role when they link to the same
    posting, or have the same company and title and share a location (or one of them names none).
    The first list given wins on wording; the earliest posted date and every flag are kept."""
    merged, by_url, by_name = [], {}, {}
    for rec in (r for l in lists for r in l):
        key = url_key(rec["url"])
        name = (norm(rec["company"]), norm(rec["title"]))
        hit = by_url.get(key)
        if hit is None:
            for cand in by_name.get(name, []):
                a, b = {loc_key(x) for x in cand["locations"]}, {loc_key(x) for x in rec["locations"]}
                if not a or not b or a & b:
                    hit = cand
                    break
        if hit is None:
            rec = dict(rec, locations=list(rec["locations"]), sources=list(rec["sources"]))
            merged.append(rec)
            by_url[key] = rec
            by_name.setdefault(name, []).append(rec)
            continue
        by_url.setdefault(key, hit)
        for s in rec["sources"]:
            if s not in hit["sources"]: hit["sources"].append(s)
        for l in rec["locations"]:
            if loc_key(l) not in {loc_key(x) for x in hit["locations"]}: hit["locations"].append(l)
        if rec["posted"] and (not hit["posted"] or rec["posted"] < hit["posted"]): hit["posted"] = rec["posted"]
        hit["no_sponsorship"] = hit["no_sponsorship"] or rec["no_sponsorship"]
        hit["citizen_only"] = hit["citizen_only"] or rec["citizen_only"]
        if hit["category"] == "other" and rec["category"] != "other": hit["category"] = rec["category"]
    return merged


# ---------------------------------------------------------------------------- the network

class Http:
    """GET with a polite gap between requests to one host, a few tries, and a size limit."""

    def __init__(self, delay=1.0, timeout=20, tries=3, sleep=time.sleep, opener=None):
        self.delay, self.timeout, self.tries, self.sleep = delay, timeout, tries, sleep
        self.last, self.opener, self.requests = {}, opener or urllib.request.urlopen, 0

    def get(self, url, accept="*/*"):
        """-> (status, final_url, text). Never raises for an HTTP or network error: status is 0 when nothing answered."""
        host = urllib.parse.urlsplit(url).netloc
        status, final, text = 0, url, ""
        for attempt in range(self.tries):
            wait = self.last.get(host, 0) + self.delay - time.time()
            if wait > 0: self.sleep(wait)
            self.last[host] = time.time()
            self.requests += 1
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": accept})
                with self.opener(req, timeout=self.timeout) as r:
                    raw = r.read(64 * 1024 * 1024)            # SimplifyJobs' listings.json alone is over 12 MB
                    return r.status, r.geturl(), raw.decode("utf-8", "replace")
            except urllib.error.HTTPError as e:
                status, final = e.code, url
                if e.code not in (429, 500, 502, 503, 504):
                    return status, final, ""
            except (urllib.error.URLError, OSError, ValueError, http.client.HTTPException):
                status = 0                                    # no answer, or one that broke off half way (IncompleteRead)
            if attempt + 1 < self.tries:
                self.sleep(min(30, 2 ** attempt * 2))
        return status, final, text


def _json(text):
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return None


def _jsonld_description(page):
    """The description from a page's JobPosting data (schema.org), which most career sites carry for search engines."""
    for block in re.findall(r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>', page, flags=re.S | re.I):
        data = _json(block.strip())
        stack = [data]
        while stack:
            d = stack.pop()
            if isinstance(d, list):
                stack.extend(d)
            elif isinstance(d, dict):
                kind = d.get("@type")
                if (kind == "JobPosting" or (isinstance(kind, list) and "JobPosting" in kind)) and isinstance(d.get("description"), str):
                    return html_to_text(d["description"])
                stack.extend(v for v in d.values() if isinstance(v, (dict, list)))
    return ""


def feed_url(url):
    """-> (system, feed address, key inside the feed) for a hiring system we know, else None.
    This is pure string work, so it can be checked without a network."""
    p = urllib.parse.urlsplit(url)
    host, parts, q = p.netloc.lower(), [x for x in p.path.split("/") if x], urllib.parse.parse_qs(p.query)
    if host.endswith("greenhouse.io"):
        if "jobs" in parts and parts.index("jobs") >= 1 and len(parts) > parts.index("jobs") + 1:
            i = parts.index("jobs")
            board, jid = parts[i - 1], parts[i + 1]
        elif q.get("for") and q.get("token"):
            board, jid = q["for"][0], q["token"][0]
        else:
            return None
        if not jid.isdigit():
            return None
        return "greenhouse", "https://boards-api.greenhouse.io/v1/boards/%s/jobs/%s" % (urllib.parse.quote(board), jid), ""
    if q.get("gh_jid") and q["gh_jid"][0].isdigit() and host.count(".") >= 1:
        return None                                           # a company page that embeds Greenhouse: the board name is not in the link
    if host in ("jobs.lever.co", "jobs.eu.lever.co") and len(parts) >= 2:
        api = "api.eu.lever.co" if ".eu." in host else "api.lever.co"
        return "lever", "https://%s/v0/postings/%s/%s" % (api, urllib.parse.quote(parts[0]), urllib.parse.quote(parts[1])), ""
    if host == "jobs.ashbyhq.com" and len(parts) >= 2:
        return "ashby", "https://api.ashbyhq.com/posting-api/job-board/%s" % urllib.parse.quote(parts[0]), parts[1].lower()
    m = re.fullmatch(r"([a-z0-9_-]+)\.(wd\d+)\.myworkdayjobs\.com", host)
    if m and "job" in parts:
        i = parts.index("job")
        site = parts[i - 1] if i >= 1 else ""
        rest = "/".join(urllib.parse.quote(x) for x in parts[i + 1:] if x.lower() != "apply")
        if site and rest:
            return "workday", "https://%s/wday/cxs/%s/%s/job/%s" % (host, m.group(1), urllib.parse.quote(site), rest), ""
    if host.endswith(".oraclecloud.com") and "sites" in parts and "job" in parts:
        i, k = parts.index("sites"), parts.index("job")
        if k == i + 2 and len(parts) > k + 1 and re.fullmatch(r"[A-Za-z0-9_-]+", parts[k + 1]) and re.fullmatch(r"[A-Za-z0-9_-]+", parts[i + 1]):
            return ("oracle", "https://%s/hcmRestApi/resources/latest/recruitingCEJobRequisitionDetails?expand=all&onlyData=true"
                    "&finder=ById;Id=%%22%s%%22,siteNumber=%s" % (host, parts[k + 1], parts[i + 1]), "")
    if host == "jobs.smartrecruiters.com" and len(parts) >= 2:
        jid = parts[1].split("-")[0]
        if jid.isdigit():
            return "smartrecruiters", "https://api.smartrecruiters.com/v1/companies/%s/postings/%s" % (urllib.parse.quote(parts[0]), jid), ""
    return None


def read_feed(system, body, key=""):
    """The feed's JSON (as text) -> the description as plain text, '' when it is not there."""
    d = _json(body)
    if system == "greenhouse" and isinstance(d, dict):
        return html_to_text(d.get("content") if isinstance(d.get("content"), str) else "")
    if system == "lever" and isinstance(d, dict):
        parts = [d.get("descriptionPlain") if isinstance(d.get("descriptionPlain"), str) else html_to_text(d.get("description") or "")]
        for l in d.get("lists") or []:
            if isinstance(l, dict):
                parts.append((l.get("text") or "").strip())
                parts.append(html_to_text("<ul>%s</ul>" % (l.get("content") or "")))
        parts.append(d.get("additionalPlain") if isinstance(d.get("additionalPlain"), str) else html_to_text(d.get("additional") or ""))
        return "\n\n".join(x.strip() for x in parts if isinstance(x, str) and x.strip())
    if system == "ashby" and isinstance(d, dict):
        for j in d.get("jobs") or []:
            if isinstance(j, dict) and str(j.get("id", "")).lower() == key:
                text = html_to_text(j.get("descriptionHtml") or "")
                return text or (j.get("descriptionPlain") or "").strip()
        return ""
    if system == "workday" and isinstance(d, dict):
        info = d.get("jobPostingInfo")
        return html_to_text(info.get("jobDescription") or "") if isinstance(info, dict) else ""
    if system == "oracle" and isinstance(d, dict):
        items = d.get("items")
        if isinstance(items, list) and items and isinstance(items[0], dict):
            it, out = items[0], []
            for name, title in (("ExternalDescriptionStr", ""), ("ExternalResponsibilitiesStr", "Responsibilities"),
                                ("ExternalQualificationsStr", "Qualifications")):
                if isinstance(it.get(name), str) and it[name].strip():
                    out.append((title + "\n" if title else "") + html_to_text(it[name]))
            return "\n\n".join(out)
        return ""
    if system == "smartrecruiters" and isinstance(d, dict):
        sections = (d.get("jobAd") or {}).get("sections") if isinstance(d.get("jobAd"), dict) else None
        if isinstance(sections, dict):
            out = []
            for name in ("companyDescription", "jobDescription", "qualifications", "additionalInformation"):
                s = sections.get(name)
                if isinstance(s, dict) and s.get("text"):
                    out.append((s.get("title") or "").strip() + "\n" + html_to_text(s["text"]))
            return "\n\n".join(out)
    return ""


# A page a browser was sent away from, or a post that is gone, is long enough to pass for a description. These say it is not one.
NOT_A_POST = ("verify you are human", "verifying you are human", "are you a robot", "unusual traffic", "access denied", "captcha",
              "enable javascript", "javascript is disabled", "just a moment", "request blocked", "page not found", "404 not found",
              "no longer available", "no longer accepting", "position has been filled", "job has expired", "job not found",
              "this job is closed", "sign in to continue", "log in to continue")


def looks_like_post(text, title=""):
    """Is this page text the job post we asked for? Not a bot check, a gone post or some other page: none of the
    tell-tale phrases, and (when the title is known) at least half of the title's longer words are in it."""
    low = text.lower()
    if any(p in low[:3000] for p in NOT_A_POST):
        return False
    words = {w for w in re.findall(r"[a-z]{4,}", title.lower())}
    if words and sum(w in low for w in words) * 2 < len(words):
        return False
    return True


class Browser:
    """One headless browser for the whole run, for career sites that only show the post after their scripts ran.
    Call it with a link to get the page's text. It stops trying once `budget` seconds have gone into it, so a run
    with hundreds of slow sites still ends: active() says whether it will still try."""

    def __init__(self, budget=1800, timeout=20, clock=time.time):
        self.budget, self.timeout, self.clock = budget, timeout, clock
        self.spent, self.calls, self._pw, self._b = 0.0, 0, None, None

    def active(self):
        return self.spent < self.budget

    def _open(self):
        from playwright.sync_api import sync_playwright
        self._pw = sync_playwright().start()
        self._b = self._pw.chromium.launch()

    def __call__(self, url):
        if not self.active():
            return ""
        self.calls += 1
        t0 = self.clock()
        try:
            if self._b is None: self._open()
            ctx = self._b.new_context(user_agent=USER_AGENT)
            try:
                page = ctx.new_page()
                page.route("**/*", lambda r: r.abort() if r.request.resource_type in ("image", "media", "font") else r.continue_())
                page.goto(url, wait_until="domcontentloaded", timeout=self.timeout * 1000)
                try: page.wait_for_load_state("networkidle", timeout=8000)      # scripts that never go quiet are not waited for
                except Exception: pass
                found = _jsonld_description(page.content())
                return found or (page.inner_text("main") if page.query_selector("main") else page.inner_text("body"))
            finally:
                ctx.close()
        finally:
            self.spent += self.clock() - t0

    def close(self):
        for thing, how in ((self._b, "close"), (self._pw, "stop")):
            try:
                if thing is not None: getattr(thing, how)()
            except Exception: pass
        self._b = self._pw = None


def describe(url, http, feeds=None, browser=None, title=""):
    """-> (final link, description, how). how is the system's name, "page", "browser", or "" when nothing worked.
    `feeds` remembers a whole-board answer (Ashby sends every job of a company at once) for the rest of the run."""
    feeds = {} if feeds is None else feeds
    final = url
    known = feed_url(url)
    page = None
    if known is None:                                         # maybe a short link: see where it leads
        status, landed, body = http.get(url, accept="text/html,*/*")
        if status == 200:
            page = body
            landed = clean_url(landed) or url
            if url_key(landed) != url_key(url):
                final = landed
                known = feed_url(final)
            else:
                m = re.search(r'<meta[^>]+http-equiv=["\']refresh["\'][^>]+url=([^"\'>\s]+)', body, flags=re.I)
                if m and clean_url(html.unescape(m.group(1))):
                    final = clean_url(html.unescape(m.group(1)))
                    known, page = feed_url(final), None
    if known:
        system, feed, key = known
        if feed not in feeds:
            status, _, body = http.get(feed, accept="application/json")
            feeds[feed] = body if status == 200 else ""
        text = read_feed(system, feeds[feed], key)
        if len(text) >= MIN_DESCRIPTION:
            return final, text[:MAX_TEXT], system
    if page is None:
        status, _, body = http.get(final, accept="text/html,*/*")
        page = body if status == 200 else ""
    text = _jsonld_description(page) if page else ""
    if len(text) >= MIN_DESCRIPTION:
        return final, text[:MAX_TEXT], "page"
    if browser and getattr(browser, "active", lambda: True)():
        try:
            text = " ".join((browser(final) or "").split(" ")).strip()
        except Exception:
            text = ""
        if len(text) >= MIN_DESCRIPTION and looks_like_post(text, title):
            return final, text[:MAX_TEXT], "browser"
    return final, "", ""


# ---------------------------------------------------------------------------- the cache of descriptions

class Cache:
    """One small JSON file per posting, named by a hash of its link. A missing or broken file is a miss."""

    def __init__(self, folder):
        self.folder = folder
        if folder: os.makedirs(folder, exist_ok=True)

    def _path(self, url):
        return os.path.join(self.folder, hashlib.sha1(url_key(url).encode()).hexdigest()[:20] + ".json")

    def get(self, url, now, browser=False):
        """`browser`: this run has a browser. A failure kept by a run that had none is then worth another try."""
        if not self.folder: return None
        try:
            with open(self._path(url), encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError):
            return None
        if not isinstance(d, dict) or not isinstance(d.get("text"), str) or not isinstance(d.get("final"), str):
            return None
        if not d["text"] and now - d.get("at", 0) > NEGATIVE_TTL:   # a failure is tried again after a while
            return None
        if not d["text"] and browser and not d.get("browser"):
            return None
        return d

    def put(self, url, final, text, how, now, browser=False):
        if not self.folder: return
        tmp = self._path(url) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"url": url, "final": final, "text": text, "how": how, "at": int(now), "browser": bool(browser)}, f)
        os.replace(tmp, self._path(url))


# ---------------------------------------------------------------------------- putting it together

def title_only_text(rec):
    """What stands in for a description that could not be fetched: the title and the kind of role, as the two
    lines to score. The company and the place are left out of the text on purpose: they are shown from the job's
    own fields, and a company name can look like something else to the engine ("Travelers" reads as travel)."""
    kind = {"software": "Software engineering", "ai": "Data science, AI and machine learning", "quant": "Quantitative finance",
            "hardware": "Hardware engineering", "product": "Product management"}.get(rec["category"], "Technology")
    return "%s\n\nRequirements\n- %s\n- %s internship" % (rec["title"], rec["title"], kind)


def _credit(sources):
    """The lists a job came from, always in the same order, as the engine's one 'source' string."""
    order = list(SOURCES)
    return ", ".join(sorted(set(sources), key=lambda s: (order.index(s) if s in order else len(order), s)))[:100]


def read_source(name, http, files=None, season="Summer 2027", log=print, now=None):
    """One list -> (records, how it was read). `files` maps a source name to a local file to read instead."""
    files = files or {}
    if name in files:
        with open(files[name], encoding="utf-8") as f:
            text = f.read()
        try:
            return parse_listings(text, name, season), "file"
        except ValueError:
            return parse_readme(text, name, now), "file (README)"
    src = SOURCES[name]
    status, _, body = http.get(src["listings"], accept="application/json")
    if status == 200:
        try:
            return parse_listings(body, name, season), "listings.json"
        except ValueError as e:
            log("  %s: listings.json could not be read (%s), trying the README" % (name, e))
    else:
        log("  %s: listings.json answered %s, trying the README" % (name, status or "nothing"))
    status, _, body = http.get(src["readme"], accept="text/plain,*/*")
    if status == 200:
        return parse_readme(body, name, now), "README"
    raise RuntimeError("%s: neither listings.json nor the README could be read" % name)


def build(records, http, cache, now, days=30, categories=None, limit=0, descriptions=True, browser=None, log=print):
    """Chosen records + their descriptions -> the jobs the engine takes, newest first, and counts for the report."""
    stats = {"listed": len(records), "too_old": 0, "other_kind": 0, "fetched": 0, "from_cache": 0, "title_only": 0, "same_post": 0, "how": {}}
    chosen = []
    for r in records:
        if days and r["posted"] and now - r["posted"] > days * 86400: stats["too_old"] += 1
        elif categories and r["category"] not in categories: stats["other_kind"] += 1
        else: chosen.append(r)
    chosen.sort(key=lambda r: -r["posted"])
    if limit: chosen = chosen[:limit]

    jobs, seen, feeds = [], {}, {}
    for i, r in enumerate(chosen):
        final, text, how = r["url"], "", ""
        if descriptions:
            will = bool(browser) and getattr(browser, "active", lambda: True)()      # a browser, with time left
            hit = cache.get(r["url"], now, will)
            if hit is not None:
                final, text, how = hit["final"] or r["url"], hit["text"], hit.get("how", "")
                stats["from_cache"] += 1
            else:
                try:
                    final, text, how = describe(r["url"], http, feeds, browser, r["title"])
                except Exception as e:                        # one odd site must not end a run of a thousand roles
                    final, text, how = r["url"], "", ""
                    stats["errors"] = stats.get("errors", 0) + 1
                    log("  %s: %s (kept with its title only)" % (r["url"][:80], repr(e)[:120]))
                cache.put(r["url"], final, text, how, now, will)
                stats["fetched"] += 1
                if (stats["fetched"]) % 25 == 0: log("  %d descriptions fetched (%d of %d roles)" % (stats["fetched"], i + 1, len(chosen)))
        title_only = len(text) < MIN_DESCRIPTION
        if title_only:
            text = title_only_text(r)
            stats["title_only"] += 1
        else:
            stats["how"][how] = stats["how"].get(how, 0) + 1
        # Two records are one job when a short link turned out to lead to a posting we already have, or when the
        # title, company and text are the same (the engine names a job by those three, so it would keep one anyway).
        key, link = (r["title"], r["company"], text), ("link", url_key(final or r["url"]))
        first = seen.get(link) or seen.get(key)
        if first is not None:
            for l in r["locations"]:
                if loc_key(l) not in {loc_key(x) for x in first["_locs"]}: first["_locs"].append(l)
            first["location"] = "; ".join(first["_locs"])[:300]
            for src in r["sources"]:
                if src not in first["_srcs"]: first["_srcs"].append(src)
            first["source"] = _credit(first["_srcs"])
            first["no_sponsorship"] = first["no_sponsorship"] or r["no_sponsorship"]
            first["citizen_only"] = first["citizen_only"] or r["citizen_only"]
            if r["posted"] and r["posted"] < first.get("posted", r["posted"] + 1): first["posted"] = r["posted"]
            stats["same_post"] += 1
            continue
        if len(text.encode("utf-8")) > MAX_TEXT:              # the engine counts bytes, and accents and bullets take two or three
            text = text.encode("utf-8")[:MAX_TEXT].decode("utf-8", "ignore")
        job = {"title": r["title"], "company": r["company"], "url": (final or r["url"])[:1000], "text": text,
               "location": "; ".join(r["locations"])[:300], "source": _credit(r["sources"]), "category": r["category"],
               "fetched": int(now), "no_sponsorship": r["no_sponsorship"], "citizen_only": r["citizen_only"], "title_only": title_only,
               "_locs": list(r["locations"]), "_srcs": list(r["sources"])}
        if r["posted"]: job["posted"] = r["posted"]
        seen[key] = seen[link] = job
        jobs.append(job)
    for j in jobs:
        del j["_locs"], j["_srcs"]
        j.update(job_facts.facts(j))                           # after same posts were joined: the places are complete now
    stats["jobs"] = len(jobs)
    stats["jobs_title_only"] = sum(1 for j in jobs if j["title_only"])   # jobs, after same posts were joined (title_only counts records)
    return jobs, stats


def server_headers():
    """A server started with --public refuses writes, except from its own helper. It puts a secret in
    RME_ADMIN_TOKEN before it starts this script, and the secret goes along with every request."""
    h = {"Content-Type": "application/json"}
    token = os.environ.get("RME_ADMIN_TOKEN", "")
    if token:
        h["X-Admin-Token"] = token
    return h


def _call(base, path, body=None, method=None, timeout=120):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base.rstrip("/") + path, data=data, method=method or ("POST" if data else "GET"),
                                 headers=server_headers())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode() or "{}")
    except urllib.error.HTTPError as e:
        try: return e.code, json.loads(e.read().decode() or "{}")
        except ValueError: return e.code, {}


def push(base, jobs, now, log=print, chunk=100, wait=6 * 3600):
    """Uploads the jobs in batches, waits for the engine to finish them, then removes the listed jobs that
    this run did not bring (they left the lists). Jobs added by hand are never touched.
    -> counts. Raises RuntimeError when the engine cannot be reached.
    The wait is long on purpose: a 2-core CPU embeds under one job a second, so a first load of 1,400 jobs
    took over half an hour there (2 minutes on a T4). Later loads are quick, the embeddings are cached."""
    try:
        code, before = _call(base, "/v1/jobs")
    except OSError as e:
        raise RuntimeError("cannot reach the engine at %s (%s)" % (base, e))
    if code != 200:
        raise RuntimeError("the engine at %s answered %s to GET /v1/jobs" % (base, code))
    result = {"added": 0, "failed": 0, "duplicates": 0, "removed": 0, "reasons": [], "retried_title_only": 0}
    job_facts.add_facts(jobs)                                  # a list built before these fields existed gets them here

    def upload(batch_jobs):
        """Sends the jobs in batches and waits. -> the jobs the engine refused, each with the reason."""
        batches, refused = [], []
        for i in range(0, len(batch_jobs), chunk):
            code, r = _call(base, "/v1/bulk/jobs", {"jobs": batch_jobs[i:i + chunk]})
            if code not in (200, 202) or "id" not in r:
                raise RuntimeError("the engine refused a batch: %s %s" % (code, json.dumps(r)[:200]))
            batches.append((r["id"], batch_jobs[i:i + chunk]))
        deadline, told = time.time() + wait, time.time()
        for n, (bid, part) in enumerate(batches):
            while True:
                code, st = _call(base, "/v1/bulk/" + bid)
                if time.time() - told > 60:                   # a slow first load should not look like a hang
                    told = time.time()
                    log("  engine: about %d of %d jobs loaded so far" % (n * chunk + (st.get("done", 0) + st.get("failed", 0) if code == 200 else 0), len(batch_jobs)))
                if code == 200 and st.get("state") == "finished":
                    result["added"] += st.get("done", 0)
                    result["duplicates"] += st.get("duplicates", 0)      # the same post twice in one batch: it ran once
                    for f in st.get("failed_items") or []:
                        i = f.get("index")
                        refused.append((part[i] if isinstance(i, int) and 0 <= i < len(part) else None, f))
                    break
                if time.time() > deadline:
                    raise RuntimeError("the engine did not finish the upload within %d s" % wait)
                time.sleep(0.5)
        return refused

    try:
        refused = upload(jobs)
    except OSError as e:                                      # the engine went away in the middle of the upload
        raise RuntimeError("lost the engine at %s during the upload (%s)" % (base, e))
    # A real description the engine cannot use (it found only boilerplate in it: 7 of 1,410 on the first real
    # run) is sent once more with the title as its text, so the role is still listed, marked title-only.
    again = []
    for job, f in refused:
        if job is not None and not job.get("title_only") and "no requirements to score" in str(f.get("error", "")):
            again.append(dict(job, text=title_only_text({"title": job["title"], "category": job.get("category", "other")}), title_only=True))
        else:
            result["failed"] += 1
            if len(result["reasons"]) < 5: result["reasons"].append(json.dumps(f)[:200])
    if again:
        result["retried_title_only"] = len(again)
        try:
            left = upload(again)
        except OSError as e:
            raise RuntimeError("lost the engine at %s during the upload (%s)" % (base, e))
        for job, f in left:
            result["failed"] += 1
            if len(result["reasons"]) < 5: result["reasons"].append(json.dumps(f)[:200])
    # A listed job this run did not bring carries an older "fetched" time. Only removed when the upload
    # went well: a run that fetched nothing must not empty the engine.
    if jobs and result["failed"] <= len(jobs) // 2:
        try:
            code, after = _call(base, "/v1/jobs")
            for j in after.get("data", []) if code == 200 else []:
                if j.get("source") and j.get("fetched", 0) < int(now):
                    code, _ = _call(base, "/v1/jobs/" + j["id"], method="DELETE")
                    result["removed"] += code == 200
        except OSError as e:
            raise RuntimeError("lost the engine at %s while removing old roles (%s)" % (base, e))
    return result


def run(args, http=None, log=print, now=None):
    """One whole pass. -> (jobs, stats). Raises RuntimeError when no list could be read."""
    now = time.time() if now is None else now
    http = http or Http(delay=args.delay)
    files = dict(x.split("=", 1) for x in args.source_file)
    lists, read = [], {}
    for name in SOURCES:
        if args.only and name not in args.only:
            continue
        try:
            recs, how = read_source(name, http, files, args.season, log, now)
            lists.append(recs)
            read[name] = {"roles": len(recs), "read_from": how}
            log("  %s: %d open %s roles (from %s)" % (name, len(recs), args.season, how))
        except (RuntimeError, OSError) as e:
            read[name] = {"roles": 0, "error": str(e)}
            log("  %s: could not be read: %s" % (name, e))
    if not any(lists):
        raise RuntimeError("no list could be read, so nothing was changed")
    records = merge_lists(lists)
    browser = Browser(budget=args.browser_minutes * 60) if args.browser else None
    try:
        jobs, stats = build(records, http, Cache(args.cache), now, args.days, set(args.category) if args.category else None,
                            args.limit, not args.no_descriptions, browser, log)
    finally:
        if browser: browser.close()
    if browser:
        stats["browser_pages"] = browser.calls
        log("  the browser opened %d pages in %.0f min%s" % (browser.calls, browser.spent / 60, "" if browser.active() else " and ran out of time: the rest is tried on the next run"))
    stats.update({"sources": read, "merged": len(records), "shared_by_both": sum(len(l) for l in lists) - len(records)})
    return jobs, stats


def write_file(path, jobs, stats, now):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"updated": int(now), "powered_by": {n: s["page"] for n, s in SOURCES.items()}, "stats": stats, "jobs": jobs},
                  f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def load_file(path):
    """A file write_file() wrote -> (jobs, the time of that run). Raises ValueError when it is something else."""
    with open(path, encoding="utf-8") as f:
        return parse_file(f.read())


def parse_file(text):
    """The text of a file write_file() wrote -> (jobs, the time of that run). Raises ValueError otherwise."""
    d = json.loads(text)
    if not isinstance(d, dict) or not isinstance(d.get("jobs"), list) or not isinstance(d.get("updated"), int):
        raise ValueError("not a file written by fetch_jobs.py")
    jobs = [j for j in d["jobs"] if isinstance(j, dict) and isinstance(j.get("title"), str) and isinstance(j.get("text"), str)]
    if len(jobs) != len(d["jobs"]):
        raise ValueError("%d of its jobs have no title or text" % (len(d["jobs"]) - len(jobs)))
    return jobs, d["updated"]


def ready_list(http, url, now, max_age=READY_MAX_AGE):
    """The list somebody else already built (the repo's workflow) -> (jobs, its time, ""), or (None, 0, why not).
    It is turned down when it cannot be had, is not such a file, is empty, or is older than max_age."""
    status, _, body = http.get(url, accept="application/json")
    if status != 200:
        return None, 0, "the ready-made list answered %s" % (status or "nothing")
    try:
        jobs, at = parse_file(body)
    except ValueError as e:
        return None, 0, "the ready-made list cannot be read (%s)" % str(e)[:80]
    if not jobs:
        return None, 0, "the ready-made list is empty"
    if now - at > max_age:
        return None, 0, "the ready-made list is %.0f hours old" % ((now - at) / 3600)
    if at > now + 3600:
        return None, 0, "the ready-made list is dated in the future"
    return jobs, at, ""


READY_BACKUP_AGE = 7 * 86400      # with --fallback-ready the ready-made list is only a backup, so an older one still helps


def fill_from_ready(jobs, ready):
    """Roles this run kept with the title only, whose description the ready-made list has (the workflow that
    builds it also uses a browser, so it gets some pages this run could not): their text is taken from there.
    Matched by the posting's link, or else by the same title and company. -> how many were filled."""
    by_link, by_name = {}, {}
    for r in ready:
        if r.get("title_only") or not isinstance(r.get("text"), str) or len(r["text"]) < MIN_DESCRIPTION:
            continue
        if r.get("url"): by_link.setdefault(url_key(r["url"]), r)
        by_name.setdefault((norm(r.get("title", "")), norm(r.get("company", ""))), r)
    n = 0
    for j in jobs:
        if not j.get("title_only"):
            continue
        r = by_link.get(url_key(j.get("url", ""))) or by_name.get((norm(j["title"]), norm(j.get("company", ""))))
        if r is None:
            continue
        j["text"], j["title_only"] = r["text"], False
        j.update(job_facts.facts(j))
        n += 1
    return n


def seed_cache(cache, ready, now):
    """Puts the descriptions of the ready-made list into the description cache, for the postings it has none for.
    The first run in a new place then only asks the sites the ready-made list could not describe: minutes,
    not an hour. -> how many were put in."""
    if not cache.folder:
        return 0
    n = 0
    for r in ready:
        url, text = r.get("url"), r.get("text")
        if r.get("title_only") or not url or not isinstance(text, str) or len(text) < MIN_DESCRIPTION:
            continue
        if cache.get(url, now) is None:
            cache.put(url, url, text, "ready-made list", now)
            n += 1
    return n


def engine_count(base):
    """How many jobs the engine holds, or None when it cannot be asked."""
    try:
        code, st = _call(base, "/stats", timeout=10)
    except OSError:
        return None
    return st.get("jobs") if code == 200 and isinstance(st, dict) and isinstance(st.get("jobs"), int) else None


def engine_has(base, at, n_jobs):
    """Does the engine already hold the list of that time? (It keeps its jobs across a restart, so loading
    the same list again would only cost time.) Any doubt, or an engine that cannot be asked, counts as no."""
    try:
        code, st = _call(base, "/stats", timeout=10)
    except OSError:
        return False
    have = st.get("job_list") if code == 200 and isinstance(st, dict) else None
    if not isinstance(have, dict):
        return False
    # "facts": the engine's jobs carry the place, class-year and size fields of this version. Without that the
    # same list is loaded once more, so the filters built on them work.
    return (have.get("updated") == int(at) and n_jobs > 0 and have.get("jobs", 0) >= 0.9 * n_jobs
            and have.get("facts", 0) >= job_facts.FACTS)


def pid_alive(pid):
    """Is that process still there? Used by --while-pid, so a helper started by the engine stops with it."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except (PermissionError, OSError):
        return True
    return True


def parse_every(s):
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(m|h|d)", s.strip().lower())
    if not m or float(m.group(1)) <= 0:
        raise argparse.ArgumentTypeError("use a number and m, h or d, like 6h")
    return float(m.group(1)) * {"m": 60, "h": 3600, "d": 86400}[m.group(2)]


def _sleep(seconds, pid=None, step=2.0, sleep=time.sleep):
    """Waits that long. With a pid, looks every couple of seconds whether that process is still there
    and gives up (returns False) once it is gone."""
    if not pid:
        sleep(seconds)
        return True
    left = seconds
    while left > 0:
        if not pid_alive(pid):
            return False
        sleep(min(step, left))
        left -= step
    return pid_alive(pid)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Read the GitHub internship lists and load the roles into the engine.")
    ap.add_argument("--out", default="data/live_jobs.json", help="where the job list is written")
    ap.add_argument("--cache", default="data/live_cache", help="folder that keeps each description after the first fetch ('' = none)")
    ap.add_argument("--push", metavar="URL", help="the engine to load the jobs into, e.g. http://127.0.0.1:8080")
    ap.add_argument("--load", metavar="FILE", help="do not fetch: read a job list this script wrote earlier (use with --push)")
    ap.add_argument("--ready", action="store_true", help="take the list the repo's workflow already built; fetch here only if that fails or is over a day old")
    ap.add_argument("--ready-url", default=READY_URL, metavar="URL", help="where the ready-made list is")
    ap.add_argument("--fallback-ready", action="store_true", help="read the lists here, but load the ready-made list first when the engine is empty, "
                    "use it when no list can be read, and take from it the descriptions this run could not fetch")
    ap.add_argument("--while-pid", type=int, metavar="PID", help="stop when that process is gone (the engine passes its own)")
    ap.add_argument("--every", type=parse_every, metavar="6h", help="run again and again with this gap (m, h or d)")
    ap.add_argument("--days", type=int, default=30, help="only roles posted within this many days (0 = all)")
    ap.add_argument("--category", action="append", choices=CATEGORIES, help="only this kind of role (may be given more than once)")
    ap.add_argument("--limit", type=int, default=2000, help="at most this many roles, newest first (the engine holds 3000)")
    ap.add_argument("--season", default="Summer 2027", help="which term to keep")
    ap.add_argument("--only", action="append", choices=list(SOURCES), help="read only this list")
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between two requests to the same site")
    ap.add_argument("--no-descriptions", action="store_true", help="do not fetch descriptions (every role is title only)")
    ap.add_argument("--browser", action="store_true", help="try a headless browser when nothing else gives a description (needs playwright)")
    ap.add_argument("--browser-minutes", type=float, default=30, help="with --browser: stop opening pages after this many minutes in one run")
    ap.add_argument("--source-file", action="append", default=[], metavar="NAME=PATH", help="read a list from a saved file instead of GitHub")
    args = ap.parse_args(argv)
    if args.ready and args.fallback_ready:
        ap.error("--ready and --fallback-ready cannot be used together")
    if args.load:
        if not args.push or args.every:
            ap.error("--load needs --push, and cannot be used with --every")
        try:
            jobs, at = load_file(args.load)
        except (OSError, ValueError) as e:
            print("stopped: %s cannot be read as a job list (%s)" % (args.load, e))
            return 1
        try:
            r = push(args.push, jobs, at)
        except RuntimeError as e:
            print("stopped: %s" % e)
            return 1
        print("engine: %d loaded, %d refused, %d old ones removed  (%d jobs in %s)" % (r["added"], r["failed"], r["removed"], len(jobs), args.load))
        for why in r["reasons"]: print("  refused: " + why)
        return 0
    for x in args.source_file:
        if "=" not in x or x.split("=", 1)[0] not in SOURCES:
            ap.error("--source-file wants NAME=PATH with NAME one of: " + ", ".join(SOURCES))

    try: sys.stdout.reconfigure(line_buffering=True)          # progress lines show at once, also in a log file
    except (AttributeError, ValueError): pass
    if args.while_pid:
        # A run that reads every role's page can take an hour. When the engine that started us is gone, leave
        # at once, not at the end of the run: a watcher looks every two seconds.
        def watch(pid=args.while_pid):
            while pid_alive(pid):
                time.sleep(2)
            print("live jobs: the engine stopped, so this helper stops too")
            os._exit(0)
        threading.Thread(target=watch, daemon=True).start()
    while True:
        now = time.time()
        if args.while_pid and not pid_alive(args.while_pid):
            return 0
        if args.ready:
            jobs, at, why = ready_list(Http(delay=0, tries=2), args.ready_url, now)
            if jobs is not None:
                stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(at))
                print("live jobs: took the ready-made list of %s: %d jobs, %d with a description" % (stamp, len(jobs), sum(1 for j in jobs if not j.get("title_only"))))
                try:
                    if args.push and engine_has(args.push, at, len(jobs)):
                        print("live jobs: the engine already holds this list, nothing to load")
                    elif args.push:
                        r = push(args.push, jobs, at)
                        print("live jobs: %d loaded, %d refused, %d old ones removed" % (r["added"], r["failed"], r["removed"]))
                    ok = True
                except RuntimeError as e:
                    print("live jobs: stopped: %s" % e)
                    ok = False
                if not args.every:
                    return 0 if ok else 1
                # A load that did not go through (the engine was busy, or restarting) is tried again in a few
                # minutes, not at the next round hours away.
                if not _sleep(args.every if ok else min(args.every, RETRY_AFTER), args.while_pid):
                    return 0
                continue
            print("live jobs: %s, so the roles are fetched here (about an hour the first time)" % why)
        backup = None
        if args.fallback_ready:
            backup, backup_at, why = ready_list(Http(delay=0, tries=2), args.ready_url, now, max_age=READY_BACKUP_AGE)
            if backup is None:
                print("live jobs: no backup list (%s)" % why)
            elif args.push and engine_count(args.push) == 0:
                # An empty engine (a first start, or a new disk) gets the ready-made list at once, so people can
                # match while this run reads every role's page. The run's own list replaces it when it is done.
                print("live jobs: the engine is empty, loading the ready-made list of %s first (%d jobs)"
                      % (time.strftime("%Y-%m-%d %H:%M", time.localtime(backup_at)), len(backup)))
                try:
                    r = push(args.push, backup, backup_at)
                    print("live jobs: %d loaded, %d refused" % (r["added"], r["failed"]))
                except RuntimeError as e:
                    print("live jobs: stopped: %s" % e)
        if backup and not args.no_descriptions:
            seeded = seed_cache(Cache(args.cache), backup, now)
            if seeded:
                print("live jobs: %d descriptions taken into the cache from the ready-made list" % seeded)
        print("fetching the lists  (%s)" % time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)))
        try:
            try:
                jobs, stats = run(args, now=now)
            except RuntimeError as e:
                if not backup:
                    raise
                print("  %s: using the ready-made list instead" % e)
                r = push(args.push, backup, backup_at) if args.push else None
                if r: print("  engine: %d loaded, %d refused, %d old ones removed" % (r["added"], r["failed"], r["removed"]))
                if not args.every:
                    return 0
                if not _sleep(args.every, args.while_pid):
                    return 0
                continue
            if backup:
                stats["filled_from_ready"] = fill_from_ready(jobs, backup)
                if stats["filled_from_ready"]:
                    stats["jobs_title_only"] -= stats["filled_from_ready"]
                    print("  %d descriptions this run could not fetch were taken from the ready-made list" % stats["filled_from_ready"])
            write_file(args.out, jobs, stats, now)
            print("  %d roles after merging the lists (%d were on both)" % (stats["merged"], stats["shared_by_both"]))
            print("  %d jobs written to %s: %d with a description %s, %d with the title only; %d fetched now, %d from the cache"
                  % (stats["jobs"], args.out, stats["jobs"] - stats["jobs_title_only"], json.dumps(stats["how"]), stats["jobs_title_only"],
                     stats["fetched"], stats["from_cache"]))
            if args.push:
                r = push(args.push, jobs, now)
                print("  engine: %d loaded, %d refused, %d old ones removed" % (r["added"], r["failed"], r["removed"]))
                for why in r["reasons"]: print("    refused: " + why)
            ok = True
        except RuntimeError as e:
            print("  stopped: %s" % e)
            ok = False
        if not args.every:
            return 0 if ok else 1
        print("  next run in %s" % (args.every >= 3600 and "%.1f h" % (args.every / 3600) or "%.0f min" % (args.every / 60)))
        sys.stdout.flush()
        if not _sleep(args.every, args.while_pid):
            return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:                 # Ctrl-C (also when the engine that started us is stopped that way): leave quietly
        sys.exit(130)
