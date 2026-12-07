"""
Checks tools/fetch_jobs.py without a network and without the engine: reading both lists
(listings.json and the README tables), dropping closed roles and roles both lists share,
finding each hiring system's feed, turning its answer into text, the cache, and what
happens when a site is down or answers rubbish.

    python tests/test_fetch_jobs.py

The files in tests/fixtures/ use the lists' real layout with made-up companies.
Only Python's standard library.
"""
import argparse, json, os, shutil, sys, tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import fetch_jobs as fj

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
NOW = 1796500000
H, D = 3600, 86400
failed = 0


def check(name, ok, detail=""):
    global failed
    print("%-4s %s%s" % ("ok" if ok else "FAIL", name, ("   [" + str(detail)[:300] + "]") if detail != "" and not ok else ""))
    if not ok:
        failed += 1


def read(name):
    with open(os.path.join(FIX, name), encoding="utf-8") as f:
        return f.read()


class FakeHttp:
    """Answers from a table instead of the network. A value is (status, text) or (status, text, final_url)."""

    def __init__(self, table):
        self.table, self.asked = table, []

    def get(self, url, accept="*/*"):
        self.asked.append(url)
        hit = self.table.get(url)
        if hit is None:
            return 404, url, ""
        return hit[0], (hit[2] if len(hit) > 2 else url), hit[1]


LONG = ("Build and test services in C++ and Python on Linux. " * 8).strip()
DESC_HTML = ("<div><p>About the team</p><h3>Responsibilities</h3><ul><li>Write C++ services &amp; tests</li><li>Profile GPU kernels</li></ul>"
             "<h3>Requirements</h3><ul><li>Experience with Python</li><li>Familiarity with Linux</li><li></li></ul><p>%s</p>"
             "<script>alert(1)</script><style>p{}</style></div>" % LONG)

def ld_json(obj):
    """JobPosting data as a page carries it: '</' is written '<\\/' so a tag inside the text cannot end the script block."""
    return json.dumps(obj).replace("</", "<\\/")


# ------------------------------------------------------------------ html_to_text
t = fj.html_to_text(DESC_HTML)
lines = t.split("\n")
check("html: list items become '- ' lines", "- Write C++ services & tests" in lines and "- Profile GPU kernels" in lines, t[:200])
check("html: headings stand on their own line", "Responsibilities" in lines and "Requirements" in lines)
check("html: scripts and styles are dropped", "alert" not in t and "p{}" not in t)
check("html: an empty list item leaves no stray dash", "-" not in lines)
check("html: no run of blank lines", "\n\n\n" not in t)
esc = fj.html_to_text("&lt;p&gt;Hello &amp;amp; welcome&lt;/p&gt;&lt;ul&gt;&lt;li&gt;One&lt;/li&gt;&lt;/ul&gt;")
check("html: Greenhouse's doubly escaped HTML is decoded", esc.split("\n") == ["Hello & welcome", "", "- One"] or esc.split("\n") == ["Hello & welcome", "- One"], repr(esc))
check("html: plain text passes through", fj.html_to_text("Just text.\n- a bullet") == "Just text.\n- a bullet")
check("html: empty and None give ''", fj.html_to_text("") == "" and fj.html_to_text(None) == "")
check("html: broken markup does not raise", isinstance(fj.html_to_text("<ul><li>open <b>never closed"), str))

# ------------------------------------------------------------------ links
check("link: tracking parameters go, real ones stay",
      fj.clean_url("https://x.icims.com/jobs/7/job?mobile=true&utm_source=Simplify&ref=Simplify&gh_src=abc") == "https://x.icims.com/jobs/7/job?mobile=true")
check("link: only web links are kept", fj.clean_url("javascript:alert(1)") == "" and fj.clean_url("ftp://a/b") == "" and fj.clean_url("") == "" and fj.clean_url("not a link") == "")
check("link: the short link's own parameter is kept (the redirect may need it)", fj.clean_url("https://go.vansh.example/1T4?s=y") == "https://go.vansh.example/1T4?s=y")
check("link key: /application and the board's two host names are the same posting",
      fj.url_key("https://job-boards.greenhouse.io/acme/jobs/12") == fj.url_key("https://boards.greenhouse.io/acme/jobs/12/") ==
      "boards.greenhouse.io/acme/jobs/12" and
      fj.url_key("https://jobs.ashbyhq.com/acme/ABC/application?embed=true") == fj.url_key("https://jobs.ashbyhq.com/acme/abc"))
check("link key: two postings stay two", fj.url_key("https://jobs.lever.co/a/1/apply") != fj.url_key("https://jobs.lever.co/a/2/apply"))

# ------------------------------------------------------------------ category
cases = {"Software Engineer Intern": "software", "Machine Learning Engineer Intern": "ai", "Data Science Intern": "ai",
         "Quantitative Trading Intern": "quant", "FPGA Design Intern": "hardware", "Digital Firmware Engineer Intern": "hardware",
         "Product Management Intern": "product", "Pastry Intern": "other", "AI Developer Intern, Finance": "ai",
         "LLM Inference Acceleration Architecture Intern": "ai", "Application Development Intern": "software", "HPC Benchmarking Intern": "software",
         "Quality Assurance Intern": "software", "Business Intelligence Intern": "ai"}
got = {k: fj.guess_category(k) for k in cases}
check("category is read off the title when the list names none", got == cases, got)
check("the list's own category wins over the title", fj.guess_category("Software Engineer Intern", "Hardware") == "hardware" and
      fj.guess_category("Intern", "AI/ML/Data") == "ai" and fj.guess_category("Intern", "Quant") == "quant")

# ------------------------------------------------------------------ listings.json
simp = fj.parse_listings(read("simplify_listings.json"), "SimplifyJobs")
names = [(r["company"], r["title"]) for r in simp]
check("listings: closed, hidden, other-season, linkless and malformed entries are dropped",
      not any(c in ("Closed Co", "Hidden Co", "Winter Co", "No Link Co", "Bad Link Co", "") for c, _ in names) and len(simp) == 11, names)
orbit = simp[0]
check("listings: fields are read", orbit["company"] == "Orbit Forge" and orbit["title"] == "Software Engineer Intern" and
      orbit["locations"] == ["Tukwila, WA"] and orbit["posted"] == NOW - 9 * H and orbit["category"] == "software" and orbit["sources"] == ["SimplifyJobs"], orbit)
check("listings: the apply link loses its tracking", orbit["url"] == "https://jobs.ashbyhq.com/orbit-forge/f45f0297-e21f-4c74-bf22-d8c30e72db9e/application?embed=true", orbit["url"])
by = {(r["company"], r["title"], tuple(r["locations"])): r for r in simp}
reyes = by[("Reyes Beverage", "Data Science Intern", ("Niles, IL",))]
gran = by[("Granite Dynamics", "Security Technical Intern", ("Windsor Mill, MD",))]
check("listings: 'does not offer sponsorship' sets that flag only", reyes["no_sponsorship"] and not reyes["citizen_only"])
check("listings: 'citizenship required' sets both flags", gran["citizen_only"] and gran["no_sponsorship"])
check("listings: no flag by default", not orbit["no_sponsorship"] and not orbit["citizen_only"])
weird = [r for r in simp if r["company"] == "Weird Date Co"][0]
check("listings: a date that is not a number becomes 'not known', locations that are not a list are ignored", weird["posted"] == 0 and weird["locations"] == [], weird)
van = fj.parse_listings(read("vansh_listings.json"), "vanshb03")
check("listings (vanshb03): open Summer roles only", [r["company"] for r in van] ==
      ["Orbit Forge", "Northwind Power", "Tessel Medical", "Seven Research", "Granite Dynamics"], [r["company"] for r in van])
check("listings (vanshb03): the category comes from the title", {r["title"]: r["category"] for r in van}["Machine Learning Engineer Intern"] == "ai" and
      {r["title"]: r["category"] for r in van}["Digital Firmware Engineer Intern"] == "hardware")
for bad in ("{}", '"text"', "not json at all", ""):
    try:
        fj.parse_listings(bad, "x")
        ok = False
    except ValueError:
        ok = True
    check("listings: %r raises ValueError (so the README is tried)" % bad[:14], ok)
check("listings: an empty list is fine", fj.parse_listings("[]", "x") == [])
check("listings: another season can be asked for", [r["company"] for r in fj.parse_listings(read("vansh_listings.json"), "v", "Fall")] == ["Offseason Co"])
T = fj._term_fits
check("term: 'Summer 2027' and a bare 'Summer' fit; last summer, another season and another year do not",
      T("Summer 2027", "Summer 2027") and T("Summer", "Summer 2027") and T(" summer  2027 ", "Summer 2027") and not T("Summer 2026", "Summer 2027") and
      not T("Fall 2027", "Summer 2027") and not T("Winter", "Summer 2027") and T("Summer 2026", "Summer"))
last = json.dumps([{"active": True, "is_visible": True, "title": "Software Intern", "company_name": "Last Year Co", "url": "https://a.example/1", "terms": ["Summer 2026"]},
                   {"active": True, "is_visible": True, "title": "Software Intern", "company_name": "Both Years Co", "url": "https://a.example/2", "terms": ["Summer 2026", "Summer 2027"]},
                   {"active": True, "is_visible": True, "title": "Software Intern", "company_name": "No Term Co", "url": "https://a.example/3", "terms": ["N/A"]}])
check("listings: a role still open from last summer is not this summer's", [r["company"] for r in fj.parse_listings(last, "x")] == ["Both Years Co", "No Term Co"])

# ------------------------------------------------------------------ README tables
rs = fj.parse_readme(read("simplify_readme.md"), "SimplifyJobs", NOW)
got = [(r["company"], r["title"]) for r in rs]
check("README (HTML rows): open rows are read, the closed one and the short one are not",
      got == [("Orbit Forge", "Software Engineer Intern"), ("Northwind Power", "Digital Twin Developer Intern"),
              ("Northwind Power", "AI Developer Intern - HR Technology & Workforce Intelligence"), ("Closed Co", "Platform Intern"),
              ("Lumen Circuits", "Design Intern")], got)
check("README (HTML rows): the arrow means 'same company as above'", rs[2]["company"] == "Northwind Power" and rs[3]["company"] == "Closed Co")
check("README (HTML rows): the apply link, not the Simplify one, without tracking",
      rs[0]["url"] == "https://jobs.ashbyhq.com/orbit-forge/f45f0297-e21f-4c74-bf22-d8c30e72db9e/application?embed=true", rs[0]["url"])
check("README (HTML rows): flags come from the emoji and leave the title", rs[1]["no_sponsorship"] and not rs[1]["citizen_only"] and
      rs[2]["citizen_only"] and rs[2]["no_sponsorship"] and "\U0001F6C2" not in rs[1]["title"] and "\U0001F1FA" not in rs[2]["title"])
check("README (HTML rows): the fire emoji leaves the company name", rs[1]["company"] == "Northwind Power")
check("README (HTML rows): ages become dates", rs[0]["posted"] == NOW - D and rs[1]["posted"] == NOW - 21 * D and rs[2]["posted"] == NOW - 60 * D and rs[4]["posted"] == NOW)
check("README (HTML rows): several locations are split, the '2 locations' label is not one", rs[2]["locations"] == ["Bellevue, WA", "Remote"], rs[2]["locations"])
check("README (HTML rows): the category comes from the section heading", rs[0]["category"] == "software" and rs[4]["category"] == "hardware")
rv = fj.parse_readme(read("vansh_readme.md"), "vanshb03", NOW)
got = [(r["company"], r["title"]) for r in rv]
check("README (markdown rows): open rows are read; the header, the closed, the linkless and the broken row are not",
      got == [("Seven Research", "Machine Learning Engineer Intern"), ("US Provisions", "Application Developer Intern"),
              ("Northwind Power", "AI Developer Intern, Finance"), ("Northwind Power", "Digital Twin Developer Intern"),
              ("Reyes Beverage", "Data Science Intern"), ("Granite Dynamics", "Security Technical Intern"), ("Closed Co", "Platform Intern")], got)
check("README (markdown rows): </br> splits locations", rv[1]["locations"] == ["Rosemont, IL", "Remote", "United States"], rv[1]["locations"])
check("README (markdown rows): flags", rv[4]["no_sponsorship"] and not rv[4]["citizen_only"] and rv[5]["citizen_only"])
import calendar, time as _t
y = _t.gmtime(NOW).tm_year
check("README (markdown rows): 'Dec 04' is this year, a date later than today is last year",
      rv[1]["posted"] == calendar.timegm((y, 12, 4, 12, 0, 0)) and rv[5]["posted"] == calendar.timegm((y - 1, 12, 20, 12, 0, 0)), (rv[1]["posted"], rv[5]["posted"]))
check("README: text with no table gives nothing", fj.parse_readme("# A list\n\nNothing here yet.\n", "x", NOW) == [])
check("age: unreadable ages are 'not known'", fj._age_to_posted("soon", NOW) == 0 and fj._age_to_posted("", NOW) == 0 and fj._age_to_posted("Foo 99", NOW) == 0)

# ------------------------------------------------------------------ merging the two lists
merged = fj.merge_lists([simp, van])
check("merge: a role on both lists is kept once", len(merged) == len(simp) + 2, (len(merged), len(simp)))
m = {(r["company"], r["title"]): r for r in merged}
o = m[("Orbit Forge", "Software Engineer Intern")]
check("merge: both lists are credited, the earliest date is kept", o["sources"] == ["SimplifyJobs", "vanshb03"] and o["posted"] == NOW - 20 * H, o)
check("merge: 'AI Developer Intern - Finance' and '..., Finance' are the same role", ("Northwind Power", "AI Developer Intern, Finance") not in m and
      m[("Northwind Power", "AI Developer Intern - Finance")]["sources"] == ["SimplifyJobs", "vanshb03"] and
      m[("Northwind Power", "AI Developer Intern - Finance")]["posted"] == NOW - 3 * D)
check("merge: the first list's link is kept", o["url"].startswith("https://jobs.ashbyhq.com/"))
check("merge: a role only one list has stays, with that list's name", m[("Seven Research", "Machine Learning Engineer Intern")]["sources"] == ["vanshb03"] and
      m[("Tessel Medical", "Digital Firmware Engineer Intern")]["sources"] == ["vanshb03"] and m[("Lumen Circuits", "FPGA Design Intern")]["sources"] == ["SimplifyJobs"])
check("merge: same company and title in two cities stay two roles", sum(1 for r in merged if r["title"] == "Data Science Intern") == 2)
check("merge: a flag set on either list stays set", m[("Granite Dynamics", "Security Technical Intern")]["citizen_only"])
a = [{"title": "SWE Intern", "company": "Acme, Inc.", "url": "https://a.example/1", "locations": [], "posted": 0, "no_sponsorship": False,
      "citizen_only": False, "sources": ["A"], "category": "other"}]
b = [{"title": "SWE Intern", "company": "ACME", "url": "https://b.example/9", "locations": ["Austin, TX"], "posted": NOW, "no_sponsorship": True,
      "citizen_only": False, "sources": ["B"], "category": "software"}]
ab = fj.merge_lists([a, b])
check("merge: 'Acme, Inc.' and 'ACME' are one company; missing facts are filled in from the other list",
      len(ab) == 1 and ab[0]["locations"] == ["Austin, TX"] and ab[0]["posted"] == NOW and ab[0]["no_sponsorship"] and ab[0]["category"] == "software" and
      ab[0]["sources"] == ["A", "B"], ab)
c1 = [dict(a[0], company="Seven Research", title="ML Intern", locations=["NYC"], url="https://x.example/1")]
c2 = [dict(b[0], company="Seven Research", title="ML Intern", locations=["New York, NY"], url="https://go.example/z")]
c3 = [dict(b[0], company="Seven Research", title="ML Intern", locations=["Boston, MA"], url="https://go.example/y")]
check("merge: 'NYC' and 'New York, NY' are the same place, Boston is not", len(fj.merge_lists([c1, c2])) == 1 and len(fj.merge_lists([c1, c3])) == 2 and
      fj.merge_lists([c1, c2])[0]["locations"] == ["NYC"], fj.merge_lists([c1, c2]))
check("place: city names are compared, not states or spelling", fj.loc_key("New York City, New York") == fj.loc_key("NYC") == "new york" and
      fj.loc_key("SF") == fj.loc_key("San Francisco, CA") and fj.loc_key("Austin, TX") != fj.loc_key("Boston, MA"))
check("merge: the input lists are not changed", a[0]["locations"] == [] and a[0]["sources"] == ["A"])
check("merge: the same list twice adds nothing", len(fj.merge_lists([simp, simp])) == len(fj.merge_lists([simp])))
check("merge: nothing in, nothing out", fj.merge_lists([]) == [] and fj.merge_lists([[], []]) == [])

# ------------------------------------------------------------------ which feed belongs to a link
F = fj.feed_url
check("feed: Greenhouse, both host names", F("https://job-boards.greenhouse.io/acme/jobs/4530529009") ==
      ("greenhouse", "https://boards-api.greenhouse.io/v1/boards/acme/jobs/4530529009", "") and
      F("https://boards.greenhouse.io/acme/jobs/77?gh_src=x")[1].endswith("/boards/acme/jobs/77"))
check("feed: Greenhouse embedded form", F("https://boards.greenhouse.io/embed/job_app?for=acme&token=123")[1].endswith("/boards/acme/jobs/123"))
check("feed: Lever, with and without /apply, and the EU site", F("https://jobs.lever.co/octo/15798f86-55b1/apply") ==
      ("lever", "https://api.lever.co/v0/postings/octo/15798f86-55b1", "") and
      F("https://jobs.eu.lever.co/octo/abc")[1] == "https://api.eu.lever.co/v0/postings/octo/abc")
check("feed: Ashby asks for the company's board and remembers the job id", F("https://jobs.ashbyhq.com/orbit-forge/F45F0297-e21f/application?embed=true") ==
      ("ashby", "https://api.ashbyhq.com/posting-api/job-board/orbit-forge", "f45f0297-e21f"))
check("feed: Workday, with and without the language part", F("https://granite.wd5.myworkdayjobs.com/en-US/External/job/Windsor-Mill-MD/Security-Intern_R1-2") ==
      ("workday", "https://granite.wd5.myworkdayjobs.com/wday/cxs/granite/External/job/Windsor-Mill-MD/Security-Intern_R1-2", "") and
      F("https://tencent.wd1.myworkdayjobs.com/OA_Platform/job/UK-London/Data-Intern_R9/apply")[1] ==
      "https://tencent.wd1.myworkdayjobs.com/wday/cxs/tencent/OA_Platform/job/UK-London/Data-Intern_R9")
check("feed: SmartRecruiters", F("https://jobs.smartrecruiters.com/LumenCircuits/744000012345678-fpga-design-intern") ==
      ("smartrecruiters", "https://api.smartrecruiters.com/v1/companies/LumenCircuits/postings/744000012345678", ""))
check("feed: Oracle", F("https://hcwp.fa.us2.oraclecloud.com/hcmUI/CandidateExperience/en/sites/CX_1/job/2016423") ==
      ("oracle", "https://hcwp.fa.us2.oraclecloud.com/hcmRestApi/resources/latest/recruitingCEJobRequisitionDetails?expand=all&onlyData=true"
                 "&finder=ById;Id=%222016423%22,siteNumber=CX_1", ""))
check("feed: an Oracle link with odd characters in the id is not turned into a request", F('https://x.fa.oraclecloud.com/hcmUI/CandidateExperience/en/sites/CX_1/job/1";x') is None)
unknown = ["https://www.tesla.com/careers/search/job/292179", "https://careers-gdms.icims.com/jobs/71986/job", "https://jobs.lever.co/onlycompany",
           "https://job-boards.greenhouse.io/acme", "https://job-boards.greenhouse.io/acme/jobs/not-a-number", "https://jobs.ashbyhq.com/acme",
           "https://granite.wd5.myworkdayjobs.com/External", "https://acme.example/careers?gh_jid=123", "", "nonsense"]
check("feed: a link we have no feed for gives None (it never raises)", all(F(u) is None for u in unknown), [u for u in unknown if F(u) is not None])

# ------------------------------------------------------------------ reading a feed's answer
GH = json.dumps({"title": "X", "content": DESC_HTML.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")})
LV = json.dumps({"descriptionPlain": "About the team\n" + LONG, "lists": [{"text": "Requirements", "content": "<li>Experience with Python</li><li>Familiarity with Linux</li>"}],
                 "additionalPlain": "We are an equal opportunity employer."})
AS = json.dumps({"jobs": [{"id": "OTHER-1", "descriptionHtml": "<p>Another job entirely. %s</p>" % LONG},
                          {"id": "F45F0297-E21F-4C74-BF22-D8C30E72DB9E", "descriptionHtml": DESC_HTML, "descriptionPlain": "plain"}]})
WD = json.dumps({"jobPostingInfo": {"title": "X", "jobDescription": DESC_HTML}})
SR = json.dumps({"jobAd": {"sections": {"jobDescription": {"title": "Job Description", "text": DESC_HTML},
                                        "qualifications": {"title": "Qualifications", "text": "<ul><li>Verilog</li></ul>"}}}})
check("read: Greenhouse", "- Experience with Python" in fj.read_feed("greenhouse", GH) and "Requirements" in fj.read_feed("greenhouse", GH))
lv = fj.read_feed("lever", LV)
check("read: Lever joins the description, its lists and the closing text", lv.startswith("About the team") and "Requirements" in lv and
      "- Experience with Python" in lv and lv.endswith("equal opportunity employer."), lv[-120:])
check("read: Ashby picks the right job out of the board, whatever the letter case",
      "- Profile GPU kernels" in fj.read_feed("ashby", AS, "f45f0297-e21f-4c74-bf22-d8c30e72db9e") and "Another job" not in fj.read_feed("ashby", AS, "f45f0297-e21f-4c74-bf22-d8c30e72db9e"))
check("read: Ashby gives '' for a job that is not on the board", fj.read_feed("ashby", AS, "no-such-id") == "")
check("read: Workday", "- Write C++ services & tests" in fj.read_feed("workday", WD))
sr = fj.read_feed("smartrecruiters", SR)
check("read: SmartRecruiters joins its sections under their titles", "Job Description" in sr and "Qualifications" in sr and "- Verilog" in sr)
OR = json.dumps({"items": [{"Id": "1", "Title": "X", "ExternalDescriptionStr": DESC_HTML, "ExternalQualificationsStr": "<ul><li>Verilog</li></ul>",
                            "ExternalResponsibilitiesStr": None, "ShortDescriptionStr": "short"}]})
orc = fj.read_feed("oracle", OR)
check("read: Oracle joins the description and the qualifications", "- Profile GPU kernels" in orc and "Qualifications\n- Verilog" in orc and "short" not in orc)
check("read: Oracle with no such job gives ''", fj.read_feed("oracle", '{"items": []}') == "" and fj.read_feed("oracle", '{"items": [5]}') == "")
rubbish = ["", "not json", "[]", "null", "42", '{"content": 5}', '{"jobs": "x"}', '{"jobPostingInfo": []}', '{"jobAd": {"sections": []}}', '{"lists": [1, 2]}']
ok = True
for system in ("greenhouse", "lever", "ashby", "workday", "oracle", "smartrecruiters", "no-such-system"):
    for body in rubbish:
        try:
            if fj.read_feed(system, body, "k") != "":
                ok = False
        except Exception as e:                                # noqa
            ok = False
            print("     raised on", system, repr(body), repr(e))
check("read: an answer that is not what we expect gives '', for every system (70 cases)", ok)

# ------------------------------------------------------------------ describe(): the whole path for one link
GH_URL = "https://job-boards.greenhouse.io/tesselmedical/jobs/4530529009"
GH_FEED = "https://boards-api.greenhouse.io/v1/boards/tesselmedical/jobs/4530529009"
http = FakeHttp({GH_FEED: (200, GH)})
final, text, how = fj.describe(GH_URL, http)
check("describe: a Greenhouse link is answered by its feed alone", how == "greenhouse" and final == GH_URL and http.asked == [GH_FEED] and "- Experience with Python" in text)

ASH_URL = "https://jobs.ashbyhq.com/orbit-forge/f45f0297-e21f-4c74-bf22-d8c30e72db9e/application?embed=true"
ASH_FEED = "https://api.ashbyhq.com/posting-api/job-board/orbit-forge"
http, feeds = FakeHttp({ASH_FEED: (200, AS)}), {}
r1 = fj.describe(ASH_URL, http, feeds)
r2 = fj.describe("https://jobs.ashbyhq.com/orbit-forge/other-1", http, feeds)
check("describe: two jobs of one Ashby company cost one request", r1[2] == "ashby" and r2[2] == "ashby" and "Another job" in r2[1] and http.asked == [ASH_FEED], http.asked)

SHORT = "https://go.vansh.example/1T4?s=y"
http = FakeHttp({SHORT: (200, "<html>the ashby page</html>", ASH_URL + "&utm_source=vansh"), ASH_FEED: (200, AS)})
final, text, how = fj.describe(SHORT, http)
check("describe: a short link is followed, then the real site's feed is used", how == "ashby" and final == ASH_URL and "- Profile GPU kernels" in text and
      http.asked == [SHORT, ASH_FEED], (final, how, http.asked))

META = "https://go.vansh.example/meta"
http = FakeHttp({META: (200, '<html><head><meta http-equiv="refresh" content="0; url=%s"></head></html>' % GH_URL), GH_FEED: (200, GH)})
final, text, how = fj.describe(META, http)
check("describe: a redirect written in the page (meta refresh) is followed too", how == "greenhouse" and final == GH_URL, (final, how))

PAGE = "https://careers.fiverings.example/jobs/quant-intern"
ld = {"@context": "https://schema.org", "@graph": [{"@type": "Organization", "name": "x"}, {"@type": "JobPosting", "title": "Quant", "description": DESC_HTML}]}
http = FakeHttp({PAGE: (200, '<html><script type="application/ld+json">%s</script><body>menu menu</body></html>' % ld_json(ld))})
final, text, how = fj.describe(PAGE, http)
check("describe: an unknown site is read from its JobPosting data, with one request", how == "page" and "- Experience with Python" in text and http.asked == [PAGE], (how, http.asked))

http = FakeHttp({PAGE: (200, "<html><body>" + "Careers at our company. " * 60 + "</body></html>")})
check("describe: a page with no JobPosting data is not guessed at", fj.describe(PAGE, http)[1:] == ("", ""))
calls = []
def fake_browser(u):
    calls.append(u)
    return "Rendered by the browser. " + LONG
final, text, how = fj.describe(PAGE, http, browser=fake_browser)
check("describe: with --browser the headless browser is the last try", how == "browser" and text.startswith("Rendered by the browser.") and calls == [PAGE])
def broken_browser(u):
    raise RuntimeError("chromium crashed")
check("describe: a browser that crashes is a miss, not a crash", fj.describe(PAGE, http, browser=broken_browser)[1:] == ("", ""))

# What a browser brings back is only a description when it reads like the post that was asked for.
def says(t): return lambda u: t
check("describe: a bot check shown to the browser is not taken for a description",
      fj.describe(PAGE, http, browser=says("Verify you are human. " + LONG))[1:] == ("", ""))
check("describe: a post that is gone is not taken for a description",
      fj.describe(PAGE, http, browser=says("This job is no longer available. " + LONG))[1:] == ("", ""))
check("describe: a page about something else (none of the title's words) is not taken",
      fj.describe(PAGE, http, browser=says(LONG), title="Zeppelin Navigator Apprentice")[1:] == ("", ""))
check("looks_like_post: half of the title's longer words are enough, short words do not count",
      fj.looks_like_post("We need a quantitative researcher for the summer.", "Quantitative Trading Intern") is False and
      fj.looks_like_post("We need a quantitative trading person.", "Quantitative Trading Intern") is True and
      fj.looks_like_post("anything at all", "QA / ML") is True)

# The shared browser keeps to its time budget: once it is spent it is not asked again, and says so.
class Clock:
    def __init__(self): self.t = 0.0
    def __call__(self): return self.t
clock = Clock()
br = fj.Browser(budget=50, clock=clock)
opened = []
def fake_open():                                               # no real Chromium here: a stand-in with the same shape
    class Req:
        resource_type = "document"
    class Page:
        def route(self, pattern, fn): pass
        def goto(self, u, **kw): opened.append(u); clock.t += 30
        def wait_for_load_state(self, *a, **kw): pass
        def content(self): return "<html></html>"
        def query_selector(self, sel): return None
        def inner_text(self, sel): return "Rendered. " + LONG
    class Ctx:
        def new_page(self): return Page()
        def close(self): pass
    class B:
        def new_context(self, **kw): return Ctx()
        def close(self): pass
    br._b = B()
br._open = fake_open
r1 = fj.describe(PAGE, http, browser=br)
check("Browser: a page is opened and its text comes back", r1[2] == "browser" and opened == [PAGE] and br.calls == 1 and br.spent == 30 and br.active())
fj.describe(PAGE, http, browser=br)
check("Browser: time is added up, and with the budget spent it is no longer active", br.spent == 60 and not br.active())
r3 = fj.describe(PAGE, http, browser=br)
check("Browser: after that no more pages are opened", r3[1:] == ("", "") and len(opened) == 2 and br.calls == 2)
br.close()

http = FakeHttp({GH_FEED: (500, ""), GH_URL: (200, '<script type="application/ld+json">%s</script>' % ld_json({"@type": "JobPosting", "description": DESC_HTML}))})
final, text, how = fj.describe(GH_URL, http)
check("describe: when the feed is down, the posting's own page is tried", how == "page" and http.asked == [GH_FEED, GH_URL], (how, http.asked))
http = FakeHttp({GH_FEED: (200, json.dumps({"content": "&lt;p&gt;Too short.&lt;/p&gt;"}))})
check("describe: a stub of a description counts as none", fj.describe(GH_URL, http)[1:] == ("", ""))
http = FakeHttp({})
check("describe: every request failing gives ('', ''), no exception", fj.describe(GH_URL, http)[1:] == ("", "") and fj.describe(PAGE, http)[1:] == ("", "") and
      fj.describe(SHORT, http)[1:] == ("", ""))
http = FakeHttp({GH_FEED: (200, json.dumps({"content": "<p>" + "word " * 30000 + "</p>"}))})
check("describe: a huge description is cut to what the engine accepts", len(fj.describe(GH_URL, http)[1]) == fj.MAX_TEXT)
http = FakeHttp({PAGE: (200, '<script type="application/ld+json">{broken json</script><script type="application/ld+json">[1, "x", null]</script>')})
check("describe: broken JobPosting data is skipped", fj.describe(PAGE, http)[1:] == ("", ""))

# ------------------------------------------------------------------ the real Http class: retries and failures
class Resp:
    def __init__(self, status, body, url): self.status, self._b, self._u = status, body, url
    def read(self, n=-1): return self._b
    def geturl(self): return self._u
    def __enter__(self): return self
    def __exit__(self, *a): return False

import urllib.error
script, slept = [], []
def opener(req, timeout=0):
    step = script.pop(0)
    if isinstance(step, Exception): raise step
    return step
h = fj.Http(delay=0, tries=3, sleep=slept.append, opener=opener)
script[:] = [Resp(200, b"hello", "https://a.example/final")]
check("http: a good answer comes back with the address it ended at", h.get("https://a.example/x") == (200, "https://a.example/final", "hello"))
script[:] = [urllib.error.HTTPError("u", 503, "busy", {}, None), urllib.error.HTTPError("u", 429, "slow down", {}, None), Resp(200, b"ok", "u")]
slept.clear()
check("http: 503 and 429 are tried again, with a wait in between", h.get("https://a.example/x")[0] == 200 and len(slept) == 2 and slept[1] > slept[0], slept)
script[:] = [urllib.error.HTTPError("u", 404, "gone", {}, None)]
check("http: 404 is not tried again", h.get("https://a.example/x") == (404, "https://a.example/x", "") and script == [])
script[:] = [urllib.error.URLError("no route"), OSError("reset"), urllib.error.URLError("timeout")]
check("http: a dead site gives status 0 after three tries, no exception", h.get("https://a.example/x")[0] == 0 and script == [])
import http.client as _hc
class Broken(Resp):
    def read(self, n=-1): raise _hc.IncompleteRead(b"half an answer")
script[:] = [Broken(200, b"", "u"), Broken(200, b"", "u"), Resp(200, b"whole", "u")]
check("http: an answer that breaks off half way is tried again (found on the first real run)", h.get("https://a.example/x") == (200, "u", "whole"))
script[:] = [Broken(200, b"", "u"), _hc.RemoteDisconnected("hung up"), _hc.BadStatusLine("???")]
check("http: ...and three broken answers in a row give status 0, no exception", h.get("https://a.example/x")[0] == 0 and script == [])
script[:] = [Resp(200, b"caf\xc3\xa9 \xff\xfe", "u")]
check("http: bytes that are not UTF-8 do not raise", "café" in h.get("https://a.example/x")[2])
waits = []
h2 = fj.Http(delay=5, tries=1, sleep=waits.append, opener=lambda req, timeout=0: Resp(200, b"x", "u"))
h2.get("https://one.example/a"); h2.get("https://two.example/a"); h2.get("https://one.example/b")
check("http: the gap is per site: a second site does not wait, the same site does", len(waits) == 1 and 4 < waits[0] <= 5, waits)

# ------------------------------------------------------------------ the cache
# ---------------------------------------------------------------------------- job_facts: what a post says about who it is for
import job_facts as jf

def W(loc): return jf.where(loc)
check("where: a city with a state is in the United States", W("Austin, TX") == (["us"], False) and W("Washington, DC") == (["us"], False))
check("where: the lists' short names for US places are known", all(W(x) == (["us"], False) for x in ("NYC", "SF", "South SF", "LA", "United States", "California")))
check("where: Canada by province or by name", W("Toronto, ON, Canada") == (["canada"], False) and W("Mississauga, Canada") == (["canada"], False) and W("Canada") == (["canada"], False))
check("where: anywhere else is 'other'", W("London, UK; Singapore") == (["other"], False) and W("Paris, France") == (["other"], False))
check("where: a job with several places is in each region", W("NYC; Toronto, ON, Canada; Remote in USA") == (["us", "canada"], True))
check("where: 'Remote in Canada' is remote and in Canada", W("Remote in Canada") == (["canada"], True) and W("Remote in UK") == (["other"], True))
check("where: plain 'Remote' is remote with no region; no text is nothing", W("Remote") == ([], True) and W("") == ([], False) and W(None) == ([], False))
check("where: one place being remote does not make the others remote regions", W("SF; Remote") == (["us"], True))

def Y(t): return jf.class_years(t)
check("class years: a plain list", Y("Open to: Sophomores, Juniors, Seniors, Graduates, Grad Students") == ["sophomore", "junior", "senior", "grad"])
check("class years: 'junior or senior' with a class word after it", Y("Junior or Senior classification preferred") == ["junior", "senior"] and
      Y("Undergraduate Junior or Senior enrolled full time") == ["junior", "senior"])
check("class years: 'rising' means the year below, for the whole list", Y("a rising Sophomore, Junior, or Senior") == ["freshman", "sophomore", "junior"] and
      Y("Rising juniors and seniors are preferred.") == ["sophomore", "junior"] and Y("We welcome rising seniors graduating in Spring 2028") == ["junior"])
check("class years: 'entering their senior year' is a junior now", Y("students who will be entering their senior year") == ["junior"])
check("class years: 'or higher' adds the years above", Y("a standing of a sophomore or higher") == ["sophomore", "junior", "senior"])
check("class years: standing, year and level make junior/senior a class year", Y("Junior-level standing preferred.") == ["junior"] and
      Y("Senior standing, preferred") == ["senior"] and Y("completed at least one semester of Sophomore year") == ["sophomore"])
check("class years: senior and junior as job ranks are not class years", Y("mentored by senior engineers and present to senior executives") == [] and
      Y("The Junior Software Engineer Intern will be mentored by Senior staff") == [] and Y("Junior Data Science Consultant starting salary") == [])
check("class years: the paired form carries 'rising' over", Y("A rising junior (graduating 2029) or senior (graduating 2028) in a U.S. college") == ["sophomore", "junior"])
check("class years: penultimate or final year", Y("penultimate or final year ideal, though all years are welcome") == ["junior", "senior"])
check("class years: only a PhD or master's named leaves grad students", Y("Currently pursuing a Ph.D. in Machine Learning") == ["grad"] and
      Y("Currently enrolled in a Master's Degree program") == ["grad"])
check("class years: a bachelor's and a master's named is no limit", Y("Pursuing a Bachelor's or Master's degree in Computer Science") == [])
check("class years: only a bachelor's named is every undergraduate year", Y("Enrolled in a bachelor's degree program") == ["freshman", "sophomore", "junior", "senior"])
check("class years: a grad student named next to class years is added", Y("rising junior, senior, or graduate student pursuing a degree") == ["sophomore", "junior", "grad"])
check("class years: a post that says nothing gives nothing", Y("Python and SQL. Strong communication.") == [] and Y("") == [] and Y(None) == [])

def TY(t): return jf.title_years(t)
check("title: a degree level in the title is read", TY("MLOps Software Engineering Intern (MS/PhD)") == ["grad"] and TY("PhD Intern, AI") == ["grad"] and
      TY("MBA Marketing Intern") == ["grad"] and TY("Master's Intern") == ["grad"] and TY("Graduate Student Intern - Logistics") == ["grad"])
check("title: 'Research Scientist Intern' is a doctoral role", TY("Research Scientist Intern - LLM Memory and Skills") == ["grad"])
check("title: 'Undergraduate' in the title is the four undergraduate years", TY("Undergraduate Software Engineer Intern") == ["freshman", "sophomore", "junior", "senior"])
check("title: BS/MS, or undergraduate and graduate together, is everyone", TY("BS/MS Hardware Intern") == list(jf.LEVELS) and
      TY("Undergraduate / Graduate Research Assistant Intern") == list(jf.LEVELS))
check("title: words that only look like one are left alone", TY("Master Data Intern") == [] and TY("Systems Intern") == [] and TY("Research Intern") == [] and
      TY("Software Engineer Intern") == [] and TY("") == [] and TY(None) == [])
f = jf.facts({"title": "Research Scientist Intern - Robotics", "company": "Acme", "url": "", "location": "NYC", "source": "SimplifyJobs",
              "text": "We are seeking candidates. Open to sophomores and juniors."})
check("facts: the title's degree level wins over the text", f["levels"] == "grad", f)
f = jf.facts({"title": "MLOps Software Engineer Intern", "company": "Acme", "location": "NYC", "source": "SimplifyJobs", "text": "Python.",
              "url": "https://acme.wd1.myworkdayjobs.com/careers/job/San-Jose/MLOps-Software-Engineering-Intern--MS-PhD-_JR-25612"})
check("facts: a degree level that is only in the link is read from there", f["levels"] == "grad", f)
f = jf.facts({"title": "PhD Research Intern", "company": "Acme", "url": "", "location": "", "title_only": True, "text": "PhD Research Intern."})
check("facts: a title-only job still gets its title's degree level", f["levels"] == "grad", f)

def GW(t): return jf.grad_window(t)
check("graduation: between two months", GW("Current student graduating between December 2027 to May 2028") == (202712, 202805) and
      GW("Graduating December 2027 – August 2028.") == (202712, 202808))
check("graduation: seasons are read as their usual months", GW("Must be graduating between spring 2027 and summer 2028") == (202705, 202808) and
      GW("Graduating in Fall/Winter 2027 or Spring/Summer 2028.") == (202712, 202805))
check("graduation: two dates in either order are one window", GW("Graduation date of Spring 2028 or Fall 2027") == (202712, 202805))
check("graduation: 'or later' and 'after' leave the end open", GW("expected graduation date of December 2027 or later.") == (202712, 0) and
      GW("expected graduation date after August 2027.") == (202708, 0))
check("graduation: 'by', 'or earlier' and 'no later than' leave the start open", GW("graduating and obtaining their degree by June of 2028.") == (0, 202806) and
      GW("graduation date of Spring 2028 or earlier") == (0, 202805) and GW("graduating no later than June 2028") == (0, 202806))
check("graduation: a bare year is the whole year", GW("Must be planning on graduating in 2028. This should be your final internship") == (202801, 202812) and
      GW("You have a graduation year date of 2027 or 2028") == (202701, 202812) and GW("Class of 2029 preferred") == (202901, 202912))
check("graduation: one month is that month", GW("You must be a student graduating in May of 2028.") == (202805, 202805))
check("graduation: several statements are joined", GW("A rising junior (graduating 2029) or senior (graduating 2028)") == (202801, 202912) and
      GW("graduating in 2028. Recent graduates (December 2026 or May 2027) are also eligible.") == (202612, 202812))
check("graduation: the internship's own dates and 'graduate program' are not graduation dates",
      GW("Available May - August 2027. Enrolled in a graduate degree program.") == (0, 0) and GW("our 2028 Graduate Programme") == (0, 0) and GW("") == (0, 0))
check("graduation: a date in the next sentence is not picked up", GW("Graduation is not required. The internship runs June 2027 to August 2027.") == (0, 0))

def S(company, url="", text=""): return jf.company_size(company, url, text)
check("size: a well-known large employer is big whatever the link", S("NVIDIA", "https://jobs.lever.co/x/1") == "big" and S("Amazon") == "big" and
      S("Keysight Technologies", "") == "big" and S("Garmin International") == "big")
check("size: a stated headcount decides", S("Acme", "", "We are 12,000 employees strong.") == "big" and S("Acme", "", "Our 800 employees ship daily.") == "mid" and
      S("Acme", "", "more than 45k team members") == "big")
check("size: Fortune 500 or a stock ticker is big", S("Acme", "", "A Fortune 500 company.") == "big" and S("Acme", "", "Acme (NYSE: ACM) builds things.") == "big")
check("size: funding words mean a startup", S("Acme", "", "We just raised our Series B.") == "startup" and S("Acme", "", "We are a venture-backed company.") == "startup" and
      S("Acme", "", "We're an early-stage startup.") == "startup")
check("size: 'the pace of a start-up' said by anyone is not enough", S("Acme", "https://acme.wd1.myworkdayjobs.com/x", "the entrepreneurial mindset of a start-up") == "big")
check("size: with nothing said, the hiring system is the hint", S("Acme", "https://jobs.ashbyhq.com/acme/1") == "startup" and S("Acme", "https://jobs.lever.co/acme/1") == "startup" and
      S("Acme", "https://job-boards.greenhouse.io/acme/jobs/1") == "mid" and S("Acme", "https://acme.wd5.myworkdayjobs.com/x/job/1") == "big" and
      S("Acme", "https://careers.acme.com/jobs/1") == "big")
check("size: a short link or no link says nothing", S("Acme", "https://go.vansh.nyc/abc") == "" and S("Acme", "") == "" and S("", "") == "")

f = jf.facts({"title": "SWE Intern", "company": "Acme", "url": "https://jobs.ashbyhq.com/acme/1", "location": "Austin, TX; Remote in USA", "source": "SimplifyJobs",
              "text": "Requirements\n- Rising juniors graduating between December 2027 and May 2028\n- Python"})
check("facts: everything in one go, with the version", f == {"regions": "us", "remote": True, "levels": "sophomore", "grad_from": 202712, "grad_to": 202805,
                                                             "size": "startup", "facts": jf.FACTS}, f)
f = jf.facts({"title": "Junior Analyst Intern", "company": "Acme", "url": "", "location": "", "title_only": True, "text": "Junior Analyst Intern. Seniors graduating 2028."})
check("facts: a title-only job says nothing about students", f["levels"] == "" and f["grad_from"] == 0 and f["grad_to"] == 0 and f["regions"] == "" and f["size"] == "", f)
old = [{"title": "A", "text": "x", "source": "SimplifyJobs", "location": "NYC"}, {"title": "B", "text": "x", "source": "SimplifyJobs", "location": "NYC", "facts": jf.FACTS, "regions": "kept"},
       {"title": "Mine", "text": "x"}]
n = jf.add_facts(old)
check("add_facts: fills in the listed jobs that have none, leaves the rest", n == 1 and old[0]["regions"] == "us" and old[1]["regions"] == "kept" and "facts" not in old[2], old)

work = tempfile.mkdtemp(prefix="fetch_jobs_")
try:
    c = fj.Cache(os.path.join(work, "cache"))
    check("cache: nothing stored is a miss", c.get(GH_URL, NOW) is None)
    c.put(GH_URL, GH_URL, "a description", "greenhouse", NOW)
    check("cache: what was stored comes back", c.get(GH_URL, NOW + 99 * D)["text"] == "a description")
    check("cache: the same posting under its other host name is the same entry", c.get(GH_URL.replace("job-boards.", "boards.") + "?utm_source=x", NOW) is not None)
    c.put(PAGE, PAGE, "", "", NOW)
    check("cache: a failure is remembered for a while, then tried again", c.get(PAGE, NOW + D) is not None and c.get(PAGE, NOW + 4 * D) is None)
    check("cache: a failure from a run without a browser is tried again by a run that has one", c.get(PAGE, NOW + D, True) is None)
    c.put(PAGE, PAGE, "", "", NOW, True)
    check("cache: ...but not when the browser already failed on it", c.get(PAGE, NOW + D, True) is not None)
    check("cache: a description that was found is never fetched again because a browser is there", c.get(GH_URL, NOW, True) is not None)
    for name in os.listdir(c.folder):
        with open(os.path.join(c.folder, name), "w") as f: f.write("{half a file")
    check("cache: a damaged file is a miss, not a crash", c.get(GH_URL, NOW) is None)
    check("cache: '' as the folder turns it off", fj.Cache("").get(GH_URL, NOW) is None and fj.Cache("").put(GH_URL, GH_URL, "x", "y", NOW) is None)

    # -------------------------------------------------------------- build(): from records to jobs
    LEVER1 = "https://api.lever.co/v0/postings/reyesbev/15798f86-55b1-4d45-b543-0aab77950756"
    LEVER2 = "https://api.lever.co/v0/postings/reyesbev/25798f86-55b1-4d45-b543-0aab77950757"
    WD_FEED = "https://granite.wd5.myworkdayjobs.com/wday/cxs/granite/External/job/Windsor-Mill-MD/Security-Technical-Intern_R106486-2"
    SR_FEED = "https://api.smartrecruiters.com/v1/companies/LumenCircuits/postings/744000012345678"
    table = {ASH_FEED: (200, AS), GH_FEED: (200, GH), LEVER1: (200, LV), LEVER2: (200, LV), WD_FEED: (200, WD), SR_FEED: (200, SR),
             "https://careers.fiverings.example/jobs/quant-intern": (200, '<script type="application/ld+json">%s</script>' % ld_json({"@type": "JobPosting", "description": DESC_HTML})),
             "https://go.vansh.example/1Tc?s=y": (200, "<html>plain page</html>", "https://sevenresearch.example/careers/ml-intern"),
             "https://go.vansh.example/1SK?s=y": (200, "x", "https://job-boards.greenhouse.io/tesselmedical/jobs/4530529010"),
             "https://boards-api.greenhouse.io/v1/boards/tesselmedical/jobs/4530529010": (200, GH.replace("About the team", "About the firmware team"))}
    http = FakeHttp(table)
    cache = fj.Cache(os.path.join(work, "cache2"))
    log = []
    jobs, st = fj.build(merged, http, cache, NOW, days=30, log=log.append)
    J = {(j["company"], j["title"]): j for j in jobs}
    check("build: the 45-day-old role is left out by --days 30", ("Oldpost Systems", "Backend Intern") not in J and st["too_old"] == 1, st)
    check("build: every job carries its facts", all(j.get("facts") == jf.FACTS and "regions" in j and "size" in j and "levels" in j for j in jobs))
    check("build: jobs come newest first", [j.get("posted", 0) for j in jobs] == sorted((j.get("posted", 0) for j in jobs), reverse=True))
    o = J[("Orbit Forge", "Software Engineer Intern")]
    check("build: a job has everything the engine takes", o["url"] == ASH_URL and "- Profile GPU kernels" in o["text"] and o["location"] == "Tukwila, WA" and
          o["source"] == "SimplifyJobs, vanshb03" and o["category"] == "software" and o["posted"] == NOW - 20 * H and o["fetched"] == NOW and
          o["title_only"] is False and o["no_sponsorship"] is False and o["citizen_only"] is False, o)
    check("build: no helper field is left on a job", all(not k.startswith("_") for j in jobs for k in j))
    d = J[("Reyes Beverage", "Data Science Intern")]
    check("build: the same post in two cities becomes one job that lists both", sum(1 for j in jobs if j["title"] == "Data Science Intern") == 1 and
          d["location"] == "Niles, IL; Irvine, CA" and d["no_sponsorship"] and st["same_post"] == 1, d["location"])
    f = J[("Tessel Medical", "Digital Firmware Engineer Intern")]
    check("build: a short link is replaced by the real apply link", f["url"] == "https://job-boards.greenhouse.io/tesselmedical/jobs/4530529010" and "firmware team" in f["text"], f["url"])
    s = J[("Seven Research", "Machine Learning Engineer Intern")]
    check("build: no description found: kept, marked title-only, with a line made from the list's facts", s["title_only"] is True and
          s["text"] == "Machine Learning Engineer Intern\n\nRequirements\n- Machine Learning Engineer Intern\n- Data science, AI and machine learning internship", s["text"])
    check("build: ...and its link is where the short link led", s["url"] == "https://sevenresearch.example/careers/ml-intern", s["url"])
    w = J[("Weird Date Co", "Platform Intern")]
    check("build: a role with no known date is kept and carries no 'posted'", "posted" not in w and w["title_only"] is True)
    check("build: the counts add up", st["jobs"] == len(jobs) and st["fetched"] + st["from_cache"] == st["jobs"] + st["same_post"] and
          sum(st["how"].values()) + st["title_only"] == st["jobs"] + st["same_post"], st)
    check("build: jobs_title_only counts jobs, not records", st["jobs_title_only"] == sum(1 for j in jobs if j["title_only"]) and st["jobs_title_only"] <= st["title_only"])
    check("build: every text is one the engine will accept", all(0 < len(j["text"]) <= 60000 and len(j["title"]) <= 300 and len(j["location"]) <= 300 and
                                                               len(j["source"]) <= 100 and j["url"].startswith("http") for j in jobs))

    two = [dict(a[0], company="Seven Research", title="ML Engineer Intern", locations=["NYC"], sources=["SimplifyJobs"], posted=NOW - 5 * H,
                url="https://job-boards.greenhouse.io/tesselmedical/jobs/4530529009"),
           dict(a[0], company="Seven Research", title="Machine Learning Engineer Intern (Summer)", locations=["Boston, MA"], sources=["vanshb03"], posted=NOW - 9 * H,
                citizen_only=True, url="https://go.vansh.example/dup")]
    hd = FakeHttp({GH_FEED: (200, GH), "https://go.vansh.example/dup": (200, "x", "https://boards.greenhouse.io/tesselmedical/jobs/4530529009?gh_src=abc")})
    jd, sd = fj.build(two, hd, fj.Cache(""), NOW, log=log.append)
    check("build: a short link that leads to a posting we already have is the same job, whatever the list called it", len(jd) == 1 and
          jd[0]["source"] == "SimplifyJobs, vanshb03" and jd[0]["location"] == "NYC; Boston, MA" and jd[0]["posted"] == NOW - 9 * H and
          jd[0]["citizen_only"] is True and jd[0]["title"] == "ML Engineer Intern" and sd["same_post"] == 1, jd)

    jr, _ = fj.build(list(reversed(two)), FakeHttp(hd.table), fj.Cache(""), NOW, log=log.append)
    check("build: the lists are always credited in the same order, whichever record came first", jr[0]["source"] == "SimplifyJobs, vanshb03", jr[0]["source"])
    check("credit: order and repeats", fj._credit(["vanshb03", "SimplifyJobs", "vanshb03"]) == "SimplifyJobs, vanshb03" and fj._credit(["Other", "vanshb03"]) == "vanshb03, Other")

    class Exploding:
        def get(self, url, accept="*/*"): raise RuntimeError("something nobody planned for")
    je, se = fj.build(two, Exploding(), fj.Cache(""), NOW, log=log.append)
    check("build: a fetch that raises something unexpected costs that role its description, not the run", len(je) == 2 and all(j["title_only"] for j in je) and
          se["errors"] == 2, se)

    big = FakeHttp({GH_FEED: (200, json.dumps({"content": "<p>" + "caf\u00e9 \u2022 r\u00e9sum\u00e9 " * 6000 + "</p>"}))})
    jb, _ = fj.build([two[0]], big, fj.Cache(""), NOW, log=log.append)
    check("build: a long text with accents is cut by bytes, the way the engine counts", len(jb[0]["text"].encode("utf-8")) <= fj.MAX_TEXT and
          len(jb[0]["text"]) > 30000 and jb[0]["title_only"] is False, len(jb[0]["text"].encode("utf-8")))

    asked_first = len(http.asked)
    http.asked.clear()
    jobs2, st2 = fj.build(merged, http, cache, NOW + H, days=30, log=log.append)
    check("build: a second run asks the network for nothing", http.asked == [] and st2["fetched"] == 0 and st2["from_cache"] == st["fetched"] and asked_first > 0, http.asked)
    same = [(j["title"], j["company"], j["text"], j["url"]) for j in jobs] == [(j["title"], j["company"], j["text"], j["url"]) for j in jobs2]
    check("build: ...and gives the same jobs, stamped with the new run's time", same and all(j["fetched"] == NOW + H for j in jobs2))
    http.asked.clear()
    fj.build(merged, http, cache, NOW + 4 * D, days=30, log=log.append)
    check("build: after three days only the roles that had no description are asked for again", 0 < len(http.asked) <= 2 * st["title_only"], http.asked)

    jobs3, st3 = fj.build(merged, FakeHttp(table), fj.Cache(""), NOW, days=30, categories={"software"}, log=log.append)
    check("build: --category keeps only that kind", jobs3 and all(j["category"] == "software" for j in jobs3) and st3["other_kind"] > 0)
    jobs4, _ = fj.build(merged, FakeHttp(table), fj.Cache(""), NOW, days=30, limit=3, log=log.append)
    check("build: --limit keeps the newest", len(jobs4) <= 3 and jobs4[0]["company"] == "Seven Research", [j["company"] for j in jobs4])
    jobs5, st5 = fj.build(merged, FakeHttp(table), fj.Cache(""), NOW, days=0, log=log.append)
    check("build: --days 0 keeps old roles too", any(j["company"] == "Oldpost Systems" for j in jobs5) and st5["too_old"] == 0)
    h6 = FakeHttp(table)
    jobs6, st6 = fj.build(merged, h6, fj.Cache(""), NOW, days=30, descriptions=False, log=log.append)
    check("build: --no-descriptions asks for nothing and marks every job title-only", h6.asked == [] and jobs6 and all(j["title_only"] for j in jobs6))
    jobs7, st7 = fj.build(merged, FakeHttp({}), fj.Cache(""), NOW, days=30, log=log.append)
    check("build: with every site down, every role is still there, title-only", st7["title_only"] == st7["jobs"] + st7["same_post"] and st7["jobs"] >= 9 and st7["how"] == {}, st7)
    check("build: no records, no jobs", fj.build([], FakeHttp({}), fj.Cache(""), NOW)[0] == [])

    # -------------------------------------------------------------- run(): reading the lists, with fallbacks
    def args(**kw):
        d = dict(delay=0, source_file=[], only=None, season="Summer 2027", cache=os.path.join(work, "cache3"), days=30, category=None, limit=0,
                 no_descriptions=True, browser=False)
        d.update(kw)
        return argparse.Namespace(**d)

    S, V = fj.SOURCES["SimplifyJobs"], fj.SOURCES["vanshb03"]
    net = FakeHttp({S["listings"]: (200, read("simplify_listings.json")), V["listings"]: (200, read("vansh_listings.json"))})
    jobs, st = fj.run(args(), http=net, log=log.append, now=NOW)
    check("run: both lists are read from their listings.json", st["sources"]["SimplifyJobs"]["read_from"] == "listings.json" and
          st["sources"]["vanshb03"]["roles"] == 5 and st["shared_by_both"] == 3 and len(jobs) == st["jobs"] > 0, st["sources"])
    net = FakeHttp({S["listings"]: (404, ""), S["readme"]: (200, read("simplify_readme.md")), V["listings"]: (200, "<html>rate limited</html>"),
                    V["readme"]: (200, read("vansh_readme.md"))})
    jobs, st = fj.run(args(days=0), http=net, log=log.append, now=NOW)
    check("run: a missing or unreadable listings.json falls back to the README table", st["sources"]["SimplifyJobs"]["read_from"] == "README" and
          st["sources"]["vanshb03"]["read_from"] == "README" and st["sources"]["SimplifyJobs"]["roles"] == 5 and st["sources"]["vanshb03"]["roles"] == 7, st["sources"])
    net = FakeHttp({V["listings"]: (200, read("vansh_listings.json"))})
    jobs, st = fj.run(args(), http=net, log=log.append, now=NOW)
    check("run: one list down: the other is still used, and the report says which failed", "error" in st["sources"]["SimplifyJobs"] and
          st["sources"]["vanshb03"]["roles"] == 5 and len(jobs) == 5, st["sources"])
    try:
        fj.run(args(), http=FakeHttp({}), log=log.append, now=NOW)
        ok = False
    except RuntimeError as e:
        ok = "nothing was changed" in str(e)
    check("run: both lists down raises, so the old job list is left alone", ok)
    net = FakeHttp({S["listings"]: (200, "[]"), V["listings"]: (200, "[]")})
    try:
        fj.run(args(), http=net, log=log.append, now=NOW)
        ok = False
    except RuntimeError:
        ok = True
    check("run: two empty lists are treated as a failure, not as 'every role closed'", ok)
    jobs, st = fj.run(args(only=["vanshb03"]), http=FakeHttp({V["listings"]: (200, read("vansh_listings.json"))}), log=log.append, now=NOW)
    check("run: --only reads one list", list(st["sources"]) == ["vanshb03"])
    jobs, st = fj.run(args(source_file=["SimplifyJobs=" + os.path.join(FIX, "simplify_listings.json"), "vanshb03=" + os.path.join(FIX, "vansh_readme.md")], days=0),
                      http=FakeHttp({}), log=log.append, now=NOW)
    check("run: --source-file reads saved copies, a listings file or a README", st["sources"]["SimplifyJobs"]["read_from"] == "file" and
          st["sources"]["vanshb03"]["read_from"] == "file (README)" and st["sources"]["vanshb03"]["roles"] == 7, st["sources"])

    # -------------------------------------------------------------- the file that is written
    out = os.path.join(work, "sub", "live_jobs.json")
    fj.write_file(out, jobs, st, NOW)
    with open(out, encoding="utf-8") as f:
        d = json.load(f)
    check("file: holds the jobs, the time, the counts and the credit to both lists", d["updated"] == NOW and d["jobs"] == jobs and
          d["powered_by"] == {"SimplifyJobs": S["page"], "vanshb03": V["page"]} and d["stats"]["jobs"] == len(jobs) and not os.path.exists(out + ".tmp"))

    back, at = fj.load_file(out)
    check("file: --load reads it back, jobs and time", back == jobs and at == NOW)
    for name, content in (("a.json", "[]"), ("b.json", '{"jobs": "x", "updated": 1}'), ("c.json", '{"jobs": [{"title": "t"}], "updated": 1}'),
                          ("d.json", "not json"), ("e.json", '{"jobs": [], "updated": "today"}')):
        pth = os.path.join(work, name)
        with open(pth, "w") as f: f.write(content)
        try:
            fj.load_file(pth)
            ok = False
        except ValueError:
            ok = True
        check("file: --load refuses %s" % content[:34], ok)

    # -------------------------------------------------------------- the ready-made list (--ready, what --live uses)
    RURL = "https://ready.example/live_jobs.json"
    good = open(out, encoding="utf-8").read()
    got, at, why = fj.ready_list(FakeHttp({RURL: (200, good)}), RURL, NOW + 3600)
    check("ready: a fresh ready-made list is taken as it is, with its time", got == jobs and at == NOW and why == "")
    got, at, why = fj.ready_list(FakeHttp({RURL: (200, good)}), RURL, NOW + 30 * 3600)
    check("ready: a list over a day old is turned down, and says how old", got is None and "30 hours old" in why, why)
    check("ready: the age limit can be set", fj.ready_list(FakeHttp({RURL: (200, good)}), RURL, NOW + 30 * 3600, max_age=48 * 3600)[0] == jobs)
    got, at, why = fj.ready_list(FakeHttp({}), RURL, NOW)
    check("ready: a list that cannot be had is turned down (the branch may not exist yet)", got is None and "404" in why, why)
    got, at, why = fj.ready_list(FakeHttp({RURL: (0, "")}), RURL, NOW)
    check("ready: no answer at all is turned down", got is None and "nothing" in why, why)
    for what, body in (("a web page", "<html>rate limited</html>"), ("another JSON", '{"hello": 1}'), ("a list with a job that has no text", '{"jobs": [{"title": "t"}], "updated": %d}' % NOW)):
        got, at, why = fj.ready_list(FakeHttp({RURL: (200, body)}), RURL, NOW)
        check("ready: %s is turned down, no exception" % what, got is None and "cannot be read" in why, why)
    got, at, why = fj.ready_list(FakeHttp({RURL: (200, '{"jobs": [], "updated": %d}' % NOW)}), RURL, NOW)
    check("ready: an empty list is turned down (it must never empty the engine)", got is None and "empty" in why, why)
    got, at, why = fj.ready_list(FakeHttp({RURL: (200, good)}), RURL, NOW - 5 * 3600)
    check("ready: a list dated in the future is turned down", got is None and "future" in why, why)

    # -------------------------------------------------------------- stopping with the engine (--while-pid)
    import subprocess as _sp
    child = _sp.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    check("pid: a running process is alive", fj.pid_alive(child.pid) and fj.pid_alive(os.getpid()))
    naps = []
    check("sleep: with a live process the whole wait is slept, in short steps", fj._sleep(6, child.pid, step=2, sleep=naps.append) is True and naps == [2, 2, 2], naps)
    child.kill(); child.wait()
    check("pid: a process that ended is not alive", not fj.pid_alive(child.pid))
    naps = []
    check("sleep: with the process gone it returns at once and says so", fj._sleep(3600, child.pid, sleep=naps.append) is False and naps == [], naps)
    naps = []
    check("sleep: with no process to watch it just sleeps", fj._sleep(7, None, sleep=naps.append) is True and naps == [7], naps)
    def dies_after_two(n):
        naps.append(n)
        if len(naps) == 2: gone["pid"] = child.pid
    gone = {"pid": os.getpid()}                               # a pid that "dies" during the wait
    real = fj.pid_alive
    fj.pid_alive = lambda pid: gone["pid"] == os.getpid()
    naps = []
    r_sleep = fj._sleep(100, 1, step=2, sleep=dies_after_two)
    fj.pid_alive = real
    check("sleep: a process that goes away during the wait ends the wait early", r_sleep is False and naps == [2, 2], naps)

    # -------------------------------------------------------------- command line
    check("--every: 6h, 30m and 1d are read", fj.parse_every("6h") == 21600 and fj.parse_every("30m") == 1800 and fj.parse_every(" 1D ") == 86400)
    bad = 0
    for s in ("6", "h", "0h", "-2h", "six hours", ""):
        try:
            fj.parse_every(s)
        except argparse.ArgumentTypeError:
            bad += 1
    check("--every: anything else is refused", bad == 6, bad)
finally:
    shutil.rmtree(work, ignore_errors=True)

print("\n%s" % ("all passed" if not failed else "%d FAILED" % failed))
sys.exit(1 if failed else 0)
