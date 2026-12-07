#!/usr/bin/env python3
"""job_facts.py - what a job post says about who it is for, read from its own words.

fetch_jobs.py calls facts(job) for every listed job and sends the result to the engine, which
filters on it:

  regions, remote   where the job is: "us", "canada", "other" (several when it has several places)
  levels            which students it is open to: freshman, sophomore, junior, senior, grad
  grad_from/_to     the graduation dates it accepts, as YYYYMM (0 = no limit on that side)
  size              the company's size: "startup", "mid" or "big". This one is an estimate.

Everything is read from the post: nothing is looked up. A post that says nothing about class
year or graduation gets no levels and no dates, and the engine then lets every student see it.
Only Python's standard library is needed.
"""

import re
from urllib.parse import urlparse

FACTS = 2                                    # raise when the rules change, so engines load the list again

# ---------------------------------------------------------------------------- where the job is

US_STATES = {"AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA",
             "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN",
             "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY", "DC", "PR"}
US_STATE_NAMES = {"alabama", "alaska", "arizona", "arkansas", "california", "colorado", "connecticut", "delaware", "florida", "georgia",
                  "hawaii", "idaho", "illinois", "indiana", "iowa", "kansas", "kentucky", "louisiana", "maine", "maryland", "massachusetts",
                  "michigan", "minnesota", "mississippi", "missouri", "montana", "nebraska", "nevada", "new hampshire", "new jersey",
                  "new mexico", "new york", "north carolina", "north dakota", "ohio", "oklahoma", "oregon", "pennsylvania",
                  "rhode island", "south carolina", "south dakota", "tennessee", "texas", "utah", "vermont", "virginia", "washington",
                  "west virginia", "wisconsin", "wyoming", "district of columbia"}
US_SHORT = {"nyc", "sf", "south sf", "la", "bay area", "silicon valley", "usa", "us", "u.s.", "u.s.a.", "united states", "united states of america"}
CA_PROVINCES = {"ON", "QC", "BC", "AB", "MB", "SK", "NS", "NB", "NL", "PE", "YT", "NT", "NU"}


def _one_place(place):
    """One place of a job ("Austin, TX", "Remote in Canada", "Toronto, Canada") -> (region or "", remote)."""
    p = " ".join(place.split()).strip(" .")
    low = p.lower()
    remote = low.startswith("remote")
    if remote:
        low = re.sub(r"^remote\s*(in|-|,)?\s*", "", low)
        p = p[len(p) - len(low):] if low else ""
        if not low:
            return "", True                                   # just "Remote": the lists do not say where from
    if low in US_SHORT or low in US_STATE_NAMES:
        return "us", remote
    if low == "canada" or low.endswith(", canada") or low.endswith(" canada"):
        return "canada", remote
    last = p.rsplit(",", 1)[-1].strip()
    if last.upper() in US_STATES and last == last.upper():
        return "us", remote
    if last.upper() in CA_PROVINCES and last == last.upper():
        return "canada", remote
    if last.lower() in US_SHORT or last.lower() in US_STATE_NAMES:
        return "us", remote
    return "other", remote


def where(location):
    """The list's location text ("NYC; Toronto, ON, Canada; Remote in USA") -> (["us", "canada"], remote).
    A job with several places is in each of their regions. "" -> ([], False): not known."""
    regions, remote = [], False
    for place in (location or "").split(";"):
        if not place.strip():
            continue
        region, rem = _one_place(place)
        remote = remote or rem
        if region and region not in regions:
            regions.append(region)
    return [r for r in ("us", "canada", "other") if r in regions], remote


# ---------------------------------------------------------------------------- which students it is for

LEVELS = ("freshman", "sophomore", "junior", "senior", "grad")
_UNDERGRAD = LEVELS[:4]

# A class word. "junior" and "senior" are also job ranks ("senior engineers", "Junior Developer"), so those two
# only count where the words around them make them a class year (see _class_words).
_WORD = r"(freshm[ae]n|first[- ]years?|sophomores?|juniors?|seniors?)"
_NAME = {"fres": "freshman", "firs": "freshman", "soph": "sophomore", "juni": "junior", "seni": "senior"}
_JOIN = r"(?:\s*(?:,|/|&|or|and|,\s*or|,\s*and|to|through|-|–)\s*)"                  # what stands between two class words in a list
_GRAD = r"(?:graduate|grad|master'?s|master’s|masters|mba|ph\.?d\.?|doctoral)(?:[- ]level)?\s+(?:students?|candidates?|degree|program|studies)"
_GRAD2 = r"pursuing\s+(?:an?\s+|your\s+|their\s+)?(?:bs/ms|m\.?s\.?|ph\.?d\.?|master'?s|master’s|masters|graduate|doctoral|advanced)\b"
_UG = r"bachelor'?s?|bachelor’s|undergraduate|undergrad\b|\bb\.?s\.?/b\.?a\.?|\bba/bs\b|\bbs/ba\b"
_AFTER = r"\s*(?:-|\s)?(?:level\s+)?(?:year|standing|status|classification|class\b|undergraduate|student)"   # "junior standing", "senior year"
_BEFORE = r"(?:rising|entering|incoming|college|undergraduate|university|current|upcoming|a|an|their|your)\s+(?:\w+\s+)?$"
_RISING = r"(?:rising|entering|incoming|upcoming|going\s+into|entering\s+(?:their|your))\s+(?:\w+\s+){0,2}$"
_UP = r"\s*(?:,\s*)?(?:standing\s+)?(?:or|and)\s+(?:higher|above|beyond|later|up|more\s+senior)"


def _class_words(text):
    """Every run of class words in the text -> [(start, end, [level names])], dropping "junior"/"senior" as job ranks."""
    runs = []
    for m in re.finditer(_WORD + r"(?:" + _JOIN + _WORD + r")*", text, flags=re.I):
        words = re.findall(_WORD, m.group(0), flags=re.I)
        names = []
        for w in words:
            n = _NAME[w[:4].lower()]
            if n not in names: names.append(n)
        sure = any(n in ("freshman", "sophomore") for n in names) or len(names) > 1        # a list of class years, or a word that is only that
        if not sure:
            before, after, word = text[max(0, m.start() - 40):m.start()], text[m.end():m.end() + 40], m.group(0)
            if names == ["junior"] and word.lower() == "juniors": sure = True               # the plural is the class year
            elif re.match(_AFTER, after, flags=re.I): sure = True
            elif re.search(_RISING, before, flags=re.I): sure = True
            elif re.search(r"(?:college|undergraduate|university)\s+$", before, flags=re.I): sure = True
            elif re.match(r"\s*\(\s*graduat", after, flags=re.I): sure = True                # "senior (graduating 2028)"
            elif re.search(r"(?:graduat\w+)", after[:30], flags=re.I) and re.search(_BEFORE, before, flags=re.I): sure = True
        if sure:
            runs.append((m.start(), m.end(), names))
    return runs


# A title that names the degree level: "Software Engineer Intern (MS/PhD)", "PhD Research Intern", "MBA Intern".
# "Research Scientist Intern" is a doctoral role wherever it appeared on the lists.
_TITLE_GRAD = (r"\bph\.?\s?d\b|\bdoctoral\b|\bpostdoc|\bmaster'?s\b|\bmaster’s\b|\bmaster\s+of\b|\bm\.?s\.?\s*/\s*ph\.?d|\(\s*m\.?s\.?\s*\)|"
               r"\bms\s+intern|\bb\.?s\.?\s*/\s*m\.?s\b|"
               r"\bmba\b|\bgraduate\s+(?:student|intern|research|level)|\bgrad\s+(?:student|intern)|\bresearch\s+scientist\b")
_TITLE_UNDER = r"\bundergrad(?:uate)?s?\b|\bbachelor'?s?\b|\bbachelor’s\b|\bb\.?s\.?\s*/\s*m\.?s|\(\s*b\.?s\.?\s*\)|\bbs\s+intern"


def title_years(title):
    """What a job title alone says about the degree level -> a list in LEVELS order, [] when it says nothing.
    "(MS/PhD)" -> grad. "Undergraduate Intern" -> the four undergraduate years. "BS/MS" -> all five."""
    t = title or ""
    grad = bool(re.search(_TITLE_GRAD, t, flags=re.I))
    under = bool(re.search(_TITLE_UNDER, t, flags=re.I))
    if grad and under: return list(LEVELS)
    if grad: return ["grad"]
    if under: return list(_UNDERGRAD)
    return []


def class_years(text):
    """The students a post says it is for -> a list in LEVELS order, [] when it does not say.
    "Rising juniors" are this year's sophomores: the filter asks what a student is now.
    "Sophomore or higher" adds the years above. Naming only a master's or PhD leaves only grad students."""
    text = text or ""
    found = set()
    was_rising, was_end = False, -1000
    for start, end, names in _class_words(text):
        rising = bool(re.search(_RISING, text[max(0, start - 45):start], flags=re.I))
        # "a rising junior (graduating 2029) or senior (graduating 2028)": the second one is rising too.
        if not rising and was_rising and start - was_end < 40 and re.search(r"\)\s*(?:,\s*)?(?:or|and)\s+$", text[was_end:start], flags=re.I):
            rising = True
        was_rising, was_end = rising, end
        idx = [_UNDERGRAD.index(n) for n in names]
        if rising:
            idx = [i - 1 for i in idx if i > 0]              # a rising freshman is still at school: not our business
        if re.match(_UP, text[end:end + 45], flags=re.I) and idx:
            idx = list(range(min(idx), len(_UNDERGRAD)))
        found.update(_UNDERGRAD[i] for i in idx)
    if re.search(r"penultimate[- ]year|penultimate\s+or\s+final", text, flags=re.I):
        found.add("junior")
        if re.search(r"penultimate\s+or\s+final|final[- ]year", text, flags=re.I): found.add("senior")
    grad = bool(re.search(_GRAD, text, flags=re.I) or re.search(_GRAD2, text, flags=re.I))
    under = bool(re.search(_UG, text, flags=re.I))
    if found:
        if grad: found.add("grad")
    elif grad and not under:
        found = {"grad"}
    elif under and not grad:
        found = set(_UNDERGRAD)
    return [l for l in LEVELS if l in found]


# ---------------------------------------------------------------------------- which graduation dates it takes

_MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12}
_SEASON = {"spring": 5, "summer": 8, "fall": 12, "autumn": 12, "winter": 12}
_WHEN = (r"(?:(?:the\s+)?(?:end\s+of\s+|late\s+|early\s+|mid[- ]?)?"
         r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
         r"|spring|summer|fall|autumn|winter)(?:\s*/\s*(?:spring|summer|fall|autumn|winter))?\.?,?\s+(?:of\s+)?)?(20(?:2[5-9]|3[0-3]))")


def _date(word, year, last):
    """A month or season word (or "") and a year -> YYYYMM. A bare year is its January, or its December when it ends a window."""
    w = (word or "").lower()
    month = _MONTHS.get(w[:3]) or _SEASON.get(w) or (12 if last else 1)
    return int(year) * 100 + month


def grad_window(text):
    """The graduation dates a post accepts -> (from, to) as YYYYMM, 0 for an open side. (0, 0) when it names none.
    Reads the dates that follow "graduating", "graduation date", "class of" and the like:
    "between December 2027 and June 2028", "May 2028 or later", "by June 2028", "in 2028", "2027 or 2028"."""
    text = " ".join((text or "").split())
    windows = []
    for m in re.finditer(r"(?:graduat(?:ing|ion|e|es)\b|class\s+of|degree\s+(?:completion|conferral)|complet(?:e|ing)\s+(?:your|their)\s+degree)", text, flags=re.I):
        # Leave "graduate student", "graduate program", "graduate degree": those are not about a date.
        if re.match(r"graduate\s+(?:student|program|degree|school|level|studies|or\b)", text[m.start():m.start() + 30], flags=re.I):
            continue
        tail = text[m.end():m.end() + 110]
        stop = re.search(r"[.;•]\s|\s-\s", tail)               # the sentence it is in, no further
        if stop: tail = tail[:stop.start()]
        dates = [(d.start(), d.end(), d.group(1), d.group(2)) for d in re.finditer(_WHEN, tail, flags=re.I)]
        if not dates:
            continue
        lead = tail[:dates[0][0]].lower()
        after = tail[dates[-1][1]:dates[-1][1] + 25].lower()
        first, last = dates[0], dates[-1]
        if len(dates) == 1:
            lo, hi = _date(first[2], first[3], False), _date(first[2], first[3], True)
            if re.search(r"\b(or|and)\s+(later|after|beyond)\b", after) or re.search(r"\b(after|no\s+earlier\s+than|not\s+before)\b", lead):
                hi = 0
            elif re.search(r"\b(or|and)\s+(earlier|before|sooner)\b", after) or re.search(r"\b(by|before|no\s+later\s+than|prior\s+to|on\s+or\s+before)\b", lead):
                lo = 0
        else:
            lo, hi = _date(first[2], first[3], False), _date(last[2], last[3], True)
            if lo > hi: lo, hi = _date(last[2], last[3], False), _date(first[2], first[3], True)
            if re.search(r"\b(or|and)\s+(later|after|beyond)\b", after): hi = 0
        if lo or hi:
            windows.append((lo, hi))
    if not windows:
        return (0, 0)
    # Several statements ("juniors graduating 2029 or seniors graduating 2028") are one rule: anyone one of them takes.
    lo = 0 if any(w[0] == 0 for w in windows) else min(w[0] for w in windows)
    hi = 0 if any(w[1] == 0 for w in windows) else max(w[1] for w in windows)
    return (lo, hi)


# ---------------------------------------------------------------------------- how big the company is (an estimate)

# Well-known large employers that hire interns. A company on this list is "big" whatever else is found.
BIG = {
    "google", "alphabet", "meta", "amazon", "amazon web services", "aws", "apple", "microsoft", "nvidia", "netflix", "tesla", "ibm", "intel",
    "oracle", "cisco", "salesforce", "adobe", "qualcomm", "amd", "advanced micro devices", "broadcom", "texas instruments", "micron",
    "micron technology", "dell", "dell technologies", "hp", "hewlett packard enterprise", "hpe", "sap", "vmware", "servicenow", "workday",
    "intuit", "paypal", "ebay", "uber", "lyft", "airbnb", "linkedin", "tiktok", "bytedance", "snap", "pinterest", "spotify", "stripe",
    "block", "square", "doordash", "instacart", "shopify", "atlassian", "samsung", "sony", "lg", "panasonic", "siemens", "bosch", "abb",
    "schneider electric", "honeywell", "ge", "general electric", "ge aerospace", "ge vernova", "ge healthcare", "3m", "caterpillar",
    "john deere", "deere", "cummins", "emerson", "eaton", "rockwell automation", "boeing", "lockheed martin", "northrop grumman",
    "raytheon", "rtx", "general dynamics", "l3harris", "bae systems", "leidos", "booz allen hamilton", "saic", "caci", "mitre",
    "spacex", "blue origin", "ford", "ford motor company", "general motors", "gm", "toyota", "honda", "hyundai", "bmw", "volkswagen",
    "stellantis", "rivian", "lucid motors", "jpmorgan chase", "jpmorgan", "jp morgan", "goldman sachs", "morgan stanley", "bank of america",
    "citi", "citigroup", "wells fargo", "capital one", "american express", "visa", "mastercard", "blackrock", "fidelity",
    "fidelity investments", "charles schwab", "vanguard", "state street", "bny", "bny mellon", "ubs", "barclays", "deutsche bank", "hsbc",
    "rbc", "td", "td bank", "scotiabank", "bmo", "cibc", "citadel", "citadel securities", "two sigma", "jane street", "bloomberg",
    "walmart", "target", "costco", "home depot", "the home depot", "lowe's", "best buy", "kroger", "cvs health", "walgreens", "nike",
    "pepsico", "coca-cola", "the coca-cola company", "procter & gamble", "p&g", "johnson & johnson", "pfizer", "merck", "abbvie",
    "eli lilly", "amgen", "medtronic", "abbott", "boston scientific", "unitedhealth group", "optum", "elevance health", "cigna", "humana",
    "at&t", "verizon", "t-mobile", "comcast", "charter communications", "disney", "the walt disney company", "warner bros. discovery",
    "nbcuniversal", "deloitte", "pwc", "ey", "kpmg", "accenture", "mckinsey", "bcg", "capgemini", "cognizant", "infosys", "tcs", "wipro",
    "fedex", "ups", "delta air lines", "united airlines", "american airlines", "southwest airlines", "exxonmobil", "chevron", "shell",
    "bp", "conocophillips", "duke energy", "nextera energy", "motorola solutions", "garmin", "keysight technologies", "keysight",
    "analog devices", "nxp", "nxp semiconductors", "marvell", "applied materials", "lam research", "kla", "asml", "synopsys", "cadence",
    "cadence design systems", "arm", "western digital", "seagate", "netapp", "juniper networks", "arista networks", "palo alto networks",
    "fortinet", "crowdstrike", "snowflake", "databricks", "palantir", "autodesk", "electronic arts", "ea", "activision blizzard",
    "roblox", "zoom", "dropbox", "twilio", "okta", "splunk", "red hat", "nokia", "ericsson", "thermo fisher scientific", "danaher",
    "philips", "stryker", "nasa", "state farm", "allstate", "progressive", "liberty mutual", "travelers", "usaa", "nationwide",
    "prudential", "metlife", "manulife", "sun life", "chick-fil-a", "mcdonald's", "starbucks", "marriott", "hilton", "tencent", "alibaba",
    "huawei", "baidu", "openai", "anthropic", "ciena", "trane technologies", "carrier", "otis", "parker hannifin", "ametek", "te connectivity",
    "skyworks", "skyworks solutions", "onsemi", "microchip technology", "zebra technologies", "ptc", "ansys", "ncr", "fiserv", "fis",
    "global payments", "adp", "paychex", "intuitive surgical", "intuitive", "moderna", "solidigm", "toyota research institute",
    "rivian and volkswagen group technologies", "roche", "genentech", "novartis", "sanofi", "astrazeneca", "gsk", "bayer", "staples",
    "the hartford", "vertiv", "jabil", "flex", "kbr", "mantech", "saab", "motorola", "carrier global", "pricewaterhousecoopers",
    "bank of montreal", "cboe global markets", "autonation", "draper", "argonne national laboratory", "sandia national laboratories",
    "lawrence livermore national laboratory", "los alamos national laboratory", "oak ridge national laboratory", "jet propulsion laboratory",
    "mit lincoln laboratory", "johns hopkins applied physics laboratory", "nike", "under armour", "adidas", "lenovo", "asus", "acer",
    "xerox", "canon", "ricoh", "hitachi", "toshiba", "fujitsu", "nec", "mitsubishi electric", "denso", "magna", "aptiv", "continental",
    "zf", "bose", "harman", "dolby", "logitech", "gopro", "peloton", "wayfair", "chewy", "etsy", "expedia", "expedia group", "booking holdings",
    "tripadvisor", "zillow", "redfin", "coinbase", "robinhood", "sofi", "affirm", "chime", "plaid", "ramp", "brex", "figma", "notion",
    "canva", "discord", "reddit", "twitch", "x", "waymo", "cruise", "zoox", "aurora", "nuro", "anduril", "shield ai", "scale ai", "s&p global", "moody's", "nasdaq", "cme group", "intercontinental exchange", "ice",
}
_BIG_SYSTEMS = ("myworkdayjobs.com", "myworkdaysite.com", "oraclecloud.com", "successfactors.com", "successfactors.eu", "taleo.net",
                "eightfold.ai", "avature.net", "phenompeople.com", "brassring.com", "jibeapply.com")
_MID_SYSTEMS = ("greenhouse.io", "smartrecruiters.com", "icims.com", "ultipro.com", "ukg.net", "paylocity.com", "jobvite.com", "dayforcehcm.com",
                "adp.com", "paycomonline.net", "csod.com")
_SMALL_SYSTEMS = ("ashbyhq.com", "lever.co", "workable.com", "rippling.com", "dover.com", "applytojob.com", "bamboohr.com", "gusto.com",
                  "breezy.hr", "recruitee.com", "notion.site", "wellfound.com", "ycombinator.com", "workatastartup.com", "gem.com", "pinpointhq.com")
_LINK_ONLY = ("vansh.nyc", "simplify.jobs", "bit.ly", "lnkd.in", "linkedin.com", "indeed.com", "handshake.com", "joinhandshake.com")


def _company_key(name):
    n = re.sub(r"\s*\(.*?\)", "", (name or "").lower()).strip(" .,")
    n = re.sub(r",?\s+(inc|incorporated|llc|ltd|limited|corp|corporation|co|company|plc|group|holdings|technologies|international)\.?$", "", n).strip(" .,")
    return n


def _headcount(text):
    """The largest "N employees" the post states about the company, 0 when it states none."""
    best = 0
    for m in re.finditer(r"(?:(?:more\s+than|over|nearly|approximately|about|around|\+)\s*)?(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?\s?k|\d{2,6})\+?\s+"
                         r"(?:\w+\s+){0,2}?(?:employees|team\s+members|associates|colleagues|professionals|people\s+(?:worldwide|globally|across))",
                         text, flags=re.I):
        raw = m.group(1).lower().replace(",", "").strip()
        try:
            n = int(float(raw[:-1].strip()) * 1000) if raw.endswith("k") else int(raw)
        except ValueError:
            continue
        best = max(best, n)
    return best


def company_size(company, url="", text=""):
    """-> "startup" (startups and small companies), "mid", "big", or "" when there is nothing to go by.
    An estimate, in this order: a list of well-known large employers; what the post says about the company
    (headcount, "Fortune 500", a stock ticker, "Series B", "startup"); and last the hiring system behind the
    link, since small companies and large ones buy different ones."""
    key = _company_key(company)
    if key in BIG or (company or "").lower().strip() in BIG:
        return "big"
    text = text or ""
    n = _headcount(text)
    if n >= 5000: return "big"
    if re.search(r"fortune\s*(?:50|100|500)\b|\((?:nyse|nasdaq)\s*:|\b(?:nyse|nasdaq)\s*:\s*[A-Z]|publicly[- ]traded|s&p\s*500", text, flags=re.I):
        return "big"
    if n >= 500: return "mid"
    # "startup" alone is not enough: large companies write "the pace of a start-up" about themselves.
    if re.search(r"\bseries\s+[abc]\b|\bseed[- ](?:stage|funded|round)|\bpre[- ]seed\b|early[- ]stage\s+(?:company|start)|y\s?combinator|"
                 r"\byc\s?[swf]\d{2}\b|venture[- ]backed|\b(?:we\s+are|we're|we’re|is)\s+an?\s+(?:\w+[- ]){0,3}start[- ]?up\b", text, flags=re.I):
        return "startup"
    if re.search(r"\bseries\s+[d-h]\b|late[- ]stage|unicorn|pre[- ]ipo|fortune\s*1000", text, flags=re.I) or n >= 200:
        return "mid"
    host = urlparse(url or "").netloc.lower()
    if not host:
        return ""
    if any(host == s or host.endswith("." + s) for s in _LINK_ONLY):
        return ""                                             # a short link or a job board: says nothing about the company
    if any(host == s or host.endswith("." + s) for s in _SMALL_SYSTEMS): return "startup"
    if any(host == s or host.endswith("." + s) for s in _MID_SYSTEMS): return "mid"
    if any(host == s or host.endswith("." + s) for s in _BIG_SYSTEMS): return "big"
    return "big"                                              # its own careers site: companies that run one are mostly large


def facts(job):
    """A job as fetch_jobs builds it -> the extra fields the engine filters on. A title-only job has no real
    text, so nothing about students is read from its text; its title is still read."""
    text = "" if job.get("title_only") else job.get("text", "")
    regions, remote = where(job.get("location", ""))
    lo, hi = grad_window(text)
    # The title wins when it names a degree level: it is the one line every post has, and the one a
    # half-fetched description cannot get wrong. Otherwise what the description says.
    # Some sites only put it in the link ("...Engineering-Intern--MS-PhD-_JR-25612").
    slug = urlparse(job.get("url", "") or "").path.rsplit("/", 1)[-1].replace("-", " ").replace("_", " ")
    in_link = ["grad"] if re.search(r"\bms\s+phd\b|\bphd\b|\bph\s+d\b", slug, flags=re.I) else []
    levels = title_years(job.get("title", "")) or in_link or class_years(text)
    return {"regions": ",".join(regions), "remote": remote, "levels": ",".join(levels), "grad_from": lo, "grad_to": hi,
            "size": company_size(job.get("company", ""), job.get("url", ""), text), "facts": FACTS}


def add_facts(jobs):
    """Fills in the facts of every job that has none (or older ones). -> how many were filled in."""
    n = 0
    for j in jobs:
        if j.get("source") and j.get("facts", 0) != FACTS:
            j.update(facts(j))
            n += 1
    return n
