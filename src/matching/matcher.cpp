// matcher.cpp - text splitting, the skills lexicon, and the retrieve-then-rerank match.
#include "matcher.h"
#include "json.h"
#include <algorithm>
#include <cmath>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <thread>
#include <unordered_set>

// How the two signals are blended for one requirement, and how much each kind
// of requirement counts toward the job's fit. These are judgment calls, not
// laws: tune them against real resumes and jobs.
static const float W_MEANING = 0.6f, W_SKILLS = 0.4f;

// MiniLM's cosine similarity does not use the whole 0..1 range. Measured on a
// real resume against a real-style job post: a requirement and the resume line
// that clearly answers it land around 0.55 to 0.62, a loosely related pair
// around 0.40, and an unrelated pair around 0.15 to 0.25. This stretches that
// useful band onto 0..1 so the score reads like a percentage.
static const float COS_LOW = 0.15f, COS_HIGH = 0.60f;
static float stretch(float cosine) {
    float v = (cosine - COS_LOW) / (COS_HIGH - COS_LOW);
    return v < 0 ? 0 : v > 1 ? 1 : v;
}

// Lines a resume almost never answers in words ("must be returning to school",
// "able to communicate clearly"). They still show up, but count for less.
static const float SOFT_WEIGHT = 0.35f;
static float kind_weight(Kind k) {
    switch (k) {
        case Kind::Required: return 1.0f;
        case Kind::Responsibility: return 0.7f;
        case Kind::Preferred: return 0.5f;
        case Kind::Other: return 0.6f;
        default: return 0.0f;
    }
}

const char *kind_name(Kind k) {
    switch (k) {
        case Kind::Required: return "required";
        case Kind::Preferred: return "preferred";
        case Kind::Responsibility: return "responsibility";
        case Kind::Boilerplate: return "boilerplate";
        default: return "other";
    }
}

// ---------------------------------------------------------------- small text helpers

namespace {

std::string lower(const std::string &s) {
    std::string o = s;
    for (char &c : o) c = (char)tolower((unsigned char)c);
    return o;
}

bool is_space(unsigned char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v'; }

std::string trim(const std::string &s) {
    size_t a = 0, b = s.size();
    while (a < b && is_space((unsigned char)s[a])) a++;
    while (b > a && is_space((unsigned char)s[b - 1])) b--;
    return s.substr(a, b - a);
}

// Unicode spaces and soft hyphens that survive copy-paste from PDFs and web pages.
std::string normalize_spaces(const std::string &s) {
    std::string o;
    for (size_t i = 0; i < s.size();) {
        unsigned char c = (unsigned char)s[i];
        if (c == 0xC2 && i + 1 < s.size() && (unsigned char)s[i + 1] == 0xA0) { o += ' '; i += 2; continue; }   // nbsp
        if (c == 0xC2 && i + 1 < s.size() && (unsigned char)s[i + 1] == 0xAD) { i += 2; continue; }             // soft hyphen
        if (c == 0xE2 && i + 2 < s.size() && (unsigned char)s[i + 1] == 0x80) {
            unsigned char d = (unsigned char)s[i + 2];
            if ((d >= 0x80 && d <= 0x8A) || d == 0xAF) { o += ' '; i += 3; continue; }                           // en/em/thin spaces
            if (d == 0x8B || d == 0x8C || d == 0x8D) { i += 3; continue; }                                       // zero width
        }
        if (c == 0xE3 && i + 2 < s.size() && (unsigned char)s[i + 1] == 0x80 && (unsigned char)s[i + 2] == 0x80) {
            o += ' '; i += 3; continue;                                                                          // ideographic space
        }
        if (c == '\t') { o += ' '; i++; continue; }
        o += (char)c;
        i++;
    }
    return o;
}

std::vector<std::string> split_lines(const std::string &text) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : normalize_spaces(text)) {
        if (c == '\n') { out.push_back(trim(cur)); cur.clear(); }
        else if (c != '\r') cur += c;
    }
    out.push_back(trim(cur));
    return out;
}

// If the line starts with a bullet or list number, remove it and report that it did.
bool strip_bullet(std::string &line) {
    static const char *marks[] = {"\xE2\x80\xA2", "\xC2\xB7", "\xE2\x80\xA3", "\xE2\x97\xA6", "\xE2\x96\xAA", "\xE2\x96\xA0",
                                  "\xE2\x97\x8F", "\xE2\x97\x8B", "\xE2\x9C\x93", "\xE2\x9C\x94", "\xE2\x9E\xA4",
                                  "\xE2\x80\x93 ", "\xE2\x80\x94 ", "- ", "* ", "+ ", "\xEF\x82\xB7", "\xEF\x82\xA7"};
    for (const char *m : marks) {
        size_t n = strlen(m);
        if (line.compare(0, n, m) == 0) { line = trim(line.substr(n)); return true; }
    }
    if (line == "-" || line == "*" || line == "+") { line.clear(); return true; }
    // "1." "12)" "(3)" "a)" style numbering
    size_t i = 0;
    if (i < line.size() && line[i] == '(') i++;
    size_t start = i;
    while (i < line.size() && isdigit((unsigned char)line[i])) i++;
    if (i > start && i - start <= 2 && i < line.size() && (line[i] == '.' || line[i] == ')') && i + 1 < line.size() &&
        line[i + 1] == ' ') {
        line = trim(line.substr(i + 2));
        return true;
    }
    return false;
}

std::vector<std::string> words_of(const std::string &s) {
    std::vector<std::string> w;
    std::string cur;
    for (unsigned char c : s) {
        if (isalnum(c) || c >= 0x80 || c == '\'' || c == '+' || c == '#') cur += (char)c;
        else if (!cur.empty()) { w.push_back(cur); cur.clear(); }
    }
    if (!cur.empty()) w.push_back(cur);
    return w;
}

// Words that carry meaning: not numbers, not month names, at least two letters.
int content_words(const std::string &s) {
    static const std::set<std::string> skip = {"jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "sept", "oct",
                                               "nov", "dec", "january", "february", "march", "april", "june", "july",
                                               "august", "september", "october", "november", "december", "present",
                                               "current", "to"};
    int n = 0;
    for (const std::string &w : words_of(lower(s))) {
        bool has_alpha = false;
        for (unsigned char c : w) if (isalpha(c) || c >= 0x80) has_alpha = true;
        if (has_alpha && w.size() >= 2 && !skip.count(w)) n++;
    }
    return n;
}

bool ends_sentence(const std::string &s) {
    if (s.empty()) return true;
    char c = s.back();
    return c == '.' || c == '!' || c == '?' || c == ':';
}

bool all_caps(const std::string &s) {
    int letters = 0;
    for (unsigned char c : s) {
        if (islower(c)) return false;
        if (isupper(c)) letters++;
    }
    return letters >= 3;
}

bool has_any(const std::string &hay, std::initializer_list<const char *> needles) {
    for (const char *n : needles)
        if (hay.find(n) != std::string::npos) return true;
    return false;
}

// Contact details, links and other lines that say nothing about fit.
bool is_noise(const std::string &line) {
    std::string l = lower(line);
    bool linky = l.find('@') != std::string::npos || has_any(l, {"http://", "https://", "www.", "linkedin.com", "github.com/"});
    return linky && content_words(line) < 12;
}

// Cut a long paragraph into sentences.
std::vector<std::string> sentences(const std::string &s) {
    std::vector<std::string> out;
    std::string cur;
    for (size_t i = 0; i < s.size(); i++) {
        cur += s[i];
        bool stop = (s[i] == '.' || s[i] == '!' || s[i] == '?' || s[i] == ';') && i + 1 < s.size() && s[i + 1] == ' ';
        if (stop && i + 2 < s.size() && islower((unsigned char)s[i + 2]) && s[i] == '.') stop = false;   // "e.g. this"
        if (stop && content_words(cur) >= 4) { out.push_back(trim(cur)); cur.clear(); }
    }
    if (!trim(cur).empty()) {
        if (!out.empty() && content_words(cur) < 4) out.back() += " " + trim(cur);
        else out.push_back(trim(cur));
    }
    return out;
}

// What a job-post heading says about the lines under it.
// A heading is a short line that either contains a strong phrase ("Requirements",
// "What you'll do") or IS one of a few plain words ("Skills", "Experience").
// Plain words only count when they are the whole line, so a requirement such
// as "Experience with Python" is not mistaken for a heading.
Kind heading_kind(const std::string &line, bool &is_heading) {
    is_heading = false;
    std::string l = lower(line);
    for (size_t p; (p = l.find("\xE2\x80\x99")) != std::string::npos;) l.replace(p, 3, "'");   // curly apostrophe
    for (unsigned char c : l) if (isdigit(c) || c == '$') return Kind::Other;                    // "$2500 relocation bonus" is not a heading
    while (!l.empty() && strchr(": -*#\xE2\x80\x94", l.back())) l.pop_back();
    while (!l.empty() && strchr(" -*#", l.front())) l.erase(l.begin());
    if (l.empty() || content_words(l) > 7 || l.size() > 70) return Kind::Other;

    struct Rule { Kind kind; std::initializer_list<const char *> strong, exact; };
    static const Rule rules[] = {
        {Kind::Boilerplate,
         {"equal opportunity", "equal employment", "accommodation", "privacy notice", "e-verify", "benefits", "perks",
          "compensation", "salary", "pay range", "what we offer", "we offer", "why join", "why you'll love",
          "about us", "about the company", "who we are", "our mission", "our story", "our values", "about the team",
          "company overview", "how to apply", "application process", "interview process", "hiring process",
          "diversity", "disclaimer", "work authorization", "sponsorship", "life at ", "a day in the life",
          "what you'll gain", "what you will gain", "what you'll get", "what's in it for you", "timeline", "rewards",
          "eeo statement", "our commitment", "how we work", "our culture", "next steps", "pay transparency", "pay information",
          "our core values", "get to know us", "how we support"},
         {"location", "locations", "eeo", "the team", "team", "about", "company", "culture"}},
        {Kind::Preferred,
         {"preferred", "nice to have", "nice-to-have", "bonus points", "a plus", "desired", "extra credit",
          "it would be great", "even better", "stand out", "good to have", "may work on", "example projects", "sample projects",
          "what will impress", "extra points", "strong plus"},
         {"plus", "pluses", "ideally"}},
        {Kind::Required,
         {"requirement", "required", "qualification", "what you bring", "what you'll bring", "what you will bring",
          "what we're looking for", "what we are looking for", "who you are", "must have", "must-have", "about you",
          "what you need", "what you'll need", "you should have", "your background", "your profile",
          "we're looking for", "skills and experience", "skills & experience", "experience and skills",
          "you might be a fit", "you may be a fit", "you'd be a great fit", "a good fit if", "a great fit if", "a strong fit if",
          "what sets you apart", "the ideal candidate", "what it takes", "excited to meet", "students who",
          "candidates who", "you'll need", "what we look for", "what we're seeking", "what we need to see",
          "what you need to succeed", "what we expect", "we'd love to see", "you will need"},
         {"skills", "technical skills", "experience", "education", "minimum", "basic", "you have", "you are",
          "must haves", "who we want"}},
        {Kind::Responsibility,
         {"responsibilit", "what you'll do", "what you will do", "what you'll be doing", "what you will be doing",
          "in this role", "duties", "day to day", "day-to-day", "your impact", "what you'll work on",
          "what you'll experience", "what you'll build", "the work"},
         {"you will", "you'll", "your role"}},
        // The pitch: a paragraph or two about the role before the real lists start. Not scored
        // when the post also has proper sections.
        {Kind::Other,
         {"role overview", "job description", "the opportunity", "position overview", "what to expect",
          "about the role", "about the job", "about this role", "about the position", "job summary"},
         {"the role", "role", "overview", "summary", "the job", "description", "introduction"}},
    };
    for (const Rule &r : rules) {
        for (const char *k : r.exact)
            if (l == k) { is_heading = true; return r.kind; }
        for (const char *k : r.strong)
            if (l.find(k) != std::string::npos) { is_heading = true; return r.kind; }
    }
    // "Why Goaly", "Why this role?": the company's pitch. Read last, so "Why you might stand out" stays what it is.
    if (l.compare(0, 4, "why ") == 0) { is_heading = true; return Kind::Boilerplate; }
    return Kind::Other;
}

bool has_term(const std::string &hay, const std::string &term);

// Lines of legal or benefits text that sit outside a labelled section.
bool looks_boilerplate(const std::string &line) {
    std::string l = lower(line);
    if (has_any(l, {"equal opportunity employer", "regard to race", "without regard to", "reasonable accommodation",
                    "protected veteran", "sexual orientation", "gender identity", "e-verify", "background check",
                    "401(k)", "health insurance", "paid time off", "parental leave", "salary range", "base salary",
                    "pay range", "stock options", "equity package", "all qualified applicants", "visa sponsorship",
                    "authorized to work", "work authorization", "apply now", "click here"}))
        return true;
    for (const char *t : {"pto", "401k", "dental"})
        if (has_term(l, t)) return true;
    return false;
}

// Sentences every posting of a company carries and no resume can answer: legal notices, pay and benefits,
// how to apply, the company's pitch about itself, "other duties as assigned". Found by reading the lines that
// repeat across the 1,400 real postings of December 2026: before this, they were scored as requirements,
// counted as "not met", and pulled every score of that company down.
bool is_filler(const std::string &line) {
    std::string l = lower(line);
    for (size_t p; (p = l.find("\xE2\x80\x99")) != std::string::npos;) l.replace(p, 3, "'");
    // pay: any amount of money, and the sentences around it
    for (size_t i = 0; i + 1 < l.size(); i++)
        if (l[i] == '$' && isdigit((unsigned char)l[i + 1])) return true;
    if (has_any(l, {
            // legal, privacy, export control, equal opportunity
            "unlawful", "lie detector", "criminal penalties", "civil liability", "fair chance", "arrest and conviction",
            "privacy notice", "personal information", "eeo is the law", "applicant rights", "export licens", "export control",
            "department of state", "department of commerce", "u.s.c.", "equal opportunity", "protected individuals",
            "security investigation", "security clearance", "secret clearance", "u.s. citizenship", "us citizenship",
            "citizenship is required", "permanent resident", "fraudulent", "recruitment scam", "never ask",
            "condition of employment", "employment eligibility", "drug test", "drug-free",
            // pay and benefits
            "base pay", "hourly rate", "pay offered", "wage offered", "wage range", "expected wage", "pay will", "compensation:",
            "compensation is based", "benefit plans", "intern benefits", "benefits package", "eligible for benefits",
            "also be eligible", "offer of employment", "new hire", "benefit programs", "benefits are designed", "benefits guide",
            "individual pay", "target salaries", "union ranges", "collective bargaining", "sponsorship for employment",
            "unable to consider applicants", "are ineligible", "not eligible for", "child labor", "fraud alert", "job seekers",
            "contact channel", "application period", "employee benefits", "education assistance", "housing assistance",
            "financial assistance", "tuition", "reimbursement", "volunteer hours", "paid time", "vacation", "green card",
            "work-life balance", "featured in", "as seen in", "u.s. citizens", "us citizens", "citizens only", "can be found at", "deferred compensation",
            "income threshold", "incentive compensation", "on target earnings", "employment authorization", "f-1 ", "cpt ",
            "controlled data", "eligibility requirement", "itar", "export administration", "relocation assistance", "housing stipend", "housing/transportation",
            "own living arrangements", "paid holidays", "sign-on bonus", "signing bonus",
            // how to apply, how the hiring goes
            "this posting is for", "existing vacancy", "recruiting process", "uses ai tools", "reference letter", "letter writers",
            "letters of recommendation", "submit your application", "cover letter", "interview process", "apply by", "apply online",
            "application deadline", "applications will be", "learn more about",
            "follow us", "visit our", "our website", "posting will", "this role is not eligible", "learn more at", "www.",
            "http://", "https://", "be uploaded", "click the", "upload button", "required materials", "my experience section",
            "staffing and recruiting", "recruiting agencies", "careers site", "kept confidential", "eeo guidelines",
            "check every box", "we encourage you to apply", "encouraged to apply", "know your rights", "we comply",
            // the company about itself
            "mission is to", "our mission", "we are dedicated to", "we're dedicated to", "we are committed to", "we're committed to",
            "proud to be", "is fueled by", "a better place", "join us", "we celebrate", "we believe", "our values", "our culture",
            "inclusive community", "diverse and inclusive", "world's leading", "world leader", "industry leader", "leading provider",
            "founded in", "headquartered", "our customers include", "fortune 500", "we provide advanced", "great place to work",
            "why you'll love", "what we offer", "employee resource group", "immediate opening", "our interns", "research interns",
            "internships are available", "interns will also", "interns will enjoy", "the position provides an opportunity",
            "world-class teams", "work/life", "life outside of work", "never stop growing", "talent comes in", "inclusivity",
            "high-performance culture", "paired with a mentor", "professional development workshops", "social events",
            "speaker series", "speaker sessions", "networking events", "networking opportunities", "competitive wage",
            "consistently ranks", "consistently recognized", "recognized as", "industry-leading", "driving force",
            "inclusion and diversity", "diversity and inclusion", "our expertise in", "our team is", "we are a ", "we're a ",
            "trusted by", "global leader", "millions of users", "billions of people", "equity grants", "health care",
            "wellness", "we value", "we match", "you'll find it", "is located in", "reports to the", "give you an offer",
            "move forward", "online application", "actual compensation", "esteemed customers", "future generations",
            "dedicated mentor", "real-time feedback", "widely considered", "desirable employers", "applications for this",
            "will be accepted", "must be submitted", "submitted by", "accepted until", "accepted through", "apply before",
            // dates and conditions of the internship
            "able to commit", "timing:", "program dates", "duration:", "internship dates", "start date", "proof of enrollment",
            "must be available", "availability to work", "full-time availability", "must graduate",
            "academic quarter", "semester remaining", "course(s) remaining", "courses remaining", "continue enrollment",
            "returning to school", "return to school", "intent to return", "flexibility regarding hours", "school schedule",
            "extended periods of time", "standing, crouching", "sedentary work", "stationary position", "physical demands", "lift up to",
            // seen on the page in December 2026: application widgets, recruiter notes, pay and perks sentences
            "equal employment", "veteran", "disabilit", "immigration sponsorship", "mental health", "registered trademark",
            "trade secret", "paid days", "peripheral vision", "repetitive motion", "visual perception", "local laws",
            "applicable law", "talent community", "privacy policy", "hiring process", "actual salary",
            "opt-in", "message frequency", "undelivered", "case-by-case", "information provided", "instagram", "facebook",
            "nasdaq", "nyse:", "equitable access",
            "accept resumes", "please login", "application process", "was posted", "eeoc", "criminal histor",
            "physical exertion", "long periods", "\xC2\xA9", "all rights reserved",
            "attach resume", "paste resume", "apply to only one", "multiple applications", "recruitment process",
            "not permitted", "legally permitted", "permitted by", "employment decisions", "interview integrity",
            "unsolicited", "recruiting agency", "note to recruiters", "contact your recruiter", "selection process",
            "accommodations are available", "request accommodation", "salaries ", "pro-rated", "commission roles",
            "compensation package", "performance-based incentives", "discretionary bonus", "monthly drinks",
            "wins deserve", "for the full internship", "entire program duration", "valued, respected",
            "customers count on us", "largest bank", "everywhere we do business", "reach new milestones",
            "broaden your skillset", "each other's differences", "boldly grow",
            // perks and offers under a heading no rule knows, read off the same posts on 22 December 2026
            "stipend", "discount program", "employee discount", "assistance program", "death benefits", "free parking",
            "competitive pay", "competitive salary", "competitive compensation", "lunch and learn", "lunch-and-learn",
            "team outings", "group lunches", "catered", "subsidized housing", "full-time offer", "return offer", "fitness center",
            "sick leave", "one-on-one mentorship", "one on one mentorship", "mentorship and support:", "mentorship will be provided", "mentorship provided for",
            "h-1b", "opt/cpt", "cpt/opt", "sponsor visas", "employment visa", "immigration visas", "of cookies", "accept cookies",
            "geographic differentials", "commutable distance", "exhaustive list", "accessible workplace",
            // catch-alls that are no requirement
            "other duties as assigned", "duties as assigned", "projects as needed", "as requested by", "as needed by",
            "day-to-day functions within the department", "specific project needs"}))
        return true;
    // A grade point average on its own line. Next to a degree ("pursuing a BS in CS with a 3.0 GPA") the line stays.
    if (has_term(l, "gpa") && !has_any(l, {"degree", "bachelor", "master", "pursuing", "enrolled", "majoring"})) return true;
    // "Prior SAP experience is not required": says what is NOT asked for
    // Only when it is what the line opens with: "Coursework in ML or software. Prior industry experience is not
    // required." still asks for the coursework.
    for (const char *neg : {"is not required", "are not required", "not a requirement", "isn't required", "aren't required",
                            "is not necessary", "no prior experience", "no experience required", "no experience necessary"}) {
        size_t at = l.find(neg);
        if (at != std::string::npos && l.rfind(". ", at) == std::string::npos) return true;
    }
    return false;
}

// Hours, dates, age, location and pay: conditions of the job, not things a resume can match.
bool is_logistics(const std::string &line) {
    std::string l = lower(line);
    return has_any(l, {"years of age", "hours/week", "hours per week", "hours a week", "consecutive week", "-week internship",
                       "week internship", "weeks beginning", "onsite", "on-site", "on site in", "relocat", "travel",
                       "able to lift", "lbs", "applications accepted", "interviews:", "internship:", "junior or senior standing",
                       "holiday", "/hour", "per hour", "start date", "graduating", "graduation date", "work authorization",
                       "authorized to work", "authorised to work", "physically located", "background check", "drug screen",
                       "mentorship from", "valid driver"});
}

// A short Title Case line that no rule knows ("Build Technology That Matters").
// It is some kind of heading, so it is not a requirement. The section stays what it was.
bool looks_like_title(const std::string &line) {
    if (line.size() > 60 || line.find(',') != std::string::npos) return false;
    char last = line.back();
    if (last == '.' || last == '!' || last == '?' || last == ';') return false;
    int words = 0, caps = 0;
    bool start = true;
    std::string word;
    auto flush = [&]() {
        if (word.empty()) return;
        std::string w = lower(word);
        bool small = false;
        for (const char *s : {"a", "an", "the", "of", "to", "in", "and", "or", "for", "on", "at", "with", "is", "it", "by", "as"})
            if (w == s) small = true;
        if (!small) { words++; if (isupper((unsigned char)word[0])) caps++; }
        word.clear();
    };
    for (unsigned char c : line) {
        if (isdigit(c)) return false;
        if (c == ' ') { flush(); start = true; }
        else { word += (char)c; start = false; }
    }
    (void)start;
    flush();
    return words >= 2 && words <= 6 && caps == words;
}

struct RawChunk {
    std::string text;
    Kind kind;
};

// Shared splitter. `job` turns on section headings; resumes just get lines.
std::vector<TextChunk> split_text(const std::string &text, bool job) {
    std::vector<RawChunk> raw;
    Kind kind = Kind::Other;
    bool open = false;          // can the last chunk still take a wrapped continuation line?
    // Under a "Why <company>" heading. No list of headings knows them all, so the next one that is not known ends
    // the pitch: without this, everything after it would be dropped as pitch too.
    bool pitch = false;
    auto unknown_heading = [&]() { if (pitch) { kind = Kind::Other; pitch = false; } open = false; };
    auto is_pitch = [](const std::string &h) { return lower(h).find("why ") < 3; };

    for (std::string line : split_lines(text)) {
        if (line.empty()) { open = false; continue; }
        bool bullet = strip_bullet(line);
        if (line.empty()) { open = false; continue; }                  // a bullet mark alone on its line

        if (!bullet) {
            if (job) {
                bool is_h = false;
                // "Requirements: 3+ years of ..." : a heading and its first line together
                size_t colon = line.find(':');
                if (colon != std::string::npos && colon < 50 && colon + 1 < line.size()) {
                    Kind k = heading_kind(line.substr(0, colon), is_h);
                    if (is_h) { kind = k; pitch = is_pitch(line); line = trim(line.substr(colon + 1)); open = false; }
                }
                // "Requirements" or "What you'll do:" on a line of its own
                bool sentence = line.back() == '.' || line.back() == '!' || line.back() == '?';
                if (!is_h && !sentence) {
                    Kind k = heading_kind(line, is_h);
                    if (is_h) { kind = k; pitch = is_pitch(line); open = false; continue; }
                    if (looks_like_title(line) && find_skills(line).empty()) { unknown_heading(); continue; }
                    // "What we need to see:" in words no rule knows: still a heading, not a requirement.
                    if (line.back() == ':' && content_words(line) <= 9 && line.size() <= 80) { unknown_heading(); continue; }
                }
            } else if (all_caps(line) && content_words(line) <= 6) {
                open = false;                                           // EDUCATION, SKILLS, the name line
                continue;
            }
        }
        if (is_noise(line)) { open = false; continue; }

        // A line that only exists because the PDF wrapped the one before it.
        if (!bullet && open && !raw.empty()) {
            const std::string &prev = raw.back().text;
            std::string pl = lower(prev);
            bool starts_lower = islower((unsigned char)line[0]);
            bool prev_dangles = !prev.empty() && strchr(",;(&-/", prev.back()) != nullptr;
            for (const char *w : {" and", " or", " with", " of", " to", " the", " a", " for", " in", " on", " by"}) {
                size_t n = strlen(w);
                if (pl.size() >= n && pl.compare(pl.size() - n, n, w) == 0) prev_dangles = true;
            }
            bool label = line.find(": ") != std::string::npos && line.find(": ") < 30 && isupper((unsigned char)line[0]);
            // Resumes come from PDFs, where any line may be a wrap. Job posts are mostly
            // one thought per line, so there only an obviously unfinished line is joined.
            bool wrapped = job ? prev_dangles : (starts_lower || prev_dangles);
            if (!ends_sentence(prev) && wrapped && !label) {
                raw.back().text += " " + line;
                continue;
            }
        }
        raw.push_back({line, kind});
        open = true;
    }

    std::vector<TextChunk> out;
    for (RawChunk &r : raw) {
        std::vector<std::string> parts;
        if (content_words(r.text) > 45) parts = sentences(r.text);
        else parts.push_back(r.text);
        for (std::string &p : parts) {
            // Too short to compare by meaning. In a job post such a line is still kept when it is a qualification
            // that names a must-have ("RN license", "BLS and ACLS"): the rules of fit_rules.h check it, nothing else does.
            bool tiny = content_words(p) < 3 || p.size() < 15;
            if (tiny && !(job && p.size() >= 4 && (r.kind == Kind::Required || r.kind == Kind::Preferred || says_required(p)) &&
                          must_have_of(p, !find_skills(p).empty()).any()))
                continue;
            if (p.size() > 1000) {
                size_t cut = 1000;                             // not in the middle of a character: half a dash is not valid UTF-8
                while (cut > 0 && ((unsigned char)p[cut] & 0xC0) == 0x80) cut--;
                p.resize(cut);
            }
            Kind k = r.kind;
            if (job && (looks_boilerplate(p) || is_logistics(p) || is_filler(p))) k = Kind::Boilerplate;
            if (job && p.back() == ':' && content_words(p) <= 9) k = Kind::Boilerplate;      // a heading written as a bullet
            if (tiny && k == Kind::Boilerplate) continue;
            out.push_back({p, k, tiny});
            if (out.size() >= 150) return out;
        }
    }
    return out;
}

// ---------------------------------------------------------------- skills lexicon

struct Skill {
    const char *name;
    std::initializer_list<const char *> aliases;   // whole terms. An alias with a capital letter is matched
};                                                 // case-sensitively ("Go", "REST"); all-lowercase ones are not.

// Named skills worth checking literally. An embedding knows "Postgres" and
// "MySQL" are similar, which is exactly why it cannot tell you which one is missing.
const Skill SKILLS[] = {
    {"Python", {"python"}}, {"Java", {"java"}}, {"JavaScript", {"javascript", "js"}}, {"TypeScript", {"typescript"}},
    {"C", {"C"}}, {"C++", {"c++", "cpp"}}, {"C#", {"c#"}}, {"Go", {"Go", "golang"}}, {"Rust", {"rust"}},
    {"Kotlin", {"kotlin"}}, {"Swift", {"Swift"}}, {"Ruby", {"ruby"}}, {"PHP", {"php"}}, {"Scala", {"scala"}},
    {"SQL", {"sql"}}, {"Bash", {"bash", "shell scripting", "shell scripts", "shell script"}}, {"MATLAB", {"matlab"}},
    {"HTML", {"html"}}, {"CSS", {"css"}}, {"CUDA", {"cuda"}},
    {"Assembly", {"assembly language", "x86 assembly", "arm assembly", "Assembly"}}, {"Verilog", {"verilog", "systemverilog"}},
    {"React", {"React", "ReactJS", "react.js"}}, {"Angular", {"Angular", "angularjs"}}, {"Vue", {"Vue", "vue.js"}},
    {"Node.js", {"node.js", "nodejs"}}, {"Django", {"django"}}, {"Flask", {"Flask"}}, {"FastAPI", {"fastapi"}},
    {"Spring Boot", {"spring boot", "spring framework", "spring mvc"}}, {"Rails", {"ruby on rails", "Rails"}},
    {".NET", {".net", "asp.net", "dotnet"}}, {"Next.js", {"next.js", "nextjs"}}, {"PyTorch", {"pytorch"}},
    {"TensorFlow", {"tensorflow"}}, {"scikit-learn", {"scikit-learn", "sklearn"}}, {"NumPy", {"numpy"}},
    {"Pandas", {"pandas"}}, {"Spark", {"apache spark", "pyspark", "Spark"}}, {"Hadoop", {"hadoop"}},
    {"Kafka", {"kafka"}}, {"gRPC", {"grpc"}}, {"GraphQL", {"graphql"}}, {"REST", {"REST", "RESTful", "Rest API"}},
    {"JUnit", {"junit"}}, {"pytest", {"pytest"}}, {"Maven", {"maven"}}, {"Gradle", {"gradle"}},
    {"Hugging Face", {"hugging face", "huggingface"}}, {"LangChain", {"langchain"}}, {"OpenCV", {"opencv"}},
    {"ONNX", {"onnx"}}, {"TensorRT", {"tensorrt"}},
    {"PostgreSQL", {"postgresql", "postgres"}}, {"MySQL", {"mysql"}}, {"MongoDB", {"mongodb", "mongo"}},
    {"Redis", {"redis"}}, {"SQLite", {"sqlite"}}, {"DynamoDB", {"dynamodb"}}, {"Cassandra", {"cassandra"}},
    {"Elasticsearch", {"elasticsearch", "opensearch"}}, {"Snowflake", {"Snowflake"}}, {"BigQuery", {"bigquery"}},
    {"Qdrant", {"qdrant"}}, {"Pinecone", {"Pinecone"}}, {"NoSQL", {"nosql"}},
    {"AWS", {"aws", "amazon web services"}}, {"Azure", {"azure"}}, {"GCP", {"gcp", "google cloud"}},
    {"Docker", {"docker"}}, {"Kubernetes", {"kubernetes", "k8s"}}, {"Terraform", {"terraform"}},
    {"Ansible", {"ansible"}}, {"Jenkins", {"jenkins"}}, {"GitHub Actions", {"github actions"}},
    {"CI/CD", {"ci/cd", "ci / cd", "continuous integration"}}, {"Linux", {"linux", "unix"}}, {"Git", {"git", "github", "gitlab", "version control", "source control"}},
    {"EC2", {"ec2"}}, {"S3", {"S3"}}, {"Lambda", {"aws lambda", "lambda functions"}}, {"Bedrock", {"Bedrock"}},
    {"SageMaker", {"sagemaker"}}, {"Nginx", {"nginx"}}, {"Prometheus", {"Prometheus"}}, {"Grafana", {"grafana"}},
    {"Slurm", {"slurm"}}, {"MPI", {"MPI"}}, {"OpenMP", {"openmp"}},
    {"machine learning", {"machine learning", "ML"}}, {"deep learning", {"deep learning"}},
    {"LLMs", {"LLM", "LLMs", "large language model", "large language models"}},
    {"NLP", {"NLP", "natural language processing"}}, {"computer vision", {"computer vision"}},
    {"distributed systems", {"distributed systems", "distributed system"}},
    {"microservices", {"microservices", "microservice"}},
    {"concurrency", {"concurrency", "multithreading", "multithreaded", "multi-threaded", "multi-threading", "concurrent programming"}},
    {"data structures", {"data structures"}}, {"algorithms", {"algorithms"}},
    {"object-oriented", {"object-oriented", "object oriented", "OOP"}},
    {"operating systems", {"operating systems", "operating system", "posix", "system calls", "syscalls"}},
    {"networking", {"networking", "tcp/ip", "socket programming", "sockets"}},
    {"embedded", {"embedded systems", "embedded software", "firmware"}}, {"compilers", {"compilers", "compiler design", "compiler development", "compiler optimization", "compiler optimizations",
                   "compiler infrastructure", "compiler engineering", "compiler construction", "compiler internals", "llvm"}},
    {"databases", {"databases", "database"}}, {"caching", {"caching", "cache"}}, {"APIs", {"API", "APIs"}},
    {"Agile", {"agile", "scrum"}},
    {"testing", {"unit testing", "unit tests", "integration tests", "integration testing", "test automation",
                 "automated tests", "automated testing", "automated unit", "junit", "pytest", "tdd"}},
    {"security", {"security", "cybersecurity"}}, {"GPU", {"GPU", "GPUs"}},
    {"HPC", {"HPC", "high-performance computing", "high performance computing"}}, {"inference", {"inference"}},
    {"embeddings", {"embeddings", "vector search", "vector database", "vector databases"}},
    {"RAG", {"RAG", "retrieval-augmented", "retrieval augmented"}},
    {"data pipelines", {"data pipelines", "data pipeline", "etl"}}, {"Excel", {"Microsoft Excel", "MS Excel", "Excel"}},
    // more languages, frameworks and tools
    {"Perl", {"Perl"}}, {"Lua", {"Lua"}}, {"Dart", {"Dart"}}, {"Objective-C", {"objective-c"}}, {"R", {"R programming", "RStudio"}},
    {"Flutter", {"flutter"}}, {"React Native", {"react native"}}, {"Android", {"android"}}, {"iOS", {"iOS"}},
    {"Svelte", {"svelte"}}, {"Express", {"Express.js", "ExpressJS"}}, {"Laravel", {"laravel"}}, {"Hibernate", {"hibernate"}},
    {"Tailwind", {"tailwind"}}, {"jQuery", {"jquery"}}, {"Redux", {"redux"}}, {"WebSockets", {"websocket", "websockets"}},
    {"WebAssembly", {"webassembly", "wasm"}}, {"Protobuf", {"protobuf", "protocol buffers"}}, {"OAuth", {"oauth"}},
    {"RabbitMQ", {"rabbitmq"}}, {"Airflow", {"airflow"}}, {"dbt", {"dbt"}}, {"Tableau", {"tableau"}}, {"Power BI", {"power bi", "powerbi"}},
    {"Jupyter", {"jupyter"}}, {"Matplotlib", {"matplotlib"}}, {"Keras", {"keras"}}, {"XGBoost", {"xgboost"}},
    {"OpenGL", {"opengl"}}, {"Vulkan", {"Vulkan"}}, {"ROS", {"ROS", "ROS2"}}, {"FPGA", {"fpga"}}, {"VHDL", {"vhdl"}},
    {"Qt", {"Qt"}}, {"CMake", {"cmake"}}, {"Bazel", {"bazel"}}, {"Jira", {"jira"}}, {"Figma", {"figma"}},
    {"Postman", {"postman"}}, {"Selenium", {"selenium"}}, {"Cypress", {"Cypress"}}, {"Playwright", {"Playwright"}},
    {"Jest", {"Jest"}}, {"Splunk", {"splunk"}}, {"Datadog", {"datadog"}}, {"Helm", {"Helm"}}, {"Firebase", {"firebase"}},
    {"Canva", {"canva"}}, {"Adobe Creative Suite", {"adobe creative suite", "adobe creative cloud", "photoshop", "illustrator", "indesign"}},
    {"Salesforce", {"salesforce"}}, {"SAP", {"SAP"}},
    // broader areas
    {"cloud", {"cloud infrastructure", "cloud computing", "cloud services", "cloud platforms", "cloud-native", "cloud native"}},
    {"DevOps", {"devops"}}, {"mobile development", {"mobile development", "mobile apps", "mobile applications"}},
    {"web development", {"web development", "web applications", "web apps", "frontend", "front-end", "front end"}},
    {"data science", {"data science"}}, {"statistics", {"statistics", "statistical"}},
    {"data analysis", {"data analysis", "data analytics", "data-analysis"}},
    {"optimization", {"linear programming", "nonlinear optimization", "convex optimization", "optimization mathematics"}},
    {"signal processing", {"signal processing"}}, {"robotics", {"robotics"}}, {"simulation", {"simulation", "simulators"}},
    {"fault injection", {"fault injection", "fault-injection"}}, {"real-time systems", {"real-time software", "real-time systems", "rtos"}},
    {"code review", {"code review", "code reviews"}}, {"observability", {"observability", "telemetry"}},
    {"social media", {"social media"}}, {"SEO", {"SEO"}},
};

bool term_char(unsigned char c) { return isalnum(c) || c >= 0x80; }

// Is `term` in `hay` as a whole term (not inside a longer word)?
bool has_term(const std::string &hay, const std::string &term) {
    bool ends_in_letter = term_char((unsigned char)term.back());
    for (size_t pos = hay.find(term); pos != std::string::npos; pos = hay.find(term, pos + 1)) {
        bool left_ok = pos == 0 || !term_char((unsigned char)hay[pos - 1]);
        if (left_ok && pos > 0 && (hay[pos - 1] == '.' || hay[pos - 1] == '-') && term.size() <= 2) left_ok = false;
        size_t end = pos + term.size();
        bool right_ok = end >= hay.size() || !term_char((unsigned char)hay[end]);
        // "C" must not match the C in "C++" or "C#", "Java" must not match "Java-like"... keep it simple:
        if (right_ok && ends_in_letter && end < hay.size() && (hay[end] == '+' || hay[end] == '#')) right_ok = false;
        if (right_ok && term.size() <= 2 && end < hay.size() && hay[end] == '-') right_ok = false;       // "C-level"
        if (left_ok && right_ok) return true;
    }
    return false;
}

std::string job_id_for(const std::string &title, const std::string &company, const std::string &text) {
    uint64_t h = 1469598103934665603ull;
    for (const std::string *s : {&title, &company, &text}) {
        for (unsigned char c : *s) h = (h ^ c) * 1099511628211ull;
        h = (h ^ 0xFF) * 1099511628211ull;
    }
    char b[20];
    snprintf(b, sizeof(b), "%012llx", (unsigned long long)(h & 0xFFFFFFFFFFFFull));
    return b;
}

uint64_t chunk_id_for(const std::string &job_id, size_t index) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : job_id) h = (h ^ c) * 1099511628211ull;
    h = (h ^ (uint64_t)index) * 1099511628211ull;
    return h & 0x1FFFFFFFFFFFFFull;          // 53 bits: survives a trip through JSON numbers
}

double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// "C++, Java, Python, or JavaScript": any one of the named skills is enough.
bool is_any_of(const std::string &line) {
    std::string l = " " + lower(line) + " ";
    return has_any(l, {" or ", "/or ", "one or more", "such as", "e.g.", "any of", "at least one"});
}

bool is_soft(const std::string &line) {
    std::string l = lower(line);
    // A short line about how somebody works. In a long line these words sit next to what is really asked for.
    if (content_words(line) <= 20 &&
        has_any(l, {"curiosity", "curious", "humility", "grit,", "grit and", "initiative", "work ethic", "motivated", "enthusias", "positive attitude",
                    "willingness", "eager", "adaptab", "adapt quickly", "time management", "organizational skills", "problem-solving",
                    "problem solving", "problem solver", "ownership", "proactive", "detail-oriented", "detail oriented", "learn quickly",
                    "learning quickly", "fast learner", "quick learner", "multitask", "multi-task", "thrive", "collaborative",
                    "team environment", "team setting", "team-oriented", "work in teams", "critical thinking", "critical-thinking"}))
        return true;
    return has_any(l, {"returning to school", "return to school", "communicat", "interpersonal", "team player",
                       "self-starter", "self starter", "passion", "eager to learn", "willing to", "attention to detail",
                       "work independently", "fast-paced", "fast paced", "authorized to work", "available to work",
                       "available for", "must be able to", "must be enrolled", "legally", "in english", "english skills",
                       "english proficiency", "fluent in", "fluency", "spoken and written", "written and spoken"});
}

// "Enrolled in a degree in Computer Science, Data Science, or ..." lists fields of study,
// not skills to tick off. Such a line is scored on meaning alone.
bool is_degree_line(const std::string &line) {
    std::string l = lower(line);
    bool degree = has_any(l, {"degree", "enrolled", "majoring", "pursuing a", "program in", "bachelor", "master's", "phd", "b.s.", "m.s."});
    bool study = has_any(l, {"computer science", "engineering", "related field", "related technical", "majors", "university", "program"});
    return degree && study;
}

// Having one skill can prove a broader one: a resume that lists SQL has worked with databases.
void add_implied(std::set<std::string> &have) {
    struct Rule { const char *broad; std::initializer_list<const char *> proof; };
    static const Rule rules[] = {
        {"databases", {"SQL", "PostgreSQL", "MySQL", "SQLite", "MongoDB", "Redis", "DynamoDB", "Cassandra", "NoSQL", "Snowflake", "BigQuery"}},
        {"machine learning", {"PyTorch", "TensorFlow", "scikit-learn", "deep learning", "LLMs", "NLP", "computer vision"}},
        {"deep learning", {"PyTorch", "TensorFlow", "Keras", "LLMs"}},
        {"algorithms", {"data structures"}},                  // one subject: no course teaches one without the other
        {"APIs", {"REST", "gRPC", "GraphQL"}},
        {"testing", {"JUnit", "pytest"}},
        {"object-oriented", {"Java", "C++", "C#", "Kotlin", "Swift"}},
        {"NoSQL", {"MongoDB", "DynamoDB", "Cassandra", "Redis"}},
        {"CI/CD", {"GitHub Actions", "Jenkins"}},
        {"inference", {"LLMs", "CUDA", "TensorRT", "ONNX"}},
        {"cloud", {"AWS", "Azure", "GCP", "EC2", "S3", "Lambda"}},
        {"web development", {"React", "Angular", "Vue", "Next.js", "HTML", "CSS", "JavaScript", "TypeScript"}},
        {"mobile development", {"Android", "iOS", "Flutter", "React Native", "Swift", "Kotlin"}},
        {"DevOps", {"Docker", "Kubernetes", "Terraform", "Ansible", "Jenkins", "CI/CD"}},
        {"data analysis", {"Pandas", "Tableau", "Power BI", "Excel", "data science"}},
        {"real-time systems", {"embedded"}},
        {"GPU", {"CUDA"}},
    };
    for (const Rule &r : rules)
        for (const char *p : r.proof)
            if (have.count(p)) { have.insert(r.broad); break; }
}

// Phrases that hold a skill's word and mean something else: "networking events" is not networking, a "security
// clearance" is not security. They are blanked out before the lexicon looks. All were found in real postings.
const char *const FALSE_FRIENDS[] = {
    "networking event", "networking opportunit", "networking with", "networking session", "networking and mentor",
    "networking, and mentor", "networking:", "opportunities for networking", "social and networking", "and networking events",
    "security clearance", "secret security", "social security", "security number", "security investigation",
    "physical security", "job security", "security deposit", "statistical inference", "adobe analytics", "adobe launch",
    "adobe workspace", "adobe clickstream", "adobe experience", "github copilot",
};

// Words every posting uses and no resume is "missing": the verbs and adjectives of job-speak, degree words.
const std::set<std::string> &job_speak() {
    static const std::set<std::string> w = {
        "experience", "experienced", "ability", "able", "strong", "skill", "knowledge", "understanding", "familiarity",
        "familiar", "working", "work", "including", "include", "related", "using", "used", "use", "well", "good",
        "excellent", "demonstrated", "demonstrate", "proven", "required", "preferred", "plus", "team", "role", "intern",
        "internship", "position", "candidate", "student", "basic", "solid", "new", "various", "multiple", "across",
        "within", "through", "year", "minimum", "effectively", "efficiently", "quickly", "highly", "develop", "developing",
        "development", "support", "help", "ensure", "provide", "perform", "participate", "contribute", "assist", "learn",
        "learning", "apply", "build", "building", "create", "write", "writing", "implement", "passion", "passionate",
        "interest", "interested", "desire", "willing", "willingness", "eager", "motivated", "great", "high", "level",
        "area", "field", "project", "task", "assigned", "complete", "identify", "outline", "account", "communicate",
        "collaborate", "environment", "opportunity", "company", "business", "need", "want", "like", "make", "take",
        "time", "degree", "bachelor", "master", "pursuing", "enrolled", "university", "college", "program", "computer",
        "science", "engineering", "engineer", "technical", "technology", "relevant", "similar", "equivalent", "currently",
        "current", "should", "would", "could", "also", "more", "most", "least", "about", "what", "when", "where", "which",
        "while", "who", "how", "all", "any", "both", "each", "few", "some", "one", "two", "three", "being", "have",
        "having", "does", "done", "over", "under", "between", "after", "before", "during", "per", "via", "etc", "e.g",
        "ideal", "ideally", "preferably", "prior", "previous", "hands-on", "hands", "exposure", "proficiency", "proficient",
        "understand", "capable", "comfortable", "day", "week", "month", "summer", "fall", "spring", "people", "others",
        "tool", "member", "part", "based", "key", "best", "practice", "following", "result", "way", "thing", "very",
        "you'll", "we're", "you", "your", "our", "their", "them", "they", "this", "that", "these", "those", "there",
        // soft skills and the furniture of a posting: never a keyword somebody is "missing"
        "verbal", "written", "oral", "interpersonal", "communication", "organizational", "analytical", "problem-solving",
        "detail", "detail-oriented", "professional", "effective", "clear", "collaborative", "self-motivated", "hardworking",
        "team-oriented", "fast-paced", "dynamic", "creative", "innovative", "curious", "flexible", "reliable", "positive",
        "attitude", "mindset", "ethic", "self-starter", "job", "description", "function", "essential", "duty",
        "responsibility", "requirement", "qualification", "office", "location", "city", "manager", "director", "leader",
        "leadership", "mentor", "mentorship", "cohort", "employee", "issue", "point", "right", "now", "today", "world",
        "real-world", "unique", "dedicated", "wider", "external", "internal", "senior", "junior", "staff", "department",
        "organization", "group", "division", "unit", "site", "campus", "headquarters", "hq", "remote", "hybrid", "onsite",
        // the page showed these as "missing keywords" in December 2026; none of them is one
        "english", "fluent", "fluency", "language", "entrepreneurial", "proactive", "resourceful", "driven", "ambitious",
        "enthusiastic", "energetic", "in-depth", "concept", "fundamental", "basics", "trend", "stakeholder", "accountability",
        "judgment", "recommendation", "finding", "insight", "initiative", "nature", "aspect", "ownership", "impactful",
        // hiring, law, pay and school words: they sit in lines that slipped past is_filler
        "hiring", "hire", "employment", "employer", "equal", "privacy", "policy", "diploma", "school", "graduate",
        "graduation", "undergrad", "undergraduate", "coursework", "semester", "subject", "accredited", "institution",
        "institute", "academic", "extracurricular", "talent", "community", "career", "salary", "compensation", "benefit",
        "legal", "law", "lawful", "applicable", "authorization", "sponsorship", "immigration", "citizen", "citizenship",
        "veteran", "disabled", "disability", "personnel", "inclusion", "inclusive", "diverse", "diversity", "trademark",
        "registered", "accommodation", "eligibility", "eligible", "applicant", "recruiter", "recruitment", "grade",
        "permanent", "mandatory", "confidential", "confidentiality", "sensitive", "supervision", "health", "motion",
        "finger", "break", "date", "paid", "bonus", "discount", "requisition", "title",
        // vague words: "complex problems", "fresh ideas", "career growth", "constructive feedback"
        "complex", "problem", "solver", "audience", "growth", "feedback", "curiosity", "intellectual", "recent", "lesson",
        "discipline", "teamwork", "perspective", "genuine", "local", "thoughtful", "question", "tomorrow", "brightest",
        "mind", "challenge", "idea", "comprehensive", "constructive", "expertise", "education", "presentation", "future",
        "personal", "uniqueness", "celebrate", "enthusiasm", "methodical", "knowledgeable", "learner", "empowered",
        "articulate", "competence", "competency", "innovation", "otherwise", "themselves", "everywhere", "status", "quo",
        "practical", "solution", "activity", "success", "step", "norm", "cost", "resolution", "discretion", "manner",
        "metric", "topic", "characteristic", "specifics", "ethics", "ability", "summary", "overview", "importance",
        "advantage", "excellence", "dedication", "commitment", "motivation", "appreciation", "achievement", "accomplishment",
        "professionalism", "integrity", "excitement", "confident", "responsive", "adaptable", "accountable", "respected",
        "productive", "relentless", "energized", "difficult", "significant", "extensive", "specialized", "designated",
        "anticipated", "guaranteed", "acceptable", "desirable", "beneficial", "recommended", "demonstrable",
        // places
        "canada", "america", "american", "north", "south", "london", "california", "chicago", "seattle", "kingdom",
        "texas", "boston", "austin", "toronto", "europe", "asia", "india", "china", "germany", "mexico", "linkedin",
        "stem", "gpa", "ged", "eecs", "ece",
        // more of the same, from a second read of what the real list produced
        "below", "outlined", "resume", "anywhere", "else", "posted", "please", "login", "application", "selves", "authentic",
        "path", "forward", "period", "long", "physical", "exertion", "light", "standard", "criminal", "history", "guideline",
        "term", "concern", "obstacle", "ambiguity", "core", "four", "five", "six", "seven", "eight", "nine", "ten", "yes",
        "notice", "respect", "culture", "firm", "user", "fast", "back", "length", "doctorate", "recruiting", "federal",
        "consumer", "executive", "associate", "operator", "cutting-edge", "exceptional", "individual", "contributor",
        "los", "angeles", "county", "usd", "nasdaq", "colorado", "wisconsin", "florida", "virginia", "washington", "oregon",
        "arizona", "georgia", "ohio", "michigan", "illinois", "massachusetts", "pennsylvania", "carolina", "minnesota",
        "utah", "maryland", "indiana", "tennessee", "missouri", "jersey", "ontario", "quebec", "vancouver", "montreal",
        "insatiable", "impulse", "transformative", "potential", "era", "behind", "readiness",
        // sizes and rankings: "broader AI community" showed up as the keyword "broader ai"
        "broader", "broad", "bigger", "deeper", "larger", "better", "greater", "greatest", "superior", "important",
        "particular", "above", "listed", "workplace", "tuesday", "monday", "wednesday", "thursday", "friday",
    };
    return w;
}

// Verbs a requirement opens with or strings together ("design, build and test ..."). A phrase stops at one.
const std::set<std::string> &job_verbs() {
    static const std::set<std::string> w = {
        "collaborate", "integrate", "translate", "read", "explore", "analyze", "analyse", "assess", "answer", "deliver",
        "maintain", "design", "test", "debug", "document", "present", "research", "lead", "manage", "drive", "own", "define",
        "evaluate", "optimize", "improve", "automate", "deploy", "monitor", "troubleshoot", "investigate", "conduct",
        "prepare", "generate", "review", "gather", "track", "report", "solve", "execute", "plan", "coordinate", "run",
        "ship", "push", "ramp", "partner", "engage", "handle", "follow", "meet", "bring", "join", "seek", "look", "show",
        "enable", "leverage", "utilize", "operate", "configure", "install", "update", "extend", "enhance", "refine",
        "prototype", "validate", "verify", "measure", "compare", "study", "discover", "propose", "summarize", "share",
        "explain", "interpret", "organize", "prioritize", "adapt", "thrive", "grow", "gain", "become", "receive", "obtain",
        "comply", "adhere", "attend", "travel", "commit", "start", "begin", "finish", "continue", "remain", "keep", "allow",
        "require", "expect", "offer", "love", "enjoy", "care", "think", "know", "feel", "find", "see", "come", "go",
        "discuss", "compile", "accomplish", "match", "resolve", "excite", "connect", "change", "print", "move", "ask",
        "locate", "place", "turn", "call", "tell", "say", "put", "set", "let", "try", "hold", "play", "pay", "send", "serve",
        "spend", "stand", "stay", "stop", "talk", "walk", "watch", "win", "wish", "add", "act", "aim", "align", "appear",
        "approach", "arrange", "assign", "attach", "base", "believe", "belong", "carry", "choose", "close", "collect",
        "combine", "consider", "consist", "contact", "contain", "cover", "decide", "depend", "describe", "determine",
        "embed", "employ", "encourage", "establish", "exceed", "exist", "experience", "expose", "focus", "form", "foster",
        "guide", "happen", "host", "impact", "inform", "interact", "involve", "launch", "live", "manage", "mentor", "need",
        "note", "open", "pair", "pass", "pick", "produce", "promote", "protect", "prove", "pursue", "raise", "reach",
        "realize", "recognize", "reduce", "reflect", "relate", "rely", "represent", "request", "respond", "return", "reward",
        "round", "scale", "select", "shape", "speak", "submit", "succeed", "suggest", "supply", "tackle", "tailor", "train",
        "transform", "treat", "unlock", "value", "view", "visit", "vary", "welcome", "accelerate", "advance", "afford",
        "built", "made", "done", "given", "taken", "known", "shown", "led", "held", "kept", "met", "ran", "sent", "wrote",
    };
    return w;
}

// A word as the sets above hold it: lower case, without a plural s or a verb ending.
std::string plain(std::string w) {
    w = lower(w);
    while (!w.empty() && !isalnum((unsigned char)w.back()) && (unsigned char)w.back() < 0x80 && w.back() != '+' && w.back() != '#') w.pop_back();
    size_t ap = w.find('\'');
    if (ap != std::string::npos) w.resize(ap);
    return w;
}
bool is_verb(const std::string &w) {
    if (job_verbs().count(w)) return true;
    // "-ing" words are verbs here ("addressing client needs", "helping reconcile") unless they are a field's name.
    static const std::set<std::string> ing_nouns = {
        "testing", "computing", "learning", "modeling", "modelling", "networking", "processing", "programming", "engineering",
        "manufacturing", "marketing", "accounting", "banking", "trading", "training", "scripting", "prototyping", "debugging",
        "monitoring", "logging", "caching", "routing", "rendering", "scheduling", "profiling", "tuning", "mining", "pricing",
        "forecasting", "reporting", "planning", "branding", "advertising", "packaging", "tooling", "licensing", "billing",
        "streaming", "threading", "hashing", "parsing", "indexing", "clustering", "labeling", "sampling", "sensing", "imaging",
        "welding", "machining", "casting", "molding", "painting", "drafting", "surveying", "nursing", "teaching", "coaching",
        "writing", "reading", "listening", "speaking", "lighting", "housing", "building", "funding", "staffing", "hiring",
        "onboarding", "sourcing", "purchasing", "shipping", "receiving", "warehousing", "merchandising", "underwriting",
        "bookkeeping", "auditing", "consulting", "recruiting", "fundraising", "storytelling", "troubleshooting", "benchmarking",
        "multithreading", "multiprocessing", "fine-tuning", "pre-training", "post-training", "finetuning", "pretraining",
    };
    if (w.size() > 5 && w.compare(w.size() - 3, 3, "ing") == 0 && !ing_nouns.count(w)) return true;
    for (const char *end : {"ing", "es", "ed", "s", "e"}) {      // designing, optimizes, solved, runs, leverage
        size_t n = strlen(end);
        if (w.size() > n + 2 && w.compare(w.size() - n, n, end) == 0) {
            std::string stem = w.substr(0, w.size() - n);
            if (job_verbs().count(stem) || job_verbs().count(stem + "e")) return true;
            if (stem.size() > 2 && stem[stem.size() - 1] == stem[stem.size() - 2] && job_verbs().count(stem.substr(0, stem.size() - 1))) return true;
        }
    }
    return false;
}

// A lower-case word that can stand alone as a keyword: the name of a field.
bool is_field(const std::string &w) {
    static const std::set<std::string> fields = {
        "finance", "marketing", "accounting", "chemistry", "automation", "authentication", "cybersecurity", "aerospace",
        "microservices", "containerization", "virtualization", "quantization", "tokenization", "probability", "calculus",
        "algebra", "concurrency", "encryption", "derivatives", "semiconductors", "observability", "parallelism",
        "multithreading", "biotechnology", "neuroscience", "propulsion", "avionics", "serialization", "orchestration",
    };
    if (fields.count(w)) return true;
    for (const char *end : {"ics", "ology", "graphy", "metry", "ware"}) {
        size_t n = strlen(end);
        if (w.size() >= n + 4 && w.compare(w.size() - n, n, end) == 0) return true;
    }
    return false;
}

// A line that asks for something a person can have: experience, knowledge, a degree, a skill. Only such a
// line may give a phrase that no second company uses: a benefits line ("monthly pool party"), a culture line
// ("we don't guess") or an office address under a requirements heading reads as a requirement but names none.
bool asks_for_something(const std::string &line) {
    std::string l = " " + lower(line) + " ";
    return has_any(l, {"experience", "knowledge", "proficien", "familiar", "understanding", "degree", "background in",
                       "skill", "ability to", "able to", "expertise", "coursework", "major in", "majoring", "pursuing",
                       "certif", "years of", "hands-on", "hands on", "exposure to", "working with", "comfortable with",
                       "strong in", "fluency with", "track record", "knowledgeable", "competen", "grasp of", "studying"});
}

// Words that keep a phrase only one company uses off a card: the ends of "don't" and "isn't" once the apostrophe
// is gone, the parts of a street address, and what an office offers rather than what a job asks.
bool junk_phrase(const std::string &phrase) {
    static const std::set<std::string> junk = {
        "don", "won", "isn", "aren", "doesn", "didn", "couldn", "wouldn", "shouldn", "haven", "hasn", "wasn", "weren",
        "ll", "ve", "re", "blvd", "boulevard", "street", "st", "ave", "avenue", "road", "rd", "suite", "ste", "drive",
        "dr", "lane", "ln", "pkwy", "parkway", "highway", "hwy", "plaza", "pointe", "ct",
        "snacks", "lunch", "lunches", "happy", "heart", "swag", "gym", "festivities",
    };
    std::string w;
    for (size_t i = 0; i <= phrase.size(); i++) {
        char c = i < phrase.size() ? phrase[i] : ' ';
        if (isalnum((unsigned char)c)) w += (char)tolower((unsigned char)c);
        else { if (!w.empty() && junk.count(w)) return true; w.clear(); }
    }
    return false;
}

// "Belgrade, Serbia", "Austin, TX": a place, not a requirement. Two to four words, a comma, every word
// starting with a capital.
bool looks_like_place(const std::string &line) {
    if (line.find(',') == std::string::npos) return false;
    int words = 0;
    bool start = true;
    for (char c : line) {
        if (isspace((unsigned char)c) || c == ',') { start = true; continue; }
        if (start) {
            words++;
            if (!isupper((unsigned char)c)) return false;
            start = false;
        }
    }
    return words >= 2 && words <= 4;
}

// What a requirement line names that the resume does not have, as short phrases, most telling first:
// "research papers", "vulnerability management", "unit tests". A phrase is a run of content words; it ends at a
// comma, a small word ("of", "with"), a verb, or a word of job-speak ("experience", "strong"). It counts as
// missing when one of its words is not in the resume. `resume` holds the resume's words as keyword_tokens
// writes them. A word is telling when few job posts use it; with only a handful of jobs loaded there is
// nothing to count, and longer phrases go first. With even_if_present, phrases the resume has are kept too.
std::vector<std::string> missing_terms(const std::string &line_in, const std::set<std::string> &resume, const Bm25Index &index,
                                       bool even_if_present, const std::string &company = "",
                                       const std::unordered_set<std::string> *ordinary = nullptr) {
    std::set<std::string> own_name;                            // the company's own name is not a keyword
    for (const std::string &w : keyword_tokens(company)) own_name.insert(w);
    static const std::set<std::string> small = {
        "a", "an", "and", "or", "the", "of", "in", "on", "at", "to", "for", "with", "by", "as", "from", "into", "is", "are",
        "be", "been", "it", "its", "that", "this", "these", "those", "will", "can", "may", "must", "not", "no", "but", "if",
        "than", "then", "so", "such", "like", "via", "per", "we", "us", "i", "he", "she", "who", "whom", "whose", "out",
        "up", "down", "off", "about", "around", "toward", "towards", "against", "among", "without", "within", "across",
        "through", "throughout", "during", "including", "includes", "etc", "eg", "ie", "e.g", "i.e", "vs", "plus", "well",
        "either", "both", "all", "any", "each", "every", "other", "another", "more", "most", "less", "least", "very",
        "also", "just", "only", "even", "still", "yet", "too", "how", "why", "when", "where", "what",
        "which", "while", "after", "before", "over", "under", "between", "our", "your", "their", "his", "her", "my", "you",
        "they", "them", "have", "has", "had", "do", "does", "did", "should", "would", "could", "one", "two", "three",
        "was", "were", "am", "because", "depending", "however", "whether", "although", "though", "since", "unless", "until", "once", "upon",
        "according", "due", "regarding", "given", "there", "here", "own", "real", "range", "variety", "majority", "lot",
        "lots", "kind", "type", "sort", "number", "amount", "bonus", "nice", "first", "second", "third", "last", "next",
        "many", "much", "several", "certain", "different", "same", "whole", "full", "entire", "general", "specific",
        "overall", "additional", "together", "alongside", "ever", "never", "always", "often", "sometimes", "something",
        "anything", "everything", "someone", "anyone", "everyone", "nothing", "ourselves", "yourself", "itself",
        "january", "february", "march", "april", "june", "july", "august", "september", "october", "november", "december",
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "u.s", "usa", "united", "states",
        "bs", "ba", "ms", "b.s", "b.a", "m.s", "m.a", "bsc", "msc", "phd", "ph.d", "mba", "vp", "ceo", "cto", "cfo", "coo",
        "hr", "us", "uk", "eu", "nyc", "sf", "la", "dc", "inc", "llc", "ltd", "co", "corp", "new", "york", "san", "francisco",
    };
    std::string line = line_in;
    for (size_t p; (p = line.find("\xE2\x80\x99")) != std::string::npos;) line.replace(p, 3, "'");         // curly apostrophe
    for (size_t p; (p = line.find("\xEF\xBB\xBF")) != std::string::npos;) line.erase(p, 3);                // a stray byte-order mark
    for (const char *sign : {"\xE2\x80\x94", "\xE2\x80\x93", "\xE2\x80\x9C", "\xE2\x80\x9D", "\xE2\x80\xA2", "\xC2\xA0"})   // dashes, quotes, bullet
        for (size_t p; (p = line.find(sign)) != std::string::npos;) line.replace(p, strlen(sign), " , ");
    size_t n_docs = index.size();
    std::vector<std::pair<double, std::string>> ranked;
    std::set<std::string> seen;
    std::vector<std::string> run;                              // the words of the phrase being read, as written
    bool at_start = true;                                      // is the next word the first of its sentence?
    std::vector<bool> run_named;                               // per word: written with a capital in mid sentence, or all capitals

    auto close = [&]() {
        while (run.size() > 4) { run.erase(run.begin()); run_named.erase(run_named.begin()); }   // the head of a long run is an adjective pile
        if (run.empty()) return;
        bool named = false;
        for (bool b : run_named) named = named || b;
        std::string text;
        double best = -1;
        bool any_missing = false;
        int common = 0;
        for (const std::string &raw : run) {
            std::string w = plain(raw);
            text += (text.empty() ? "" : " ") + w;
            std::vector<std::string> keys = keyword_tokens(w);
            bool missing = false;
            for (const std::string &k : keys) if (!resume.count(k)) missing = true;
            if (keys.empty()) continue;
            double rarity = 1;
            if (n_docs >= 50) {
                int df = 0;
                for (const std::string &k : keys) df = std::max(df, index.doc_count(k));
                if (df * 5 > (int)n_docs) common++;            // in every fifth post
                rarity = log((n_docs + 1.0) / (df + 1.0));
            }
            if (missing) { any_missing = true; best = std::max(best, rarity); }
            else if (even_if_present) best = std::max(best, rarity);
        }
        bool ok = (any_missing || even_if_present) && best > 0 && text.size() >= (named ? 2u : 5u) && text.size() <= 40 && common < (int)run.size();
        // One word alone is a keyword only when it is a name (a tool, a product: "Redshift") or a rare long
        // word ("tokenization"). Plain words on their own ("delivery", "perspectives") say nothing.
        // With the real list loaded that second kind was mostly noise ("festivities", "permitted", "arguments"),
        // so there a plain word has to look like a field: statistics, cryptography, firmware, tokenization.
        if (ok && run.size() == 1) ok = (named && text.size() >= 3) || (n_docs < 50 ? text.size() >= 9 : is_field(text));
        if (ok && seen.insert(text).second)
            ranked.push_back({best + 0.4 * (run.size() > 1) + 0.6 * named + (double)text.size() / 1000, text});
        run.clear();
        run_named.clear();
    };

    size_t i = 0;
    while (i <= line.size()) {
        unsigned char c = i < line.size() ? (unsigned char)line[i] : ' ';
        if (isalnum(c) || c >= 0x80 || c == '+' || c == '#' || c == '\'' || c == '-' || c == '/' || (c == '.' && i + 1 < line.size() && isalnum((unsigned char)line[i + 1]))) {
            size_t j = i;
            while (j < line.size()) {
                unsigned char d = (unsigned char)line[j];
                if (!(isalnum(d) || d >= 0x80 || d == '+' || d == '#' || d == '\'' || d == '-' || d == '/' || (d == '.' && j + 1 < line.size() && isalnum((unsigned char)line[j + 1])))) break;
                j++;
            }
            std::string raw = line.substr(i, j - i), w = plain(raw);
            bool digits = false;
            for (unsigned char d : w) digits = digits || isdigit(d);
            bool adverb = w.size() > 4 && w.compare(w.size() - 2, 2, "ly") == 0;
            std::string one = w;                               // the singular: duties -> duty, norms -> norm
            if (one.size() > 4 && one.compare(one.size() - 3, 3, "ies") == 0) one.replace(one.size() - 3, 3, "y");
            else if (one.size() > 4 && one.back() == 's' && one[one.size() - 2] != 's') one.pop_back();
            bool upper_first = isupper((unsigned char)raw[0]), all_upper = raw.size() >= 2;
            for (unsigned char d : raw) if (islower(d)) all_upper = false;
            bool own = false;
            for (const std::string &k : keyword_tokens(w)) own = own || own_name.count(k);
            // A capital in mid sentence marks a name ("Tableau"), unless the postings also write the word in
            // lower case: then it is an ordinary word that opened a list item ("Back", "Culture").
            bool name = all_upper || (upper_first && !at_start && !(ordinary && ordinary->count(w)));
            if (w.empty() || digits || adverb || own || small.count(w) || job_speak().count(w) || job_speak().count(one) || is_verb(w)) close();
            else { run.push_back(raw); run_named.push_back(name); }
            at_start = false;
            i = j;
        } else {
            if (c != ' ' && c != '\t') close();                // a comma, a bracket, a colon: the phrase is over
            if (c == '.' || c == '!' || c == '?' || c == ':' || c == ';' || c == '(' || c == '\n') at_start = true;
            i++;
        }
    }
    close();
    std::stable_sort(ranked.begin(), ranked.end(),
                     [](const std::pair<double, std::string> &a, const std::pair<double, std::string> &b) { return a.first > b.first; });
    std::vector<std::string> out;
    for (const auto &r : ranked) out.push_back(r.second);
    return out;
}

}  // namespace

std::vector<TextChunk> split_resume(const std::string &text) { return split_text(text, false); }
std::vector<TextChunk> split_job(const std::string &text) { return split_text(text, true); }

std::vector<std::string> words_not_in_resume(const std::string &line, const std::string &resume, const Bm25Index &index) {
    std::set<std::string> have;
    for (const std::string &w : keyword_tokens(resume)) have.insert(w);
    return missing_terms(line, have, index, false);
}

std::vector<std::string> line_phrases(const std::string &line, const Bm25Index &index, const std::string &company,
                                      const std::unordered_set<std::string> *ordinary) {
    return missing_terms(line, {}, index, false, company, ordinary);
}

std::vector<std::string> find_skills(const std::string &text_in) {
    std::string text = text_in, low = lower(text_in);
    for (const char *ff : FALSE_FRIENDS) {
        size_t n = strlen(ff);
        for (size_t at = low.find(ff); at != std::string::npos; at = low.find(ff, at + n))
            for (size_t i = at; i < at + n; i++) low[i] = text[i] = ' ';
    }
    // "GitHub Actions" is its own skill (a CI system). The "github" in it is not a sign of Git: a post that asks for
    // "CI/CD pipelines (e.g., GitHub Actions)" was counted as met by a resume that only lists Git. So "github" is
    // looked for with "github actions" taken out.
    std::string low_no_actions = low;
    {
        static const char inside[] = "github actions";
        size_t n = sizeof(inside) - 1;
        for (size_t at = low_no_actions.find(inside); at != std::string::npos; at = low_no_actions.find(inside, at + n))
            for (size_t i = at; i < at + n; i++) low_no_actions[i] = ' ';
    }
    std::vector<std::string> out;
    for (const Skill &s : SKILLS) {
        bool found = false;
        for (const char *a : s.aliases) {
            bool has_upper = false;
            for (const char *p = a; *p; p++) if (isupper((unsigned char)*p)) has_upper = true;
            if (strcmp(a, "github") == 0) { if (has_term(low_no_actions, a)) { found = true; break; } continue; }
            if (has_upper ? has_term(text, a) : has_term(low, a)) { found = true; break; }
        }
        if (found && std::find(out.begin(), out.end(), s.name) == out.end()) out.push_back(s.name);
    }
    return out;
}

// ---------------------------------------------------------------- embedding with the cache

std::vector<SharedVec> Matcher::embed_shared(const std::vector<std::string> &texts, size_t *hits, size_t *misses,
                                             long *tokens) {
    std::vector<SharedVec> out(texts.size());
    std::vector<size_t> todo;
    for (size_t i = 0; i < texts.size(); i++) {
        out[i] = cache_.get(texts[i]);
        if (!out[i]) todo.push_back(i);
    }
    if (hits) *hits += texts.size() - todo.size();
    if (misses) *misses += todo.size();

    if (batch_ && !todo.empty()) {                          // GPU: tokenize here, run them all together there
        std::vector<std::vector<int>> ids;
        long n_tok = 0;
        for (size_t i : todo) {
            ids.push_back(enc_.tok.encode(texts[i], enc_.max_tokens));
            n_tok += (long)ids.back().size();
        }
        std::vector<std::vector<float>> vecs = batch_->embed_batch(ids);
        for (size_t k = 0; k < todo.size(); k++) out[todo[k]] = cache_.put(texts[todo[k]], std::move(vecs[k]));
        if (tokens) *tokens += n_tok;
        return out;
    }

    // The encoder keeps no shared state, so several threads can run it at once.
    std::vector<std::vector<float>> fresh(todo.size());
    std::atomic<size_t> next{0};
    std::atomic<long> tok{0};
    auto work = [&]() {
        for (size_t k = next++; k < todo.size(); k = next++) {
            int n = 0;
            fresh[k] = enc_.embed(texts[todo[k]], &n);
            tok += n;
        }
    };
    unsigned hw = std::thread::hardware_concurrency();
    size_t n_threads = std::min<size_t>(todo.size(), std::min<unsigned>(hw ? hw : 2, 8));
    std::vector<std::thread> pool;
    for (size_t t = 1; t < n_threads; t++) pool.emplace_back(work);
    if (!todo.empty()) work();
    for (std::thread &t : pool) t.join();

    for (size_t k = 0; k < todo.size(); k++) out[todo[k]] = cache_.put(texts[todo[k]], std::move(fresh[k]));
    if (tokens) *tokens += tok.load();
    return out;
}

std::vector<std::vector<float>> Matcher::embed_all(const std::vector<std::string> &texts, size_t *hits, size_t *misses,
                                                   long *tokens) {
    std::vector<SharedVec> shared = embed_shared(texts, hits, misses, tokens);
    std::vector<std::vector<float>> out(shared.size());
    for (size_t i = 0; i < shared.size(); i++) out[i] = *shared[i];
    return out;
}

// ---------------------------------------------------------------- jobs

// Everything a job list says about a post, apart from what the engine works out itself.
static bool same_meta(const JobMeta &a, const JobMeta &b) {
    return a.location == b.location && a.source == b.source && a.category == b.category && a.posted == b.posted &&
           a.fetched == b.fetched && a.no_sponsorship == b.no_sponsorship && a.citizen_only == b.citizen_only &&
           a.title_only == b.title_only && a.regions == b.regions && a.remote == b.remote && a.levels == b.levels &&
           a.grad_from == b.grad_from && a.grad_to == b.grad_to && a.size == b.size && a.facts == b.facts;
}

bool Matcher::add_job(const std::string &title, const std::string &company, const std::string &url,
                      const std::string &text, Job &out, std::string &err, const JobMeta &meta) {
    if (trim(title).empty()) { err = "title is required"; return false; }
    if (trim(text).empty()) { err = "text is required"; return false; }
    if (text.size() > MAX_JOB_TEXT) { err = "job text is too long (limit " + std::to_string(MAX_JOB_TEXT) + " characters)"; return false; }
    if (title.size() > 300 || company.size() > 300 || url.size() > 1000) { err = "title, company or url is too long"; return false; }
    if (meta.location.size() > 300 || meta.source.size() > 100 || meta.category.size() > 40) { err = "location, source or category is too long"; return false; }

    std::vector<TextChunk> chunks = split_job(text);
    if (chunks.empty()) { err = "could not find any sentences in the job text"; return false; }

    // If the post has no recognisable Requirements/Responsibilities sections,
    // score against everything that is not boilerplate.
    bool labelled = false;
    for (const TextChunk &c : chunks)
        if (!c.rules_only && (c.kind == Kind::Required || c.kind == Kind::Preferred || c.kind == Kind::Responsibility)) labelled = true;

    Job job;
    job.title = trim(title);
    job.company = trim(company);
    job.url = trim(url);
    job.text = text;
    job.meta = meta;
    job.meta.location = trim(meta.location);
    job.meta.source = trim(meta.source);
    job.meta.category = lower(trim(meta.category));
    job.id = job_id_for(job.title, job.company, text);

    // The id is a hash of the title, company and text, so a job that is already here under this id reads
    // the same and would embed the same. A list that is loaded again every few hours is mostly such jobs:
    // doing them over would build a second copy of each before the first is let go.
    {
        std::lock_guard<std::mutex> g(mu_);
        for (std::shared_ptr<const Job> &have : jobs_) {
            if (have->id != job.id || have->title != job.title || have->company != job.company || have->text != job.text) continue;
            if (have->url != job.url || !same_meta(have->meta, job.meta)) {      // only the facts around it changed
                Job next = *have;                                                // lines and vectors are shared, not redone
                next.url = job.url;
                bool incomplete = next.meta.incomplete;                          // worked out from the text, which is the same
                next.meta = job.meta;
                next.meta.incomplete = incomplete;
                have = std::make_shared<const Job>(std::move(next));
                save_file();
            }
            out = *have;
            return true;
        }
    }

    std::vector<std::string> texts;
    for (const TextChunk &c : chunks) texts.push_back(c.text);
    std::vector<SharedVec> vecs = embed_shared(texts);       // shared with the cache: one copy in memory

    std::vector<StoredPoint> points;
    for (size_t i = 0; i < chunks.size(); i++) {
        JobChunk jc;
        jc.id = chunk_id_for(job.id, i);
        jc.text = chunks[i].text;
        jc.kind = chunks[i].kind;
        jc.vec = vecs[i];
        jc.skills = find_skills(jc.text);
        jc.must = must_have_of(jc.text, !jc.skills.empty());
        jc.years = years_in(jc.text);
        jc.demanded = jc.kind == Kind::Required || says_required(jc.text);
        jc.rules_only = chunks[i].rules_only;
        bool scored = labelled ? (jc.kind != Kind::Other && jc.kind != Kind::Boilerplate) : (jc.kind != Kind::Boilerplate);
        if (!scored && jc.kind == Kind::Other) jc.kind = Kind::Boilerplate;      // intro text outside the sections
        if (scored && !jc.rules_only) { job.n_scored++; points.emplace_back(jc.id, job.id, jc.vec); }
        job.chunks.push_back(std::move(jc));
    }
    if (job.n_scored == 0) { err = "the job text has no requirements to score (only boilerplate was found)"; return false; }
    // No qualifications section and only a few lines: the intro paragraph of a page, not a description to score.
    bool has_quals = false;
    for (const TextChunk &c : chunks) if (!c.rules_only && (c.kind == Kind::Required || c.kind == Kind::Preferred)) has_quals = true;
    job.meta.incomplete = !job.meta.title_only && !has_quals && job.n_scored < 8;

    {
        std::lock_guard<std::mutex> g(mu_);
        bool replacing = false;
        for (const auto &j : jobs_) if (j->id == job.id) replacing = true;
        if (!replacing && (int)jobs_.size() >= MAX_JOBS) { err = "job limit reached (" + std::to_string(MAX_JOBS) + ")"; return false; }
    }
    std::string serr;
    store_.remove_job(job.id, serr);                       // replacing: clear the old vectors first
    if (!store_.upsert(points, serr)) { err = "vector store: " + serr; return false; }

    out = job;
    {
        std::lock_guard<std::mutex> g(mu_);
        jobs_.erase(std::remove_if(jobs_.begin(), jobs_.end(), [&](const std::shared_ptr<const Job> &j) { return j->id == job.id; }),
                    jobs_.end());
        // The keyword index reads what scoring reads: the title and the lines that count.
        std::string doc = job.title;
        for (const JobChunk &c : job.chunks)
            if (c.kind != Kind::Boilerplate && !c.rules_only) doc += "\n" + c.text;
        keywords_.add(job.id, doc);
        jobs_.push_back(std::make_shared<const Job>(std::move(job)));
        phrases_stale_ = true;
        save_file();
    }
    return true;
}

bool Matcher::remove_job(const std::string &id) {
    {
        std::lock_guard<std::mutex> g(mu_);
        size_t before = jobs_.size();
        jobs_.erase(std::remove_if(jobs_.begin(), jobs_.end(), [&](const std::shared_ptr<const Job> &j) { return j->id == id; }),
                    jobs_.end());
        if (jobs_.size() == before) return false;
        keywords_.remove(id);
        phrases_stale_ = true;
        save_file();
    }
    std::string err;
    store_.remove_job(id, err);
    return true;
}

// How many different companies say each phrase, over every saved job. A real keyword ("unit tests",
// "risk management") turns up at more than one company; a phrase only one post uses ("monthly festivities",
// "forward deployment playbook") is that post's own wording. Rebuilt on the first match after the jobs changed:
// about half a second for 1,400 jobs.
std::shared_ptr<const PhraseTable> Matcher::phrase_table() {
    std::lock_guard<std::mutex> pg(ph_mu_);
    std::vector<std::shared_ptr<const Job>> all;
    {
        std::lock_guard<std::mutex> g(mu_);
        if (!phrases_stale_ && phrases_) return phrases_;
        all = jobs_;
        phrases_stale_ = false;
    }
    auto out = std::make_shared<PhraseTable>();
    // First which words the postings write in lower case: "Back" at the head of a list item is no name.
    std::unordered_map<std::string, int> lower_seen;
    for (const auto &j : all)
        for (const JobChunk &c : j->chunks) {
            if (c.rules_only) continue;
            const std::string &t = c.text;
            for (size_t i = 0; i < t.size();) {
                if (!isalpha((unsigned char)t[i])) { i++; continue; }
                size_t k = i;
                bool low = true;
                while (k < t.size() && (isalnum((unsigned char)t[k]) || t[k] == '-')) { low = low && !isupper((unsigned char)t[k]); k++; }
                if (low && k - i >= 3) lower_seen[t.substr(i, k - i)]++;
                i = k;
            }
        }
    for (const auto &p : lower_seen) if (p.second >= 2) out->ordinary.insert(p.first);
    std::unordered_map<std::string, std::set<std::string>> said;
    for (const auto &j : all) {
        if (j->meta.title_only) continue;
        std::string who = j->company.empty() ? j->id : lower(j->company);
        for (const JobChunk &c : j->chunks) {
            if (c.kind == Kind::Boilerplate || c.rules_only) continue;
            std::lock_guard<std::mutex> g(mu_);                // keywords_ changes under mu_
            for (const std::string &t : line_phrases(c.text, keywords_, j->company + " " + j->meta.location, &out->ordinary)) said[t].insert(who);
        }
    }
    for (const auto &p : said) out->said[p.first] = (int)p.second.size();
    phrases_ = out;
    return phrases_;
}

std::vector<std::shared_ptr<const Job>> Matcher::jobs() {
    std::lock_guard<std::mutex> g(mu_);
    return jobs_;
}

void Matcher::save_file() {                                 // caller holds mu_
    if (file_.empty()) return;
    std::string tmp = file_ + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) return;
        f << "[";
        for (size_t i = 0; i < jobs_.size(); i++) {
            const Job &j = *jobs_[i];
            f << (i ? ",\n" : "\n") << "{\"title\":" << json_string(j.title) << ",\"company\":" << json_string(j.company)
              << ",\"url\":" << json_string(j.url) << ",\"text\":" << json_string(j.text);
            const JobMeta &m = j.meta;                      // only what is set, so a hand-added job's line looks as before
            if (!m.location.empty()) f << ",\"location\":" << json_string(m.location);
            if (!m.source.empty()) f << ",\"source\":" << json_string(m.source);
            if (!m.category.empty()) f << ",\"category\":" << json_string(m.category);
            if (m.posted > 0) f << ",\"posted\":" << m.posted;
            if (m.fetched > 0) f << ",\"fetched\":" << m.fetched;
            if (m.no_sponsorship) f << ",\"no_sponsorship\":true";
            if (m.citizen_only) f << ",\"citizen_only\":true";
            if (m.title_only) f << ",\"title_only\":true";
            if (!m.regions.empty()) f << ",\"regions\":" << json_string(m.regions);
            if (m.remote) f << ",\"remote\":true";
            if (!m.levels.empty()) f << ",\"levels\":" << json_string(m.levels);
            if (m.grad_from > 0) f << ",\"grad_from\":" << m.grad_from;
            if (m.grad_to > 0) f << ",\"grad_to\":" << m.grad_to;
            if (!m.size.empty()) f << ",\"size\":" << json_string(m.size);
            if (m.facts > 0) f << ",\"facts\":" << m.facts;
            f << "}";
        }
        f << "\n]\n";
    }
    rename(tmp.c_str(), file_.c_str());                     // swap in one step: never a half-written file
}

int Matcher::load_file(std::string &err) {
    if (file_.empty()) return 0;
    std::ifstream f(file_, std::ios::binary);
    if (!f) return 0;                                       // no file yet is fine
    std::stringstream ss;
    ss << f.rdbuf();
    Json j;
    if (!json_parse(ss.str(), j, err, 16) || !j.is_array()) {
        if (err.empty()) err = "not a JSON list";
        err = file_ + ": " + err;
        return 0;
    }
    std::string keep = file_;
    file_.clear();                                          // do not rewrite the file once per job while loading
    int n = 0;
    for (const Json &e : j.a) {
        Job out;
        std::string jerr;
        JobMeta meta;
        if (e["location"].is_string()) meta.location = e["location"].s;
        if (e["source"].is_string()) meta.source = e["source"].s;
        if (e["category"].is_string()) meta.category = e["category"].s;
        if (e["posted"].is_number() && e["posted"].n > 0) meta.posted = (long long)e["posted"].n;
        if (e["fetched"].is_number() && e["fetched"].n > 0) meta.fetched = (long long)e["fetched"].n;
        meta.no_sponsorship = e["no_sponsorship"].is_bool() && e["no_sponsorship"].b;
        meta.citizen_only = e["citizen_only"].is_bool() && e["citizen_only"].b;
        meta.title_only = e["title_only"].is_bool() && e["title_only"].b;
        if (e["regions"].is_string()) meta.regions = e["regions"].s;
        meta.remote = e["remote"].is_bool() && e["remote"].b;
        if (e["levels"].is_string()) meta.levels = e["levels"].s;
        if (e["grad_from"].is_number() && e["grad_from"].n > 0) meta.grad_from = (int)e["grad_from"].n;
        if (e["grad_to"].is_number() && e["grad_to"].n > 0) meta.grad_to = (int)e["grad_to"].n;
        if (e["size"].is_string()) meta.size = e["size"].s;
        if (e["facts"].is_number() && e["facts"].n > 0) meta.facts = (int)e["facts"].n;
        if (e["title"].is_string() && e["text"].is_string() &&
            add_job(e["title"].s, e["company"].is_string() ? e["company"].s : "", e["url"].is_string() ? e["url"].s : "",
                    e["text"].s, out, jerr, meta))
            n++;
    }
    file_ = keep;
    return n;
}

// ---------------------------------------------------------------- matching

const char *retrieve_name(MatchOptions::Retrieve r) {
    return r == MatchOptions::Dense ? "dense" : r == MatchOptions::Keyword ? "keyword" : "hybrid";
}

bool parse_retrieve(const std::string &name, MatchOptions::Retrieve &out) {
    if (name == "hybrid") out = MatchOptions::Hybrid;
    else if (name == "dense") out = MatchOptions::Dense;
    else if (name == "keyword") out = MatchOptions::Keyword;
    else return false;
    return true;
}

MatchResult Matcher::match(const std::string &resume, int top_k, float threshold, const MatchOptions &opt) {
    MatchResult res;
    double t0 = now_s();
    res.store = store_.name();
    res.retrieve = retrieve_name(opt.retrieve);

    std::vector<TextChunk> lines = split_resume(resume);
    std::vector<std::string> texts;
    for (const TextChunk &c : lines) texts.push_back(c.text);
    res.resume_lines = (int)texts.size();
    res.lines = texts;
    std::vector<std::vector<float>> rvecs = embed_all(texts, &res.cache_hits, &res.cache_misses);
    double t_embedded = now_s();
    res.t_embed = t_embedded - t0;                             // cutting the resume into lines + the model
    std::vector<std::string> resume_skills = find_skills(resume);
    std::set<std::string> have(resume_skills.begin(), resume_skills.end());
    add_implied(have);
    // What the rules of fit_rules.h need from the resume: its years, its degree, and which skills it shows in a
    // line of work and not only in a skills list.
    ResumeFacts facts = read_resume_facts(resume, opt.today > 0 ? opt.today : this_month());
    std::set<std::string> used;
    for (const std::string &sk : find_skills(facts.shown)) used.insert(sk);
    add_implied(used);
    res.rules = opt.rules;
    res.resume_years = facts.years();
    res.resume_degree = facts.degree;
    std::set<std::string> resume_words;                     // for "which words of this requirement are not in the resume"
    for (const std::string &w : keyword_tokens(resume)) resume_words.insert(w);
    std::shared_ptr<const PhraseTable> table = phrase_table();
    const std::unordered_map<std::string, int> *said = &table->said;
    bool counted = keywords_.size() >= 50;                  // with a handful of jobs there is nothing to count

    std::vector<std::shared_ptr<const Job>> all = jobs();
    res.jobs_total = (int)all.size();
    // The request's filter (posted within, sponsorship, citizenship, kind of role, ids to leave out) comes first: a hidden job is not a
    // candidate, so it can never take a place in the top `cap` from a job the person may apply to.
    std::unordered_set<std::string> shown;
    if (opt.filter.any()) {
        all.erase(std::remove_if(all.begin(), all.end(), [&](const std::shared_ptr<const Job> &j) { return !opt.filter.allows(j->id, j->meta); }),
                  all.end());
        res.jobs_hidden = res.jobs_total - (int)all.size();
        for (const auto &j : all) shown.insert(j->id);
    }
    if (texts.empty()) { res.warning = "could not find any lines in the resume"; res.seconds = now_s() - t0; return res; }

    // Stage 1, retrieve: rank the jobs by meaning, by keywords, or by both, and keep the top `cap`.
    // With few jobs there is nothing to cut, so the ranking is only worked out if somebody asked to see it.
    size_t cap = opt.candidates > 0 ? (size_t)opt.candidates : (size_t)std::max(top_k * 3, 30);
    std::vector<std::shared_ptr<const Job>> cand = all;
    if (all.size() > cap || opt.debug || opt.candidates > 0) {
        // Meaning: every resume line votes for the jobs whose lines are nearest to it.
        std::vector<std::shared_ptr<const Job>> by_votes;
        size_t n_voted = 0;                                    // jobs that got any vote stand first in by_votes
        bool dense_ok = false;
        std::string store_err;
        if (opt.retrieve != MatchOptions::Keyword) {
            std::map<std::string, float> votes;
            std::vector<std::vector<SearchHit>> hits;
            long calls_before = store_.search_calls();
            // With a filter on, some of the nearest lines belong to hidden jobs, so ask for more of them.
            dense_ok = store_.search_batch(rvecs, opt.filter.any() ? 96 : 24, hits, store_err);      // one round trip for the whole resume
            res.store_calls = (int)(store_.search_calls() - calls_before);
            if (dense_ok) {
                for (const std::vector<SearchHit> &hs : hits)
                    for (const SearchHit &h : hs) votes[h.job_id] += std::max(h.score, 0.0f);
                by_votes = all;
                std::sort(by_votes.begin(), by_votes.end(), [&](const std::shared_ptr<const Job> &a, const std::shared_ptr<const Job> &b) {
                    float va = votes.count(a->id) ? votes[a->id] : 0, vb = votes.count(b->id) ? votes[b->id] : 0;
                    return va > vb;
                });
                while (n_voted < by_votes.size() && votes.count(by_votes[n_voted]->id) && votes[by_votes[n_voted]->id] > 0) n_voted++;
            }
        }
        // Keywords: BM25 over the resume's words, without the candidate's own name.
        std::vector<std::pair<std::string, float>> by_words;
        if (opt.retrieve != MatchOptions::Dense) {
            double t_kw0 = now_s();
            by_words = keywords_.search(keyword_query(resume), res.jobs_total);
            if (opt.filter.any())                              // the keyword index holds every job: drop the hidden ones
                by_words.erase(std::remove_if(by_words.begin(), by_words.end(),
                                              [&](const std::pair<std::string, float> &w) { return !shown.count(w.first); }),
                               by_words.end());
            res.t_keyword = now_s() - t_kw0;
        }

        // The chosen ranking, as job ids.
        std::vector<std::string> ranked;
        bool have_ranking = true;
        if (opt.retrieve == MatchOptions::Dense) {
            if (dense_ok) for (const auto &j : by_votes) ranked.push_back(j->id);     // jobs without votes stay at the end, as before
            else { have_ranking = false; res.warning = "vector store search failed (" + store_err + "), scored every job instead"; }
        } else if (opt.retrieve == MatchOptions::Keyword || !dense_ok) {
            for (const auto &w : by_words) ranked.push_back(w.first);
            if (opt.retrieve == MatchOptions::Hybrid) {
                res.retrieve = retrieve_name(MatchOptions::Keyword);
                res.warning = "vector store search failed (" + store_err + "), picked candidates by keywords only";
            }
        } else {
            std::vector<std::string> dense, words;
            for (size_t i = 0; i < n_voted; i++) dense.push_back(by_votes[i]->id);
            for (const auto &w : by_words) words.push_back(w.first);
            for (const auto &f : rrf_fuse(dense, words, opt.w_dense, opt.w_keyword)) ranked.push_back(f.first);
        }
        if (have_ranking) {
            if (ranked.size() > cap) ranked.resize(cap);
            if (opt.debug) res.candidate_ids = ranked;
            if (all.size() > cap || opt.candidates > 0) {      // otherwise every job is scored anyway
                std::unordered_map<std::string, std::shared_ptr<const Job>> by_id;
                for (const auto &j : all) by_id[j->id] = j;
                cand.clear();
                for (const std::string &id : ranked) {
                    auto it = by_id.find(id);
                    if (it != by_id.end()) cand.push_back(it->second);   // a job removed a moment ago is simply skipped
                }
            }
        }
    }
    res.jobs_considered = (int)cand.size();
    double t_searched = now_s();
    res.t_search = t_searched - t_embedded - res.t_keyword;    // the vector store picking candidate jobs

    // Stage 2: for every requirement of every candidate, the three closest resume lines.
    struct Top { int idx[3]; float cos[3]; int n = 0; };
    std::vector<std::vector<Top>> tops(cand.size());
    for (size_t ji = 0; ji < cand.size(); ji++) {
        for (const JobChunk &c : cand[ji]->chunks) {
            Top t;
            if (c.kind != Kind::Boilerplate) {
                for (size_t i = 0; i < rvecs.size(); i++) {
                    float sc = cosine(*c.vec, rvecs[i]);
                    int at = t.n;
                    while (at > 0 && sc > t.cos[at - 1]) at--;            // keep the three best, in order
                    if (at >= 3) continue;
                    for (int k = std::min(t.n, 2); k > at; k--) { t.idx[k] = t.idx[k - 1]; t.cos[k] = t.cos[k - 1]; }
                    t.idx[at] = (int)i; t.cos[at] = sc;
                    if (t.n < 3) t.n++;
                }
            }
            tops[ji].push_back(t);
        }
    }

    // Stage 3 (only with a reranker): read each requirement together with each of its three lines.
    // The work is independent per pair, so it is spread over threads; scores are remembered.
    double t_rerank0 = now_s();
    std::unordered_map<std::string, float> rr;                 // this request's view of the scores
    auto pair_key = [](const std::string &a, const std::string &b) { return a + '\x1f' + b; };
    if (rerank_) {
        std::vector<std::pair<const std::string *, const std::string *>> todo;
        {
            std::lock_guard<std::mutex> g(rr_mu_);
            for (size_t ji = 0; ji < cand.size(); ji++)
                for (size_t ci = 0; ci < cand[ji]->chunks.size(); ci++)
                    for (int k = 0; k < tops[ji][ci].n; k++) {
                        const std::string &q = cand[ji]->chunks[ci].text, &p = texts[tops[ji][ci].idx[k]];
                        std::string key = pair_key(q, p);
                        auto it = rr_cache_.find(key);
                        if (it != rr_cache_.end()) rr[key] = it->second;
                        else if (!rr.count(key)) { rr[key] = 0; todo.push_back({&q, &p}); }
                    }
        }
        std::vector<float> got(todo.size());
        std::atomic<size_t> next{0};
        auto work = [&]() { for (size_t k = next++; k < todo.size(); k = next++) got[k] = rerank_->relevance(*todo[k].first, *todo[k].second); };
        unsigned hw = std::thread::hardware_concurrency();
        size_t n_threads = std::min<size_t>(todo.size(), std::min<unsigned>(hw ? hw : 2, 8));
        std::vector<std::thread> pool;
        for (size_t t = 1; t < n_threads; t++) pool.emplace_back(work);
        if (!todo.empty()) work();
        for (std::thread &t : pool) t.join();
        std::lock_guard<std::mutex> g(rr_mu_);
        if (rr_cache_.size() > 200000) rr_cache_.clear();
        for (size_t k = 0; k < todo.size(); k++) {
            std::string key = pair_key(*todo[k].first, *todo[k].second);
            rr[key] = got[k];
            rr_cache_[key] = got[k];
        }
        res.reranked = true;
        res.pairs_reranked = todo.size();
        res.t_rerank = now_s() - t_rerank0;
    }
    bool trained = scorer_ && scorer_->loaded && (!scorer_->uses_ce || rerank_);
    res.scoring = trained ? "trained" : "hand-tuned";

    // Stage 4: score every requirement, then the job.
    for (size_t ji = 0; ji < cand.size(); ji++) {
        const Job &job = *cand[ji];
        JobMatch jm;
        jm.id = job.id; jm.title = job.title; jm.company = job.company; jm.url = job.url; jm.meta = job.meta;
        std::set<std::string> job_have, job_missing, job_listed;
        double sum = 0, wsum = 0;
        int missing_credentials = 0, missing_initials = 0;         // required must-haves the resume does not show
        for (size_t ci = 0; ci < job.chunks.size(); ci++) {
            const JobChunk &c = job.chunks[ci];
            if (c.kind == Kind::Boilerplate || (c.rules_only && !opt.rules)) continue;
            const Top &t = tops[ji][ci];
            ReqMatch rm;
            rm.requirement = c.text;
            rm.kind = kind_name(c.kind);
            int best = t.n > 0 ? t.idx[0] : -1;
            float best_s = t.n > 0 ? t.cos[0] : 0;
            rm.feat.cos = best_s;
            for (int k = 0; k < t.n; k++) rm.feat.cos3 += t.cos[k] / t.n;
            if (rerank_ && t.n > 0) {                              // the reranker picks which of the three lines to show
                float top_ce = -1e30f;
                for (int k = 0; k < t.n; k++) {
                    float v = rr[pair_key(c.text, texts[t.idx[k]])];
                    if (v > top_ce) { top_ce = v; best = t.idx[k]; }
                }
                rm.feat.ce = top_ce;
            }
            rm.semantic = stretch(best_s);
            if (best >= 0) { rm.resume_line = texts[best]; rm.resume_line_index = best; }
            bool use_skills = !c.skills.empty() && !is_degree_line(c.text);
            std::map<std::string, float> alternatives_met;
            std::set<std::string> required_missing;
            bool mixed_skill_clauses = false;
            if (use_skills && is_any_of(c.text)) {
                // An "or" applies within its own clause. In "Python and AWS or Azure",
                // Python alone must not erase the missing cloud requirement.
                const std::string lowered = lower(c.text);
                size_t start = 0;
                while (start < c.text.size()) {
                    size_t end = lowered.find(" and ", start);
                    // In "at least one of AWS, Azure and GCP", the final "and"
                    // belongs to the alternatives rather than a new requirement.
                    for (const char *marker : {"at least one", "any of", "one or more"}) {
                        size_t at = lowered.find(marker, start);
                        if (at != std::string::npos && (end == std::string::npos || at < end)) {
                            end = std::string::npos;
                            break;
                        }
                    }
                    const std::string clause = c.text.substr(start, end == std::string::npos ? end : end - start);
                    const std::vector<std::string> skills = find_skills(clause);
                    bool satisfied = is_any_of(clause) && std::any_of(skills.begin(), skills.end(),
                        [&](const std::string &skill) { return have.count(skill) > 0; });
                    float alternative_credit = LISTED_SKILL_CREDIT;
                    for (const std::string &skill : skills)
                        if (have.count(skill) && used.count(skill)) alternative_credit = 1;
                    for (const std::string &skill : skills) {
                        if (have.count(skill)) continue;
                        if (satisfied) alternatives_met[skill] = std::max(alternatives_met[skill], alternative_credit);
                        else required_missing.insert(skill);
                    }
                    if (end == std::string::npos) break;
                    mixed_skill_clauses = true;
                    start = end + 5;
                }
            }
            if (use_skills)
                for (const std::string &s : c.skills) {
                    if (have.count(s)) rm.skills_have.push_back(s);
                    else if (required_missing.count(s) || !alternatives_met.count(s)) rm.skills_missing.push_back(s);
                }
            // Preserve the distinction between a listed skill and evidence of using it.
            float n_have = 0;
            bool any_used = false;
            for (const std::string &sk : rm.skills_have) {
                if (used.count(sk)) { n_have += 1; any_used = true; }
                else { n_have += LISTED_SKILL_CREDIT; rm.skills_listed.push_back(sk); job_listed.insert(sk); }
            }
            float skill_part = use_skills ? n_have / c.skills.size() : 0;
            if (use_skills && is_any_of(c.text)) {
                if (!mixed_skill_clauses && !rm.skills_have.empty()) {
                    skill_part = any_used ? 1 : LISTED_SKILL_CREDIT;
                } else {
                    for (const std::string &sk : c.skills) {
                        auto covered = alternatives_met.find(sk);
                        if (covered != alternatives_met.end() && !required_missing.count(sk)) n_have += covered->second;
                    }
                    skill_part = n_have / c.skills.size();
                }
            }

            rm.feat.skill = skill_part;
            rm.feat.has_skills = use_skills ? 1.0f : 0.0f;
            for (const std::string &s : rm.skills_have) job_have.insert(s);
            for (const std::string &s : rm.skills_missing) job_missing.insert(s);
            if (trained) rm.score = scorer_->predict(rm.feat);         // learned from labelled examples
            else if (!use_skills) rm.score = rm.semantic;              // the hand-tuned formula
            else rm.score = W_MEANING * rm.semantic + W_SKILLS * skill_part;
            if (opt.rules) {
                // A licence, certification or degree is there or it is not: without it in the resume the line is not
                // met, however close some other line sounds. Only qualifications are read this way, not duties.
                if (c.must.any() && (c.demanded || c.kind == Kind::Preferred)) {
                    // Initials that the saved posts also write as a lower-case word ("LEAD", "CORE") are emphasis, not a name.
                    MustHave must = c.must;
                    must.initials.erase(std::remove_if(must.initials.begin(), must.initials.end(),
                                                       [&](const std::string &x) { return table->ordinary.count(lower(x)) > 0; }),
                                        must.initials.end());
                    if (must.any()) {
                        rm.must = must.label;
                        rm.must_shown = shows(facts, must);
                        if (!rm.must_shown) {
                            rm.score = std::min(rm.score, UNMET_LINE_SCORE);
                            if (c.demanded && c.kind != Kind::Preferred) {
                                (must.credential ? missing_credentials : missing_initials)++;
                                jm.must_missing.push_back(must.label);
                            }
                        }
                    }
                }
                if (c.demanded && c.kind != Kind::Preferred) jm.years_asked = std::max(jm.years_asked, c.years);
            }
            const bool missing_clause = mixed_skill_clauses && !rm.skills_missing.empty();
            if (missing_clause) rm.score = std::min(rm.score, 0.49f);
            rm.matched = !missing_clause && rm.score >= threshold;

            float w = kind_weight(c.kind);
            if (!use_skills && is_soft(c.text)) w *= SOFT_WEIGHT;
            sum += w * rm.score;
            wsum += w;
            jm.total++;
            if (rm.matched) jm.matched++;
            jm.reqs.push_back(std::move(rm));
        }
        if (jm.total == 0) continue;
        jm.fit_lines = wsum > 0 ? (float)(sum / wsum) : 0;
        jm.years_shown = facts.years();
        // The two checks on the whole job: required must-haves that are missing, and too few years.
        jm.fit = jm.fit_lines * must_factor(missing_credentials, missing_initials) * years_factor(jm.years_asked, jm.years_shown);
        // keep lexicon order for display
        for (const std::string &s : find_skills(job.text)) {
            if (job_have.count(s)) { jm.skills_have.push_back(s); if (job_listed.count(s)) jm.skills_listed.push_back(s); }
            else if (job_missing.count(s)) jm.skills_missing.push_back(s);
        }
        // A score under 100% has to say what is missing. Named skills come first (above). For a requirement that
        // was not met and names none, the words of it that the resume does not have.
        if (!job.meta.title_only) {
            // Which phrases are worth showing. One that holds a named skill is left out: the skill is already
            // listed, as in the resume or as missing ("networking concepts" next to "networking" read as a
            // contradiction). With enough jobs saved to count, a single word, and any phrase from a line that is
            // not a qualification, has to be said by a second company.
            bool lenient = false;                             // second pass: a qualification's own wording is let in
            auto holds = [](const std::string &text, const std::string &word) {          // as a whole word
                for (size_t at = text.find(word); at != std::string::npos; at = text.find(word, at + 1)) {
                    bool l = at == 0 || !isalnum((unsigned char)text[at - 1]);
                    bool r = at + word.size() >= text.size() || !isalnum((unsigned char)text[at + word.size()]);
                    if (l && r) return true;
                }
                return false;
            };
            auto worth = [&](const std::string &w, const ReqMatch &rm) {
                const std::string &kind = rm.kind;
                std::string up = w;
                for (char &ch : up) ch = (char)toupper((unsigned char)ch);
                if (!find_skills(w).empty() || !find_skills(up).empty()) return false;       // "NLP" is listed as "nlp" here
                for (const std::vector<std::string> *list : {&jm.skills_have, &jm.skills_missing})
                    for (const std::string &sk : *list) if (holds(w, lower(sk))) return false;    // "cloud platforms" next to "cloud"
                if (!counted) return true;
                auto it = said->find(w);
                if (it != said->end() && it->second >= 2) return true;
                return lenient && (kind == "required" || kind == "preferred") && w.find(' ') != std::string::npos
                       && asks_for_something(rm.requirement) && !junk_phrase(w);
            };
            const std::string not_keywords = job.company + " " + job.meta.location;      // the company's name, its city
            auto add_from = [&](const ReqMatch &rm, std::vector<std::string> &to, bool even_if_present, size_t per_line) {
                size_t took = 0, accents = 0;
                if (is_soft(rm.requirement)) return;          // "strong communication skills" names no keyword
                for (unsigned char ch : rm.requirement) accents += ch == 0xC3;
                if (accents >= 3) return;                     // a line in French or Spanish: its words are not keywords here
                for (const std::string &w : missing_terms(rm.requirement, resume_words, keywords_, even_if_present, not_keywords,
                                                          counted ? &table->ordinary : nullptr)) {
                    if (to.size() >= 6 || took >= per_line) break;
                    if (!worth(w, rm)) continue;
                    if (std::find(to.begin(), to.end(), w) == to.end()) { to.push_back(w); took++; }
                }
            };
            std::vector<const ReqMatch *> weakest;
            for (const ReqMatch &rm : jm.reqs) weakest.push_back(&rm);
            std::stable_sort(weakest.begin(), weakest.end(), [](const ReqMatch *a, const ReqMatch *b) { return a->score < b->score; });
            // Qualifications first, then what the job has you do. Lines outside any section (a post with no
            // headings at all) are left out here: too many of them are not requirements.
            for (const char *kind : {"required", "preferred", "responsibility"})
                for (const ReqMatch *rm : weakest)
                    if (!rm->matched && rm->skills_missing.empty() && rm->kind == kind) add_from(*rm, jm.terms_missing, false, 2);
            // A post with no headings has only lines of kind "other". They used to be left out here, which put a
            // score of 18% next to a single keyword. Now they are read when the list is still short, one phrase a
            // line, and only phrases a second company uses.
            if (counted && jm.skills_missing.size() + jm.terms_missing.size() < 4)
                for (const ReqMatch *rm : weakest)
                    if (!rm->matched && rm->kind == "other") add_from(*rm, jm.terms_missing, false, 1);
            // Still short: then what this post's qualifications say in their own words, which no second company
            // repeats ("solid-state qubits"). Better a phrase only this job uses than a low score with nothing by it.
            if (counted && jm.skills_missing.size() + jm.terms_missing.size() < 3) {
                lenient = true;
                for (const char *kind : {"required", "preferred"})
                    for (const ReqMatch *rm : weakest)
                        if (!rm->matched && rm->skills_missing.empty() && rm->kind == kind) add_from(*rm, jm.terms_missing, false, 2);
            }
            bool shown_full = (int)(jm.fit * 100 + 0.5f) >= 100;
            if (!shown_full && jm.skills_missing.empty() && jm.terms_missing.empty()) {
                lenient = true;
                for (const ReqMatch *rm : weakest)                // every line "matched", some only just: take theirs
                    if (rm->score < 0.995f && jm.terms_missing.size() < 4) add_from(*rm, jm.terms_missing, false, 2);
                // Words from the weakest real requirement. weakest[0] used to be taken as is, and on some pages that
                // was "Choose file" or "Belgrade, Serbia", which many posts repeat, so it passed as a keyword.
                if (jm.terms_missing.empty())
                    for (const ReqMatch *rm : weakest) {
                        if (rm->kind != "required" && rm->kind != "preferred") continue;
                        if (looks_like_place(rm->requirement)) continue;
                        if (std::count(rm->requirement.begin(), rm->requirement.end(), ' ') < 3) continue;
                        add_from(*rm, jm.terms_weak, true, 3);
                        break;
                    }
                // Nothing reads as a phrase ("Strong work ethic"): then a short quote of the weakest line that is a
                // real requirement, so the card never shows a score under 100% with nothing next to it. Its longest
                // words used to be shown instead, which turned "Choose file" or "Belgrade, Serbia" into keywords.
                if (jm.terms_missing.empty() && jm.terms_weak.empty()) {
                    const ReqMatch *pick = nullptr;
                    for (int pass = 0; pass < 2 && !pick; pass++)
                        for (const ReqMatch *rm : weakest) {
                            if (rm->score >= 0.995f || looks_like_place(rm->requirement)) continue;
                            if (rm->kind != "required" && rm->kind != "preferred") continue;
                            if (pass == 0 && !asks_for_something(rm->requirement)) continue;
                            if (std::count(rm->requirement.begin(), rm->requirement.end(), ' ') < 3) continue;   // "Choose file": a scrap of the page
                            pick = rm;
                            break;
                        }
                    if (pick) {
                        std::vector<std::string> words;
                        std::string cur;
                        for (char c : pick->requirement) {
                            if (isspace((unsigned char)c)) { if (!cur.empty()) words.push_back(cur); cur.clear(); }
                            else cur += c;
                        }
                        if (!cur.empty()) words.push_back(cur);
                        while (!words.empty() && !isalnum((unsigned char)words[0][0])) words.erase(words.begin());   // a bullet
                        std::string quote;
                        for (size_t k = 0; k < words.size() && k < 8; k++) quote += (k ? " " : "") + words[k];
                        while (!quote.empty() && strchr(".,;:", quote.back())) quote.pop_back();
                        if (words.size() > 8) quote += "\u2026";
                        if (quote.size() >= 8) jm.terms_weak.push_back("\u201c" + quote + "\u201d");
                    }
                }
            }
        }
        std::stable_sort(jm.reqs.begin(), jm.reqs.end(), [](const ReqMatch &a, const ReqMatch &b) { return a.score > b.score; });
        res.jobs.push_back(std::move(jm));
    }
    // Three groups, each best first: jobs scored on their real requirements; then the ones with only a scrap
    // of a description (a high score there says little); then the ones scored on their title alone.
    auto group = [](const JobMatch &j) { return j.meta.title_only ? 2 : j.meta.incomplete ? 1 : 0; };
    std::stable_sort(res.jobs.begin(), res.jobs.end(), [&](const JobMatch &a, const JobMatch &b) {
        if (group(a) != group(b)) return group(a) < group(b);
        return a.fit > b.fit;
    });
    if ((int)res.jobs.size() > top_k) res.jobs.resize(top_k);
    res.seconds = now_s() - t0;
    res.t_score = res.seconds - res.t_embed - res.t_search - res.t_keyword - res.t_rerank;   // comparing lines, the scorer, sorting
    return res;
}
