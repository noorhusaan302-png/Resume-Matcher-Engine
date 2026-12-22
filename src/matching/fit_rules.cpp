// fit_rules.cpp - must-haves, years, and listed-or-used. See fit_rules.h.
#include "fit_rules.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <ctime>
#include <initializer_list>

namespace {

std::string lower(std::string s) {
    for (char &c : s) c = (char)tolower((unsigned char)c);
    return s;
}

std::string trim(const std::string &s) {
    size_t a = 0, b = s.size();
    while (a < b && isspace((unsigned char)s[a])) a++;
    while (b > a && isspace((unsigned char)s[b - 1])) b--;
    return s.substr(a, b - a);
}

bool is_one_of(const std::string &w, std::initializer_list<const char *> list) {
    for (const char *x : list)
        if (w == x) return true;
    return false;
}

bool contains_any(const std::string &hay, std::initializer_list<const char *> needles) {
    for (const char *n : needles)
        if (hay.find(n) != std::string::npos) return true;
    return false;
}

// A word of a line: as written, in lower case, where it starts, and whether a '/' or '-' ties it to the word before.
struct Word {
    std::string raw, low;
    size_t at = 0;
    bool dotted = false;                   // had dots inside: "B.S."
    char joined = 0;                       // the single character between this word and the one before, if it is '-' or '/'
};

// Words are runs of letters, digits, '+', '#' and apostrophes. A dot between single letters stays inside the
// word ("B.S.", "Ph.D."), and is dropped from it, so "B.S." reads as "BS" with `dotted` set.
std::vector<Word> words_of(const std::string &s) {
    std::vector<Word> out;
    size_t i = 0, n = s.size();
    auto in_word = [](unsigned char c) { return isalnum(c) || c == '+' || c == '#' || c == '\'' || c >= 0x80; };
    size_t last_end = 0;
    while (i < n) {
        if (!in_word((unsigned char)s[i])) { i++; continue; }
        Word w;
        w.at = i;
        if (!out.empty() && i == last_end + 1 && (s[i - 1] == '-' || s[i - 1] == '/')) w.joined = s[i - 1];
        size_t seg = 0;                                     // letters since the last dot
        bool letters_only = true;
        while (i < n) {
            unsigned char c = (unsigned char)s[i];
            if (in_word(c)) { w.raw += (char)c; i++; seg++; letters_only = letters_only && isalpha(c); continue; }
            if (c == '.' && letters_only && seg <= 4) {
                size_t p = i + 1, len = 0;                  // the letters right behind the dot
                while (p < n && isalpha((unsigned char)s[p])) { p++; len++; }
                bool goes_on = len >= 1 && len <= 4 && (p >= n || !isalnum((unsigned char)s[p])) && (w.dotted || seg <= 2);
                if (goes_on) { w.dotted = true; seg = 0; i++; continue; }
                if (w.dotted && len == 0) i++;              // the closing dot of "B.S."
            }
            break;
        }
        while (!w.raw.empty() && w.raw.back() == '\'') w.raw.pop_back();
        if (w.raw.empty()) continue;
        w.low = lower(w.raw);
        last_end = i;
        out.push_back(w);
    }
    return out;
}

double number_of(const std::string &low) {
    static const char *names[] = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                                  "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"};
    for (int i = 1; i <= 20; i++)
        if (low == names[i]) return i;
    if (low == "twenty-five" || low == "twentyfive") return 25;
    if (low == "thirty") return 30;
    size_t k = 0;
    double v = 0;
    while (k < low.size() && isdigit((unsigned char)low[k])) { v = v * 10 + (low[k] - '0'); k++; }
    if (k == 0 || k > 2) return -1;
    while (k < low.size() && low[k] == '+') k++;
    return k == low.size() ? v : -1;
}

// 1 associate, 2 bachelor, 3 master, 4 doctorate: every degree level a line names.
std::vector<int> degree_levels(const std::string &line) {
    std::vector<int> out;
    std::vector<Word> w = words_of(line);
    for (size_t i = 0; i < w.size(); i++) {
        const std::string &l = w[i].low;
        const std::string next = i + 1 < w.size() ? w[i + 1].low : "";
        int level = 0;
        if (l.compare(0, 8, "bachelor") == 0 || l == "baccalaureate") level = 2;
        else if (l == "master's" || (l == "masters" && is_one_of(next, {"degree", "in", "of"})) || (l == "master" && is_one_of(next, {"of", "degree"}))) level = 3;
        else if (l == "doctorate" || l == "doctoral" || l == "phd" || l == "dphil") level = 4;
        else if ((l == "associate" || l == "associate's" || l == "associates") && is_one_of(next, {"degree", "of", "in"}) &&
                 (next != "in" || isupper((unsigned char)w[i].raw[0]))) level = 1;
        else if (l == "undergraduate" && next == "degree") level = 2;
        else if (l == "graduate" && next == "degree") level = 3;
        else {
            // Abbreviations. Written with dots ("B.S.") they are taken as they are. Without dots the short ones are
            // also ordinary words and product names ("MS Office", "as"), so those need the capitals and "in" or
            // "degree" right behind them, or a second degree tied on with a slash ("BS/MS").
            const std::string &raw = w[i].raw;
            int capitals = 0;
            bool all_caps = true;
            for (unsigned char c : raw) { if (isupper(c)) capitals++; else all_caps = false; }
            bool caps = isupper((unsigned char)raw[0]) && capitals >= 2;
            int short_one = is_one_of(l, {"bs", "ba", "bsc"}) ? 2 : is_one_of(l, {"ms", "ma", "msc"}) ? 3 : is_one_of(l, {"aa", "as", "aas"}) ? 1 : 0;
            if (short_one && !w[i].dotted && !all_caps && raw != "BSc" && raw != "MSc") short_one = 0;
            int long_one = is_one_of(l, {"bsn", "bba", "bfa", "beng", "btech", "llb"}) ? 2
                         : is_one_of(l, {"msn", "mba", "mfa", "mph", "meng", "mtech", "mphil", "msci", "llm"}) ? 3 : 0;
            bool tied = w[i].joined == '/' || (i + 1 < w.size() && w[i + 1].joined == '/');
            if (short_one && (w[i].dotted || is_one_of(next, {"in", "degree"}) || tied)) level = short_one;
            else if (long_one && caps) level = long_one;
            else if (l == "phd" || (l == "ph" && next == "d")) level = 4;
        }
        if (level) out.push_back(level);
    }
    return out;
}

const char *degree_name(int level) {
    return level == 1 ? "associate degree" : level == 2 ? "bachelor's degree" : level == 3 ? "master's degree" : "doctorate";
}

// Words that make a line's credential something other than a plain demand: it is only wished for, it can be
// got later, something of equal worth is accepted, or the line says what is NOT asked.
bool not_demanded(const std::string &low) {
    return contains_any(low, {"or equivalent", "equivalent experience", "preferred", "a plus", "nice to have", "bonus", "willing",
                              "ability to obtain", "able to obtain", "eligible", "in progress", "working toward", "pursuing", "enrolled",
                              "candidate for", "currently", "student", "studying", "completing", "graduating",
                              "not required", "not necessary", "not needed", "ideally", "desired", "helpful", "of hire", "of employment",
                              "upon hire", "after hire", "optional", "or the ability", "or ability", "or willingness", "training provided",
                              "will train", "we train", "we will", "we provide", "provided by", "paid training", "to complete", "to obtain", "to earn"});
}
// Words that say the named thing is an example: another of its kind will do. That frees a name, not a degree.
bool example_only(const std::string &low) {
    return contains_any(low, {"or similar", "or a similar", "or comparable", "or related", "or another", "or other", "such as", "e.g.", "for example"});
}

bool is_trigger_noun(const std::string &l) {
    return is_one_of(l, {"license", "licence", "licenses", "licences", "licensure", "certification", "certifications", "certificate",
                         "certificates", "credential", "credentials", "clearance", "endorsement", "endorsements", "registration"});
}
bool is_trigger_adjective(const std::string &l) { return is_one_of(l, {"licensed", "licenced", "certified", "registered", "chartered"}); }

// Words that stand next to "license" or "certification" and say nothing about which one.
bool generic(const std::string &l) {
    return is_one_of(l, {"valid", "current", "active", "a", "an", "the", "and", "or", "state", "professional", "relevant", "required",
                         "appropriate", "applicable", "unrestricted", "any", "your", "our", "industry", "must", "have", "hold", "holds",
                         "possess", "obtain", "maintain", "new", "other", "related", "similar", "additional", "specific", "necessary",
                         "national", "board", "full", "clean", "recognized", "recognised", "official", "proper", "formal", "is", "are",
                         "be", "this", "that", "their", "its", "all", "one", "some", "both",
                         "equivalent", "advanced", "basic", "level", "compact", "multistate", "federal", "local"});
}
bool preposition(const std::string &l) { return is_one_of(l, {"of", "in", "for", "to", "as", "by", "from", "on", "at", "with", "within", "before", "after"}); }

// Capitals that are not the name of a credential or a tool: everyday abbreviations, words written in capitals
// for emphasis, the two-letter codes of the US states, and degrees (those are read by degree_levels).
bool everyday_initials(const std::string &raw) {
    return is_one_of(raw, {"US", "USA", "UK", "EU", "UN", "AM", "PM", "ID", "OK", "IT", "HR", "PR", "VP", "CEO", "CTO", "CFO", "COO", "TBD",
                           "FAQ", "ASAP", "II", "III", "IV", "TV", "PC", "NA", "FT", "PT", "HQ", "QA", "RD", "AI", "ML", "UI", "UX",
                           "OS", "BI", "DB", "JS", "TS", "VR", "AR", "GPA", "STEM", "EOE", "EEO", "ADA", "PTO", "NYC",
                           "MUST", "NOT", "AND", "OR", "NO", "ALL", "ANY", "THE", "FOR", "YOU", "YOUR", "WE", "OUR", "ARE", "IS", "NOTE",
                           "PLEASE", "ONLY", "NEW", "PLUS", "BONUS", "NEED", "HAVE", "WILL", "ONE", "TWO", "TOP", "KEY", "DO", "WHO",
                           "WHAT", "WHY", "HOW", "JOB", "ROLE", "TEAM", "WORK", "DAY", "PAY", "FULL", "PART", "TIME", "HIGH", "GOOD",
                           "BEST", "MORE", "MOST", "YES", "NOW", "TO", "OF", "IN", "ON", "AT", "BY", "AS", "BE", "IF", "UP", "SO", "MAY", "CAN",
                           "AL", "AK", "AZ", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "IA", "IL", "KS", "KY", "LA", "MD",
                           "ME", "MI", "MN", "MO", "MT", "NC", "ND", "NE", "NH", "NJ", "NM", "NV", "NY", "OH", "OR", "PA", "RI", "SC", "SD",
                           "TN", "TX", "UT", "VA", "VT", "WA", "WI", "WV", "WY",
                           "BS", "BA", "MS", "MA", "BSC", "MSC", "PHD", "MBA"});
}

bool is_initials(const Word &w) {
    const std::string &r = w.raw;
    if (r.size() < 2 || r.size() > 6) return false;
    int upper = 0;
    for (unsigned char c : r) {
        if (isupper(c)) upper++;
        else if (!isdigit(c)) return false;                 // lower case, '+', '#': a word or "C++", not initials
    }
    return upper >= 2 && !everyday_initials(r);
}

bool word_char(unsigned char c) { return isalnum(c) || c >= 0x80; }

// `word` at the start of a word of `low` ("forklift" in "forklifts", not "fork" in "pitchfork"). Both lower case.
bool has_word_start(const std::string &low, const std::string &word) {
    for (size_t p = low.find(word); p != std::string::npos; p = low.find(word, p + 1))
        if (p == 0 || !word_char((unsigned char)low[p - 1])) return true;
    return false;
}

bool small_word(const std::string &l) { return is_one_of(l, {"of", "in", "and", "the", "for", "a", "an", "to", "on", "with", "&"}); }

MustHave must_have_of_clause(const std::string &clause, bool names_skill) {
    MustHave m;
    std::string low = lower(clause);
    if (not_demanded(low)) return m;
    bool example = example_only(low);
    std::vector<Word> w = words_of(clause);
    bool any_lower = false;
    for (unsigned char c : clause) if (islower(c)) any_lower = true;
    if (w.empty() || !any_lower) return m;                 // a heading in capitals names no credential
    if (is_one_of(w[0].low, {"no", "not", "without", "non"})) return m;      // "No CDL required", "No DUI ..."

    bool trigger = false;
    for (const Word &x : w) if (is_trigger_noun(x.low) || is_trigger_adjective(x.low)) trigger = true;

    // Initials: "RN", "BLS and ACLS", "CDL-A". In a line that names a lexicon skill only next to "certification" and the like.
    if (!example && (trigger || !names_skill))
        for (size_t i = 0; i < w.size(); i++) {
            if (!is_initials(w[i])) continue;
            if (i > 0 && is_one_of(w[i - 1].low, {"no", "non", "not", "without"})) continue;
            if (std::find(m.initials.begin(), m.initials.end(), w[i].raw) == m.initials.end()) m.initials.push_back(w[i].raw);
        }
    // "High school diploma or GED", "bug bounty or CTF participation": the initials are one way of two, and the
    // other way has no name to look for. Only when every side of an "or" names initials or a credential is it a demand.
    if (!m.initials.empty()) {
        bool every_side = true;
        for (size_t from = 0; from <= low.size();) {
            size_t at = low.find(" or ", from);
            size_t end = at == std::string::npos ? low.size() : at;
            bool named = false;
            for (const Word &x : words_of(clause.substr(from, end - from)))
                named = named || is_initials(x) || is_trigger_noun(x.low) || is_trigger_adjective(x.low);
            every_side = every_side && named;
            if (at == std::string::npos) break;
            from = at + 4;
        }
        if (!every_side) m.initials.clear();
    }
    if (m.initials.size() > 1) m.any_of = (" " + low + " ").find(" or ") != std::string::npos || low.find('/') != std::string::npos;
    if (m.initials.size() > 4) m.initials.clear();         // a line of capitals, not a credential

    // No initials: the word the credential is about. "forklift certification" -> forklift. "Licensed Practical Nurse" -> practical, nurse (and LPN).
    if (m.initials.empty() && trigger && !example) {
        std::vector<std::string> heads;
        for (size_t i = 0; i < w.size(); i++) {
            if (is_trigger_noun(w[i].low)) {
                size_t before = heads.size();
                for (size_t k = i; k > 0 && heads.size() - before < 2; k--) {
                    const Word &p = w[k - 1];
                    if (preposition(p.low) || is_trigger_adjective(p.low) || is_trigger_noun(p.low)) break;
                    if (!generic(p.low) && p.low.size() >= 3 && number_of(p.low) < 0) heads.push_back(p.low);
                    else if (!generic(p.low)) break;
                }
                if (heads.size() == before && i + 2 < w.size() && is_one_of(w[i + 1].low, {"in", "as", "for"})) {       // "certification in welding"
                    for (size_t k = i + 2; k < w.size() && k < i + 4; k++) {
                        if (preposition(w[k].low)) break;
                        if (!generic(w[k].low) && w[k].low.size() >= 3) heads.push_back(w[k].low);
                    }
                }
            } else if (is_trigger_adjective(w[i].low)) {
                std::string caps(1, (char)toupper((unsigned char)w[i].raw[0]));
                bool title_case = isupper((unsigned char)w[i].raw[0]) != 0;
                size_t took = 0;
                for (size_t k = i + 1; k < w.size() && took < 3; k++) {
                    if (preposition(w[k].low) || is_trigger_noun(w[k].low) || small_word(w[k].low)) break;
                    if (generic(w[k].low)) { title_case = false; continue; }
                    if (w[k].low.size() >= 3) heads.push_back(w[k].low);
                    caps += (char)toupper((unsigned char)w[k].raw[0]);
                    if (!isupper((unsigned char)w[k].raw[0])) title_case = false;
                    took++;
                }
                if (title_case && caps.size() >= 3 && m.initials.empty()) m.word_initials = caps;       // "Licensed Practical Nurse" -> LPN
            }
        }
        for (const std::string &h : heads)
            if (std::find(m.words.begin(), m.words.end(), h) == m.words.end()) m.words.push_back(h);
    }

    // A degree: "Bachelor's degree in accounting". The lowest level named is what is asked ("bachelor's or master's").
    std::vector<int> levels = degree_levels(clause);
    if (!levels.empty()) m.degree = *std::min_element(levels.begin(), levels.end());

    if (!m.initials.empty()) {
        for (size_t i = 0; i < m.initials.size(); i++) m.label += (i ? (m.any_of ? " or " : ", ") : "") + m.initials[i];
    } else if (!m.words.empty() || !m.word_initials.empty()) {
        m.label = trim(clause);                             // the line's own words, cut short
        if (m.label.size() > 60) { m.label.resize(57); m.label += "..."; }
    }
    if (m.degree > 0) m.label += (m.label.empty() ? "" : ", ") + std::string(degree_name(m.degree));
    m.credential = trigger || m.degree > 0;
    return m;
}

// Is this short line a resume section heading, and of which kind? 'e' education, 's' skills, 'o' any other, 0 not a heading.
char resume_heading(const std::string &line) {
    std::string l = lower(trim(line));
    while (!l.empty() && (l.back() == ':' || l.back() == ' ')) l.pop_back();
    if (l.empty() || l.size() > 40) return 0;
    if (is_one_of(l, {"education", "academics", "academic background", "education and training", "education & training", "education and certifications"})) return 'e';
    if (is_one_of(l, {"skills", "technical skills", "core skills", "key skills", "technologies", "tools", "skills & tools", "skills and tools",
                      "languages and tools", "technical summary", "core competencies", "competencies", "tech stack", "languages",
                      "tools and technologies", "skills and technologies", "technical proficiencies", "areas of expertise"})) return 's';
    if (is_one_of(l, {"experience", "work experience", "professional experience", "employment", "employment history", "work history",
                      "research experience", "relevant experience", "internships", "projects", "personal projects", "technical projects",
                      "selected projects", "academic projects", "side projects", "summary", "profile", "objective", "about", "about me",
                      "certifications", "licenses", "licenses and certifications", "licences and certifications", "credentials", "awards",
                      "honors", "activities", "leadership", "publications", "interests", "volunteering", "volunteer experience", "other",
                      "additional", "additional information", "references", "coursework", "courses", "training", "career history",
                      "professional summary", "highlights", "achievements"})) return 'o';
    return 0;
}

// "Skills: Python, Go" and "Languages: ..." on one line: a skills list wherever it stands.
bool skills_label_line(const std::string &line) {
    size_t colon = line.find(':');
    if (colon == std::string::npos || colon > 30 || colon + 1 >= line.size()) return false;
    std::string l = lower(trim(line.substr(0, colon)));
    while (!l.empty() && strchr("-*\xE2\x80\xA2 ", l.front())) l.erase(l.begin());
    return resume_heading(l) == 's' || is_one_of(l, {"frameworks", "libraries", "databases", "platforms", "cloud", "programming languages",
                                                      "frameworks and libraries", "software", "tools & technologies", "stack"});
}

// "jan", "sept", "december" -> 1..12, else 0.
int month_of(const std::string &low) {
    static const char *names[] = {"jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"};
    static const char *full[] = {"january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"};
    for (int m = 0; m < 12; m++)
        if (low == names[m] || low == full[m] || (m == 8 && low == "sept")) return m + 1;
    return 0;
}

// Date ranges on a line: "2019 to 2022", "Aug 2021 - Present", "2020-2023", "03/2019 - 11/2021". -> (from, to) in years.
// A date with no month is taken as the middle of its year, so "2019 to 2022" is three years and "2019 to present"
// neither counts all of 2019 nor none of it.
void date_ranges(const std::string &line, double today, std::vector<std::pair<double, double>> &out) {
    std::string low = lower(line);
    size_t n = low.size();
    auto year_at = [&](size_t i) -> int {                   // a four-digit year standing alone at i, else 0
        if (i + 4 > n) return 0;
        for (size_t k = i; k < i + 4; k++) if (!isdigit((unsigned char)low[k])) return 0;
        if (i > 0 && isdigit((unsigned char)low[i - 1])) return 0;
        if (i + 4 < n && isdigit((unsigned char)low[i + 4])) return 0;
        int y = atoi(low.substr(i, 4).c_str());
        return y >= 1950 && y <= 2100 ? y : 0;
    };
    for (size_t i = 0; i + 4 <= n; i++) {
        int y1 = year_at(i);
        if (!y1) continue;
        double from = y1;
        // a month in front of the first date: "Aug 2021", "August, 2021", "08/2021"
        size_t b = i;
        while (b > 0 && (low[b - 1] == ' ' || low[b - 1] == ',' || low[b - 1] == '.')) b--;
        size_t a = b;
        while (a > 0 && isalpha((unsigned char)low[a - 1])) a--;
        int m1 = month_of(low.substr(a, b - a));
        if (!m1 && i >= 2 && low[i - 1] == '/' && isdigit((unsigned char)low[i - 2])) {
            m1 = low[i - 2] - '0';
            if (i >= 3 && isdigit((unsigned char)low[i - 3])) m1 += 10 * (low[i - 3] - '0');
            if (m1 < 1 || m1 > 12) m1 = 0;
        }
        from += m1 ? (m1 - 1) / 12.0 : 0.5;
        size_t k = i + 4;
        while (k < n && low[k] == ' ') k++;
        // the word or dash between the two dates
        size_t sep = 0;
        for (const char *s : {"to ", "until ", "through ", "thru ", "-", "\xE2\x80\x93", "\xE2\x80\x94"})
            if (low.compare(k, strlen(s), s) == 0) { sep = strlen(s); break; }
        if (!sep) continue;
        k += sep;
        while (k < n && low[k] == ' ') k++;
        // the second date: "present", "2022", "Mar 2022", "03/2022"
        size_t e = k;
        while (e < n && isalpha((unsigned char)low[e])) e++;
        std::string word = low.substr(k, e - k);
        double to = -1;
        if (is_one_of(word, {"present", "current", "now", "today", "date", "ongoing"})) to = today;
        else {
            int m = month_of(word);
            if (e > k && !m) continue;                      // some other word: not a date
            if (m) { k = e; while (k < n && (low[k] == '.' || low[k] == ' ' || low[k] == ',')) k++; }
            else if (k + 2 < n && isdigit((unsigned char)low[k]) && (low[k + 1] == '/' || (isdigit((unsigned char)low[k + 1]) && low[k + 2] == '/'))) {
                m = atoi(low.substr(k, 2).c_str());
                if (m < 1 || m > 12) m = 0;
                k = low.find('/', k) + 1;
            }
            int y2 = year_at(k);
            if (y2) to = y2 + (m ? m / 12.0 : 0.5);         // through the end of that month
        }
        if (to < 0) continue;
        if (to > today) to = today;
        if (to - from < 0.01 && y1 == (int)to) to = from + 0.5;                        // "2022 to 2022": part of one year
        if (from <= to) out.push_back({from, to});
    }
}

}  // namespace

// Years at school, not at work: "one year of education", "2 years of undergraduate study", "a four year degree",
// "1+ years of academic experience". `at` is the word "year(s)". Read as work, a post that asked students for one
// finished year of college cut every student's fit by up to 40%. "Two years of university teaching experience" is work.
static bool school_years(const std::vector<Word> &w, size_t at, const std::string &line) {
    auto study = [](const std::string &l) {
        return is_one_of(l, {"education", "study", "studies", "studying", "college", "university", "undergraduate", "undergrad", "school",
                             "schooling", "coursework", "curriculum", "degree", "bachelor", "bachelor's", "bachelors", "master's", "masters",
                             "postsecondary", "secondary", "academic"});
    };
    for (size_t i = at + 1; i < w.size() && i <= at + 7; i++) {
        for (size_t c = w[i - 1].at + w[i - 1].raw.size(); c < w[i].at; c++)       // another clause: about something else
            if (strchr(".,;:(", line[c])) return false;
        const std::string &l = w[i].low;
        if (is_one_of(l, {"experience", "work", "working", "professional", "industry", "employment", "and", "with", "as", "in"})) return false;
        if (l == "or" && i != at + 1) return false;                             // "a four year or advanced degree" is read on
        if (!study(l)) continue;
        // What follows says whether the school word is the thing itself ("of college", "of study in ...") or only
        // describes a job ("of school nursing", "of university teaching experience").
        if (i + 1 >= w.size()) return true;
        for (size_t c = w[i].at + w[i].raw.size(); c < w[i + 1].at; c++)
            if (strchr(".,;:()", line[c])) return true;
        const std::string &next = w[i + 1].low;
        if (next == "experience") return is_one_of(l, {"academic", "college", "undergraduate"});
        return study(next) || is_one_of(next, {"in", "of", "at", "for", "to", "by", "before", "from", "and", "or", "with", "prior", "toward",
                                               "towards", "completed", "level", "program", "programs", "credit", "credits", "institution", "is", "required"});
    }
    return false;
}

double years_in(const std::string &line) {
    // "3-5 years": the dash is a "to"
    std::string s = line;
    for (size_t i = 1; i + 1 < s.size(); i++)
        if ((s[i] == '-' || (unsigned char)s[i] == 0x93) && isdigit((unsigned char)s[i + 1])) {
            size_t b = i;
            if ((unsigned char)s[i] == 0x93 && i >= 2 && (unsigned char)s[i - 1] == 0x80 && (unsigned char)s[i - 2] == 0xE2) b = i - 2;   // an en dash
            else if (s[i] != '-') continue;
            if (b > 0 && isdigit((unsigned char)s[b - 1])) { s.replace(b, i - b + 1, " to "); i = b + 3; }
        }
    std::vector<Word> w = words_of(s);
    double best = 0;
    for (size_t i = 0; i < w.size(); i++) {
        const std::string &u = w[i].low;
        bool years = is_one_of(u, {"year", "years", "yr", "yrs"}), months = is_one_of(u, {"month", "months"});
        if (!years && !months) continue;
        if (w[i].joined == '-') continue;                   // "a 12-year battery life", "five-year plan": not time worked
        if (i + 1 < w.size() && (w[i + 1].low == "old" || (w[i + 1].low == "of" && i + 2 < w.size() && w[i + 2].low == "age"))) continue;
        // the number in front: "5", "5+", "five", "5 or more", "5 plus"
        size_t j = i;
        if (j >= 2 && w[j - 1].low == "more" && w[j - 2].low == "or") j -= 2;
        else if (j >= 1 && (w[j - 1].low == "plus" || w[j - 1].low == "+")) j -= 1;
        if (j == 0) continue;
        double v = number_of(w[j - 1].low);
        size_t first = j - 1;                               // where the amount starts
        // "a year of ...", "a year and a half". Not "130 students a year", which is a rate.
        if (v < 0 && w[j - 1].low == "a" && years && j == i && i + 1 < w.size() && is_one_of(w[i + 1].low, {"of", "and", "in", "as"})) v = 1;
        if (v < 0) continue;
        // a range: the lower end counts
        if (first >= 2 && w[first - 1].low == "to" && number_of(w[first - 2].low) >= 0) { v = number_of(w[first - 2].low); first -= 2; }
        // a time window or a frequency, not experience: "in the last three years", "every two years"
        size_t k = first;
        while (k > 0 && is_one_of(w[k - 1].low, {"the", "at", "least", "a", "minimum", "of", "than", "more", "about", "around", "nearly", "almost", "roughly"})) k--;
        if (k > 0 && is_one_of(w[k - 1].low, {"in", "last", "past", "within", "every", "previous", "next"})) continue;
        if (months) { if (v < 6) continue; v /= 12; }
        else if (i + 3 < w.size() && w[i + 1].low == "and" && w[i + 2].low == "a" && w[i + 3].low == "half") v += 0.5;
        if (v > 40 || school_years(w, i, s)) continue;
        best = std::max(best, v);
    }
    return best;
}

bool says_required(const std::string &line) {
    std::string l = " " + lower(line) + " ";
    if (contains_any(l, {"not required", "no experience required", "isn't required", "aren't required", "not a requirement"})) return false;
    return contains_any(l, {" is required", " are required", "(required)", " required.", " required ", "must have ", "must hold ", "must possess ",
                            "must be a ", "must be an ", "mandatory"});
}

MustHave must_have_of(const std::string &line, bool names_skill) {
    // "RN license; bachelor's degree preferred": each part is read on its own, so "preferred" softens only its own part.
    MustHave all;
    size_t a = 0;
    while (a <= line.size()) {
        size_t b = line.find(';', a);
        if (b == std::string::npos) b = line.size();
        MustHave m = must_have_of_clause(line.substr(a, b - a), names_skill);
        if (m.any()) {
            if (!all.any()) all = m;
            else {                                          // two demanding parts: both count
                if (all.initials.empty()) { all.initials = m.initials; all.any_of = m.any_of; }
                if (all.words.empty() && all.word_initials.empty()) { all.words = m.words; all.word_initials = m.word_initials; }
                if (m.degree > 0 && (all.degree == 0 || m.degree < all.degree)) all.degree = m.degree;
                all.credential = all.credential || m.credential;
                all.label += ", " + m.label;
            }
        }
        a = b + 1;
    }
    return all;
}

bool has_initials(const std::string &text, const std::string &initials) {
    if (initials.size() < 2) return false;
    // as written: a whole word, in the same capitals ("RN", also "RNs")
    for (size_t p = text.find(initials); p != std::string::npos; p = text.find(initials, p + 1)) {
        size_t end = p + initials.size();
        bool left = p == 0 || !word_char((unsigned char)text[p - 1]);
        if (end < text.size() && text[end] == 's') end++;
        bool right = end >= text.size() || !word_char((unsigned char)text[end]);
        if (left && right) return true;
    }
    for (unsigned char c : initials) if (!isalpha(c)) return false;         // "EC2" has no words to stand for
    // spelled out: words in a row whose first letters are the initials ("Registered Nurse", "Bachelor of Science in Nursing").
    // Small words in between are passed over. Long initials (four letters and more) may also pass over one other word
    // ("Advanced Cardiac and Pediatric Life Support" for ACLS). Two-letter initials must start with a capital, or
    // any two words in a row would do ("ran nightly" is not "RN").
    std::string want = lower(initials);
    size_t a = 0;
    while (a <= text.size()) {
        size_t b = text.find('\n', a);
        if (b == std::string::npos) b = text.size();
        std::vector<Word> w = words_of(text.substr(a, b - a));
        for (size_t i = 0; i < w.size(); i++) {
            if (w[i].low[0] != want[0] || small_word(w[i].low) || !isalpha((unsigned char)w[i].raw[0])) continue;
            if (want.size() == 2 && !isupper((unsigned char)w[i].raw[0])) continue;
            size_t k = 1, skipped = 0;
            for (size_t j = i + 1; j < w.size() && k < want.size(); j++) {
                if (w[j].low[0] == want[k] && !(small_word(w[j].low) && want.size() - k > w.size() - j)) k++;
                else if (small_word(w[j].low)) continue;
                else if (want.size() >= 4 && skipped == 0) skipped++;
                else break;
            }
            if (k == want.size()) return true;
        }
        a = b + 1;
    }
    return false;
}

bool shows(const ResumeFacts &r, const MustHave &m) {
    if (!m.initials.empty()) {
        int found = 0;
        for (const std::string &x : m.initials) found += has_initials(r.text, x);
        if (found == 0) return false;
    }
    if (!m.words.empty() || !m.word_initials.empty()) {
        bool found = !m.word_initials.empty() && has_initials(r.text, m.word_initials);
        std::string low = lower(r.text);
        for (const std::string &x : m.words) found = found || has_word_start(low, x);
        if (!found) return false;
    }
    return r.degree >= m.degree;
}

float years_factor(double asked, double shown) {
    if (asked <= 0 || shown >= asked) return 1.0f;
    double gap = (asked - std::max(shown, 0.0)) / asked;    // the share of the asked years that is missing
    return (float)(1.0 - YEARS_GAP_PENALTY * std::sqrt(gap));
}

float must_factor(int credentials, int initials) {
    int c = std::min(std::max(credentials, 0), MUST_MISSING_MAX);
    int i = std::min(std::max(initials, 0), MUST_MISSING_MAX - c);
    return (float)(std::pow((double)MUST_MISSING_FACTOR, (double)c) * std::pow((double)INITIALS_MISSING_FACTOR, (double)i));
}

double year_month(int yyyymm) { return yyyymm / 100 + (yyyymm % 100 - 1) / 12.0; }

double this_month() {
    time_t t = time(nullptr);
    struct tm g;
    gmtime_r(&t, &g);
    return (g.tm_year + 1900) + g.tm_mon / 12.0;
}

ResumeFacts read_resume_facts(const std::string &resume, double today) {
    ResumeFacts f;
    f.text = resume;
    std::vector<std::pair<double, double>> spans;
    char section = 'o';
    size_t a = 0;
    while (a <= resume.size()) {
        size_t b = resume.find('\n', a);
        if (b == std::string::npos) b = resume.size();
        std::string line = trim(resume.substr(a, b - a));
        a = b + 1;
        if (line.empty()) continue;
        char h = resume_heading(line);
        if (h) { section = h; continue; }
        bool listed = section == 's' || skills_label_line(line);
        if (!listed) f.shown += line + "\n";
        std::string low = lower(line);
        // A degree, unless the line says it is not finished yet.
        if (!contains_any(low, {"expected", "pursuing", "candidate", "in progress", "anticipated", "enrolled", "working toward", "present",
                                "currently", "incomplete", "coursework toward"}))
            for (int level : degree_levels(line)) f.degree = std::max(f.degree, level);
        if (section == 'e') continue;                       // years at school are not years of work
        if (!listed) f.years_said = std::max(f.years_said, years_in(line));
        date_ranges(line, today, spans);
    }
    // Years covered by the date ranges, each stretch of time once.
    std::sort(spans.begin(), spans.end());
    double from = 0, to = -1;
    for (const auto &s : spans) {
        if (to < 0) { from = s.first; to = s.second; }
        else if (s.first <= to) to = std::max(to, s.second);
        else { f.years_dated += to - from; from = s.first; to = s.second; }
    }
    if (to >= 0) f.years_dated += to - from;
    return f;
}
