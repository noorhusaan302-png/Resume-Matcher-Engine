// resume.cpp - rule-based resume parsing. See resume.h.
#include "resume.h"
#include "json.h"
#include <cctype>
#include <cstring>

namespace {

std::string lower(std::string s) { for (char &c : s) c = (char)tolower((unsigned char)c); return s; }

std::string trim(const std::string &s) {
    size_t a = 0, b = s.size();
    while (a < b && isspace((unsigned char)s[a])) a++;
    while (b > a && isspace((unsigned char)s[b - 1])) b--;
    return s.substr(a, b - a);
}

// Replace the punctuation PDFs and Word use (long dashes, curly quotes, odd spaces) with plain ASCII.
std::string plain(const std::string &s) {
    std::string o;
    for (size_t i = 0; i < s.size();) {
        unsigned char c = (unsigned char)s[i];
        if (c == 0xC2 && i + 1 < s.size()) {
            unsigned char d = (unsigned char)s[i + 1];
            if (d == 0xA0) { o += ' '; i += 2; continue; }               // no-break space
            if (d == 0xB7) { o += " | "; i += 2; continue; }             // middle dot, used as a separator
            if (d == 0xAD) { i += 2; continue; }                         // soft hyphen
        }
        if (c == 0xE2 && i + 2 < s.size() && (unsigned char)s[i + 1] == 0x80) {
            unsigned char d = (unsigned char)s[i + 2];
            if (d == 0x93 || d == 0x94 || d == 0x92) { o += " - "; i += 3; continue; }   // en dash, em dash
            if (d == 0x98 || d == 0x99) { o += '\''; i += 3; continue; }
            if (d == 0x9C || d == 0x9D) { o += '"'; i += 3; continue; }
            if (d == 0xA2) { o += "\x01"; i += 3; continue; }            // bullet, marked for later
            if ((d >= 0x80 && d <= 0x8B) || d == 0xAF) { o += ' '; i += 3; continue; }
        }
        if (c == '\t') { o += ' '; i++; continue; }
        o += (char)c;
        i++;
    }
    return o;
}

std::string squeeze(const std::string &s) {             // collapse runs of spaces
    std::string o;
    for (char c : s) if (!(c == ' ' && !o.empty() && o.back() == ' ')) o += c;
    return trim(o);
}

struct Line { std::string text; bool bullet; };

std::vector<Line> lines_of(const std::string &text) {
    std::vector<Line> out;
    std::string cur;
    auto flush = [&]() {
        std::string t = trim(cur);
        cur.clear();
        bool bullet = false;
        while (!t.empty() && (t[0] == '\x01' || ((t[0] == '-' || t[0] == '*' || t[0] == 'o') && t.size() > 1 && t[1] == ' '))) {
            bullet = true;
            t = trim(t.substr(1));
        }
        for (char &c : t) if (c == '\x01') c = ' ';
        t = squeeze(t);
        if (!t.empty() || bullet) out.push_back({t, bullet});
    };
    for (char c : plain(text)) {
        if (c == '\n') flush();
        else if (c != '\r') cur += c;
    }
    flush();
    // a bullet mark alone on its line belongs to the next line (some PDF extractors do this)
    std::vector<Line> fixed;
    bool pending = false;
    for (Line &l : out) {
        if (l.text.empty()) { pending = pending || l.bullet; continue; }
        if (pending) l.bullet = true;
        pending = false;
        fixed.push_back(l);
    }
    return fixed;
}

int word_count(const std::string &s) {
    int n = 0;
    bool in = false;
    for (unsigned char c : s) {
        if (isalnum(c)) { if (!in) n++; in = true; }
        else if (c == ' ') in = false;
    }
    return n;
}

enum Section { Header, Education, Skills, Projects, Experience, Other };

// Is this line a section heading, and which one?
bool heading(const std::string &line, Section &sec) {
    if (line.size() > 45 || word_count(line) > 5) return false;
    std::string l = lower(line);
    while (!l.empty() && (l.back() == ':' || l.back() == ' ')) l.pop_back();
    struct H { Section s; const char *names[12]; };
    static const H table[] = {
        {Education, {"education", "academics", "academic background", nullptr}},
        {Skills, {"skills", "technical skills", "skills & tools", "skills and tools", "technologies", "core skills", "languages and tools", nullptr}},
        {Projects, {"projects", "personal projects", "technical projects", "selected projects", "academic projects", "side projects", nullptr}},
        {Experience, {"experience", "work experience", "professional experience", "employment", "research experience",
                      "relevant experience", "internships", "work history", nullptr}},
        {Other, {"summary", "objective", "awards", "honors", "certifications", "activities", "leadership", "publications",
                 "interests", "volunteering", nullptr}},
    };
    for (const H &h : table)
        for (int i = 0; h.names[i]; i++)
            if (l == h.names[i]) { sec = h.s; return true; }
    return false;
}

bool has_word(const std::string &low, const char *w) {
    size_t n = strlen(w);
    for (size_t p = low.find(w); p != std::string::npos; p = low.find(w, p + 1)) {
        bool left = p == 0 || !isalpha((unsigned char)low[p - 1]);
        bool right = p + n >= low.size() || !isalpha((unsigned char)low[p + n]);
        if (left && right) return true;
    }
    return false;
}

bool date_word(const std::string &w) {
    std::string l = lower(w);
    while (!l.empty() && strchr(".,()", l.back())) l.pop_back();
    while (!l.empty() && l[0] == '(') l.erase(l.begin());
    if (l.empty() || l == "-" || l == "to" || l == "present" || l == "current" || l == "now" || l == "expected" || l == "|") return true;
    static const char *months[] = {"jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
                                   "january", "february", "march", "april", "june", "july", "august", "september", "october",
                                   "november", "december", "spring", "summer", "fall", "winter"};
    for (const char *m : months) if (l == m) return true;
    if (l.size() == 4 && isdigit((unsigned char)l[0]) && (l.compare(0, 2, "19") == 0 || l.compare(0, 2, "20") == 0)) {
        for (char c : l) if (!isdigit((unsigned char)c)) return false;
        return true;
    }
    return false;
}

// If the line ends with a date or date range, cut it off and return it.
std::string take_dates(std::string &line) {
    std::vector<std::pair<size_t, std::string>> words;        // start offset, word
    for (size_t i = 0; i < line.size();) {
        while (i < line.size() && line[i] == ' ') i++;
        size_t st = i;
        while (i < line.size() && line[i] != ' ') i++;
        if (i > st) words.push_back({st, line.substr(st, i - st)});
    }
    size_t k = words.size();
    bool year = false;
    while (k > 0 && date_word(words[k - 1].second)) {
        const std::string &w = words[k - 1].second;
        if (isdigit((unsigned char)w[0]) || lower(w).find("present") == 0) year = true;
        k--;
    }
    while (k < words.size() && (words[k].second == "-" || words[k].second == "|" || lower(words[k].second) == "to")) k++;   // no leading dash
    if (k >= words.size() || !year) return "";
    std::string dates = trim(line.substr(words[k].first));
    line = trim(line.substr(0, words[k].first));
    while (!line.empty() && strchr("|-,(", line.back())) { line.pop_back(); line = trim(line); }
    while (!dates.empty() && strchr("|)", dates.back())) { dates.pop_back(); dates = trim(dates); }
    return dates;
}

// Split "a, b (c, d), e" on the commas that are not inside brackets.
std::vector<std::string> split_items(const std::string &s) {
    std::vector<std::string> out;
    std::string cur;
    int depth = 0;
    for (char c : s) {
        if (c == '(') depth++;
        if (c == ')' && depth > 0) depth--;
        if ((c == ',' || c == ';') && depth == 0) { if (!trim(cur).empty()) out.push_back(trim(cur)); cur.clear(); }
        else cur += c;
    }
    if (!trim(cur).empty()) out.push_back(trim(cur));
    return out;
}

// "George Mason University Fairfax, VA" (two PDF columns read as one line): cut the "City, ST" off the end.
std::string take_location(std::string &s) {
    size_t n = s.size();
    if (n < 6 || s[n - 4] != ',' || s[n - 3] != ' ' || !isupper((unsigned char)s[n - 2]) || !isupper((unsigned char)s[n - 1])) return "";
    size_t city = s.rfind(' ', n - 5);                       // start of the city's last word
    if (city == std::string::npos) return "";
    static const char *two_word[] = {"St.", "San", "New", "Los", "Las", "Fort", "El", "Santa", "Salt", "Des", "Ann", "Palo", "Mountain", "College", "Santa", "Baton", "Grand", "Long", "Kansas", "Oklahoma", "Jersey", "Virginia"};
    size_t before = s.rfind(' ', city - 1);
    std::string prev = s.substr(before == std::string::npos ? 0 : before + 1, city - (before == std::string::npos ? 0 : before + 1));
    for (const char *w : two_word)
        if (prev == w && before != std::string::npos) city = before;
    std::string loc = trim(s.substr(city));
    s = trim(s.substr(0, city));
    while (!s.empty() && strchr(",|-", s.back())) { s.pop_back(); s = trim(s); }
    return loc;
}

bool no_dates(std::string line) { return take_dates(line).empty(); }

bool looks_like_sentence(const std::string &s) { return word_count(s) >= 9 || (!s.empty() && s.back() == '.' && word_count(s) >= 5); }

void header_line(const std::string &line, ParsedResume &r) {
    std::string rest;
    for (const std::string &part : split_items([&] { std::string t = line; for (char &c : t) if (c == '|') c = ','; return t; }())) {
        std::string l = lower(part);
        int digits = 0;
        for (unsigned char c : part) digits += isdigit(c) ? 1 : 0;
        bool phoneish = digits >= 10 && digits <= 13 && part.size() <= 22 && part.find_first_not_of("0123456789 ()+-.") == std::string::npos;
        if (part.find('@') != std::string::npos && part.find(' ') == std::string::npos) { if (r.email.empty()) r.email = part; }
        else if (phoneish) { if (r.phone.empty()) r.phone = part; }
        else if (l.find("linkedin.com") != std::string::npos || l.find("github.com") != std::string::npos ||
                 l.find("http") == 0 || l.find("www.") == 0 || l.find(".io") != std::string::npos || l.find(".dev") != std::string::npos)
            r.links.push_back(part);
        else rest += (rest.empty() ? "" : ", ") + part;
    }
    bool nameish = !rest.empty() && word_count(rest) >= 2 && word_count(rest) <= 6 && rest.find_first_of("0123456789@") == std::string::npos;
    if (r.name.empty() && nameish) {
        // "MUHAMMAD NOOR" -> "Muhammad Noor"
        bool caps = true;
        for (unsigned char c : rest) if (islower(c)) caps = false;
        if (caps) { bool start = true; for (char &c : rest) { c = start ? c : (char)tolower((unsigned char)c); start = (c == ' ' || c == '-'); } }
        r.name = rest;
    } else if (!rest.empty()) r.other.push_back(rest);
}

}  // namespace

ParsedResume parse_resume(const std::string &text) {
    ParsedResume r;
    Section sec = Header;
    std::vector<ResumeEntry> *list = nullptr;
    bool last_was_bullet = false;
    int head_lines = 0;                                   // non-bullet lines seen since the current entry started

    for (const Line &ln : lines_of(text)) {
        std::string line = ln.text;
        Section s = Other;
        if (!ln.bullet && heading(line, s)) {
            sec = s;
            list = sec == Projects ? &r.projects : sec == Experience ? &r.experience : nullptr;
            last_was_bullet = false;
            head_lines = 0;
            continue;
        }
        std::string low = lower(line);

        if (sec == Header) {
            // a resume with no headings may still have a "Skills: a, b, c" line
            size_t colon = line.find(':');
            std::string label = colon == std::string::npos ? "" : lower(trim(line.substr(0, colon)));
            if (label == "skills" || label == "technical skills" || label == "languages" || label == "tools" || label == "technologies")
                r.skills.push_back({trim(line.substr(0, colon)), split_items(line.substr(colon + 1))});
            else if (ln.bullet || looks_like_sentence(line)) r.other.push_back(line);
            else header_line(line, r);
            continue;
        }

        if (sec == Education) {
            bool is_school = has_word(low, "university") || has_word(low, "college") || has_word(low, "institute") || has_word(low, "school");
            bool is_degree = low.find("b.s") != std::string::npos || low.find("b.a") != std::string::npos || low.find("m.s") != std::string::npos ||
                             has_word(low, "bachelor") || has_word(low, "master") || has_word(low, "associate") || low.find("ph.d") != std::string::npos ||
                             has_word(low, "bs") || has_word(low, "ba") || has_word(low, "ms");
            if (is_degree && r.degree.empty()) {
                // "B.S. in Computer Science | Expected Dec 2028 | Dean's List" -> degree and graduation
                std::vector<std::string> parts;
                { std::string t = line; std::string cur; for (char c : t) { if (c == '|') { parts.push_back(trim(cur)); cur.clear(); } else cur += c; } parts.push_back(trim(cur)); }
                for (std::string &p : parts) {
                    if (p.empty()) continue;
                    std::string copy = p, d = take_dates(copy);
                    std::string pl = lower(p);
                    bool deg = pl.find("b.s") != std::string::npos || pl.find("b.a") != std::string::npos || pl.find("m.s") != std::string::npos ||
                               has_word(pl, "bachelor") || has_word(pl, "master") || has_word(pl, "associate") || pl.find("ph.d") != std::string::npos ||
                               has_word(pl, "bs") || has_word(pl, "ba") || has_word(pl, "ms");
                    if (deg && r.degree.empty()) { r.degree = d.empty() ? p : copy; if (!d.empty() && r.graduation.empty()) r.graduation = d; }
                    else if (!d.empty() && r.graduation.empty()) r.graduation = d;
                    else if (is_school && r.school.empty() && (has_word(pl, "university") || has_word(pl, "college") || has_word(pl, "institute"))) r.school = p;
                    else r.other.push_back(p);
                }
            } else if (is_school && r.school.empty() && !ln.bullet) {
                std::string copy = line;
                std::string d = take_dates(copy);
                if (!d.empty() && r.graduation.empty()) r.graduation = d;
                size_t bar = copy.find('|');
                r.school = trim(bar == std::string::npos ? copy : copy.substr(0, bar));
                std::string loc = take_location(r.school);
                if (!loc.empty()) r.school_location = loc;
            } else if (!line.empty()) r.other.push_back(line);
            continue;
        }

        if (sec == Skills) {
            size_t colon = line.find(':');
            bool cat = colon != std::string::npos && colon < 40 && colon + 1 < line.size();
            if (cat) r.skills.push_back({trim(line.substr(0, colon)), split_items(line.substr(colon + 1))});
            else if (!r.skills.empty() && !ln.bullet && (line.find(',') != std::string::npos || !looks_like_sentence(line))) {   // a wrapped line: more of the same list
                std::vector<std::string> more = split_items(line);
                std::vector<std::string> &items = r.skills.back().second;
                if (!items.empty() && !more.empty() && !line.empty() && islower((unsigned char)line[0])) { items.back() += " " + more[0]; more.erase(more.begin()); }
                items.insert(items.end(), more.begin(), more.end());
            } else r.skills.push_back({"Skills", split_items(line)});
            continue;
        }

        if (list) {
            // A wrapped bullet: the line before was a bullet that did not finish its sentence.
            if (!ln.bullet && last_was_bullet && !list->empty() && !list->back().bullets.empty()) {
                std::string &prev = list->back().bullets.back();
                std::string probe = line;
                bool headerish = !take_dates(probe).empty() || line.find(" | ") != std::string::npos;
                if (!headerish && (prev.empty() || prev.back() != '.' || islower((unsigned char)line[0]))) { prev += " " + line; continue; }
            }
            if (ln.bullet || (!list->empty() && head_lines > 0 && looks_like_sentence(line) && no_dates(line))) {
                if (list->empty()) list->push_back(ResumeEntry());
                list->back().bullets.push_back(line);
                last_was_bullet = true;
                continue;
            }
            // A heading line of an entry: title, employer, dates, technologies.
            std::string dates = take_dates(line);
            bool start_new = list->empty() || !list->back().bullets.empty() || head_lines >= 2;
            if (start_new) { list->push_back(ResumeEntry()); head_lines = 0; }
            ResumeEntry &e = list->back();
            if (!dates.empty() && e.dates.empty()) e.dates = dates;
            if (sec == Experience) { std::string loc = take_location(line); if (!loc.empty() && e.location.empty()) e.location = loc; }
            // drop a trailing "| GitHub" style link label
            for (const char *tail : {" | GitHub", " | Github", " | Link", " | Demo", " | Code"}) {
                size_t n = strlen(tail);
                if (line.size() >= n && line.compare(line.size() - n, n, tail) == 0) line = trim(line.substr(0, line.size() - n));
            }
            if (sec == Projects) {
                size_t dash = line.find(" - ");
                size_t bar = line.find(" | ");
                size_t cut = std::min(dash, bar);
                if (e.title.empty()) {
                    e.title = trim(cut == std::string::npos ? line : line.substr(0, cut));
                    if (cut != std::string::npos) e.tech = trim(line.substr(cut + 3));
                    // "Chess Engine (C++, SDL)": the brackets hold the technologies
                    size_t open = e.title.rfind(" ("), close = e.title.size();
                    if (e.tech.empty() && open != std::string::npos && close > 0 && e.title[close - 1] == ')') {
                        e.tech = e.title.substr(open + 2, close - open - 3);
                        e.title = trim(e.title.substr(0, open));
                    }
                } else if (e.tech.empty()) e.tech = line;
            } else {
                // Experience: usually two lines, employer and job title, in either order.
                size_t bar = line.find(" | ");
                if (bar != std::string::npos && e.title.empty() && e.org.empty()) {
                    e.title = trim(line.substr(0, bar));
                    e.org = trim(line.substr(bar + 3));
                } else if (head_lines == 0) {
                    e.org = line;                              // first line; may be swapped below
                } else if (e.title.empty()) {
                    e.title = line;
                }
                // "Job title, Company" on one line with nothing after it
            }
            head_lines++;
            last_was_bullet = false;
            continue;
        }
        if (!line.empty()) r.other.push_back(line);
    }

    // Experience entries with one heading line: that line is the title, not the employer.
    for (ResumeEntry &e : r.experience) {
        if (e.title.empty() && !e.org.empty()) {
            size_t comma = e.org.find(", ");
            if (comma != std::string::npos) { e.title = trim(e.org.substr(0, comma)); e.org = trim(e.org.substr(comma + 2)); }
            else std::swap(e.title, e.org);
        }
        // "Company  City, ST" from two columns: keep a trailing "City, ST" out of nothing; leave as is.
    }
    return r;
}

std::string resume_json(const ParsedResume &r) {
    auto list = [](const std::vector<std::string> &v) {
        std::string o = "[";
        for (size_t i = 0; i < v.size(); i++) o += (i ? "," : "") + json_string(v[i]);
        return o + "]";
    };
    auto entries = [&](const std::vector<ResumeEntry> &v) {
        std::string o = "[";
        for (size_t i = 0; i < v.size(); i++) {
            const ResumeEntry &e = v[i];
            o += (i ? "," : "");
            o += "{\"title\":" + json_string(e.title) + ",\"org\":" + json_string(e.org) + ",\"dates\":" + json_string(e.dates) +
                 ",\"location\":" + json_string(e.location) + ",\"tech\":" + json_string(e.tech) + ",\"bullets\":" + list(e.bullets) + "}";
        }
        return o + "]";
    };
    std::string o = "{\"name\":" + json_string(r.name) + ",\"email\":" + json_string(r.email) + ",\"phone\":" + json_string(r.phone) +
                    ",\"links\":" + list(r.links) + ",\"education\":{\"school\":" + json_string(r.school) + ",\"degree\":" +
                    json_string(r.degree) + ",\"graduation\":" + json_string(r.graduation) + ",\"location\":" + json_string(r.school_location) + "},\"skills\":[";
    for (size_t i = 0; i < r.skills.size(); i++) {
        o += (i ? "," : "");
        o += "{\"category\":" + json_string(r.skills[i].first) + ",\"items\":" + list(r.skills[i].second) + "}";
    }
    o += "],\"projects\":" + entries(r.projects) + ",\"experience\":" + entries(r.experience) + ",\"other\":" + list(r.other) + "}";
    return o;
}
