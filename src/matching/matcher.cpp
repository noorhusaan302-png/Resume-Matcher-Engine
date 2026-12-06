// matcher.cpp - text splitting, the skills lexicon, and the retrieve-then-rerank match.
#include "matcher.h"
#include "json.h"
#include <algorithm>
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
          "eeo statement", "our commitment", "how we work", "our culture", "next steps"},
         {"location", "locations", "eeo", "the team", "team", "about", "company", "culture"}},
        {Kind::Preferred,
         {"preferred", "nice to have", "nice-to-have", "bonus points", "a plus", "desired", "extra credit",
          "it would be great", "even better", "stand out", "good to have", "may work on", "example projects", "sample projects"},
         {"plus", "pluses", "ideally"}},
        {Kind::Required,
         {"requirement", "required", "qualification", "what you bring", "what you'll bring", "what you will bring",
          "what we're looking for", "what we are looking for", "who you are", "must have", "must-have", "about you",
          "what you need", "what you'll need", "you should have", "your background", "your profile",
          "we're looking for", "skills and experience", "skills & experience", "experience and skills",
          "you might be a fit", "you may be a fit", "you'd be a great fit", "excited to meet", "students who",
          "candidates who", "you'll need", "what we look for", "what we're seeking"},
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
                    if (is_h) { kind = k; line = trim(line.substr(colon + 1)); open = false; }
                }
                // "Requirements" or "What you'll do:" on a line of its own
                bool sentence = line.back() == '.' || line.back() == '!' || line.back() == '?';
                if (!is_h && !sentence) {
                    Kind k = heading_kind(line, is_h);
                    if (is_h) { kind = k; open = false; continue; }
                    if (looks_like_title(line) && find_skills(line).empty()) { open = false; continue; }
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
            if (content_words(p) < 3 || p.size() < 15) continue;
            if (p.size() > 1000) p.resize(1000);
            Kind k = r.kind;
            if (job && (looks_boilerplate(p) || is_logistics(p))) k = Kind::Boilerplate;
            out.push_back({p, k});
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
    {"operating systems", {"operating systems", "operating system"}},
    {"networking", {"networking", "tcp/ip", "socket programming", "sockets"}},
    {"embedded", {"embedded systems", "embedded software", "firmware"}}, {"compilers", {"compilers", "compiler"}},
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
    {"Canva", {"canva"}}, {"Adobe Creative Suite", {"adobe creative suite", "photoshop", "illustrator", "adobe"}},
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
    return has_any(l, {"returning to school", "return to school", "communicat", "interpersonal", "team player",
                       "self-starter", "self starter", "passion", "eager to learn", "willing to", "attention to detail",
                       "work independently", "fast-paced", "fast paced", "authorized to work", "available to work",
                       "available for", "must be able to", "must be enrolled", "legally"});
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

}  // namespace

std::vector<TextChunk> split_resume(const std::string &text) { return split_text(text, false); }
std::vector<TextChunk> split_job(const std::string &text) { return split_text(text, true); }

std::vector<std::string> find_skills(const std::string &text) {
    std::string low = lower(text);
    std::vector<std::string> out;
    for (const Skill &s : SKILLS) {
        bool found = false;
        for (const char *a : s.aliases) {
            bool has_upper = false;
            for (const char *p = a; *p; p++) if (isupper((unsigned char)*p)) has_upper = true;
            if (has_upper ? has_term(text, a) : has_term(low, a)) { found = true; break; }
        }
        if (found) out.push_back(s.name);
    }
    return out;
}

// ---------------------------------------------------------------- embedding with the cache

std::vector<std::vector<float>> Matcher::embed_all(const std::vector<std::string> &texts, size_t *hits, size_t *misses,
                                                   long *tokens) {
    std::vector<std::vector<float>> out(texts.size());
    std::vector<size_t> todo;
    for (size_t i = 0; i < texts.size(); i++)
        if (!cache_.get(texts[i], out[i])) todo.push_back(i);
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
        for (size_t k = 0; k < todo.size(); k++) {
            out[todo[k]] = std::move(vecs[k]);
            cache_.put(texts[todo[k]], out[todo[k]]);
        }
        if (tokens) *tokens += n_tok;
        return out;
    }

    // The encoder keeps no shared state, so several threads can run it at once.
    std::atomic<size_t> next{0};
    std::atomic<long> tok{0};
    auto work = [&]() {
        for (size_t k = next++; k < todo.size(); k = next++) {
            int n = 0;
            out[todo[k]] = enc_.embed(texts[todo[k]], &n);
            tok += n;
        }
    };
    unsigned hw = std::thread::hardware_concurrency();
    size_t n_threads = std::min<size_t>(todo.size(), std::min<unsigned>(hw ? hw : 2, 8));
    std::vector<std::thread> pool;
    for (size_t t = 1; t < n_threads; t++) pool.emplace_back(work);
    if (!todo.empty()) work();
    for (std::thread &t : pool) t.join();

    for (size_t i : todo) cache_.put(texts[i], out[i]);
    if (tokens) *tokens += tok.load();
    return out;
}

// ---------------------------------------------------------------- jobs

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
        if (c.kind == Kind::Required || c.kind == Kind::Preferred || c.kind == Kind::Responsibility) labelled = true;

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

    std::vector<std::string> texts;
    for (const TextChunk &c : chunks) texts.push_back(c.text);
    std::vector<std::vector<float>> vecs = embed_all(texts);

    std::vector<StoredPoint> points;
    for (size_t i = 0; i < chunks.size(); i++) {
        JobChunk jc;
        jc.id = chunk_id_for(job.id, i);
        jc.text = chunks[i].text;
        jc.kind = chunks[i].kind;
        jc.vec = vecs[i];
        jc.skills = find_skills(jc.text);
        bool scored = labelled ? (jc.kind != Kind::Other && jc.kind != Kind::Boilerplate) : (jc.kind != Kind::Boilerplate);
        if (!scored && jc.kind == Kind::Other) jc.kind = Kind::Boilerplate;      // intro text outside the sections
        if (scored) { job.n_scored++; points.push_back({jc.id, job.id, jc.vec}); }
        job.chunks.push_back(std::move(jc));
    }
    if (job.n_scored == 0) { err = "the job text has no requirements to score (only boilerplate was found)"; return false; }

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
            if (c.kind != Kind::Boilerplate) doc += "\n" + c.text;
        keywords_.add(job.id, doc);
        jobs_.push_back(std::make_shared<const Job>(std::move(job)));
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
        save_file();
    }
    std::string err;
    store_.remove_job(id, err);
    return true;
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
                    float sc = cosine(c.vec, rvecs[i]);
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
        std::set<std::string> job_have, job_missing;
        double sum = 0, wsum = 0;
        for (size_t ci = 0; ci < job.chunks.size(); ci++) {
            const JobChunk &c = job.chunks[ci];
            if (c.kind == Kind::Boilerplate) continue;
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
            if (use_skills)
                for (const std::string &s : c.skills) {
                    if (have.count(s)) rm.skills_have.push_back(s);
                    else rm.skills_missing.push_back(s);
                }
            // "X, Y or Z" is met by any one of them, so the others are not gaps.
            float skill_part = use_skills ? (float)rm.skills_have.size() / c.skills.size() : 0;
            if (!rm.skills_have.empty() && is_any_of(c.text)) { skill_part = 1; rm.skills_missing.clear(); }
            rm.feat.skill = skill_part;
            rm.feat.has_skills = use_skills ? 1.0f : 0.0f;
            for (const std::string &s : rm.skills_have) job_have.insert(s);
            for (const std::string &s : rm.skills_missing) job_missing.insert(s);
            if (trained) rm.score = scorer_->predict(rm.feat);         // learned from labelled examples
            else if (!use_skills) rm.score = rm.semantic;              // the hand-tuned formula
            else rm.score = W_MEANING * rm.semantic + W_SKILLS * skill_part;
            rm.matched = rm.score >= threshold;
            float w = kind_weight(c.kind);
            if (!use_skills && is_soft(c.text)) w *= SOFT_WEIGHT;
            sum += w * rm.score;
            wsum += w;
            jm.total++;
            if (rm.matched) jm.matched++;
            jm.reqs.push_back(std::move(rm));
        }
        if (jm.total == 0) continue;
        jm.fit = wsum > 0 ? (float)(sum / wsum) : 0;
        // keep lexicon order for display
        for (const std::string &s : find_skills(job.text)) {
            if (job_have.count(s)) jm.skills_have.push_back(s);
            else if (job_missing.count(s)) jm.skills_missing.push_back(s);
        }
        std::stable_sort(jm.reqs.begin(), jm.reqs.end(), [](const ReqMatch &a, const ReqMatch &b) { return a.score > b.score; });
        res.jobs.push_back(std::move(jm));
    }
    // A job with no fetched description is scored on its title alone, which says little: those go
    // after every job that was scored on its real requirements, each group best first.
    std::stable_sort(res.jobs.begin(), res.jobs.end(), [](const JobMatch &a, const JobMatch &b) {
        if (a.meta.title_only != b.meta.title_only) return !a.meta.title_only;
        return a.fit > b.fit;
    });
    if ((int)res.jobs.size() > top_k) res.jobs.resize(top_k);
    res.seconds = now_s() - t0;
    res.t_score = res.seconds - res.t_embed - res.t_search - res.t_keyword - res.t_rerank;   // comparing lines, the scorer, sorting
    return res;
}
