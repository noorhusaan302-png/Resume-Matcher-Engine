// fit_rules.h - checks on top of the line-by-line score. No model: plain text rules, unit-testable alone.
//
// The line-by-line score asks "is there a resume line close in meaning to this requirement?". That is the
// wrong question for three kinds of requirement, where close wording is not enough:
//
//   must-haves   A required line that names a licence, a certification or a degree, or names something by
//                its initials (RN, CDL), is met only when the resume itself has it. A nearby line
//                ("Practical Nursing diploma" for "RN license") does not count.
//   years        "5+ years of ..." is compared with the years the resume shows: what it says about itself
//                ("six years of experience"), or else its dates of work.
//   listed/used  Whether a named skill is only in the resume's skills list, or also in a line of work.
//
// Nothing here knows a credential by name. A credential is recognised by the words around it that any post
// uses ("license", "certified", "degree"), and what is then looked for in the resume comes from the post's line.
//
// The constants were set on the tuning half of the evaluation set and checked on the held-out half
// (eval/IMPROVEMENT_PROTOCOL.md).
#pragma once
#include <string>
#include <vector>

// A required licence, certification or degree the resume does not show multiplies the job's fit by this, for each one.
const float MUST_MISSING_FACTOR = 0.65f;
// The same for a required line that only names something by its initials ("Two years of ICU experience"), with no
// word like "license" next to it: weaker evidence that it is a must-have, so a smaller cut.
const float INITIALS_MISSING_FACTOR = 0.80f;
// No more than this many missing must-haves are counted, so a long list of them cannot take a fit to nothing.
const int MUST_MISSING_MAX = 2;
// A line whose must-have the resume does not show scores at most this, however close the wording.
const float UNMET_LINE_SCORE = 0.20f;
// Years: with a share g of the asked years missing, the fit is multiplied by 1 - YEARS_GAP_PENALTY * sqrt(g).
// Having more years than asked changes nothing.
const float YEARS_GAP_PENALTY = 0.40f;
// The years a resume states in words are believed unless its dates cover more than this many times as much.
const float SAID_YEARS_TRUST = 2.0f;
// What a skill counts that is only in the resume's skills list, against 1 for one shown in a line of work.
// 1 = no difference. Lower values were tried and made agreement with the judge worse, so listed-only skills
// are reported ("skills_listed_only") and not scored down.
const float LISTED_SKILL_CREDIT = 1.0f;

// "5+ years of Java", "three to five years", "at least 2 years", "18 months of ..." -> the years a line asks
// for or states (the lower end of a range). 0 = none. Ages ("21 years old") and time windows ("in the last
// three years") are not years of experience, and neither are years at school ("one year of education").
double years_in(const std::string &line);

// What a job line insists on.
struct MustHave {
    std::vector<std::string> initials;     // "RN", "BLS": looked for as written, or as the words they stand for
    bool any_of = false;                   // "X or Y": one of the initials is enough
    std::vector<std::string> words;        // "forklift" from "forklift certification": the resume must have one of these words...
    std::string word_initials;             // ...or these initials ("LPN" for "Licensed Practical Nurse")
    int degree = 0;                        // 1 associate, 2 bachelor, 3 master, 4 doctorate; 0 = none asked
    bool credential = false;               // the line says licence, certification, degree or the like (not initials alone)
    std::string label;                     // for people: "RN", "forklift certification", "bachelor's degree"
    bool any() const { return !initials.empty() || !words.empty() || !word_initials.empty() || degree > 0; }
};
// `names_skill`: the line holds a skill of the lexicon. Such a line is already checked word for word, so its
// initials only count as a must-have next to a word like "certification".
MustHave must_have_of(const std::string &line, bool names_skill);
// Does the line itself say it is required ("... is required", "must have ...")? For posts with no sections.
bool says_required(const std::string &line);

// What the rules need to know about a resume.
struct ResumeFacts {
    std::string text;                      // all of it
    std::string shown;                     // without its skills lists: where a skill counts as used
    double years_said = 0;                 // the most years it states in words ("six years of experience")
    double years_dated = 0;                // years covered by its date ranges, education left out, overlaps once
    int degree = 0;                        // highest degree held (one still being studied for does not count)
    // What it says about itself comes first: dates also cover gaps and other kinds of work. But a statement far
    // under the dates ("two years as team lead" in a ten-year career) was about one job, and then the dates count.
    double years() const { return years_said > 0 && years_dated <= SAID_YEARS_TRUST * years_said ? years_said : years_dated; }
};
// `today` is what "present" means in a date range, as a year with a fraction (2026.5 = July 2026).
ResumeFacts read_resume_facts(const std::string &resume, double today);
double this_month();                       // today, from the clock, in that form
double year_month(int yyyymm);             // 202612 -> 2026 + 11/12

// Initials as a whole word ("RN"), or the words they stand for, in order ("Registered Nurse").
bool has_initials(const std::string &text, const std::string &initials);
bool shows(const ResumeFacts &resume, const MustHave &must);
// What the fit is multiplied by when the post asks for `asked` years and the resume shows `shown`.
float years_factor(double asked, double shown);
// And for required must-haves the resume does not show: `credentials` said with a word like "license" or
// "degree", `initials` only named by initials.
float must_factor(int credentials, int initials);
