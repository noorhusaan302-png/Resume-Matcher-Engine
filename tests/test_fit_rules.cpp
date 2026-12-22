// Checks the rules of fit_rules.h, which need no model:
//   the years a line asks for, what counts as a must-have (licence, certification, degree, initials)
//   and what does not (wished for, got later, an example, a negation), initials found as written or
//   spelled out, what is read from a resume (years said and dated, degree, the text outside its
//   skills lists) and the two factors the fit is multiplied by.
//
//   make test_rules
//
// The texts were written for this test. None is from the evaluation set.
#include "fit_rules.h"
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

static int passed = 0, failed = 0;
static void check(const char *name, bool ok, const std::string &detail = "") {
    printf("  %s  %s%s%s\n", ok ? "ok  " : "FAIL", name, detail.empty() ? "" : "   ", detail.c_str());
    (ok ? passed : failed)++;
}
static bool near(double a, double b) { return std::fabs(a - b) < 1e-6; }
static void years(const char *line, double want) {
    double got = years_in(line);
    check(line, near(got, want), near(got, want) ? "" : "got " + std::to_string(got) + ", wanted " + std::to_string(want));
}
static std::string show(const MustHave &m) {
    std::string s = "initials[";
    for (const std::string &x : m.initials) s += x + " ";
    s += "] words[";
    for (const std::string &x : m.words) s += x + " ";
    return s + "] word_initials[" + m.word_initials + "] degree " + std::to_string(m.degree) + (m.credential ? " credential" : "");
}
typedef std::vector<std::string> List;

static const double DEC_2026 = 2026 + 11 / 12.0;

static void test_years() {
    printf("years a line asks for\n");
    years("5+ years of professional Java development", 5);
    years("Five years of welding, at least one as a lead", 5);
    // years at school are not years of work
    years("Must have completed at least one year of education", 0);
    years("Completed at least one year of college-level coursework in programming", 0);
    years("Two years of undergraduate study by the start of the program", 0);
    years("One year of law school before the internship starts", 0);
    years("Working toward a four year degree in biology", 0);
    years("1+ years of academic experience with Verilog", 0);
    years("High school diploma and two years of office experience", 2);
    years("Two years of university teaching experience", 2);
    years("Three years as a school nurse", 3);
    years("Four years of school nursing", 4);
    years("Three years in higher education", 3);
    years("One year of college, and 2 years of retail experience", 2);
    years("3-5 years of experience with payroll", 3);
    years("Three to five years in retail management", 3);
    years("3\xE2\x80\x93" "5 years in a call centre", 3);
    years("At least 2 years of customer support", 2);
    years("Minimum of 4 years' experience in sales", 4);
    years("7 or more years in logistics", 7);
    years("10+ years of software engineering, with 4+ in streaming systems", 10);
    years("1+ year in a help desk role", 1);
    years("A year of teaching experience", 1);
    years("18 months of recent line cook experience", 1.5);
    years("a year and a half as an analyst", 1.5);
    years("2 yrs of bookkeeping", 2);
    printf("not years of experience\n");
    years("At least 21 years old", 0);
    years("Must be 18 years of age or older", 0);
    years("No more than two moving violations in three years", 0);
    years("Graduated within the past 2 years", 0);
    years("Licence renewed every two years", 0);
    years("Strong written communication", 0);
    years("3 months of probation", 0);
    years("Founded 150 years ago", 0);
    years("Taught statistics to 130 students a year", 0);
    years("Firmware for a meter with a 12-year battery life", 0);
    years("Led the five-year replacement plan", 0);
}

static void test_must_haves() {
    printf("must-haves: licences and certifications\n");
    MustHave m = must_have_of("Active RN license in this state", false);
    check("\"Active RN license\": the initials RN, a credential", m.initials == List{"RN"} && m.credential && m.label == "RN", show(m));
    m = must_have_of("Current BLS and ACLS certification", false);
    check("\"BLS and ACLS certification\": both initials", m.initials == (List{"BLS", "ACLS"}) && !m.any_of, show(m));
    m = must_have_of("PMP or CAPM certification", false);
    check("\"PMP or CAPM\": either one", m.initials == (List{"PMP", "CAPM"}) && m.any_of, show(m));
    m = must_have_of("Current welding certification and 2 years in a fabrication shop", false);
    check("\"welding certification\": no initials, so the word it is about", m.initials.empty() && m.words == List{"welding"} && m.credential, show(m));
    m = must_have_of("Licensed Master Electrician", false);
    check("\"Licensed Master Electrician\": its words, and the initials LME", m.words == (List{"master", "electrician"}) && m.word_initials == "LME", show(m));
    m = must_have_of("Certification in phlebotomy is required", false);
    check("\"Certification in phlebotomy\": the word after \"in\"", m.words == List{"phlebotomy"}, show(m));
    m = must_have_of("CDL-A and one year of tanker driving", false);
    check("\"CDL-A\": initials with a class letter, no word like license needed", m.initials == List{"CDL"} && !m.credential, show(m));
    m = must_have_of("Two years of recent ICU experience", false);
    check("\"ICU experience\": initials alone count, as the weaker kind", m.initials == List{"ICU"} && !m.credential, show(m));
    m = must_have_of("Experience with AWS and Docker", true);
    check("a line that names a lexicon skill is left to the skill check", !m.any(), show(m));
    m = must_have_of("AWS Solutions Architect certification", true);
    check("...unless it says certification", m.initials == List{"AWS"} && m.credential, show(m));

    printf("must-haves: degrees\n");
    m = must_have_of("Bachelor's degree in accounting", false);
    check("bachelor's degree", m.degree == 2 && m.credential && m.label == "bachelor's degree", show(m));
    m = must_have_of("Bachelor's or master's degree in statistics", false);
    check("\"bachelor's or master's\": the lower one is asked", m.degree == 2, show(m));
    m = must_have_of("B.S. or M.S. in Computer Science or a related field", false);
    check("B.S. / M.S. with dots; \"or a related field\" frees the field, not the degree", m.degree == 2 && m.initials.empty(), show(m));
    m = must_have_of("BS/MS in Electrical Engineering", false);
    check("BS/MS without dots, tied by a slash", m.degree == 2 && m.initials.empty(), show(m));
    m = must_have_of("PhD in physics", false);
    check("PhD", m.degree == 4, show(m));
    m = must_have_of("Master of Science in Nursing", false);
    check("Master of Science", m.degree == 3, show(m));
    m = must_have_of("Associate degree in accounting", false);
    check("associate degree", m.degree == 1, show(m));
    m = must_have_of("Experience with MS Office in a busy front office", false);
    check("\"MS Office\" is not a master's degree", m.degree == 0, show(m));
    m = must_have_of("Works as a team with the master data group", false);
    check("\"as\" and \"master data\" are no degrees", m.degree == 0 && !m.any(), show(m));
    m = must_have_of("RN license; bachelor's degree preferred", false);
    check("\"RN license; bachelor's degree preferred\": the licence is asked, the degree is not", m.initials == List{"RN"} && m.degree == 0, show(m));
    m = must_have_of("Bachelor's degree in nursing and an active RN license", false);
    check("a degree and a licence in one line: both", m.initials == List{"RN"} && m.degree == 2, show(m));

    printf("not must-haves\n");
    for (const char *line : {"OSCP or equivalent practical certification", "Degree in engineering, or equivalent experience",
                             "PMP certification preferred", "Forklift certification a plus", "Willing to complete forklift certification",
                             "Ability to obtain a Secret clearance", "Currently pursuing a bachelor's degree in computer science",
                             "Enrolled in a BS/MS program in engineering", "CPR certification within 90 days of hire",
                             "No CDL required", "No DUI in the last five years", "High school diploma or GED",
                             "Bug bounty or CTF participation", "Experience with SAP or a similar system",
                             "A microcontroller board such as an STM32 or ESP32", "Strong written communication",
                             "REQUIREMENTS FOR ALL STAFF", "MUST have a clean driving record", "Based in Austin, TX or Denver, CO",
                             "Candidate for a Bachelor's degree graduating in 2028"}) {
        m = must_have_of(line, false);
        check(line, !m.any(), show(m));
    }
    check("says_required: \"A valid license is required\"", says_required("A valid license is required"));
    check("says_required: \"Must have a food handler card\"", says_required("Must have a food handler card"));
    check("says_required: not \"Experience is not required\"", !says_required("Prior experience is not required"));
    check("says_required: not a plain line", !says_required("Experience with spreadsheets"));
}

static void test_initials() {
    printf("initials in a resume\n");
    check("as written", has_initials("Jo Park, RN\nSix years on a surgical ward", "RN"));
    check("plural", has_initials("Precepted four new RNs", "RN"));
    check("spelled out", has_initials("Registered Nurse, state of Ohio, licensed 2021", "RN"));
    check("spelled out, lower case after the first word", has_initials("Registered nurse, licensed 2021", "RN"));
    check("small words passed over: Bachelor of Science in Nursing is BSN", has_initials("Bachelor of Science in Nursing, 2020", "BSN"));
    check("Commercial Driver's License is CDL", has_initials("Commercial Driver's License, Class A", "CDL"));
    check("four letters may pass over one more word", has_initials("Advanced cardiac and pediatric life support cards", "ACLS"));
    check("not inside a longer word", !has_initials("Returned to the BURN unit", "RN") && !has_initials("LPN license", "PN"));
    check("not in other capitals", !has_initials("Learned to rn the floor", "RN"));
    check("two lower-case words in a row are not two-letter initials", !has_initials("ran nightly batch jobs", "RN"));
    check("not across two lines", !has_initials("Registered\nNurse", "RN"));
    check("another credential is not this one", !has_initials("Licensed Practical Nurse, LPN license", "RN"));
    check("initials with a digit are only found as written", has_initials("Moved logs to S3", "S3") && !has_initials("simple three", "S3"));
}

static void test_resume() {
    printf("what is read from a resume\n");
    const char *text =
        "Dana Reyes\n"
        "dana@example.com\n"
        "\n"
        "Summary\n"
        "Bookkeeper with six years of experience in small firms.\n"
        "\n"
        "Experience\n"
        "Bookkeeper, Alder & Finch (2021 to present)\n"
        "- Reconciled 14 bank accounts a month in QuickBooks\n"
        "Accounts Clerk, Tollgate Supply (Mar 2019 - Jun 2021)\n"
        "- Entered invoices and matched purchase orders\n"
        "\n"
        "Education\n"
        "Associate Degree in Accounting, Ridgeline College, 2015 to 2017\n"
        "\n"
        "Skills\n"
        "Excel, QuickBooks, Python\n"
        "Languages: Spanish\n";
    ResumeFacts r = read_resume_facts(text, DEC_2026);
    check("years it says: six", near(r.years_said, 6), std::to_string(r.years_said));
    // Mar 2019 to the end of Jun 2021, then mid 2021 to Dec 2026, touching: Mar 2019 to Dec 2026
    check("years from its dates, an overlap counted once, school left out", near(r.years_dated, DEC_2026 - (2019 + 2 / 12.0)), std::to_string(r.years_dated));
    check("what it says comes before its dates", near(r.years(), 6));
    check("degree: associate", r.degree == 1, std::to_string(r.degree));
    check("the skills list is not a line of work", r.shown.find("Excel, QuickBooks, Python") == std::string::npos && r.shown.find("Spanish") == std::string::npos);
    check("...the lines of work are", r.shown.find("Reconciled 14 bank accounts a month in QuickBooks") != std::string::npos);
    check("the whole text is kept for the must-have check", r.text == text);

    r = read_resume_facts("Sam Okoro\nEDUCATION\nB.S. in Computer Science, Expected May 2028\nPROJECTS\nChess engine in C++\n"
                          "EXPERIENCE\nSoftware Intern, Brightwell Jun 2026 - Aug 2026\n- Wrote Go services\nSKILLS\nLanguages: Go, C++, Rust\n", DEC_2026);
    check("a degree still being studied for is not held", r.degree == 0, std::to_string(r.degree));
    check("a three-month internship is a quarter of a year", near(r.years_dated, 0.25), std::to_string(r.years_dated));
    check("no statement of years: the dates are used", near(r.years(), 0.25));
    check("a project line counts as shown, a \"Languages:\" line does not",
          r.shown.find("Chess engine in C++") != std::string::npos && r.shown.find("Rust") == std::string::npos);

    r = read_resume_facts("Lee Marsh, BSN, RN\nStaff nurse, 2018 - 2022\nCharge nurse, 2022 - present\nM.S. Nursing Education, 2024\n", DEC_2026);
    check("degrees from a name line and an abbreviation: the highest counts", r.degree == 3, std::to_string(r.degree));
    check("\"present\" is the date given, not the clock; a year with no month is its middle", near(r.years_dated, DEC_2026 - 2018.5), std::to_string(r.years_dated));
    r = read_resume_facts("Cook, 2020 to 2022\nCook, 2030 to 2031\nAge: 30 years old\n", DEC_2026);
    check("dates in the future and ages add nothing", near(r.years_dated, 2) && near(r.years_said, 0), std::to_string(r.years_dated));
    r = read_resume_facts("Operations lead\nPlant supervisor, 2014 to 2026\n- Two years as chair of the safety committee\n", DEC_2026);
    check("a statement far under the dates was about one job: the dates count", near(r.years_said, 2) && near(r.years(), 12), std::to_string(r.years()));
    r = read_resume_facts("Six years of experience in payroll\nPayroll clerk, 2019 to present\n", DEC_2026);
    check("a statement near the dates is believed over them", near(r.years(), 6) && r.years_dated > 7, std::to_string(r.years_dated));
    check("year_month: 202612 is December 2026", near(year_month(202612), DEC_2026) && near(year_month(202601), 2026));

    printf("does the resume show a must-have\n");
    ResumeFacts lpn = read_resume_facts("Ana Ruiz\nLicensed Practical Nurse, 2022 to present\nPractical Nursing diploma, 2022\nState LPN license, CPR card\n", DEC_2026);
    ResumeFacts rn = read_resume_facts("Kim Tate, RN\nRegistered Nurse, 2019 to present\nBachelor of Science in Nursing, 2019\nBLS, ACLS\n", DEC_2026);
    check("RN license: an RN shows it", shows(rn, must_have_of("Active RN license", false)));
    check("RN license: an LPN does not, however close the words", !shows(lpn, must_have_of("Active RN license", false)));
    check("BLS and ACLS: shown", shows(rn, must_have_of("Current BLS and ACLS certification", false)));
    check("one of a line's initials is enough (a resume rarely lists every card)", shows(rn, must_have_of("BLS, ACLS and PALS certification", false)));
    check("none of them is not", !shows(lpn, must_have_of("BLS, ACLS and PALS certification", false)));
    check("Licensed Practical Nurse: shown by the words", shows(lpn, must_have_of("Licensed Practical Nurse license", false)));
    check("bachelor's degree: held / not held", shows(rn, must_have_of("Bachelor's degree in nursing", false)) && !shows(lpn, must_have_of("Bachelor's degree in nursing", false)));
    check("a degree and a licence: both are needed", !shows(lpn, must_have_of("Bachelor's degree in nursing and an active LPN license", false)));
    check("welding certification: not in a nurse's resume", !shows(rn, must_have_of("Current welding certification", false)));
}

static void test_factors() {
    printf("the factors on the fit\n");
    check("years: enough, or more than asked, changes nothing", years_factor(5, 5) == 1.0f && years_factor(5, 12) == 1.0f && years_factor(0, 0) == 1.0f);
    check("years: none of five", near(years_factor(5, 0), 1 - YEARS_GAP_PENALTY), std::to_string(years_factor(5, 0)));
    check("years: four of five costs less than one of five", years_factor(5, 4) > years_factor(5, 1) && years_factor(5, 4) < 1);
    check("years: a quarter missing", near(years_factor(4, 3), 1 - YEARS_GAP_PENALTY * 0.5), std::to_string(years_factor(4, 3)));
    check("must-haves: none missing", must_factor(0, 0) == 1.0f);
    check("must-haves: one credential", near(must_factor(1, 0), MUST_MISSING_FACTOR));
    check("must-haves: one named by initials costs less", near(must_factor(0, 1), INITIALS_MISSING_FACTOR) && must_factor(0, 1) > must_factor(1, 0));
    check("must-haves: no more than MUST_MISSING_MAX are counted",
          near(must_factor(5, 0), std::pow(MUST_MISSING_FACTOR, MUST_MISSING_MAX)) && near(must_factor(5, 3), must_factor(MUST_MISSING_MAX, 0)));
    check("must-haves: one of each", near(must_factor(1, 1), MUST_MISSING_FACTOR * INITIALS_MISSING_FACTOR));
    check("a skill only in the skills list is not scored down (lower values made agreement worse)", LISTED_SKILL_CREDIT == 1.0f);
}

int main() {
    test_years();
    test_must_haves();
    test_initials();
    test_resume();
    test_factors();
    printf("\n%d passed, %d failed\n", passed, failed);
    return failed ? 1 : 0;
}
