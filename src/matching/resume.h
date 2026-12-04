// resume.h - turn a resume's plain text into fields: who, where they study, skills, projects, jobs.
//
// Rules, not a model: find the section headings, then read each section the way
// resumes are almost always laid out. It will not get every resume right, and
// anything it cannot place is kept under "other" rather than dropped.
#pragma once
#include <string>
#include <utility>
#include <vector>

struct ResumeEntry {
    std::string title;                 // project name, or job title
    std::string org;                   // employer or school (experience only)
    std::string dates;                 // "Aug 2026 - Present"
    std::string location;              // "Fairfax, VA"
    std::string tech;                  // "C, POSIX Threads, Sockets" (projects)
    std::vector<std::string> bullets;
};

struct ParsedResume {
    std::string name, email, phone;
    std::vector<std::string> links;
    std::string school, school_location, degree, graduation;
    std::vector<std::pair<std::string, std::vector<std::string>>> skills;   // category -> items
    std::vector<ResumeEntry> projects, experience;
    std::vector<std::string> other;
};

ParsedResume parse_resume(const std::string &text);
std::string resume_json(const ParsedResume &r);
