---
title: Resume Matcher Engine
emoji: 📄
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
short_description: Match a resume against open internships, in C++
---

# Resume-Matcher-Engine

Add a resume and it is ranked against every internship that is open right now. For each job it shows which
requirements the resume meets, the line that meets each one, and the keywords that are missing.

The model (MiniLM) runs on an inference engine written from scratch in C++, with no PyTorch at run time.
The HTTP server is written on raw sockets and the page is TypeScript.

- Code: https://github.com/noorhusaan302-png/Resume-Matcher-Engine
- The internship list comes from the SimplifyJobs and vanshb03 lists on GitHub and is refreshed every 6 hours.
- Your resume is sent to this server to be matched and is not stored there. PDFs are read in your browser,
  and only their text is sent.
- This copy runs in public mode: matching only. To add your own job posts or match many resumes at once,
  run the engine yourself.
