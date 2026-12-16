// ---------------------------------------------------------------- the live job list
// Jobs that tools/fetch_jobs.py loaded carry a posted date, a location, the list they came from and two flags.
// The filters above the Match button are sent with the match, so the server leaves hidden jobs out before it ranks.

function ago(seconds: number): string {
  const s = Math.max(0, Date.now() / 1000 - seconds);
  if (s < 90) return "just now";
  if (s < 3600) return Math.round(s / 60) + " min ago";
  if (s < 36 * 3600) return Math.round(s / 3600) + " h ago";
  return Math.round(s / 86400) + " days ago";
}

function drawLive(list: JobList | undefined) {
  const on = !!(list && list.jobs > 0);
  $("live").hidden = !on;
  if (!list || !on) return;
  $("livecount").textContent = list.jobs.toLocaleString() + " open internships";
  $("liveupd").textContent = J.loading ? "still loading the list…" : list.updated ? "updated " + ago(list.updated) : "";
  $("liveupd").title = list.updated ? new Date(list.updated * 1000).toLocaleString() : "";
  drawAppliedCount();
}

// A random id this browser keeps, sent with a match so the server can count how many browsers used the page.
// It is made here, says nothing about the person, and the resume is never part of the count.
function browserId(): string {
  try {
    let id = localStorage.getItem("browser-id") || "";
    if (!/^[A-Za-z0-9_-]{8,64}$/.test(id)) {
      const b = new Uint8Array(12);
      crypto.getRandomValues(b);
      id = Array.from(b, x => x.toString(16).padStart(2, "0")).join("");
      localStorage.setItem("browser-id", id);
    }
    return id;
  } catch (e) { return ""; }                 // storage is off: the match still counts, the browser does not
}

// "Applied" marks live in this browser only (localStorage): no account, nothing sent to the server
// except the ids to leave out when "hide roles I marked applied" is ticked.
const APPLIED_KEY = "applied-jobs";
const MAX_APPLIED = 3000;                    // as many ids as the server takes in "exclude"
interface AppliedMark { t?: number; title?: string; company?: string }
function appliedMap(): Record<string, AppliedMark> {
  try {
    const d = JSON.parse(localStorage.getItem(APPLIED_KEY) || "{}");
    return d && typeof d === "object" && !Array.isArray(d) ? d : {};
  } catch (e) { return {}; }                 // storage is off or holds something else: start empty
}
function setApplied(job: MatchedJob, on: boolean): boolean {
  const d = appliedMap();
  if (on) d[job.id] = { t: Math.round(Date.now() / 1000), title: job.title, company: job.company || "" };
  else delete d[job.id];
  const ids = Object.keys(d);
  if (ids.length > MAX_APPLIED)              // keep the newest marks
    for (const id of ids.sort((a, b) => ((d[a] || {}).t || 0) - ((d[b] || {}).t || 0)).slice(0, ids.length - MAX_APPLIED)) delete d[id];
  try { localStorage.setItem(APPLIED_KEY, JSON.stringify(d)); return true; } catch (e) { return false; }
}
// The list fills and refreshes by itself on the server (--live), so the line is brought up to date now and then
// without a reload. Only the count and the time: the page's own boxes are left alone.
function liveTick() {
  if (document.hidden) return;
  fetch("/stats").then(r => r.json()).then((s: Stats | null) => { if (s && s.matcher) { drawLive(s.job_list); J.listed = s.job_list ? s.job_list.jobs : 0; liveNote(); } }).catch(() => {});
}
setInterval(liveTick, 30000);
// While the list is still being loaded the count is brought up to date every few seconds, and the
// line says so. One note for the whole load, however many batches it takes.
let liveFast = 0;
function liveLoading(on: boolean) {
  J.loading = on;
  if (on && !liveFast) liveFast = setInterval(async () => {
    liveTick();
    try {
      const kept = bulkKept(), list = (await bulkApi<{ data: BulkSummary[] }>("/v1/bulk", "GET")).data;
      liveLoading(list.some(b => b.state === "running" && b.kind === "jobs" && !kept.includes(b.id)));
    } catch (e) {}
  }, 4000);
  if (!on && liveFast) { clearInterval(liveFast); liveFast = 0; liveTick(); }
}
function liveNote() {
  const all = (J.jobs ? J.jobs.length : 0) + (J.listed || 0);
  $("mnote").textContent = all ? "against " + all.toLocaleString() + (all === 1 ? " saved job" : " saved jobs") : "";
}
function drawAppliedCount() {
  const n = Object.keys(appliedMap()).length;
  $("appliedn").textContent = n ? "(" + n + ")" : "";
}

// What the filters add to a match request. Nothing at all when no filter is set.
function liveFilters(): MatchFilters {
  const f: MatchFilters = {};
  if ($("live").hidden) return f;
  if ($("fwithin").value) f.posted_within_hours = +$("fwithin").value;
  if ($("fcat").value) f.category = $("fcat").value;
  if (+$("fmin").value > 0) f.min_fit = +$("fmin").value;
  if ($("fspons").checked) f.hide_no_sponsorship = true;
  if ($("fcit").checked) f.hide_citizen_only = true;
  if ($("floc").value) f.location = $("floc").value;
  if ($("fsize").value) f.company_size = $("fsize").value;
  if ($("flevel").value) f.level = $("flevel").value;
  if ($("fgrad").value) f.graduating = +$("fgrad").value;
  if ($("fdesc").checked) f.hide_title_only = true;
  if ($("fapplied").checked) {
    const ids = Object.keys(appliedMap()).filter(id => /^[0-9a-f]{1,32}$/.test(id)).slice(0, MAX_APPLIED);
    if (ids.length) f.exclude = ids;
  }
  return f;
}
// The filters are remembered between visits (not the applied marks: those have their own key).
const FILTER_KEY = "live-filters";
function saveFilters() {
  try {
    localStorage.setItem(FILTER_KEY, JSON.stringify({ within: $("fwithin").value, cat: $("fcat").value, min: $("fmin").value,
      loc: $("floc").value, size: $("fsize").value, level: $("flevel").value, grad: $("fgrad").value,
      spons: $("fspons").checked, cit: $("fcit").checked, desc: $("fdesc").checked, applied: $("fapplied").checked }));
  } catch (e) {}
}
// "I graduate": the months people graduate in, for the classes an internship list is about.
(function gradOptions() {
  const y0 = new Date().getFullYear();
  for (let y = y0; y <= y0 + 5; y++)
    for (const [m, name] of [[5, "May"], [8, "August"], [12, "December"]] as const) {
      const o = el("option", "", name + " " + y);
      o.value = String(y * 100 + m);
      $("fgrad").append(o);
    }
})();
(function restoreFilters() {
  // What was saved could be from an older page, or not ours at all: every field is checked before it is used.
  let f: Record<string, unknown> | null = null;
  try { f = JSON.parse(localStorage.getItem(FILTER_KEY) || "null"); } catch (e) {}
  if (f && typeof f === "object") {
    const choices: [keyof PageIds & ("fwithin" | "fcat" | "floc" | "fsize" | "flevel" | "fgrad"), unknown][] =
      [["fwithin", f.within], ["fcat", f.cat], ["floc", f.loc], ["fsize", f.size], ["flevel", f.level], ["fgrad", f.grad]];
    for (const [id, v] of choices)
      if (typeof v === "string" && [...$(id).options].some(o => o.value === v)) $(id).value = v;       // only a choice the list still has
    const min = Number(f.min);
    if (f.min !== null && f.min !== "" && min >= 0 && min <= 0.95) { $("fmin").value = String(min); $("fmin").dispatchEvent(new Event("input")); }
    $("fspons").checked = f.spons === true; $("fcit").checked = f.cit === true; $("fdesc").checked = f.desc === true; $("fapplied").checked = f.applied === true;
  }
  for (const id of ["fwithin", "fcat", "floc", "fsize", "flevel", "fgrad", "fmin", "fspons", "fcit", "fdesc", "fapplied"] as const) $(id).addEventListener("change", saveFilters);
})();

// The line under a listed job's company, and its tags.
function listedParts(job: MatchedJob): { where: string; row: HTMLDivElement } {
  const where = [job.location, job.posted ? "posted " + ago(job.posted) : ""].filter(Boolean).join(" · ");
  const row = el("div", "tags");
  if (job.posted && Date.now() / 1000 - job.posted < 48 * 3600) row.append(el("span", "tag new", "new"));
  if (job.citizen_only) row.append(el("span", "tag warn", "U.S. citizens only"));
  else if (job.no_sponsorship) row.append(el("span", "tag warn", "no sponsorship"));
  if (job.title_only) {
    const t = el("span", "tag plain", "description not available");
    t.title = "The job description could not be fetched, so this score is from the title alone. Open the post to read the real requirements.";
    row.append(t);
  }
  if (job.incomplete) {
    const t = el("span", "tag plain", "description incomplete");
    t.title = "Only a few lines of this post could be read and none of them is a qualifications list, so the score says little. Open the post to read what it asks for.";
    row.append(t);
  }
  // What the post itself says about who it is for, and an estimate of the company's size.
  if (job.levels) {
    const names: Record<string, string> = { freshman: "freshmen", sophomore: "sophomores", junior: "juniors", senior: "seniors", grad: "grad students" };
    const all = job.levels.split(",");
    const t = el("span", "tag plain", all.length >= 4 && !all.includes("grad") ? "undergraduates" : "for " + all.map(l => names[l] || l).join(", "));
    t.title = "The class years the post names. \"Rising juniors\" are counted as this year's sophomores.";
    row.append(t);
  }
  if (job.grad_from || job.grad_to) {
    const mon = (v: number) => ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][v % 100] + " " + Math.floor(v / 100);
    const a = job.grad_from, b = job.grad_to;
    const t = el("span", "tag plain", "graduating " + (a && b ? (a === b ? mon(a) : mon(a) + " to " + mon(b)) : a ? mon(a) + " or later" : "by " + mon(b || 0)));
    t.title = "The graduation dates the post says it accepts.";
    row.append(t);
    // The resume says when its owner graduates. When that is surely outside what the post accepts, say so on the
    // card: a high score does not help with a post that will not take the application.
    const g = resumeGrad;
    if (g && ((b && g.from > b) || (a && g.to < a))) {
      const w = el("span", "tag warn", "your resume says " + g.said);
      w.title = "This post accepts other graduation dates than the one on your resume. Check the post before you apply.";
      row.append(w);
    }
  }
  if (job.size) {
    const t = el("span", "tag plain", { startup: "startup or small company", mid: "mid-size company", big: "large company" }[job.size]);
    t.title = "An estimate, from the company's name, what the post says about the company and the hiring system it uses.";
    row.append(t);
  }
  if (job.source) row.append(el("span", "tag plain", "from " + job.source.replace(", ", " and ")));
  return { where, row };
}

function card(job: MatchedJob, i: number, lines: string[], pdf: ParsedPdf | null): HTMLElement {
  const c = el("article", "card");
  c.style.animationDelay = Math.min(i, 8) * 60 + "ms";
  const top = el("div", "top");
  const mid = el("div");
  const h = el("h2");
  if (/^https?:\/\//i.test(job.url)) {
    const a = el("a", "", job.title);
    a.href = job.url; a.target = "_blank"; a.rel = "noopener noreferrer";
    h.append(a);
  } else h.textContent = job.title;
  mid.append(h);
  if (job.company) mid.append(el("div", "co", job.company));
  const listed = job.source ? listedParts(job) : null;
  if (listed && listed.where) mid.append(el("div", "where", listed.where));
  const fit = el("div", "fit");
  // No description was fetched: the score compares the resume with the job's title, nothing more. Say that
  // instead of counting "requirements" and calling it a strong match.
  if (job.title_only) fit.append(el("b", "", Math.round(job.fit * 100) + "%"), el("span", "", "from the title only"), el("span", "verdict plain", "title match"));
  else if (job.incomplete) fit.append(el("b", "", Math.round(job.fit * 100) + "%"), el("span", "", "from " + job.total + (job.total === 1 ? " line" : " lines") + " of the post"), el("span", "verdict plain", "partial description"));
  else fit.append(el("b", "", Math.round(job.fit * 100) + "%"), el("span", "", job.matched + " of " + job.total + " requirements met"), verdict(job.fit));
  top.append(el("span", "rank", String(i + 1).padStart(2, "0")), mid, fit);
  const meter = el("div", "meter"), bar = el("i");
  meter.append(bar);
  requestAnimationFrame(() => requestAnimationFrame(() => { bar.style.width = Math.round(job.fit * 100) + "%"; }));
  c.append(top, meter);
  if (listed && listed.row.childElementCount) c.append(listed.row);
  if (job.skills_have.length) c.append(tags("in the resume", job.skills_have));
  // What a score under 100% is missing: the skills the job names and the resume does not, then the words of the
  // requirements that were not met. When the resume has all the words and a line still matched poorly, the
  // row says "weakest on" and names that line's words.
  const gone = missingOf(job);
  if (gone.words.length) {
    const gap = tags(gone.weak ? "weakest on" : "missing keywords", gone.words, "miss");
    gap.classList.add("gap");
    gap.title = gone.weak ? "The resume has these words, but its lines answer this part of the job least well."
                          : "This job names these and the resume does not. Add the ones you really have.";
    c.append(gap);
  }
  if (job.llm && job.llm.reason) {
    const op = el("div", "llm");
    op.append(el("span", "kind", "second opinion " + job.llm.score + "%"), el("span", "", job.llm.reason));
    // With --llm-rag the model only read retrieved resume lines, and says which ones it used.
    const cites = job.llm.cites || [], gaps = job.llm.gaps || [];
    if (cites.length || gaps.length) {
      const ev = el("ul", "ev");
      for (const ct of cites) {
        const li = el("li", ""), q = el("q", "", ct.text);
        li.append(el("span", "lab", "from line " + (ct.line + 1)), q);
        ev.append(li);
      }
      for (const g of gaps.slice(0, 3)) {
        const li = el("li", "");
        li.append(el("span", "lab", "not covered"), document.createTextNode(g));
        ev.append(li);
      }
      if (gaps.length > 3) ev.append(el("li", "", "and " + (gaps.length - 3) + " more not covered"));
      op.append(ev);
    }
    c.append(op);
  }

  const acts = el("div", "acts");
  if (listed && /^https?:\/\//i.test(job.url)) {
    const a = el("a", "applybtn", "Apply \u2197");
    a.href = job.url; a.target = "_blank"; a.rel = "noopener noreferrer";
    acts.append(a);
  }
  if (lines && lines.length) {
    const view = el("button", "hlbtn", "View highlights");
    view.type = "button";
    view.setAttribute("aria-haspopup", "dialog");
    view.addEventListener("click", () => openViewer(job, lines, pdf, view));
    acts.append(view);
  }
  if (listed) {
    const mark = el("button", "markbtn"), draw = (on: boolean) => {
      mark.textContent = on ? "Applied \u2713" : "Mark applied";
      mark.setAttribute("aria-pressed", on ? "true" : "false");
      c.classList.toggle("applied", on);
    };
    mark.type = "button";
    draw(!!appliedMap()[job.id]);
    mark.addEventListener("click", () => {
      const on = mark.getAttribute("aria-pressed") !== "true";
      if (!setApplied(job, on)) { mark.textContent = "could not save"; return; }    // storage is off (private window)
      draw(on);
      drawAppliedCount();
    });
    acts.append(mark);
  }
  if (acts.childElementCount) c.append(acts);

  const d = el("details"), list = el("ul", "reqs");
  d.append(el("summary", "", job.title_only ? "what this score is from" : "line by line"));
  if (job.incomplete && !job.title_only) {
    c.classList.add("incomplete");
    d.append(el("p", "titlenote", "Only these few lines of the post could be read, and none of them is a list of qualifications. The score compares your resume with them and says little about the job. Open the post to read what it really asks for."));
  }
  if (job.title_only) {
    c.classList.add("titleonly");
    d.append(el("p", "titlenote", "The description of this job could not be fetched, so these are not its requirements. The lines below are made from the job title, and the score only says how close your resume is to that title. Open the post to read what it really asks for."));
  }
  for (const r of job.requirements) {
    const li = el("li", r.matched ? "" : "no");
    const right = el("div");
    const rq = el("div", "rq", r.text);
    rq.append(el("span", "kind", job.title_only ? "from the title" : r.kind));
    right.append(rq);
    right.append(r.matched ? el("div", "from", r.resume_line) : el("div", "from none", "nothing in the resume comes close"));
    li.append(el("span", "sc", Math.round(r.score * 100) + "%"), right);
    list.append(li);
  }
  d.append(list);
  c.append(d);
  return c;
}

async function match() {
  $("merr").textContent = "";
  const resume = $("resume").value;
  if (!resume.trim()) { $("merr").textContent = "paste a resume first"; return; }
  const go = $("mgo");
  go.classList.remove("fire"); void go.offsetWidth; go.classList.add("fire");
  go.disabled = true;
  $("mbench").classList.add("running");
  try {
    const filters = liveFilters();
    // Jobs a person added themselves are what they came for. With a job list loaded they would sink among a thousand
    // listed roles, so they are matched in a request of their own (no list filters apply to them) and shown first.
    const ownN = J.jobs ? J.jobs.length : 0, split = !$("live").hidden && ownN > 0;
    const r = await api<MatchResult>("/v1/match", "POST", Object.assign({ resume, threshold: MATCH_AT, top_k: $("live").hidden ? 25 : 50 }, filters,
      split ? { jobs_from: "lists" } : {}, browserId() ? { browser: browserId() } : {}));
    const mine = split ? await api<MatchResult>("/v1/match", "POST", { resume, threshold: MATCH_AT, top_k: 50, jobs_from: "own" }) : null;
    if (split) { r.jobs_hidden = Math.max(0, r.jobs_hidden - ownN); r.listed_total = Math.max(0, r.jobs_total - ownN); }   // the own jobs are not "hidden by your filters"
    const cards = $("cards");
    cards.textContent = "";
    $("results").hidden = false;
    // Filters can leave a handful out of a thousand: say so in plain sight, with one click to undo it.
    const cutBy = [r.jobs_hidden ? r.jobs_hidden.toLocaleString() + " hidden by your filters" : "",
      r.below_min_fit ? r.below_min_fit.toLocaleString() + " under your " + Math.round(+$("fmin").value * 100) + "% minimum match" : ""].filter(Boolean);
    $("narrow").hidden = !cutBy.length;
    $("narrowtext").textContent = cutBy.length ? "Showing " + r.jobs.length + " of " + ((split ? r.listed_total : r.jobs_total) || 0).toLocaleString() + (split ? " listed jobs: " : " jobs: ") + cutBy.join(", ") + "." : "";
    if (!r.jobs_total) $("meta").textContent = "Add a job post on the right first.";
    else if (!r.jobs.length && (r.jobs_hidden || r.below_min_fit) && !(mine && mine.jobs.length)) {
      $("meta").textContent = "Nothing passes your filters: " + [r.jobs_hidden ? r.jobs_hidden.toLocaleString() + " hidden by them" : "",
        r.below_min_fit ? r.below_min_fit + " under the minimum match" : ""].filter(Boolean).join(", ") + ". Loosen one and match again.";
    } else {
      if (r.scoring === "trained") $("footm").textContent = "Each line gets a score from a small model trained on hand-labelled examples. It looks at how close the line is in meaning to the resume and whether the tools it names are there. A low score on one line is a prompt to look, not a verdict.";
      const cached = r.cache.misses === 0 ? "every line came from the cache" : r.cache.misses + " lines embedded, " + r.cache.hits + " from the cache";
      $("meta").textContent = r.resume_lines + " resume lines against " + r.jobs_total + (r.jobs_total === 1 ? " job" : " jobs") +
        " in " + (r.seconds < 1 ? Math.max(1, Math.round(r.seconds * 1000)) + " ms" : r.seconds.toFixed(1) + " s") + " · " + cached +
        (r.jobs_hidden ? " · " + r.jobs_hidden.toLocaleString() + " hidden by your filters" : "") +
        (r.below_min_fit ? " · " + r.below_min_fit + " under the minimum match" : "") +
        (r.jobs_total > r.jobs.length && r.jobs.length >= 25 && !r.below_min_fit ? " · showing the best " + r.jobs.length : "") +
        (r.llm_jobs ? " · second opinion on the top " + r.llm_jobs + " from " + r.llm_model : "") +
        (r.warning ? " · " + r.warning : "");
    }
    const pdf = resumePdf && resumePdf.text === resume ? resumePdf : null;   // only if the box still holds that PDF's text
    if (pdf) pdf.lineRows = null;
    if (mine && mine.jobs.length) {
      cards.append(el("div", "grouphead", mine.jobs.length === 1 ? "Your job" : "Your " + mine.jobs.length + " jobs"));
      mine.jobs.forEach((j, i) => { const c = card(j, i, mine.resume_text_lines, pdf); c.classList.add("own"); cards.append(c); });
      if (r.jobs.length) cards.append(el("div", "grouphead", "From the internship lists"));
    }
    r.jobs.forEach((j, i) => {
      const c = card(j, i, r.resume_text_lines, pdf);
      if (i === 0 && !j.title_only && !j.incomplete) c.classList.add("best");     // the top match, when its score is from a real description
      cards.append(c);
    });
    if (r.jobs.length || (mine && mine.jobs.length)) $("results").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (e) { $("merr").textContent = messageOf(e, "something broke"); }
  go.disabled = false;
  $("mbench").classList.remove("running");
}
$("mgo").addEventListener("click", match);
$("narrowclear").addEventListener("click", () => {
  for (const id of ["fwithin", "fcat", "floc", "fsize", "flevel", "fgrad"] as const) $(id).value = "";
  $("fmin").value = "0"; $("fmin").dispatchEvent(new Event("input"));
  $("fspons").checked = $("fcit").checked = $("fdesc").checked = $("fapplied").checked = false;
  saveFilters();
  match();
});
$("resume").addEventListener("keydown", e => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter" && !$("mgo").disabled) match();
});

