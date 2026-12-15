// The keywords a card shows as missing: named skills first, then the words of unmet requirements.
function missingOf(job: MatchedJob): { words: string[]; weak: boolean } {
  // First what cut the score as a whole: a required licence, certification or degree, and years of experience.
  const words = [...(job.must_have_missing || [])];
  if (job.years_asked > 0 && job.years_shown < job.years_asked) {
    const n = (x: number) => String(Math.round(x * 10) / 10);
    words.push(n(job.years_asked) + " years (resume shows " + n(job.years_shown) + ")");
  }
  for (const w of job.skills_missing || []) if (!words.includes(w)) words.push(w);
  for (const w of job.keywords_missing || []) if (!words.includes(w)) words.push(w);
  if (words.length) return { words, weak: false };
  return { words: [...(job.keywords_weak || [])], weak: true };
}
function tags(label: string, names: string[], cls?: string): HTMLDivElement {
  const row = el("div", "tags");
  row.append(el("span", "lab", label));
  for (const n of names) row.append(el("span", "tag" + (cls ? " " + cls : ""), n));
  return row;
}

// The matcher's lines are pieces of the pasted text (bullets stripped, wrapped lines joined).
// Find each one again in the PDF's lines by comparing letters and digits only.
function rowsOfLines(lines: string[], rows: PdfRow[]): number[][] {
  const norm = (t: string) => t.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, "");
  let hay = "";
  const owner: number[] = [];                           // owner[k] = which PDF line character k came from
  rows.forEach((r, i) => { const t = norm(r.text); hay += t; for (let k = 0; k < t.length; k++) owner.push(i); });
  let from = 0;
  return lines.map(line => {
    const t = norm(line);
    if (!t) return [];
    let at = hay.indexOf(t, from);
    if (at < 0) at = hay.indexOf(t);
    if (at < 0) return [];
    from = at + t.length;
    const set = new Set<number>();
    for (let k = at; k < at + t.length; k++) set.add(owner[k]!);
    return [...set];
  });
}

function pdfPageImage(pdf: ParsedPdf, n: number): Promise<string> {               // each page is drawn once and reused by every card
  return pdf.pages[n] ??= (async () => {
    const page = await pdf.doc.getPage(n);
    const base = page.getViewport({ scale: 1 });
    const vp = page.getViewport({ scale: Math.min(3, 1700 / base.width) });
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(vp.width); canvas.height = Math.round(vp.height);
    await page.render({ canvasContext: ctx2d(canvas), viewport: vp }).promise;
    return canvas.toDataURL("image/png");
  })();
}

// The highlighted resume: a full-screen view over the page. The resume is on the left (the PDF
// pages if it came from a PDF, else its lines), with the lines that answered this job marked in
// yellow. The panel on the right says why: click a mark and it lists the requirements it answered.
const PDF_VIEW_PAGES = 6;
const plural = (k: number, one: string, many: string) => k + " " + (k === 1 ? one : many);

// A word for the score, so nobody has to judge a bare number. A requirement counts as met at MATCH_AT
// (the bar the scorer was trained around). A job at that bar has about half of what it asks for: that is a
// fair match, not a strong one, which starts at STRONG_AT. Up to 15 points under the bar is partial, further
// under is weak. The one slider on the page is "minimum match".
const MATCH_AT = 0.5, STRONG_AT = 0.7, NEAR = 0.15;
function verdictOf(fit: number): [string, string] {
  const f = Math.round(fit * 100) / 100;                          // compare what is shown: 70% at a 70% bar is strong
  return f >= STRONG_AT ? ["strong", "Strong match"] : f >= MATCH_AT ? ["fair", "Fair match"]
       : f >= MATCH_AT - NEAR ? ["part", "Partial match"] : ["weak", "Weak match"];
}
function verdict(fit: number): HTMLSpanElement {
  const v = verdictOf(fit), e = el("span", "verdict " + v[0], v[1]);
  e.dataset.fit = String(fit);
  return e;
}

// resume line index -> the matched requirements that landed on it, best first
function marksOf(job: MatchedJob): Map<number, Requirement[]> {
  const by = new Map<number, Requirement[]>();
  for (const r of job.requirements) {
    if (!r.matched || !(r.resume_line_index >= 0)) continue;
    const there = by.get(r.resume_line_index);
    if (there) there.push(r); else by.set(r.resume_line_index, [r]);
  }
  for (const reqs of by.values()) reqs.sort((a, b) => b.score - a.score);
  return by;
}

interface Viewer {
  root: HTMLDivElement; name: HTMLSpanElement; job: HTMLSpanElement; tag: HTMLSpanElement; x: HTMLButtonElement;
  sheets: HTMLDivElement; side: HTMLElement;
  opener: HTMLElement | null;      // what opened it: the focus goes back there on close
  run: number;                     // goes up on every open and close, so a page still being drawn knows to stop
}
let viewer: Viewer | null = null;
function viewerParts(): Viewer {
  if (viewer) return viewer;
  const root = el("div", "viewer");
  root.setAttribute("role", "dialog");
  root.setAttribute("aria-modal", "true");
  root.setAttribute("aria-label", "Highlighted resume");
  const bar = el("div", "vbar"), name = el("span", "vname"), job = el("span", "vjob"), tag = el("span"), x = el("button", "vx", "Close (Esc)");
  x.type = "button";
  bar.append(name, job, tag, el("span", "vgap"), x);
  const body = el("div", "vbody"), sheets = el("div", "vsheets"), side = el("aside", "vside");
  body.append(sheets, side);
  root.append(bar, body);
  document.body.append(root);
  viewer = { root, name, job, tag, x, sheets, side, opener: null, run: 0 };
  x.addEventListener("click", closeViewer);
  // Esc is heard on the whole page: after a click on the sheet the focus is on nothing inside the viewer,
  // and a listener on the viewer alone never got the key.
  document.addEventListener("keydown", e => {
    if (e.key === "Escape" && root.classList.contains("on")) { e.preventDefault(); closeViewer(); }
  });
  root.addEventListener("keydown", e => {
    if (e.key !== "Tab") return;                            // keep Tab inside the viewer while it is open
    const stops = [...root.querySelectorAll<HTMLElement>("button, [tabindex='0']")].filter(n => !(n instanceof HTMLButtonElement && n.disabled) && n.offsetParent !== null);
    if (!stops.length) return;
    const first = stops[0]!, last = stops[stops.length - 1]!;
    if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
    else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
  });
  return viewer;
}
function closeViewer() {
  if (!viewer || !viewer.root.classList.contains("on")) return;
  viewer.root.classList.remove("on");
  viewer.run++;                                             // stops a page that is still being drawn
  document.documentElement.style.overflow = "";
  if (viewer.opener && document.contains(viewer.opener)) viewer.opener.focus();
}

function openViewer(job: MatchedJob, lines: string[], pdf: ParsedPdf | null, opener: HTMLElement) {
  const v = viewerParts(), run = ++v.run;
  const by = marksOf(job);
  // On a PDF a mark needs a place on the page. If the lines cannot be found there, show them as text.
  let place: number[][] | null = null;
  if (pdf && pdf.doc.numPages <= PDF_VIEW_PAGES) {
    const found = pdf.lineRows || (pdf.lineRows = rowsOfLines(lines, pdf.rows));
    place = found;
    // Nothing to mark is fine: the plain PDF is shown. Only give up on the PDF when there are marks and none can be placed.
    if (by.size && ![...by.keys()].some(idx => (found[idx] || []).length)) place = null;
  }
  v.opener = opener;
  v.root.classList.remove("plain");
  v.name.textContent = place && pdf ? (pdf.name || "Resume.pdf") : "Resume";
  v.job.textContent = "matched against " + job.title + (job.company ? ", " + job.company : "") + " · ";
  v.job.append(el("span", "vpct", Math.round(job.fit * 100) + "%"));
  v.tag.textContent = "";
  v.tag.append(verdict(job.fit));
  v.sheets.textContent = "";
  v.side.textContent = "";

  // ---- the panel on the right
  const gone = missingOf(job);
  if (gone.words.length) {
    const sec = el("div", "vsec"), h = el("h3", "gap", gone.weak ? "Weakest on" : "Missing keywords"), row = el("div", "tags");
    for (const s of gone.words) row.append(el("span", "tag miss", s));
    sec.append(h, row);
    v.side.append(sec);
  }
  const whySec = el("div", "vsec"), detail = el("div");
  detail.setAttribute("aria-live", "polite");
  whySec.append(el("h3", "", "Why this line is highlighted"), detail);
  const allSec = el("div", "vsec"), all = el("ul", "vall");
  allSec.append(el("h3", "", "All highlighted lines"), all);
  v.side.append(whySec, allSec);
  v.side.append(el("p", "vnote", "A line is highlighted when it is the closest line in the resume to at least one requirement that scored over the bar. A lighter yellow means its best score is under 75%."));

  let chosen = -1;
  const rest = () => { detail.textContent = ""; detail.append(el("p", "vpick", by.size ? "Click a yellow line on the resume." : "No line of the resume cleared the bar for this job.")); };
  const pick = (idx: number, scroll?: boolean) => {
    chosen = chosen === idx ? -1 : idx;
    for (const m of v.sheets.querySelectorAll<HTMLElement>("[data-line]")) m.classList.toggle("on", Number(m.dataset.line) === chosen);
    for (const b of all.querySelectorAll("button")) b.classList.toggle("on", Number(b.dataset.line) === chosen);
    if (chosen < 0) { rest(); return; }
    detail.textContent = "";
    detail.append(el("p", "vq", lines[chosen]));
    const list = el("ul", "vwhy");
    for (const r of by.get(chosen) || []) {
      const li = el("li");
      li.append(el("b", "", Math.round(r.score * 100) + "%"), el("span", "", "The job asks: " + r.text));
      list.append(li);
    }
    detail.append(list);
    if (scroll) { const m = v.sheets.querySelector('[data-line="' + chosen + '"]'); if (m) m.scrollIntoView({ block: "center", behavior: "smooth" }); }
  };
  rest();
  const best = (idx: number) => by.get(idx)![0]!.score;       // every line in `by` has at least one requirement
  const order = [...by.keys()].sort((a, b) => best(b) - best(a));
  for (const idx of order) {
    const li = el("li"), b = el("button");
    b.type = "button";
    b.dataset.line = String(idx);
    const t = lines[idx] || "";
    b.append(el("b", "", Math.round(best(idx) * 100) + "%"), el("span", "", t.length > 80 ? t.slice(0, 78) + "…" : t));
    b.addEventListener("click", () => pick(idx, true));
    li.append(b);
    all.append(li);
  }
  if (!order.length) all.append(el("li", "vpick", "None."));

  // one stop for the keyboard per marked line
  const stop = (m: HTMLElement, idx: number) => {
    const reqs = by.get(idx) || [];
    m.tabIndex = 0;
    m.setAttribute("role", "button");
    m.setAttribute("aria-label", lines[idx] + ". Answers " + plural(reqs.length, "requirement", "requirements") + ".");
    m.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(idx); } });
  };

  // ---- the resume on the left
  if (place && pdf) {
    const at = place;
    (async () => {
      try {
        for (let p = 1; p <= pdf.doc.numPages; p++) {
          const src = await pdfPageImage(pdf, p);
          if (v.run !== run) return;                         // closed, or another job opened, while drawing
          const sheet = el("div", "pdfpage"), img = el("img");
          img.alt = "Page " + p + " of " + (pdf.name || "the resume");
          img.src = src;
          sheet.append(img);
          for (const [idx, reqs] of by) {
            let first = true;
            for (const ri of at[idx] || []) {
              const row = pdf.rows[ri];
              if (!row || row.page !== p) continue;
              const m = el("div", "hl" + (best(idx) >= 0.75 ? "" : " weak"));
              m.style.left = (row.l * 100 - 0.4) + "%"; m.style.top = row.t * 100 + "%";
              m.style.width = (row.w * 100 + 0.8) + "%"; m.style.height = row.h * 100 + "%";
              m.dataset.line = String(idx);
              m.title = "answers " + plural(reqs.length, "requirement", "requirements") + " - click to see";
              if (first) { stop(m, idx); first = false; }
              m.addEventListener("click", () => pick(idx));
              sheet.append(m);
            }
          }
          v.sheets.append(sheet);
        }
      } catch (e) {
        if (v.run === run) { v.sheets.textContent = ""; v.sheets.append(el("p", "vnote", "Could not draw the PDF here. The list on the right still shows every highlighted line.")); }
      }
    })();
  } else {
    const list = el("ul", "textsheet");
    lines.forEach((text, idx) => {
      const li = el("li"), reqs = by.get(idx);
      if (!reqs) { li.textContent = text; list.append(li); return; }
      li.className = "hit";
      const m = el("mark", best(idx) >= 0.75 ? "" : "weak", text);
      m.dataset.line = String(idx);
      m.title = "answers " + plural(reqs.length, "requirement", "requirements") + " - click to see";
      stop(m, idx);
      m.addEventListener("click", () => pick(idx));
      li.append(m);
      list.append(li);
    });
    v.sheets.append(list);
    if (!pdf) v.sheets.append(el("p", "vnote", "To see the marks on the resume itself, press \"remove resume\" and add the PDF file instead of pasting its text."));
  }

  v.root.classList.add("on");
  document.documentElement.style.overflow = "hidden";       // the page behind does not scroll
  v.sheets.scrollTop = 0;
  v.x.focus();
}

