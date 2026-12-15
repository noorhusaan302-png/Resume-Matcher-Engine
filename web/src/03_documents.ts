// ---------------------------------------------------------------- documents (resumes and job posts as files)
// Both panels show what was added as small page icons. A PDF is shown as the PDF itself, never
// retyped: the icon is its first page, the preview under the icons is that page, and a click opens
// the whole thing. Everything here is kept in this browser only (IndexedDB), never sent anywhere.
// The server still only ever gets text.
function shelf(mode: IDBTransactionMode): Promise<IDBObjectStore> {
  return new Promise<IDBObjectStore>((ok, fail) => {
    const open = indexedDB.open("resume-matcher", 1);
    open.onupgradeneeded = () => open.result.createObjectStore("kv");
    open.onsuccess = () => ok(open.result.transaction("kv", mode).objectStore("kv"));
    open.onerror = () => fail(open.error);
  });
}
async function kvGet<T>(key: string): Promise<T | null> {
  try {
    const sh = await shelf("readonly");
    return await new Promise<T | null>(ok => { const g = sh.get(key); g.onsuccess = () => ok(g.result === undefined ? null : g.result); g.onerror = () => ok(null); });
  } catch (e) { return null; }
}
async function kvSet(key: string, value: unknown): Promise<void> {
  try { const sh = await shelf("readwrite"); if (value === null) sh.delete(key); else sh.put(value, key); } catch (e) {}
}

// A PDF read into what the page needs: its pdf.js document and where every line sits (see pdfText).
const parsedPdfs = new Map<ArrayBuffer, Promise<ParsedPdf | null>>();                 // bytes -> promise of that
function parsePdf(bytes: ArrayBuffer): Promise<ParsedPdf | null> {
  let known = parsedPdfs.get(bytes);
  if (!known) {
    known = (async () => { const info: FileInfo = {}; await pdfText(bytes.slice(0), info); return info.pdf || null; })().catch(() => null);
    parsedPdfs.set(bytes, known);
  }
  return known;
}
async function pdfThumb(pdf: ParsedPdf): Promise<string> {                // first page, small, for the icon
  try {
    const page = await pdf.doc.getPage(1), base = page.getViewport({ scale: 1 });
    const vp = page.getViewport({ scale: 220 / base.width });
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(vp.width); canvas.height = Math.round(vp.height);
    await page.render({ canvasContext: ctx2d(canvas), viewport: vp }).promise;
    return canvas.toDataURL("image/jpeg", 0.82);
  } catch (e) { return ""; }
}
function fileTile(label: string, thumb: string, on: boolean, title: string): HTMLButtonElement {
  const b = el("button", "file" + (on ? " on" : ""));
  b.type = "button";
  b.title = title;
  b.setAttribute("aria-pressed", on ? "true" : "false");
  const t = el("span", "thumb" + (thumb ? "" : " text"));
  if (thumb) t.style.backgroundImage = "url(" + thumb + ")";
  b.append(t, el("span", "nm", label));
  return b;
}
function addTile(label: string, picker: FilePicker): HTMLButtonElement {
  const b = el("button", "file add");
  b.type = "button";
  b.append(el("span", "thumb", "+"), el("span", "nm", label));
  b.addEventListener("click", () => $(picker).click());
  return b;
}
// The whole document, full screen: the same viewer the highlights use, without the side panel.
async function openDoc(name: string, bytes: ArrayBuffer | null | undefined, text: string, opener: HTMLElement) {
  const v = viewerParts(), run = ++v.run;
  v.opener = opener;
  v.root.classList.add("plain");
  v.name.textContent = name;
  v.job.textContent = "";
  v.tag.textContent = "";
  v.sheets.textContent = "";
  v.side.textContent = "";
  v.root.classList.add("on");
  document.documentElement.style.overflow = "hidden";
  v.sheets.scrollTop = 0;
  v.x.focus();
  const pdf = bytes ? await parsePdf(bytes) : null;
  if (v.run !== run) return;
  if (!pdf) { const pre = el("div", "textsheet", text || "Nothing to show."); pre.style.whiteSpace = "pre-wrap"; v.sheets.append(pre); return; }
  for (let p = 1; p <= Math.min(pdf.doc.numPages, 30); p++) {
    const src = await pdfPageImage(pdf, p);
    if (v.run !== run) return;
    const sheet = el("div", "pdfpage"), img = el("img");
    img.alt = "Page " + p + " of " + name;
    img.src = src;
    sheet.append(img);
    v.sheets.append(sheet);
  }
}

// ---- resumes. The text box stays the thing that gets matched; choosing a resume fills it.
// `resumePdf` is the chosen resume's PDF, and only counts while the box still holds its text.
let resumePdf: ParsedPdf | null = null;
const R: { list: StoredResume[]; sel: string | null; asText: boolean; setting: boolean; saveTimer?: number } =
  { list: [], sel: null, asText: false, setting: false };     // list items: { id, name, text, bytes, thumb }
const MAX_RESUMES = 20;
const newId = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
const chosen = () => R.list.find(r => r.id === R.sel) || null;
function saveResumes() { kvSet("resumes", R.list); kvSet("resumeSel", R.sel); }
function setBox(text: string) {                       // fill the text box without it counting as typing
  R.setting = true;
  $("resume").value = text;
  $("resume").dispatchEvent(new Event("input"));
  R.setting = false;
}
async function chooseResume(id: string | null) {
  R.sel = id;
  R.asText = false;
  const r = chosen();
  resumePdf = null;
  setBox(r ? r.text : "");
  drawResumes();
  kvSet("resumeSel", R.sel);
  if (r && r.bytes) {
    const pdf = await parsePdf(r.bytes);
    if (pdf && R.sel === id) { resumePdf = Object.assign(pdf, { text: r.text, name: r.name }); drawResumes(); }
  }
}
async function addResume(file: File, text: string, info: FileInfo) {
  const r: StoredResume = { id: newId(), name: file.name, text, bytes: info.pdf && info.bytes ? info.bytes : null, thumb: "" };
  if (r.bytes && info.pdf) { parsedPdfs.set(r.bytes, Promise.resolve(info.pdf)); r.thumb = await pdfThumb(info.pdf); }
  R.list.push(r);
  if (R.list.length > MAX_RESUMES) R.list.shift();
  saveResumes();
  await chooseResume(r.id);
}
function removeResume() {
  const i = R.list.findIndex(r => r.id === R.sel);
  if (i >= 0) R.list.splice(i, 1);
  const next = R.list[Math.min(i, R.list.length - 1)] || null;
  saveResumes();
  chooseResume(next ? next.id : null);
}
function drawResumes() {
  const r = chosen(), box = $("rfiles");
  const pdfView = !!(r && r.bytes) && !R.asText;
  $("rdocs").hidden = !R.list.length;
  $("rtext").hidden = pdfView;
  $("rmode").hidden = !(r && r.bytes);
  $("rmode").textContent = R.asText ? "show the PDF" : "show as text";
  box.textContent = "";
  for (const x of R.list) {
    const b = fileTile(x.name, x.thumb, x.id === R.sel, "Click to use this resume. Double-click to see all of it.");
    b.addEventListener("click", () => { if (x.id !== R.sel) chooseResume(x.id); });
    b.addEventListener("dblclick", () => openDoc(x.name, x.bytes, x.text, b));
    box.append(b);
  }
  box.append(addTile("add a resume", "rpick"));
  $("rname").textContent = r ? r.name : "";
  $("rinfo").textContent = !r ? "" : r.bytes ? (resumePdf && resumePdf.name === r.name ? count(resumePdf.doc.numPages, "page", "pages") : "PDF") : "text";
  const prev = $("rprev"), shot = need(prev.querySelector("img"), "#rprev img");
  prev.hidden = !pdfView;
  if (r && pdfView && resumePdf && resumePdf.text === r.text) pdfPageImage(resumePdf, 1).then(src => { if (R.sel === r.id) shot.src = src; }, () => {});
  else if (r && pdfView && r.thumb) shot.src = r.thumb;       // until the full page is ready
}
$("rprev").addEventListener("click", () => { const r = chosen(); if (r) openDoc(r.name, r.bytes, r.text, $("rprev")); });
$("rmode").addEventListener("click", () => {
  R.asText = !R.asText;
  drawResumes();
  if (!R.asText) return;
  // Focus put the cursor at the end of the text, and the browser scrolled the box and the page down to it.
  const t = $("resume");
  t.focus({ preventScroll: true });
  t.setSelectionRange(0, 0);
  t.scrollTop = 0;
});
// Typing in the box. A typed-in resume is a resume too, so it gets its own icon. Typing over a PDF
// does not change the PDF: it makes a text copy, because the PDF would no longer be what is matched.
$("resume").addEventListener("input", () => {
  if (R.setting) return;
  const text = $("resume").value, r = chosen();
  if (r && !r.bytes) {
    if (text.trim()) r.text = text;
    else { R.list.splice(R.list.indexOf(r), 1); R.sel = null; }
  } else if (text.trim()) {
    const copy: StoredResume = { id: newId(), name: r ? r.name.replace(/\.[^.]+$/, "") + " (edited)" : "Pasted resume", text, bytes: null, thumb: "" };
    R.list.push(copy);
    R.sel = copy.id;
    R.asText = false;
    resumePdf = null;
  } else return;
  clearTimeout(R.saveTimer);
  R.saveTimer = setTimeout(saveResumes, 400);
  drawResumes();
});
attachFile("rpanel", "resume", "rfile", "rpick", "merr", 30000, null, addResume);
(async () => {                                // on load: bring back what was added before
  const list = await kvGet<StoredResume[]>("resumes"), sel = await kvGet<string>("resumeSel");
  if (Array.isArray(list)) R.list = list.filter(r => r && r.id && typeof r.text === "string");
  if (!R.list.length) {                       // from before resumes were kept as a list
    const old = await kvGet<{ name?: string; text?: string; bytes?: ArrayBuffer }>("resumePdf"), text = $("resume").value;
    if (old && old.bytes && old.text === text) R.list.push({ id: newId(), name: old.name || "Resume.pdf", text, bytes: old.bytes, thumb: "" });
    else if (text.trim()) R.list.push({ id: newId(), name: "Pasted resume", text, bytes: null, thumb: "" });
    kvSet("resumePdf", null);
  }
  if (!R.list.length) { drawResumes(); return; }
  for (const r of R.list) if (r.bytes && !r.thumb) { const pdf = await parsePdf(r.bytes); if (pdf) r.thumb = await pdfThumb(pdf); }
  saveResumes();
  await chooseResume(sel && R.list.some(r => r.id === sel) ? sel : R.list[0]!.id);
})();

// ---- job posts. The server keeps the jobs (as text). This browser keeps the file each one came from.
const J: { docs: Record<string, StoredDoc>; sel: string | null; jobs: SavedJob[]; form: boolean; listed?: number; loading?: boolean } =
  { docs: {}, sel: null, jobs: [], form: false };              // docs: job id -> { name, text, bytes, thumb }
async function addJobFile(file: File, text: string, info: FileInfo) {
  const title = file.name.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " ").trim().slice(0, 120) || "Job post";
  const job = await api<SavedJob>("/v1/jobs", "POST", { title, company: "", url: "", text });
  const d: StoredDoc = { name: file.name, text, bytes: info.pdf && info.bytes ? info.bytes : null, thumb: "" };
  if (d.bytes && info.pdf) { parsedPdfs.set(d.bytes, Promise.resolve(info.pdf)); d.thumb = await pdfThumb(info.pdf); }
  J.docs[job.id] = d;
  J.sel = job.id;
  kvSet("jobDocs", J.docs);
  await loadJobs();
}
function drawJobs() {
  const jobs = J.jobs, box = $("jfiles");
  if (!jobs.some(j => j.id === J.sel)) J.sel = jobs[0] ? jobs[0].id : null;
  const j = jobs.find(x => x.id === J.sel) || null, d = (j && J.docs[j.id]) || null;
  $("jdocs").hidden = !jobs.length;
  $("jform").hidden = !!jobs.length && !J.form;
  $("jmode").hidden = !jobs.length;
  $("jmode").textContent = J.form ? "hide the form" : "add as text";
  const all = jobs.length + (J.listed || 0);                 // the listed jobs are matched too, they are just not shown as tiles
  $("mnote").textContent = all ? "against " + count(all, "saved job", "saved jobs") : "";
  box.textContent = "";
  for (const x of jobs) {
    const xd = J.docs[x.id];
    const b = fileTile(xd ? xd.name : x.title, xd ? xd.thumb : "", x.id === J.sel, "Click to look at this job post. Double-click to see all of it.");
    b.addEventListener("click", () => { J.sel = x.id; drawJobs(); });
    b.addEventListener("dblclick", () => openDoc(xd ? xd.name : x.title, xd ? xd.bytes : null, xd ? xd.text : "", b));
    box.append(b);
  }
  box.append(addTile("add a job", "jpick"));
  if (!j) return;
  $("jname").textContent = d ? d.name : j.title;
  $("jinfo").textContent = (d && d.name !== j.title ? j.title + " · " : "") + (j.company ? j.company + " · " : "") + count(j.requirements, "line", "lines");
  $("jsel").textContent = jobs.length + " of " + jobs.length + " included";
  const prev = $("jprev"), note = $("jnote"), shot = need(prev.querySelector("img"), "#jprev img");
  prev.hidden = !(d && d.bytes);
  note.hidden = !!(d && d.bytes);
  if (d && d.bytes) {
    if (d.thumb) shot.src = d.thumb;
    parsePdf(d.bytes).then(pdf => pdf && pdfPageImage(pdf, 1)).then(src => { if (src && J.sel === j.id) shot.src = src; }, () => {});
  } else note.textContent = d && d.text ? d.text : "This job was added as text somewhere else, so only its title is kept here. Its " + count(j.requirements, "line is", "lines are") + " still matched.";
}
$("jprev").addEventListener("click", () => { const d = J.sel ? J.docs[J.sel] : null; if (d) openDoc(d.name, d.bytes, d.text, $("jprev")); });
$("jmode").addEventListener("click", () => { J.form = !J.form; drawJobs(); if (J.form) $("jtitle").focus(); });
$("jdel").addEventListener("click", async () => {
  const id = J.sel;
  if (!id) return;
  $("jdel").disabled = true;
  try { await api("/v1/jobs/" + encodeURIComponent(id), "DELETE"); delete J.docs[id]; kvSet("jobDocs", J.docs); } catch (e) { $("jerr").textContent = messageOf(e, "could not remove that job"); }
  $("jdel").disabled = false;
  loadJobs();
});
attachFile("jpanel", "jobtext", "jfile", "jpick", "jerr", 60000, null, addJobFile);
const jobDocsReady = kvGet<Record<string, StoredDoc>>("jobDocs").then(d => { if (d && typeof d === "object") J.docs = d; });

// Ask the server what it could read out of the resume: name, school, projects, jobs, skills.
let readTimer: number | undefined;
// When the resume says its owner graduates, as the earliest and latest month it can mean (202812 = December 2028).
// "Expected Dec 2028" is one month; "Expected Graduation: 2029" is any month of 2029. Null when no year is found.
let resumeGrad: { from: number; to: number; said: string } | null = null;
function gradWindow(text: string): { from: number; to: number; said: string } | null {
  const y = /\b(20[2-4]\d)\b/.exec(text);
  if (!y) return null;
  const year = Number(y[1]);
  const names = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];
  const low = text.toLowerCase();
  let month = names.findIndex(n => new RegExp("\\b" + n + "[a-z]*\\.?\\s+" + year).test(low)) + 1;
  if (!month) month = /\bspring\s/.test(low) ? 5 : /\bfall\s/.test(low) ? 12 : /\bsummer\s/.test(low) ? 8 : /\bwinter\s/.test(low) ? 12 : 0;
  const said = (month ? names[month - 1]!.replace(/^./, c => c.toUpperCase()) + " " : "") + year;
  return month ? { from: year * 100 + month, to: year * 100 + month, said } : { from: year * 100 + 1, to: year * 100 + 12, said };
}
async function readResume() {
  const text = $("resume").value;
  const box = $("readas");
  if (!text.trim()) { box.hidden = true; resumeGrad = null; return; }
  let r: ParsedResume;
  try { r = await api<ParsedResume>("/v1/parse", "POST", { resume: text }); } catch (e) { box.hidden = true; resumeGrad = null; return; }
  resumeGrad = gradWindow(r.education.graduation || "");
  const sum = $("readsum"), list = $("readlist");
  sum.textContent = ""; list.textContent = "";
  const n = (k: number, one: string, many: string) => k + " " + (k === 1 ? one : many);
  const bits: string[] = [];
  if (r.education.school) bits.push(r.education.school);
  bits.push(n(r.projects.length, "project", "projects"), n(r.experience.length, "job", "jobs"), n(r.recognised_skills.length, "skill", "skills"));
  sum.append(el("b", "", r.name || "name not found"), " · " + bits.join(" · "));
  const row = (label: string, value: string, dim?: string) => {
    if (!value) return;
    const dd = el("dd", "", value);
    if (dim) dd.append(el("span", "", "  " + dim));
    list.append(el("dt", "", label), dd);
  };
  row("email", r.email); row("phone", r.phone);
  row("school", r.education.school, r.education.location);
  row("degree", r.education.degree, r.education.graduation);
  for (const p of r.projects) row("project", p.title || "(untitled)", [p.tech, p.dates, n(p.bullets.length, "bullet", "bullets")].filter(Boolean).join(" · "));
  for (const x of r.experience) row("job", [x.title, x.org].filter(Boolean).join(", ") || "(untitled)", [x.dates, n(x.bullets.length, "bullet", "bullets")].filter(Boolean).join(" · "));
  row("skills", r.recognised_skills.join(", "));
  box.hidden = false;
}
$("resume").addEventListener("input", () => { clearTimeout(readTimer); readTimer = setTimeout(readResume, 600); });

async function loadJobs() {
  let jobs: SavedJob[] = [];
  try { jobs = (await api<{ data: SavedJob[] }>("/v1/jobs", "GET")).data; } catch (e) { $("jerr").textContent = messageOf(e, "could not load the jobs"); return; }
  await jobDocsReady;
  // Jobs that came from a job list (they have a source) can be a thousand and more: they are counted, not listed.
  const listed = jobs.filter(j => j.source).length;
  jobs = jobs.filter(j => !j.source);
  J.jobs = jobs;
  J.listed = listed;
  for (const id of Object.keys(J.docs)) if (!jobs.some(j => j.id === id)) delete J.docs[id];    // files of jobs that are gone
  drawJobs();
  const list = $("joblist");
  list.textContent = "";
  $("jobcount").textContent = [jobs.length ? jobs.length + " saved" : "", listed ? listed.toLocaleString() + " from the lists" : ""].filter(Boolean).join(" · ");
  if (!jobs.length) { list.append(el("li", "empty", listed ? "No jobs of your own yet. The " + listed.toLocaleString() + " from the lists are matched too." : "No jobs saved yet.")); return; }
  for (const j of jobs) {
    const li = el("li");
    const t = el("span", "t", j.title);
    if (j.company) t.append(el("span", "c", "  " + j.company));
    const x = el("button", "x", "remove");
    x.type = "button";
    x.setAttribute("aria-label", "Remove " + j.title);
    x.addEventListener("click", async () => {
      x.disabled = true;
      try { await api("/v1/jobs/" + encodeURIComponent(j.id), "DELETE"); } catch (e) { $("jerr").textContent = messageOf(e, "could not remove that job"); }
      loadJobs();
    });
    li.append(t, el("span", "n", j.requirements + " lines"), x);
    list.append(li);
  }
}

$("jadd").addEventListener("click", async () => {
  $("jerr").textContent = "";
  const body = { title: $("jtitle").value.trim(), company: $("jco").value.trim(), url: $("jurl").value.trim(), text: $("jobtext").value };
  if (!body.title) { $("jerr").textContent = "give it a title"; return; }
  if (!body.text.trim()) { $("jerr").textContent = "paste the job description"; return; }
  $("jadd").disabled = true;
  try {
    const job = await api<SavedJob>("/v1/jobs", "POST", body);
    J.docs[job.id] = { name: body.title, text: body.text, bytes: null, thumb: "" };      // typed in: kept as text
    J.sel = job.id;
    J.form = false;
    kvSet("jobDocs", J.docs);
    for (const id of ["jtitle", "jco", "jurl", "jobtext"] as const) $(id).value = "";
    await loadJobs();
  } catch (e) { $("jerr").textContent = messageOf(e, "could not add that job"); }
  $("jadd").disabled = false;
});

