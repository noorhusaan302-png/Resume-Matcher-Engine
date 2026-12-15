// ---------------------------------------------------------------- bulk upload
// Many resumes or many job posts go to the server in one request. The server answers
// at once with a batch id and works through the items in the background, so the page
// asks how far it is about once a second.

const BULK_MAX_ITEMS = 500;                  // per batch (max_items in bulk.h)
const BULK_MAX_BYTES = 8 * 1024 * 1024;      // per request (MAX_BODY_BULK in server.cpp)
const count = (k: number, one: string, many: string) => k + " " + (k === 1 ? one : many);
const bulkCards = new Map<string, BulkCard>();                 // batch id -> its card on the page

async function bulkApi<T>(path: string, method: "GET" | "POST", body?: string): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, { method, headers: body ? { "Content-Type": "application/json" } : {}, body });
  } catch (e) { const err: PageError = new Error("cannot reach the server"); err.offline = true; throw err; }
  const data = await res.json().catch(() => null);
  if (!res.ok) {
    const err: PageError = new Error(res.status === 413 ? "that upload is too big, the limit is 8 MB" :
                          data && data.error && data.error.message ? data.error.message : "server said " + res.status);
    err.status = res.status;
    throw err;
  }
  if (!data) throw new Error("could not read the server's answer");
  return data as T;
}

// The batches this browser started stay listed here, so their results are still shown after a reload.
function bulkKept(): string[] {
  try { const v = JSON.parse(localStorage.getItem("bulk") || "[]"); return Array.isArray(v) ? v.filter(x => typeof x === "string") : []; }
  catch (e) { return []; }
}
function bulkKeep(id: string, on: boolean) {
  const ids = bulkKept().filter(x => x !== id);
  if (on) ids.push(id);
  try { localStorage.setItem("bulk", JSON.stringify(ids.slice(-20))); } catch (e) {}
}

const shortName = (name: string) => name.length > 40 ? name.slice(0, 38) + "…" : name;
const titleOf = (file: File) => file.name.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " ").trim().slice(0, 120);

// A .json file holds the whole list. {"resumes": [...]} and {"jobs": [...]} work too.
async function bulkJson(file: File, key: "jobs" | "resumes"): Promise<unknown[]> {
  if (file.size > BULK_MAX_BYTES) throw new Error(shortName(file.name) + " is over 8 MB");
  let v: unknown;
  try { v = JSON.parse(await file.text()); } catch (e) { throw new Error(shortName(file.name) + " is not a valid .json file"); }
  if (v && typeof v === "object" && !Array.isArray(v)) { const inner = (v as Record<string, unknown>)[key]; if (Array.isArray(inner)) v = inner; }
  if (!Array.isArray(v)) throw new Error(shortName(file.name) + " must hold a list of " + (key === "jobs" ? "job posts" : "resumes"));
  return v;
}

// Turn the picked files into the list the server wants. Files that cannot be read are
// left out and named in `skipped`, so nothing goes missing without a word.
async function bulkRead(files: File[], kind: BulkKind, say: (text: string) => void): Promise<{ items: unknown[]; skipped: string[]; cut: number }> {
  const key = kind === "jobs" ? "jobs" : "resumes", limit = kind === "jobs" ? 60000 : 30000;
  const isJson = (f: File) => /\.json$/i.test(f.name) || f.type === "application/json";
  if (files.some(isJson)) {
    if (files.length > 1) throw new Error("pick one .json file on its own, or only PDF and text files");
    return { items: await bulkJson(files[0]!, key), skipped: [], cut: 0 };
  }
  const items: unknown[] = [], skipped: string[] = [];
  let cut = 0;
  for (const [i, f] of files.entries()) {
    say("reading " + (i + 1) + " of " + files.length);
    try {
      let t = (await fileText(f)).replace(/\r\n?/g, "\n");
      if (!t.trim()) throw new Error("it is empty");
      if (t.length > limit) { t = t.slice(0, limit); cut++; }
      items.push(kind === "jobs" ? { title: titleOf(f) || "(no title)", company: "", url: "", text: t } : { name: titleOf(f) || f.name, resume: t });
    } catch (e) { skipped.push(shortName(f.name) + " (" + messageOf(e, "could not read that file") + ")"); }
  }
  return { items, skipped, cut };
}

function bulkPicker(kind: BulkKind, button: "bmgo" | "bjgo", picker: "bmpick" | "bjpick", errId: "bmerr" | "bjerr") {
  const b = $(button), p = $(picker), err = $(errId), old = b.textContent;
  const what = kind === "jobs" ? ["job post", "job posts"] : ["resume", "resumes"];
  b.addEventListener("click", () => p.click());
  p.addEventListener("change", async () => {
    const files = [...(p.files || [])];
    p.value = "";
    err.textContent = "";
    if (!files.length) { err.textContent = "pick at least one file"; return; }
    b.disabled = true;
    try {
      const r = await bulkRead(files, kind, text => { b.textContent = text; });
      const notes: string[] = [];
      if (r.skipped.length) notes.push("left out " + count(r.skipped.length, "file", "files") + ": " + r.skipped.join(", "));
      if (r.cut) notes.push(count(r.cut, "file was", "files were") + " long, kept the first " + (kind === "jobs" ? 60000 : 30000) + " characters");
      if (!r.items.length) throw new Error(r.skipped.length ? notes[0] || "none of those files could be read" : "that file has no " + what[1] + " in it");
      if (r.items.length > BULK_MAX_ITEMS)
        throw new Error("that is " + r.items.length + " " + what[1] + ", the limit is " + BULK_MAX_ITEMS + " in one go. Split them up and send them in parts.");
      const body = JSON.stringify(kind === "jobs" ? { jobs: r.items } : { resumes: r.items, top_k: 5, threshold: MATCH_AT });
      if (new Blob([body]).size > BULK_MAX_BYTES) throw new Error("that is more than 8 MB of text, the limit for one go. Split them up and send them in parts.");
      b.textContent = "sending";
      const made = await bulkApi<BulkMade>("/v1/bulk/" + (kind === "jobs" ? "jobs" : "match"), "POST", body);
      if (made.existing) notes.push("these were sent before, so nothing was started again. The batch is shown below.");
      err.textContent = notes.join(". ");
      bulkKeep(made.id, true);
      bulkShow(made.id, made.kind, made.total, true);
    } catch (e) { err.textContent = messageOf(e, "something broke"); }
    b.textContent = old;
    b.disabled = false;
  });
}
bulkPicker("match", "bmgo", "bmpick", "bmerr");
bulkPicker("jobs", "bjgo", "bjpick", "bjerr");

// One card per batch: the progress bar, the failed list, and for resumes the results table.
interface BulkCard {
  id: string; kind: BulkKind;
  timer: number | undefined;     // the next "how far is it" question
  gone: boolean;                 // hidden by the person: stop asking
  failedKey: string;             // the failed list as last drawn, so it is only redrawn when it changes
  wrap: HTMLDivElement; title: HTMLSpanElement; hide: HTMLButtonElement; state: HTMLElement; cnt: HTMLSpanElement;
  bar: HTMLDivElement; ok: HTMLElement; bad: HTMLElement; note: HTMLParagraphElement;
  fail: HTMLDivElement; failTitle: HTMLSpanElement; retry: HTMLButtonElement; failList: HTMLUListElement; table: HTMLTableElement;
}
function bulkShow(id: string, kind: BulkKind, total: number, scroll?: boolean) {
  let c = bulkCards.get(id);
  if (!c) {
    const made: BulkCard = {
      id, kind, timer: undefined, gone: false, failedKey: "",
      wrap: el("div", "bwrap running"), title: el("span"), hide: el("button", "copy", "hide"), state: el("b", "", "Working"), cnt: el("span", "cnt"),
      bar: el("div", "pbar"), ok: el("i"), bad: el("i", "bad"), note: el("p", "bnote"),
      fail: el("div", "bfail"), failTitle: el("span"), retry: el("button", "ghost", "Retry failed"), failList: el("ul"), table: el("table", "btable"),
    };
    c = made;
    const card = el("article", "term");
    const bar = el("div", "bar");
    made.hide.type = "button";
    made.hide.hidden = true;
    made.hide.addEventListener("click", () => { made.gone = true; clearTimeout(made.timer); made.wrap.remove(); bulkCards.delete(id); bulkKeep(id, false); });
    const right = el("span", "right");
    right.append(made.hide);
    bar.append(el("i"), el("i"), el("i"), made.title, right);

    const body = el("div", "bbody"), state = el("div", "bstate");
    made.state.setAttribute("role", "status");
    state.append(made.state, made.cnt);
    made.bar.setAttribute("role", "progressbar");
    made.bar.setAttribute("aria-valuemin", "0");
    made.bar.append(made.ok, made.bad);
    body.append(state, made.bar, made.note);

    made.fail.hidden = true;
    const head = el("div", "head");
    made.retry.type = "button";
    made.retry.addEventListener("click", () => bulkRetry(made));
    head.append(made.failTitle, made.retry);
    made.fail.append(head, made.failList);

    made.table.hidden = true;
    card.append(bar, body, made.fail, made.table);
    made.wrap.append(card);
    $("batches").prepend(made.wrap);
    bulkCards.set(id, made);
    bulkDraw(made, { state: "running", total, done: 0, failed: 0, duplicates: 0, retrying: 0, failed_items: [], waiting_to_retry: [] });
    bulkPoll(made);
  }
  if (scroll) c.wrap.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function bulkDraw(c: BulkCard, s: BulkStatus) {
  const jobs = c.kind === "jobs", fin = s.state === "finished";
  const done = s.done + s.duplicates, settled = done + s.failed, total = s.total;
  const things = jobs ? count(total, "job post", "job posts") : count(total, "resume", "resumes");
  c.title.textContent = (jobs ? "adding " : "matching ") + things;
  c.wrap.classList.toggle("running", !fin);
  c.wrap.classList.toggle("fin", fin);
  c.wrap.classList.toggle("hasfail", s.failed > 0);
  c.wrap.classList.remove("lost");
  const clean = fin && !s.failed;                                          // everything went through
  const state = !fin ? "Working" : s.failed ? "Finished, " + s.failed + " failed"
    : "Successfully " + (jobs ? "added " + count(s.done, "job post", "job posts") : "matched " + count(s.done, "resume", "resumes"));
  if (c.state.textContent !== state) c.state.textContent = state;          // only announced when it changes
  const line = done + " of " + total + " done · " + s.retrying + " retrying · " + s.failed + " failed" +
    (s.duplicates ? " · " + count(s.duplicates, "repeat", "repeats") + " skipped" : "");
  // Once it all went through there is nothing to count: say so, and only mention repeats that were skipped.
  c.cnt.textContent = clean ? (s.duplicates ? count(s.duplicates, "repeat", "repeats") + " skipped" : "") : line;
  c.bar.setAttribute("aria-label", "Progress of " + things);
  c.bar.setAttribute("aria-valuemax", String(total));
  c.bar.setAttribute("aria-valuenow", String(settled));
  c.bar.setAttribute("aria-valuetext", line);
  c.ok.style.width = (total ? done / total * 100 : 0) + "%";
  c.bad.style.width = (total ? s.failed / total * 100 : 0) + "%";
  c.hide.hidden = !fin;

  const wait = s.waiting_to_retry[0];
  c.note.className = "bnote";
  c.note.textContent = wait ? "Trying " + (s.retrying === 1 ? "one" : s.retrying) + " again soon. The last try said: " + wait.error : "";

  const key = JSON.stringify(s.failed_items);
  if (key !== c.failedKey) {
    c.failedKey = key;
    c.failList.textContent = "";
    for (const f of s.failed_items) {
      const li = el("li", "", f.label);
      li.append(el("span", "why", f.error));
      c.failList.append(li);
    }
  }
  c.failTitle.textContent = count(s.failed, "item", "items") + " failed";
  c.fail.hidden = !s.failed_items.length;
  c.retry.disabled = !fin;
}

async function bulkPoll(c: BulkCard) {
  clearTimeout(c.timer);
  if (c.gone) return;
  let s: BulkStatus;
  try { s = await bulkApi<BulkStatus>("/v1/bulk/" + c.id, "GET"); }
  catch (caught) {
    const e: PageError = caught instanceof Error ? caught : new Error("something broke");
    if (c.gone) return;
    c.note.className = "bnote msg";
    if (e.status === 404) {                    // the server was restarted without its saved batches, or dropped an old one
      c.note.textContent = "The server no longer has this batch.";
      c.state.textContent = "Lost";
      c.wrap.classList.remove("running");
      c.wrap.classList.add("lost");
      c.hide.hidden = false;
      c.retry.disabled = true;
      bulkKeep(c.id, false);
      return;
    }
    c.note.textContent = e.message + ". Trying again in a few seconds.";
    c.timer = setTimeout(() => bulkPoll(c), 3000);
    return;
  }
  if (c.gone) return;
  bulkDraw(c, s);
  if (s.state !== "finished") { c.timer = setTimeout(() => bulkPoll(c), 1000); return; }
  if (c.kind === "jobs") { loadJobs(); return; }
  try { bulkTable(c, (await bulkApi<{ items: BulkItem[] }>("/v1/bulk/" + c.id + "/items", "GET")).items); }
  catch (e) { c.note.className = "bnote msg"; c.note.textContent = "Could not get the results: " + messageOf(e, "something broke") + "."; }
}

async function bulkRetry(c: BulkCard) {
  c.retry.disabled = true;
  try {
    await bulkApi("/v1/bulk/" + c.id + "/retry", "POST");
    bulkPoll(c);
  } catch (e) {
    c.note.className = "bnote msg";
    c.note.textContent = "Could not retry: " + messageOf(e, "something broke") + ".";
    c.retry.disabled = false;
  }
}

// Results of a finished batch of resumes: one row each, best job first, the rest behind "top jobs".
function bulkTable(c: BulkCard, items: BulkItem[]) {
  const t = c.table;
  t.textContent = "";
  const rows = items.filter(it => it.status === "done" || it.status === "duplicate");
  t.hidden = !rows.length;
  if (!rows.length) return;
  const head = el("tr");
  for (const h of ["Resume", "Best job", "Fit"]) { const th = el("th", "", h); th.scope = "col"; head.append(th); }
  const last = el("th"); last.scope = "col"; last.append(el("span", "sr", "More"));
  head.append(last);
  const thead = el("thead"), tbody = el("tbody");
  thead.append(head);
  for (const it of rows) {
    const tr = el("tr", "brow");
    const jobs = it.result && Array.isArray(it.result.jobs) ? it.result.jobs : [];
    const best = jobs[0];
    const job = el("td");
    if (best) {
      job.append(el("span", "jt", best.title));
      if (best.company) job.append(el("span", "c", best.company));
    } else job.append(el("span", "none", it.status === "duplicate" ? "same as another resume in this batch" : "no saved jobs to compare with"));
    const tog = el("td", "tog");
    tr.append(el("td", "", it.label), job, el("td", "f", best ? Math.round(best.fit * 100) + "%" : ""), tog);
    tbody.append(tr);
    if (!best) continue;
    const more = el("tr", "more"), cell = el("td"), list = el("ol");
    more.hidden = true;
    more.id = "bm-" + c.id + "-" + it.index;
    cell.colSpan = 4;
    for (const j of jobs) {
      const li = el("li"), right = el("div", "", j.title);
      if (j.company) right.append(el("span", "c", j.company));
      right.append(el("span", "n", j.matched + " of " + j.total + " requirements met"));
      li.append(el("span", "f", Math.round(j.fit * 100) + "%"), right);
      list.append(li);
    }
    cell.append(list);
    more.append(cell);
    tbody.append(more);
    const b = el("button", "ghost", "top jobs");
    b.type = "button";
    b.setAttribute("aria-expanded", "false");
    b.setAttribute("aria-controls", more.id);
    b.setAttribute("aria-label", "Top jobs for " + it.label);
    b.addEventListener("click", () => {
      more.hidden = !more.hidden;
      b.setAttribute("aria-expanded", more.hidden ? "false" : "true");
      b.textContent = more.hidden ? "top jobs" : "hide";
    });
    tog.append(b);
  }
  t.append(thead, tbody);
}

// On page load: show every batch that is still running, and the ones this browser started.
async function loadBulk() {
  let list: BulkSummary[];
  try { list = (await bulkApi<{ data: BulkSummary[] }>("/v1/bulk", "GET")).data; }
  catch (e) { $("bmerr").textContent = "could not check for running batches: " + messageOf(e, "something broke"); return; }
  const kept = bulkKept();
  // Only batches started from this browser get a card. The live list (--live) loads through the same
  // door in batches of 100: those are not this visitor's, and show as one "loading" note on the list line.
  for (const b of list.slice().reverse())                 // oldest first, so the newest ends up on top
    if (kept.includes(b.id)) bulkShow(b.id, b.kind, b.total);
  liveLoading(list.some(b => b.state === "running" && b.kind === "jobs" && !kept.includes(b.id)));
  for (const id of kept) if (!list.some(b => b.id === id)) bulkKeep(id, false);
}

