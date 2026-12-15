// The page's script. Compiled as plain scripts and joined in name order by build.mjs, so a name
// declared in one file is visible in the others. The types of what the server sends are in 00_api.ts.

// An element of the page by its id. The ids and what kind of element each is on come from page.html
// (00_ids.ts), so $("resume").value is known to be there and a mistyped id does not compile.
function $<K extends keyof PageIds>(id: K): PageIds[K] {
  const e = document.getElementById(id);
  if (!e) throw new Error("the page has no #" + id);
  return e as PageIds[K];
}
function need<T extends Element>(e: T | null, what: string): T {
  if (!e) throw new Error("the page has no " + what);
  return e;
}
type View = "m" | "g";

// theme toggle, same code path as the portfolio (view transition when the browser has it)
(function () {
  const b = need(document.querySelector<HTMLButtonElement>(".theme"), ".theme"), root = document.documentElement;
  const mq = window.matchMedia && window.matchMedia("(prefers-color-scheme: light)");
  const reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const current = () => root.getAttribute("data-theme") || (mq && mq.matches ? "light" : "dark");
  const sync = () => b.setAttribute("aria-pressed", current() === "light" ? "true" : "false");
  function apply(n: string) {
    root.setAttribute("data-theme", n);
    try { localStorage.setItem("theme", n); } catch (e) {}
    sync();
  }
  b.addEventListener("click", () => {
    const n = current() === "light" ? "dark" : "light";
    if (reduce) { apply(n); return; }
    if (document.startViewTransition) { document.startViewTransition(() => apply(n)); return; }
    root.classList.add("theming");
    apply(n);
    setTimeout(() => root.classList.remove("theming"), 400);
  });
  sync();
})();

// sliders
const SLIDERS: [keyof PageIds, keyof PageIds, (v: string) => string][] = [
  ["max", "maxv", v => v], ["temp", "tempv", v => (+v).toFixed(2)], ["topk", "topkv", v => v],
  ["fmin", "fminv", v => +v ? Math.round(+v * 100) + "%" : "off"]];
for (const [id, out, fmt] of SLIDERS) {
  const slider = $(id) as HTMLInputElement;
  const show = () => {
    $(out).textContent = fmt(slider.value);
    slider.style.setProperty("--fill", ((+slider.value - +slider.min) / (+slider.max - +slider.min)) * 100 + "%");
  };
  slider.addEventListener("input", show);
  show();
}

// example prompts
$("chips").addEventListener("click", e => {
  const chip = e.target;
  if (chip instanceof HTMLElement && chip.classList.contains("chip")) { $("prompt").value = chip.textContent || ""; $("prompt").focus(); }
});

// the two views: match (resume vs jobs) and generate (GPT-2)
let server: Stats = { gpt2: true, matcher: true, backend: "cpu" };
function statusLine(view: View): string {
  if (view === "g") {
    if (!server.gpt2) return "GPT-2 is not loaded";
    return server.backend === "cuda" ? "GPT-2 is live · NVIDIA GPU (CUDA)" : "GPT-2 is live · CPU";
  }
  if (!server.matcher) return "the matcher is not loaded";
  return "MiniLM is live · " + (server.embed_backend === "cuda" ? "NVIDIA GPU (CUDA)" : "CPU") +
    (server.vector_store === "qdrant" ? " · Qdrant vector search" : "");
}
function show(view: View) {
  for (const v of ["m", "g"] as const) {
    const on = v === view;
    $(`view${v}`).hidden = !on; $(`h1${v}`).hidden = !on; $(`lede${v}`).hidden = !on; $(`foot${v}`).hidden = !on;
    $(`tab${v}`).setAttribute("aria-selected", on ? "true" : "false");
  }
  // On a public server the first lede talks about pasting job posts, which is turned off there.
  if (server.public) $("ledem").hidden = true;
  $("ledep").hidden = !(server.public && view === "m");
  document.title = (view === "g" ? "GPT-2 Engine" : "Resume-Matcher-Engine") + " | Noor";
  $("backend").textContent = statusLine(view);
  $("status").classList.toggle("on", view === "g" ? server.gpt2 : server.matcher);
  for (const slider of document.querySelectorAll("#view" + view + " input[type=range]")) slider.dispatchEvent(new Event("input"));
}
let view: View = "m";
$("tabm").addEventListener("click", () => show(view = "m"));
$("tabg").addEventListener("click", () => show(view = "g"));

fetch("/stats").then(r => r.json()).then((s: Stats) => {
  server = s;
  if (!s.matcher && s.gpt2) view = "g";
  $("tabm").hidden = !s.matcher; $("tabg").hidden = !s.gpt2;
  need(document.querySelector<HTMLElement>(".tabs"), ".tabs").hidden = !(s.matcher && s.gpt2);      // one view: no need for tabs
  // A public server (--public) only matches against the internship list: the boxes for adding jobs and for
  // bulk uploads would only answer "turned off", so they are not shown.
  document.body.classList.toggle("public", s.public === true);
  show(view);
  if (s.matcher) loadJobs();
  if (s.matcher) drawLive(s.job_list);
  if (s.matcher) readResume();
  if (s.matcher) loadBulk();
}).catch(() => { $("backend").textContent = "the server is offline"; });

// ---------------------------------------------------------------- matcher

async function api<T>(path: string, method: "GET" | "POST" | "DELETE", body?: unknown): Promise<T> {
  const res = await fetch(path, {
    method, headers: body ? { "Content-Type": "application/json" } : {}, body: body ? JSON.stringify(body) : undefined,
  });
  const data = await res.json().catch(() => null);
  if (!res.ok) throw new Error(data && data.error ? data.error.message : "server said " + res.status);
  return data as T;
}
function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, text?: string): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
function ctx2d(canvas: HTMLCanvasElement): CanvasRenderingContext2D {
  const c = canvas.getContext("2d");
  if (!c) throw new Error("this browser cannot draw here");
  return c;
}

// the resume stays in this browser between visits
try { $("resume").value = localStorage.getItem("resume") || ""; } catch (e) {}
const showClear = () => { $("rclear").hidden = !$("resume").value.trim(); };
$("resume").addEventListener("input", () => { showClear(); try { localStorage.setItem("resume", $("resume").value); } catch (e) {} });
$("rclear").addEventListener("click", () => {          // wipe the box, the saved copy, and the old results
  removeResume();                                       // the chosen one; the next one, if any, takes its place
  if (!$("resume").value) { try { localStorage.removeItem("resume"); } catch (e) {} }
  $("merr").textContent = "";
  $("cards").textContent = "";
  $("results").hidden = true;
  $("readas").hidden = true;
  showClear();
});
showClear();
