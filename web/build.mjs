// Builds ../demo.html, the one file the engine serves.
//
//   cd web && npm ci && npm run build
//
// 1. Reads page.html (the markup and styles) and writes src/00_ids.ts: every id in the page with the
//    kind of element it is on, so $("resume") is known to be a <textarea> and a mistyped id does not compile.
// 2. Runs the TypeScript compiler (strict) over src/*.ts.
// 3. Joins the compiled files in name order and puts them where page.html says /*PAGE_SCRIPT*/.
//
// `node build.mjs --check` does the same and fails if demo.html is not what the build gives: someone
// edited demo.html by hand, or changed the sources and forgot to build.
import { execFileSync } from "node:child_process";
import { readFileSync, writeFileSync, readdirSync, rmSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const check = process.argv.includes("--check");
const page = readFileSync(join(here, "page.html"), "utf8");
const MARK = "/*PAGE_SCRIPT*/";
if (page.split(MARK).length !== 2) throw new Error("page.html must hold " + MARK + " exactly once");

// ---- 1. the ids
const KIND = { a: "HTMLAnchorElement", button: "HTMLButtonElement", input: "HTMLInputElement", textarea: "HTMLTextAreaElement",
  select: "HTMLSelectElement", output: "HTMLOutputElement", details: "HTMLDetailsElement", ul: "HTMLUListElement",
  dl: "HTMLDListElement", p: "HTMLParagraphElement", img: "HTMLImageElement" };
const ids = new Map();
for (const m of page.matchAll(/<([a-z0-9]+)\b[^>]*?\sid="([^"]+)"/g)) {
  if (ids.has(m[2])) throw new Error('page.html uses id="' + m[2] + '" twice');
  ids.set(m[2], KIND[m[1]] || "HTMLElement");
}
const idsFile = "// Written by build.mjs from page.html. Do not edit: change the page and build again.\n" +
  "interface PageIds {\n" + [...ids].map(([id, kind]) => "  " + JSON.stringify(id) + ": " + kind + ";\n").join("") + "}\n";
writeFileSync(join(here, "src", "00_ids.ts"), idsFile);

// ---- 2. compile
rmSync(join(here, "build"), { recursive: true, force: true });
try {
  execFileSync(process.execPath, [join(here, "node_modules", "typescript", "bin", "tsc"), "-p", here], { stdio: "inherit" });
} catch (e) { process.exit(1); }

// ---- 3. join and place
const parts = readdirSync(join(here, "build")).filter(f => f.endsWith(".js")).sort();
// Every compiled file starts with "use strict". Joined into one script, one at the top is enough.
const STRICT = /^"use strict";\n/;
const script = '"use strict";\n' + parts.map(f => readFileSync(join(here, "build", f), "utf8").replace(STRICT, "").trimEnd()).filter(Boolean).join("\n\n");
if (script.includes("</script")) throw new Error("the compiled script holds </script, which would end the page's script early");
const out = page.replace(MARK, () => script);
const target = join(here, "..", "demo.html");
if (check) {
  if (readFileSync(target, "utf8") !== out) { console.error("demo.html is out of date. Run: cd web && npm run build"); process.exit(1); }
  console.log("demo.html is up to date (" + parts.length + " files, " + ids.size + " ids)");
} else {
  writeFileSync(target, out);
  console.log("wrote demo.html (" + parts.length + " files, " + ids.size + " ids, " + script.length + " characters of script)");
}
