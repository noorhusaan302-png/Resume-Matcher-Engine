// ---------------------------------------------------------------- reading files (PDF, Word, text)
// Files are read here in the browser and only their text is sent to the server.

const PDFJS = "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/";
let pdfjsReady: Promise<PdfLib> | null = null;
function loadPdfjs(): Promise<PdfLib> {                       // fetched the first time a PDF is opened
  if (!pdfjsReady) pdfjsReady = new Promise<PdfLib>((ok, fail) => {
    const sc = document.createElement("script");
    sc.src = PDFJS + "pdf.min.js";
    sc.onload = () => { window.pdfjsLib.GlobalWorkerOptions.workerSrc = PDFJS + "pdf.worker.min.js"; ok(window.pdfjsLib); };
    sc.onerror = () => { pdfjsReady = null; fail(new Error("could not load the PDF reader (needs internet the first time)")); };
    document.head.append(sc);
  });
  return pdfjsReady;
}

// Pictures have no text in them, so the letters have to be recognised (OCR).
const TESS = "https://cdn.jsdelivr.net/npm/tesseract.js@5.1.1/dist/tesseract.min.js";
let ocrReady: Promise<OcrWorker> | null = null;
function loadOcr(): Promise<OcrWorker> {                         // fetched the first time an image is opened
  if (!ocrReady) ocrReady = new Promise<OcrWorker>((ok, fail) => {
    const sc = document.createElement("script");
    sc.src = TESS;
    sc.onload = () => window.Tesseract.createWorker("eng").then(ok, () => { ocrReady = null; fail(new Error("could not start the image reader")); });
    sc.onerror = () => { ocrReady = null; fail(new Error("could not load the image reader (needs internet the first time)")); };
    document.head.append(sc);
  });
  return ocrReady;
}
async function ocr(image: File | Blob | HTMLCanvasElement): Promise<string> {                  // a File, Blob or canvas
  const worker = await loadOcr();
  const { data } = await worker.recognize(image);
  return (data.text || "").trim();
}

// A PDF stores loose pieces of text with x,y positions, not lines. Put pieces
// that share a height on one line, left to right, and add spaces across gaps.
async function pdfText(buf: ArrayBuffer, info?: FileInfo): Promise<string> {
  const lib = await loadPdfjs();
  if (info) info.bytes = buf.slice(0);       // our own copy: the PDF reader may take the buffer it is given
  const doc = await lib.getDocument({ data: buf }).promise;
  if (doc.numPages > 30) throw new Error("that PDF has " + doc.numPages + " pages, the limit is 30");
  const out: string[] = [], where: PdfRow[] = [];                // where: one entry per text line, with its box on the page
  for (let n = 1; n <= doc.numPages; n++) {
    const page = await doc.getPage(n);
    const vp = page.getViewport({ scale: 1 });
    const items = (await page.getTextContent()).items.filter(it => it.str && it.str.trim());
    const rows: { y: number; parts: { x: number; end: number; str: string; h: number }[] }[] = [];
    for (const it of items) {
      const x = it.transform[4], y = it.transform[5], h = it.height || 10;
      let row = rows.find(r => Math.abs(r.y - y) < Math.max(2, h * 0.35));
      if (!row) rows.push(row = { y, parts: [] });
      row.parts.push({ x, end: x + it.width, str: it.str, h });
    }
    rows.sort((a, b) => b.y - a.y);
    for (const r of rows) {
      r.parts.sort((a, b) => a.x - b.x);
      const groups: typeof r.parts[] = [];
      for (const part of r.parts) {
        let group = groups[groups.length - 1];
        const last = group && group[group.length - 1];
        // Separate columns sharing a baseline, keeping their highlight boxes apart.
        if (!last || part.x - last.end > Math.max(30, Math.max(part.h, last.h) * 3)) {
          group = [];
          groups.push(group);
        }
        group.push(part);
      }
      for (const parts of groups) {
        let line = "";
        let last: { end: number } | null = null;
        for (const p of parts) {
          if (last && p.x - last.end > p.h * 0.18 && !line.endsWith(" ") && !p.str.startsWith(" ")) line += " ";
          line += p.str;
          last = p;
        }
        line = line.replace(/\s+/g, " ").trim();
        out.push(line);
        const x0 = parts[0].x, x1 = Math.max(...parts.map(p => p.end)), h = Math.max(...parts.map(p => p.h));
        const a = vp.convertToViewportPoint(x0, r.y + h * 0.86), b = vp.convertToViewportPoint(x1, r.y - h * 0.26);
        where.push({ page: n, text: line, l: Math.min(a[0], b[0]) / vp.width, t: Math.min(a[1], b[1]) / vp.height,
                     w: Math.abs(b[0] - a[0]) / vp.width, h: Math.abs(b[1] - a[1]) / vp.height });
      }
    }
    out.push("");
  }
  if (info && where.length) info.pdf = { doc, rows: where, pages: {} };
  let text = out.join("\n").trim();
  if (!text) {                               // a scan: every page is a picture. Draw each page and read it.
    if (doc.numPages > 5) throw new Error("that PDF is a scan with " + doc.numPages + " pages, the limit for scans is 5");
    const pages: string[] = [];
    for (let n = 1; n <= doc.numPages; n++) {
      const page = await doc.getPage(n);
      const vp = page.getViewport({ scale: 2 });
      const canvas = document.createElement("canvas");
      canvas.width = vp.width; canvas.height = vp.height;
      await page.render({ canvasContext: ctx2d(canvas), viewport: vp }).promise;
      pages.push(await ocr(canvas));
    }
    text = pages.join("\n\n").trim();
  }
  return text;
}

// A .docx is a zip file. The text is in word/document.xml inside it.
async function docxText(buf: ArrayBuffer): Promise<string> {
  const v = new DataView(buf), bytes = new Uint8Array(buf);
  let eocd = -1;
  for (let i = bytes.length - 22; i >= Math.max(0, bytes.length - 66000); i--)
    if (v.getUint32(i, true) === 0x06054b50) { eocd = i; break; }
  if (eocd < 0) throw new Error("that does not look like a Word file");
  let p = v.getUint32(eocd + 16, true);
  const count = v.getUint16(eocd + 10, true);
  for (let k = 0; k < count && p + 46 <= bytes.length; k++) {
    if (v.getUint32(p, true) !== 0x02014b50) break;
    const method = v.getUint16(p + 10, true), csize = v.getUint32(p + 20, true);
    const nlen = v.getUint16(p + 28, true), xlen = v.getUint16(p + 30, true), clen = v.getUint16(p + 32, true);
    const local = v.getUint32(p + 42, true);
    const name = new TextDecoder().decode(bytes.subarray(p + 46, p + 46 + nlen));
    p += 46 + nlen + xlen + clen;
    if (name !== "word/document.xml") continue;
    const start = local + 30 + v.getUint16(local + 26, true) + v.getUint16(local + 28, true);
    const raw = bytes.subarray(start, start + csize);
    let xml: string;
    if (method === 0) xml = new TextDecoder().decode(raw);
    else if (method === 8 && window.DecompressionStream) {
      const stream = new Blob([raw]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
      xml = await new Response(stream).text();
    } else throw new Error("this browser cannot open Word files, save it as PDF instead");
    const dom = new DOMParser().parseFromString(xml, "application/xml");
    const lines: string[] = [];
    for (const para of dom.getElementsByTagName("w:p")) {
      let line = "";
      const walk = (node: Node) => {
        for (const c of node.childNodes) {
          if (c.nodeName === "w:t") line += c.textContent;
          else if (c.nodeName === "w:tab") line += " ";
          else if (c.nodeName === "w:br" || c.nodeName === "w:cr") line += "\n";
          else walk(c);
        }
      };
      walk(para);
      const numbered = para.getElementsByTagName("w:numPr").length > 0;
      if (line.trim()) lines.push((numbered ? "• " : "") + line.trim());
    }
    return lines.join("\n");
  }
  throw new Error("that Word file has no document text");
}

async function fileText(file: File, info?: FileInfo): Promise<string> {
  if (file.size > 10 * 1024 * 1024) throw new Error("that file is over 10 MB");
  const name = file.name.toLowerCase();
  const buf = await file.arrayBuffer();
  const head = new Uint8Array(buf.slice(0, 4));
  if (name.endsWith(".pdf") || (head[0] === 0x25 && head[1] === 0x50 && head[2] === 0x44 && head[3] === 0x46)) {
    const t = await pdfText(buf, info);
    if (!t) throw new Error("could not find any text in that PDF");
    return t;
  }
  const png = head[0] === 0x89 && head[1] === 0x50, jpg = head[0] === 0xff && head[1] === 0xd8;
  if (png || jpg || file.type.startsWith("image/") || /\.(png|jpe?g|webp|gif|bmp)$/.test(name)) {
    if (/\.(heic|heif)$/.test(name) || /hei[cf]/.test(file.type)) throw new Error("HEIC photos are not supported, export it as JPG or PNG");
    let t: string;
    try { t = await ocr(file); } catch (e) { const why = messageOf(e, ""); throw new Error(/image reader/.test(why) ? why : "could not read that image"); }
    if (!t) throw new Error("could not find any text in that image");
    return t;
  }
  if (name.endsWith(".docx")) return docxText(buf);
  if (name.endsWith(".doc")) throw new Error("old .doc files are not supported, save it as .docx or PDF");
  if (head[0] === 0x50 && head[1] === 0x4b) return docxText(buf);
  return new TextDecoder().decode(buf);
}

// Can this kind of file be read? While dragging, the browser only tells us the type.
function kindOf(type: string): string | null {
  if (type === "application/pdf") return "PDF";
  if (type.startsWith("image/")) return /hei[cf]/.test(type) ? null : "image";
  if (type.includes("wordprocessingml")) return "Word file";
  if (type.startsWith("text/") || type === "") return "file";
  return null;
}
function hasFiles(e: DragEvent): e is DragEvent & { dataTransfer: DataTransfer } { return !!e.dataTransfer && [...e.dataTransfer.types].includes("Files"); }

// one "add a file" button per panel, and the whole panel takes a dropped file
type FilePanel = "rpanel" | "jpanel";
type FileBox = "resume" | "jobtext";
type FileButton = "rfile" | "jfile";
type FilePicker = "rpick" | "jpick";
type TakesFile = (file: File, text: string, info: FileInfo) => void | Promise<void>;
function attachFile(panel: FilePanel, box: FileBox, button: FileButton, picker: FilePicker, errId: "merr" | "jerr", limit: number,
                    after: ((file: File, info: FileInfo, text: string) => void) | null, direct?: TakesFile) {
  const label = need($(button).querySelector("span"), "label on #" + button), p = $(panel);
  const take = async (file: File | undefined) => {
    if (!file) return;
    $(errId).textContent = "";
    const old = label.textContent;
    label.textContent = "reading " + (file.name.length > 24 ? file.name.slice(0, 22) + "…" : file.name);
    $(button).classList.add("busy");
    $(button).disabled = true;
    try {
      const info: FileInfo = {};
      let t = (await fileText(file, info)).replace(/\r\n?/g, "\n");
      if (t.length > limit) { t = t.slice(0, limit); $(errId).textContent = "that file was long, kept the first " + limit + " characters"; }
      if (direct) await direct(file, t, info);             // the panel keeps the file itself (see "documents" below)
      else {
        $(box).value = t;
        $(box).dispatchEvent(new Event("input"));
        if (after) after(file, info, t);
      }
      label.textContent = "added " + (file.name.length > 24 ? file.name.slice(0, 22) + "…" : file.name);
      setTimeout(() => { label.textContent = old; }, 2500);
    } catch (e) { $(errId).textContent = messageOf(e, "could not read that file"); label.textContent = old; }
    $(button).classList.remove("busy");
    $(button).disabled = false;
    $(picker).value = "";
  };
  $(button).addEventListener("click", () => $(picker).click());
  const takeAll = async (files: File[]) => { for (const f of files) await take(f); };     // one after the other, in the order picked
  $(picker).addEventListener("change", () => takeAll([...($(picker).files || [])]));

  let depth = 0;                             // dragenter/leave fire for every child, so count them
  const over = need(p.querySelector(".dropover b"), ".dropover b"), sub = need(p.querySelector(".dropover span"), ".dropover span");
  p.addEventListener("dragenter", e => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    depth++;
    const item = e.dataTransfer.items && e.dataTransfer.items[0];
    const kind = item ? kindOf(item.type) : "file";
    p.classList.add("over");
    p.classList.toggle("bad", !kind);
    over.textContent = kind ? "Drop the " + kind + " here" : "Can't read that kind of file";
    sub.textContent = kind ? "it gets added to this box" : "use a PDF, Word file, image or text file";
  });
  p.addEventListener("dragover", e => { if (hasFiles(e)) { e.preventDefault(); e.dataTransfer.dropEffect = p.classList.contains("bad") ? "none" : "copy"; } });
  p.addEventListener("dragleave", () => { if (--depth <= 0) { depth = 0; p.classList.remove("over", "bad"); } });
  p.addEventListener("drop", e => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    depth = 0;
    const bad = p.classList.contains("bad");
    p.classList.remove("over", "bad");
    if (!bad) takeAll([...e.dataTransfer.files]);
  });
}
// While a file is being dragged anywhere over the page, both panels show they take files.
// A file dropped outside them is ignored (the browser would otherwise open it and leave the page).
(function () {
  let depth = 0;
  const mark = (on: boolean) => { for (const id of ["rpanel", "jpanel"] as const) $(id).classList.toggle("cando", on); };
  window.addEventListener("dragenter", e => { if (hasFiles(e)) { depth++; mark(true); } });
  window.addEventListener("dragleave", () => { if (--depth <= 0) { depth = 0; mark(false); } });
  window.addEventListener("dragover", e => { if (hasFiles(e)) e.preventDefault(); });
  window.addEventListener("drop", e => { if (hasFiles(e)) e.preventDefault(); depth = 0; mark(false); });
})();
