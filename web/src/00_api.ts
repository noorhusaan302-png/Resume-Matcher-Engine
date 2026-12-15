// What the server sends and takes, as types. The routes are listed at the top of src/server/server.cpp.
// A field marked ? is only there in some answers (a job from a list has more fields than one typed in).

// ---- GET /stats
interface JobList {
  jobs: number;                 // how many jobs came from a job list
  updated?: number;             // when the list was last read, seconds since 1970
  facts?: number;
}
interface Stats {
  backend: string;              // where GPT-2 runs: "cpu" or "cuda"
  gpt2: boolean;
  matcher: boolean;
  public?: boolean;             // --public: matching only, no adding jobs, no bulk uploads
  embed_backend?: string;       // where MiniLM runs
  vector_store?: string;        // "built-in" or "qdrant"
  job_list?: JobList;
}

// ---- GET /v1/jobs
interface SavedJob {
  id: string;
  title: string;
  company: string;
  url: string;
  requirements: number;         // how many lines the post was split into
  source?: string;              // the list it came from; empty for a job added by hand
}

// ---- POST /v1/match
interface Requirement {
  text: string;
  kind: string;                 // "required", "preferred", ...
  score: number;                // 0..1
  matched: boolean;
  resume_line: string;          // the resume line that answered it
  resume_line_index: number;    // its place in resume_text_lines, or -1
}
interface LlmOpinion {
  score: number;
  reason: string;
  cites?: { line: number; text: string }[];
  gaps?: string[];
}
interface MatchedJob {
  id: string;
  title: string;
  company: string;
  url: string;
  fit: number;                  // 0..1
  matched: number;
  total: number;
  requirements: Requirement[];
  skills_have: string[];
  skills_missing?: string[];
  keywords_missing?: string[];
  keywords_weak?: string[];
  must_have_missing?: string[];
  years_asked: number;
  years_shown: number;
  llm?: LlmOpinion;
  // only on a job from a job list
  source?: string;
  location?: string;
  posted?: number;
  citizen_only?: boolean;
  no_sponsorship?: boolean;
  title_only?: boolean;
  incomplete?: boolean;
  levels?: string;              // "sophomore,junior"
  grad_from?: number;           // 202705 = May 2027
  grad_to?: number;
  size?: "startup" | "mid" | "big";
}
interface MatchResult {
  jobs: MatchedJob[];
  jobs_total: number;
  jobs_hidden: number;
  below_min_fit: number;
  listed_total?: number;        // filled in by the page, not the server
  resume_lines: number;
  resume_text_lines: string[];
  seconds: number;
  scoring: string;
  cache: { hits: number; misses: number };
  llm_jobs?: number;
  llm_model?: string;
  warning?: string;
}
// The filters the page adds to a match request.
interface MatchFilters {
  posted_within_hours?: number;
  category?: string;
  min_fit?: number;
  hide_no_sponsorship?: boolean;
  hide_citizen_only?: boolean;
  hide_title_only?: boolean;
  location?: string;
  company_size?: string;
  level?: string;
  graduating?: number;
  exclude?: string[];
}

// ---- POST /v1/parse
interface ParsedResume {
  name: string;
  email: string;
  phone: string;
  education: { school: string; location: string; degree: string; graduation: string };
  projects: { title: string; tech: string; dates: string; bullets: string[] }[];
  experience: { title: string; org: string; dates: string; bullets: string[] }[];
  recognised_skills: string[];
}

// ---- /v1/bulk
type BulkKind = "jobs" | "match";
interface BulkSummary { id: string; kind: BulkKind; total: number; state: "running" | "finished" }
interface BulkMade { id: string; kind: BulkKind; total: number; existing?: boolean }
interface BulkProblem { label: string; error: string }
interface BulkStatus {
  state: "running" | "finished";
  total: number;
  done: number;
  failed: number;
  duplicates: number;
  retrying: number;
  failed_items: BulkProblem[];
  waiting_to_retry: BulkProblem[];
}
interface BulkItem {
  index: number;
  label: string;
  status: string;               // "done", "duplicate", "failed", ...
  result?: { jobs?: MatchedJob[] };
}

// ---- kept in this browser
// A PDF read into what the page needs: where every text line sits on its page.
interface PdfRow { page: number; text: string; l: number; t: number; w: number; h: number }   // the box, as fractions of the page
interface ParsedPdf {
  doc: PdfDocument;
  rows: PdfRow[];
  pages: Record<number, Promise<string>>;     // page number -> its picture, drawn once
  text?: string;
  name?: string;
  lineRows?: number[][] | null;               // resume line -> the rows it covers (see rowsOfLines)
}
interface FileInfo { bytes?: ArrayBuffer; pdf?: ParsedPdf }
interface StoredDoc { name: string; text: string; bytes: ArrayBuffer | null; thumb: string }
interface StoredResume extends StoredDoc { id: string }

// ---- the two libraries the page fetches when a PDF or an image is opened. Only the parts it uses.
interface PdfViewport { width: number; height: number; convertToViewportPoint(x: number, y: number): [number, number] }
interface PdfTextItem { str: string; transform: number[]; width: number; height: number }
interface PdfPage {
  getViewport(o: { scale: number }): PdfViewport;
  getTextContent(): Promise<{ items: PdfTextItem[] }>;
  render(o: { canvasContext: CanvasRenderingContext2D; viewport: PdfViewport }): { promise: Promise<void> };
}
interface PdfDocument { numPages: number; getPage(n: number): Promise<PdfPage> }
interface PdfLib {
  GlobalWorkerOptions: { workerSrc: string };
  getDocument(o: { data: ArrayBuffer }): { promise: Promise<PdfDocument> };
}
interface OcrWorker { recognize(image: File | Blob | HTMLCanvasElement): Promise<{ data: { text?: string } }> }
interface Window {
  pdfjsLib: PdfLib;
  Tesseract: { createWorker(lang: string): Promise<OcrWorker> };
}
// An Error the page throws with a little more on it.
interface PageError extends Error { status?: number; offline?: boolean }
// What a caught value says. Anything can be thrown, so it is not always an Error.
function messageOf(e: unknown, otherwise: string): string {
  return e instanceof Error && e.message ? e.message : otherwise;
}
