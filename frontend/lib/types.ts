// Mirrors backend/app/state.py and the SSE event protocol in backend/app/server.py.
// Bounding boxes are NORMALIZED to the page: [x0, y0, x1, y1] in 0..1, origin top-left.

export type BBox = [number, number, number, number];

export type NodeName =
  | "ingest_and_ocr"
  | "split_and_identify"
  | "personal_ocr"
  | "verify_ocr"
  | "classify_assignment"
  | "grade_multiple_choice"
  | "spell_check_filter"
  | "rubric_or_rag_eval"
  | "generate_feedback"
  | "next_submission"
  | "export_csv";

export const PIPELINE: NodeName[] = [
  "ingest_and_ocr",
  "split_and_identify",
  "personal_ocr",
  "verify_ocr",
  "classify_assignment",
  "grade_multiple_choice",
  "spell_check_filter",
  "rubric_or_rag_eval",
  "generate_feedback",
  "export_csv",
];

export interface PageInfo {
  page_index: number;
  image_url: string;
  width_px: number;
  height_px: number;
}

export type AnnotationKind =
  | "misspelling"
  | "ocr_suspect"
  | "mcq_correct"
  | "mcq_incorrect"
  | "mcq_answer"
  | "thesis_weak"
  | "thesis_strong"
  | "highlight"
  | "margin_note"
  | "name_field";

export interface Annotation {
  id: string;
  submission_id: string;
  page: number;
  kind: AnnotationKind;
  boxes: BBox[];
  label: string;
  detail?: string;
}

export interface Submission {
  submission_id: string;
  pages?: number[];
  raw_name?: string;
  student_id?: string | null;
  student_name?: string | null;
  name_confidence?: number;
  name_source?: "fuzzy" | "teacher";
  ocr_source?: "local" | "claude";
  ocr_personal?: { version: string; lines: number; confidence_before: number; confidence_after: number; trained?: number };
  ocr_quality?: { words: number; mean_confidence: number; unknown_share: number; reasons: string[] };
  redacted_pdf_url?: string;
  assignment_id?: string | null;
  assignment_type?: "mcq" | "essay" | null;
  classify_confidence?: number;
  classify_source?: "title" | "model" | "teacher";
  score?: number;
  max_score?: number;
  feedback?: string;
  feedback_parts?: { understanding: string; extension: string; praise: string };
}

export interface GradeRow {
  student_id: string;
  student_name: string;
  assignment_id: string;
  score: number;
  max_score: number;
  percent: number;
  feedback: string;
}

export interface IdentifyStudentInterrupt {
  kind: "identify_student";
  submission_id: string;
  raw_name: string;
  confidence: number;
  page: number;
  bbox: BBox | null;
  candidates: { student_id: string; name: string; score: number }[];
  roster: { student_id: string; name: string; period?: string | null }[];
  periods?: string[];
}

export interface ClassifyAssignmentInterrupt {
  kind: "classify_assignment";
  submission_id: string;
  student_name: string | null;
  page: number;
  confidence: number;
  candidates: { assignment_id: string; title: string; probability: number }[];
  assignments: { assignment_id: string; title: string }[];
  rubric_files?: string[];
}

export type InterruptPayload = IdentifyStudentInterrupt | ClassifyAssignmentInterrupt;

export type GraderEvent =
  | { type: "job"; job_id: string; filename: string; step_mode?: boolean }
  | { type: "page"; page: PageInfo }
  | { type: "node"; node: NodeName; status: "start" | "end"; submission_id: string | null }
  | { type: "annotation"; annotation: Annotation }
  | { type: "submission"; submission: Partial<Submission> & { submission_id: string } }
  | { type: "current"; submission_id: string | null }
  | { type: "interrupt"; interrupt_id: string; payload: InterruptPayload }
  | { type: "paused"; next: NodeName[]; submission_id: string | null }
  | { type: "result"; row: GradeRow }
  | { type: "log"; message: string; level?: "info" | "warn" }
  | { type: "done"; csv_url: string; count: number }
  | { type: "error"; message: string };

/** Server-side job summary (GET /jobs). */
export interface JobSummary {
  job_id: string;
  filename: string;
  created: number;
  status: string;
  step_mode: boolean;
  pages: number;
}

/** One OCR word (GET /jobs/{id}/ocr). */
export interface OcrWord {
  index: number;
  page: number;
  text: string;
  bbox: BBox;
  confidence: number;
  line_id: string;
  reader?: "trocr" | "doctr" | "answer_list" | "personal" | "claude";
}

export interface OcrResponse {
  pages: (PageInfo & { image_path?: string })[];
  words: OcrWord[];
  submissions: {
    submission_id: string;
    pages: number[];
    student_name?: string | null;
    raw_name?: string;
    ocr_source?: "local" | "claude" | null;
    ocr_quality?: { words: number; mean_confidence: number; unknown_share: number; reasons: string[] } | null;
    redacted_pdf_url?: string | null;
    ocr_personal?: { version: string; lines: number; confidence_before: number; confidence_after: number; trained?: number } | null;
  }[];
}
