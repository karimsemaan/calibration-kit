/**
 * Input parsing — PURE, deterministic text -> LabeledPrediction[].
 *
 * Takes a single string (never reads files or the network), so it stays
 * dependency-free. Tolerant by design: accepts comma- OR whitespace-separated
 * "p y" rows, skips blank lines, and tolerates a single header row (e.g. "p,y"
 * or "prob,label"). Anything malformed produces a line-numbered error rather
 * than throwing, so a UI can surface exactly which row a user mistyped while
 * still parsing the good rows.
 */

import type { LabeledPrediction } from "./metrics";

/** A single parse problem, tied to the 1-based source line it came from. */
export interface ParseError {
  line: number;
  message: string;
}

/** The outcome of parsing: the valid rows plus any line-numbered errors. */
export interface ParseResult {
  rows: LabeledPrediction[];
  errors: ParseError[];
}

/** Split a raw line into fields on commas, tabs, or runs of whitespace. */
function splitFields(line: string): string[] {
  return line
    .trim()
    .split(/[\s,]+/)
    .filter((f) => f.length > 0);
}

/** True when a token is a finite number (rejects "", "NaN", "abc"). */
function isNumeric(token: string): boolean {
  if (token.trim() === "") return false;
  const v = Number(token);
  return Number.isFinite(v);
}

/**
 * Parse a "p,y" (or "p y") block into labelled predictions.
 *
 * Rules:
 *  - Blank / whitespace-only lines are skipped (no error).
 *  - A first non-blank line whose fields are non-numeric is treated as a header
 *    and skipped (no error). A first line that IS numeric is parsed as data.
 *  - Each data line must yield exactly two numeric fields; `0 <= p <= 1` and
 *    `y` in {0, 1}. Violations become line-numbered errors and the row is
 *    dropped, but parsing continues for the remaining lines.
 *
 * Returns finite-only `rows` and a (possibly empty) `errors` list.
 */
export function parseCalibrationInput(text: string): ParseResult {
  const rows: LabeledPrediction[] = [];
  const errors: ParseError[] = [];

  if (typeof text !== "string" || text.length === 0) {
    return { rows, errors };
  }

  const lines = text.split(/\r\n|\r|\n/);
  let headerChecked = false;

  for (let i = 0; i < lines.length; i++) {
    const lineNo = i + 1;
    const raw = lines[i]!;
    if (raw.trim() === "") continue; // skip blanks silently

    const fields = splitFields(raw);

    // Header detection: only the FIRST non-blank line is eligible. If its
    // fields are not both numeric, treat the whole line as a header and skip.
    if (!headerChecked) {
      headerChecked = true;
      const looksNumeric =
        fields.length >= 2 && isNumeric(fields[0]!) && isNumeric(fields[1]!);
      if (!looksNumeric) {
        continue; // header row, no error
      }
      // else: fall through and parse this first line as data.
    }

    if (fields.length < 2) {
      errors.push({
        line: lineNo,
        message: `Expected two values "p,y" but found ${fields.length}.`,
      });
      continue;
    }

    const pTok = fields[0]!;
    const yTok = fields[1]!;

    if (!isNumeric(pTok) || !isNumeric(yTok)) {
      errors.push({
        line: lineNo,
        message: `Non-numeric value in "${raw.trim()}".`,
      });
      continue;
    }

    const p = Number(pTok);
    const yNum = Number(yTok);

    if (p < 0 || p > 1) {
      errors.push({
        line: lineNo,
        message: `Probability ${p} is out of range; expected 0 <= p <= 1.`,
      });
      continue;
    }
    if (yNum !== 0 && yNum !== 1) {
      errors.push({
        line: lineNo,
        message: `Outcome ${yNum} is invalid; expected 0 or 1.`,
      });
      continue;
    }

    rows.push({ p, y: yNum === 1 ? 1 : 0 });
  }

  return { rows, errors };
}
