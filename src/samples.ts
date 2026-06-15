/**
 * Synthetic calibration samples — PURE, deterministic, clearly illustrative.
 *
 * Three fixed datasets generated with a SEEDED mulberry32 PRNG so the arrays are
 * byte-identical every run (the unit tests pin this). The PRNG is INLINED here
 * so this module carries no dependency on anything else.
 *
 * The three samples illustrate the three calibration regimes:
 *  - overconfident:  reported probabilities are SHARPENED (pushed toward 0/1),
 *                    so the model claims more certainty than its hit-rate earns.
 *  - wellcalibrated: reported probability ~ true probability (identity).
 *  - underconfident: reported probabilities are BLUNTED (pulled toward 0.5),
 *                    so the model hedges more than the outcomes warrant.
 *
 * None of this is real model output. Every label and description says so: these
 * are synthetic, illustrative datasets for demonstrating recalibration only.
 */

import type { LabeledPrediction } from "./metrics";

/** One generated demonstration dataset. */
export interface SyntheticSample {
  id: "overconfident" | "wellcalibrated" | "underconfident";
  label: string;
  description: string;
  /** Discriminant flag making the synthetic nature explicit in the type. */
  synthetic: true;
  data: LabeledPrediction[];
}

/**
 * Mulberry32 — tiny seedable 32-bit PRNG. Same seed yields the same stream.
 * Inlined (no external dependency) so the calibration library stays
 * self-contained. Returns a function producing floats in [0, 1).
 */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return function next(): number {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Number of points per synthetic dataset. */
const SAMPLE_SIZE = 300;

/** Fixed seed so the generated arrays are reproducible across runs. */
const SEED = 0x5ca1ab1e;

/**
 * Generate one synthetic dataset.
 *
 * For each point: draw a "true" probability `t` uniformly in [0, 1], draw the
 * outcome `y ~ Bernoulli(t)` from the SAME stream, then distort the REPORTED
 * probability with `distort(t)`:
 *  - identity  -> well-calibrated
 *  - sharpen   -> overconfident (push away from 0.5 toward the nearer extreme)
 *  - blunt     -> underconfident (pull toward 0.5)
 *
 * Because the outcome is drawn from the true `t` while the reported `p` is the
 * distorted value, overconfident/underconfident sets are genuinely mis-calibrated.
 */
function generate(distort: (t: number) => number): LabeledPrediction[] {
  const rng = mulberry32(SEED);
  const out: LabeledPrediction[] = [];
  for (let i = 0; i < SAMPLE_SIZE; i++) {
    const t = rng(); // true probability
    const u = rng(); // outcome draw
    const y: 0 | 1 = u < t ? 1 : 0;
    let p = distort(t);
    // Numerical hygiene: keep reported probability inside [0, 1].
    if (p < 0) p = 0;
    if (p > 1) p = 1;
    out.push({ p, y });
  }
  return out;
}

/** Identity: reported probability equals true probability. */
function identity(t: number): number {
  return t;
}

/**
 * Sharpen toward the nearer extreme (overconfidence): map the distance from 0.5
 * through a concave power (exponent < 1) so probabilities are pushed toward 0
 * and 1, making the model sound more certain than its hit rate justifies. The
 * 0.3 exponent gives an ECE materially above the well-calibrated baseline.
 */
function sharpen(t: number): number {
  const half = (t - 0.5) / 0.5; // signed distance in [-1, 1]
  return 0.5 + Math.sign(half) * 0.5 * Math.pow(Math.abs(half), 0.3);
}

/** Blunt toward 0.5 (underconfidence): linear shrink of the distance to 0.5. */
function blunt(t: number): number {
  return 0.5 + (t - 0.5) * 0.5;
}

/**
 * The three deterministic synthetic samples. Regenerating with the same fixed
 * seed reproduces identical arrays (asserted in the unit tests).
 */
export const SYNTHETIC_SAMPLES: readonly SyntheticSample[] = [
  {
    id: "overconfident",
    label: "Overconfident (synthetic)",
    description:
      "Illustrative synthetic data: reported probabilities are sharpened toward 0 and 1, so the model sounds more certain than its hit rate justifies. Not real model output.",
    synthetic: true,
    data: generate(sharpen),
  },
  {
    id: "wellcalibrated",
    label: "Well calibrated (synthetic)",
    description:
      "Illustrative synthetic data: reported probability tracks the true probability, so stated confidence matches observed frequency. Not real model output.",
    synthetic: true,
    data: generate(identity),
  },
  {
    id: "underconfident",
    label: "Underconfident (synthetic)",
    description:
      "Illustrative synthetic data: reported probabilities are blunted toward 0.5, so the model hedges more than the outcomes warrant. Not real model output.",
    synthetic: true,
    data: generate(blunt),
  },
] as const;
