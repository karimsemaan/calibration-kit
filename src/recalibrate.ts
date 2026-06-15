/**
 * Recalibration — PURE, deterministic post-hoc probability correction.
 *
 * Two classic methods, both framework-free and RNG-free so the package stays
 * dependency-free and tree-shakeable:
 *
 *  - Platt scaling: fit sigmoid(a * logit(p) + b) by minimising log-loss with a
 *    fixed-iteration batch gradient descent. Deterministic — identical input
 *    yields byte-identical (a, b) every run (no random init, no shuffling).
 *  - Isotonic regression (Pool Adjacent Violators): fit a monotone
 *    non-decreasing step map from p to a calibrated probability. Exact,
 *    parameter-free, deterministic.
 *
 * Every path is guarded against NaN/Infinity (logit input clamped away from 0
 * and 1, divisions guarded) so single-class, all-positive, all-negative,
 * duplicate-p, and empty inputs stay finite.
 */

import {
  computeMetrics,
  type CalibrationMetrics,
  type LabeledPrediction,
} from "./metrics";

/** Fitted Platt parameters for sigmoid(a * logit(p) + b). */
export interface PlattParams {
  a: number;
  b: number;
}

/** A fitted isotonic step map: x[] are sorted thresholds, y[] the calibrated
 *  outputs (non-decreasing). applyCalibration interpolates/steps over these. */
export interface IsotonicModel {
  x: number[];
  y: number[];
}

/** Options for the deterministic Platt fit. */
export interface PlattOptions {
  /** Number of full-batch gradient steps (fixed for determinism). */
  iterations?: number;
  /** Learning rate. */
  learningRate?: number;
  /** Clamp for the logit input, keeping logit(p) finite. */
  eps?: number;
}

const DEFAULT_PLATT: Required<PlattOptions> = {
  iterations: 2000,
  learningRate: 0.1,
  eps: 1e-6,
};

function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

/** logit(p) with p clamped to (eps, 1 - eps) so the result is always finite. */
function logit(p: number, eps: number): number {
  const cp = clamp(p, eps, 1 - eps);
  return Math.log(cp / (1 - cp));
}

/** Numerically stable logistic sigmoid. */
function sigmoid(z: number): number {
  if (z >= 0) {
    const e = Math.exp(-z);
    return 1 / (1 + e);
  }
  const e = Math.exp(z);
  return e / (1 + e);
}

/**
 * Deterministically fit Platt parameters minimising log-loss of
 * sigmoid(a * logit(p) + b) against the labels via fixed-iteration full-batch
 * gradient descent. No RNG, no early stopping → identical (a, b) every run.
 *
 * Starts from the identity-ish (a = 1, b = 0). Empty input returns {a:1, b:0}.
 * The logit input is clamped so confident probabilities never produce
 * non-finite gradients; the resulting (a, b) are always finite.
 */
export function plattScale(
  data: readonly LabeledPrediction[],
  opts: PlattOptions = {},
): PlattParams {
  const { iterations, learningRate, eps } = { ...DEFAULT_PLATT, ...opts };
  const n = data.length;
  if (n === 0) return { a: 1, b: 0 };

  // Precompute the (logit) features once.
  const z = new Array<number>(n);
  const labels = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    z[i] = logit(data[i]!.p, eps);
    labels[i] = data[i]!.y;
  }

  let a = 1;
  let b = 0;
  for (let it = 0; it < iterations; it++) {
    let ga = 0;
    let gb = 0;
    for (let i = 0; i < n; i++) {
      const pred = sigmoid(a * z[i]! + b);
      const err = pred - labels[i]!; // dLoss/d(linear) for log-loss
      ga += err * z[i]!;
      gb += err;
    }
    ga /= n;
    gb /= n;
    a -= learningRate * ga;
    b -= learningRate * gb;
  }

  // Final finiteness guard (defensive — clamping above should prevent this).
  if (!Number.isFinite(a)) a = 1;
  if (!Number.isFinite(b)) b = 0;
  return { a, b };
}

/**
 * Isotonic regression via the Pool Adjacent Violators (PAV) algorithm.
 *
 * Sorts the data by predicted probability ascending, then pools adjacent
 * blocks that violate monotonicity (a later block with a smaller mean) into a
 * single block carrying the weighted mean of its members. The result is a
 * monotone non-decreasing step map from p to calibrated probability.
 *
 * Ties in p are pooled FIRST (all rows at the same p share one block) so the
 * returned x[] is strictly increasing. Each block is keyed by its LEFT edge
 * (smallest member p), so applyCalibration's "largest threshold <= p" lookup
 * assigns every in-sample p back to its own block — the property that makes an
 * in-sample isotonic fit-then-apply never increase log-loss. Empty input yields
 * empty arrays. All outputs are finite and within [0, 1] (weighted means of
 * 0/1 labels).
 */
export function isotonicRegressionPAV(
  data: readonly LabeledPrediction[],
): IsotonicModel {
  const n = data.length;
  if (n === 0) return { x: [], y: [] };

  // Stable sort by p ascending (preserve input order within equal p).
  const sorted = data
    .map((d, i) => ({ p: d.p, y: d.y, i }))
    .sort((u, v) => u.p - v.p || u.i - v.i);

  // Step 1: collapse ties. All rows with identical p MUST share a block (a step
  // map cannot give two outputs for one input), so pre-pool them into unique
  // (p, sumY, weight) points before running PAV.
  interface Point {
    p: number;
    sumY: number;
    weight: number;
  }
  const points: Point[] = [];
  for (const { p, y } of sorted) {
    const last = points[points.length - 1];
    if (last && last.p === p) {
      last.sumY += y;
      last.weight += 1;
    } else {
      points.push({ p, sumY: y, weight: 1 });
    }
  }

  // Step 2: PAV over the unique points. Each block carries its pooled sum,
  // weight, and the LEFT edge (smallest p of its members) as its threshold.
  interface Block {
    sumY: number;
    weight: number;
    leftEdge: number;
  }
  const stack: Block[] = [];
  for (const pt of points) {
    let block: Block = { sumY: pt.sumY, weight: pt.weight, leftEdge: pt.p };
    // Merge with the previous block while the previous block's mean exceeds
    // this block's mean (a monotonicity violation).
    while (
      stack.length > 0 &&
      stack[stack.length - 1]!.sumY / stack[stack.length - 1]!.weight >
        block.sumY / block.weight
    ) {
      const prev = stack.pop()!;
      block = {
        sumY: prev.sumY + block.sumY,
        weight: prev.weight + block.weight,
        // The merged block's threshold is the smaller (left) edge.
        leftEdge: Math.min(prev.leftEdge, block.leftEdge),
      };
    }
    stack.push(block);
  }

  // Materialise the step map keyed by each block's left edge (strictly
  // increasing because points were de-duplicated and blocks are contiguous).
  const x: number[] = [];
  const yv: number[] = [];
  for (const block of stack) {
    x.push(block.leftEdge);
    yv.push(block.sumY / block.weight);
  }
  return { x, y: yv };
}

/** Type guard distinguishing the two model shapes. */
function isPlatt(model: PlattParams | IsotonicModel): model is PlattParams {
  return (
    typeof (model as PlattParams).a === "number" &&
    typeof (model as PlattParams).b === "number"
  );
}

/**
 * Apply a fitted calibration model to a list of probabilities, returning the
 * calibrated probabilities (same length, same order).
 *
 * Overloaded by model shape: a {a, b} Platt model maps p to
 * sigmoid(a*logit(p)+b); an {x, y} isotonic model performs a piecewise-constant
 * lookup over the left-edge thresholds. For a query at or below the smallest
 * threshold it returns the first y, above the largest threshold the last y, and
 * otherwise the y of the largest threshold <= the query. An empty isotonic
 * model passes probabilities through unchanged. All outputs are finite.
 */
export function applyCalibration(
  model: PlattParams,
  ps: readonly number[],
): number[];
export function applyCalibration(
  model: IsotonicModel,
  ps: readonly number[],
): number[];
export function applyCalibration(
  model: PlattParams | IsotonicModel,
  ps: readonly number[],
): number[] {
  if (isPlatt(model)) {
    const { a, b } = model;
    return ps.map((p) => sigmoid(a * logit(p, DEFAULT_PLATT.eps) + b));
  }

  const { x, y } = model;
  if (x.length === 0) return ps.slice();
  return ps.map((p) => {
    // Find the largest threshold x[j] <= p (binary search; x is increasing).
    if (p <= x[0]!) return y[0]!;
    if (p >= x[x.length - 1]!) return y[y.length - 1]!;
    let lo = 0;
    let hi = x.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (x[mid]! <= p) lo = mid;
      else hi = mid - 1;
    }
    return y[lo]!;
  });
}

/** Result of a recalibration pass: the calibrated probabilities plus the
 *  before/after metric bundles (same labels, n preserved). */
export interface RecalibrationResult {
  calibrated: LabeledPrediction[];
  before: CalibrationMetrics;
  after: CalibrationMetrics;
}

/**
 * Fit the chosen recalibration method on `data`, apply it back to the same
 * predictions, and report metrics before and after. The outcome labels are
 * preserved one-to-one, so `n` is unchanged and `before`/`after` are directly
 * comparable. Empty input returns empty calibrated data with zeroed metrics.
 */
export function recalibrate(
  data: readonly LabeledPrediction[],
  method: "platt" | "isotonic",
): RecalibrationResult {
  const before = computeMetrics(data);
  const ps = data.map((d) => d.p);

  let calibratedPs: number[];
  if (method === "platt") {
    calibratedPs = applyCalibration(plattScale(data), ps);
  } else {
    calibratedPs = applyCalibration(isotonicRegressionPAV(data), ps);
  }

  const calibrated: LabeledPrediction[] = data.map((d, i) => ({
    p: calibratedPs[i]!,
    y: d.y,
  }));
  const after = computeMetrics(calibrated);
  return { calibrated, before, after };
}
