/**
 * Calibration metrics — PURE, deterministic scoring of probabilistic predictions.
 *
 * No React, no DOM, no Node I/O. Every function takes plain data and returns
 * plain numbers, so this module is dependency-free and tree-shakeable.
 *
 * A "calibrated" model is one whose stated probabilities match observed
 * frequencies: of all the events it called 70% likely, about 70% should occur.
 * These functions measure how far a set of (probability, outcome) pairs departs
 * from that ideal. Every path is hardened against NaN/Infinity (clamped logs,
 * guarded divisions) so degenerate inputs (all-positive, single-class, empty,
 * fewer rows than bins) return finite numbers rather than blowing up.
 */

/** One labelled prediction: a stated probability `p` and its binary outcome `y`. */
export interface LabeledPrediction {
  /** Predicted probability of the positive class, expected in [0, 1]. */
  p: number;
  /** Observed outcome: 1 = event happened, 0 = it did not. */
  y: 0 | 1;
}

/** One bucket of a reliability (calibration) diagram. */
export interface ReliabilityBin {
  /** Inclusive lower edge of the probability range this bin covers. */
  lo: number;
  /** Exclusive upper edge (the final bin treats 1.0 as included). */
  hi: number;
  /** How many predictions fell in this bin. */
  count: number;
  /** Mean predicted probability of the rows in this bin (0 when empty). */
  meanPredicted: number;
  /** Observed positive frequency of the rows in this bin (0 when empty). */
  observedFrequency: number;
}

/** A bundle of the headline calibration + accuracy scores for a dataset. */
export interface CalibrationMetrics {
  /** Mean negative log-likelihood (lower is better). */
  logLoss: number;
  /** Mean squared error of probability vs outcome (lower is better). */
  brier: number;
  /** Expected Calibration Error (lower is better). */
  ece: number;
  /** Fraction of correct hard classifications at the 0.5 threshold. */
  accuracy: number;
  /** Number of predictions scored. */
  n: number;
}

/** Clamp x into [lo, hi]. */
function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

/**
 * Mean negative log-likelihood (a.k.a. cross-entropy / log-loss).
 *
 * `p` is clamped to [eps, 1 - eps] before taking logs so a confident miss
 * (p = 1, y = 0 or p = 0, y = 1) yields a large-but-finite penalty instead of
 * Infinity. Returns 0 for empty input (nothing to score).
 */
export function logLoss(
  data: readonly LabeledPrediction[],
  eps = 1e-15,
): number {
  if (data.length === 0) return 0;
  let sum = 0;
  for (const { p, y } of data) {
    const cp = clamp(p, eps, 1 - eps);
    sum += y === 1 ? -Math.log(cp) : -Math.log(1 - cp);
  }
  return sum / data.length;
}

/**
 * Brier score: mean of (p - y)^2. A proper scoring rule in [0, 1] where 0 is a
 * perfect deterministic forecast. Returns 0 for empty input.
 */
export function brierScore(data: readonly LabeledPrediction[]): number {
  if (data.length === 0) return 0;
  let sum = 0;
  for (const { p, y } of data) {
    const d = p - y;
    sum += d * d;
  }
  return sum / data.length;
}

/**
 * Hard-classification accuracy at `threshold` (default 0.5): the fraction of
 * rows whose thresholded prediction equals the outcome. `p >= threshold`
 * predicts the positive class. Returns 0 for empty input.
 */
export function accuracy(
  data: readonly LabeledPrediction[],
  threshold = 0.5,
): number {
  if (data.length === 0) return 0;
  let correct = 0;
  for (const { p, y } of data) {
    const predicted = p >= threshold ? 1 : 0;
    if (predicted === y) correct++;
  }
  return correct / data.length;
}

/**
 * Partition [0, 1] into `nBins` equal-width buckets and summarise each.
 *
 * Edges are [lo, hi): a row lands in bin `i` when `lo_i <= p < hi_i`. The final
 * bin is closed on the right so p = 1.0 is included rather than dropped. Empty
 * bins are kept with count 0 and zeroed means (so a reliability diagram always
 * has a fixed x-axis). `nBins` is coerced to at least 1.
 */
export function reliabilityBins(
  data: readonly LabeledPrediction[],
  nBins = 10,
): ReliabilityBin[] {
  const k = Math.max(1, Math.floor(nBins));
  const width = 1 / k;

  const sumP = new Array<number>(k).fill(0);
  const sumY = new Array<number>(k).fill(0);
  const count = new Array<number>(k).fill(0);

  for (const { p, y } of data) {
    // Clamp index into [0, k-1]; p = 1.0 maps to the last bin (closed right).
    let idx = Math.floor(clamp(p, 0, 1) * k);
    if (idx >= k) idx = k - 1;
    if (idx < 0) idx = 0;
    sumP[idx]! += p;
    sumY[idx]! += y;
    count[idx]! += 1;
  }

  const bins: ReliabilityBin[] = [];
  for (let i = 0; i < k; i++) {
    const c = count[i]!;
    bins.push({
      lo: i * width,
      hi: i === k - 1 ? 1 : (i + 1) * width,
      count: c,
      meanPredicted: c === 0 ? 0 : sumP[i]! / c,
      observedFrequency: c === 0 ? 0 : sumY[i]! / c,
    });
  }
  return bins;
}

/**
 * Expected Calibration Error: the count-weighted mean gap between observed
 * frequency and mean predicted probability across the reliability bins,
 *
 *   ECE = sum_b (count_b / n) * |observedFrequency_b - meanPredicted_b|.
 *
 * Empty bins contribute 0. Returns 0 for empty input.
 */
export function expectedCalibrationError(
  data: readonly LabeledPrediction[],
  nBins = 10,
): number {
  const n = data.length;
  if (n === 0) return 0;
  const bins = reliabilityBins(data, nBins);
  let ece = 0;
  for (const b of bins) {
    if (b.count === 0) continue;
    ece += (b.count / n) * Math.abs(b.observedFrequency - b.meanPredicted);
  }
  return ece;
}

/**
 * Compute the full {logLoss, brier, ece, accuracy, n} bundle in one pass over
 * the same data. Convenience wrapper; each underlying metric is also exported.
 */
export function computeMetrics(
  data: readonly LabeledPrediction[],
  nBins = 10,
): CalibrationMetrics {
  return {
    logLoss: logLoss(data),
    brier: brierScore(data),
    ece: expectedCalibrationError(data, nBins),
    accuracy: accuracy(data),
    n: data.length,
  };
}
