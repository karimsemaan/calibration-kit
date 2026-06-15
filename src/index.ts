/**
 * calibration-kit — public surface.
 *
 * PURE TypeScript: no React, no DOM, no Node I/O, zero runtime dependencies.
 * This barrel is the single entrypoint; import everything from the package root.
 */

export type {
  LabeledPrediction,
  ReliabilityBin,
  CalibrationMetrics,
} from "./metrics";
export {
  logLoss,
  brierScore,
  accuracy,
  reliabilityBins,
  expectedCalibrationError,
  computeMetrics,
} from "./metrics";

export type {
  PlattParams,
  PlattOptions,
  IsotonicModel,
  RecalibrationResult,
} from "./recalibrate";
export {
  plattScale,
  isotonicRegressionPAV,
  applyCalibration,
  recalibrate,
} from "./recalibrate";

export type { ParseError, ParseResult } from "./parse";
export { parseCalibrationInput } from "./parse";

export type { SyntheticSample } from "./samples";
export { SYNTHETIC_SAMPLES } from "./samples";
