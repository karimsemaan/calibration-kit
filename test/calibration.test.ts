import { describe, expect, it } from "vitest";

import {
  accuracy,
  applyCalibration,
  brierScore,
  computeMetrics,
  expectedCalibrationError,
  isotonicRegressionPAV,
  logLoss,
  parseCalibrationInput,
  plattScale,
  recalibrate,
  reliabilityBins,
  SYNTHETIC_SAMPLES,
  type LabeledPrediction,
} from "../src";

/**
 * Reference-value tests for the PURE calibration math library. These pin the
 * numeric contract (hand-computed expectations, classic algorithm outputs) and
 * the degenerate-input guarantees (no NaN/Infinity for all-positive,
 * single-class, n<bins, empty). Correctness-critical: keep these green.
 */

const LN2 = Math.log(2); // 0.6931471805599453

describe("logLoss", () => {
  it("is ~0 for perfect confident predictions", () => {
    expect(
      logLoss([
        { p: 1, y: 1 },
        { p: 0, y: 0 },
      ]),
    ).toBeCloseTo(0, 12);
  });

  it("returns ln(2) when every prediction is 0.5", () => {
    const data: LabeledPrediction[] = [
      { p: 0.5, y: 1 },
      { p: 0.5, y: 0 },
      { p: 0.5, y: 1 },
    ];
    expect(logLoss(data)).toBeCloseTo(LN2, 15);
  });

  it("clamps confident misses to a finite penalty (p=1,y=0)", () => {
    const v = logLoss([{ p: 1, y: 0 }]);
    expect(Number.isFinite(v)).toBe(true);
    expect(v).toBeGreaterThan(0);
  });

  it("clamps confident misses to a finite penalty (p=0,y=1)", () => {
    const v = logLoss([{ p: 0, y: 1 }]);
    expect(Number.isFinite(v)).toBe(true);
    expect(v).toBeGreaterThan(0);
  });

  it("returns 0 for empty input (no NaN)", () => {
    expect(logLoss([])).toBe(0);
  });
});

describe("brierScore", () => {
  it("is 0 for perfect confident predictions", () => {
    expect(
      brierScore([
        { p: 1, y: 1 },
        { p: 0, y: 0 },
      ]),
    ).toBe(0);
  });

  it("is 0.25 for 0.5 predictions split across both outcomes", () => {
    expect(
      brierScore([
        { p: 0.5, y: 1 },
        { p: 0.5, y: 0 },
      ]),
    ).toBe(0.25);
  });

  it("returns 0 for empty input", () => {
    expect(brierScore([])).toBe(0);
  });
});

describe("accuracy", () => {
  it("computes the exact correct fraction at threshold 0.5", () => {
    // 3 of 4 correctly classified at 0.5.
    const data: LabeledPrediction[] = [
      { p: 0.9, y: 1 }, // correct
      { p: 0.6, y: 1 }, // correct
      { p: 0.4, y: 0 }, // correct
      { p: 0.8, y: 0 }, // wrong
    ];
    expect(accuracy(data)).toBe(0.75);
  });

  it("treats p exactly at the threshold as the positive class", () => {
    expect(accuracy([{ p: 0.5, y: 1 }])).toBe(1);
    expect(accuracy([{ p: 0.5, y: 0 }])).toBe(0);
  });

  it("returns 0 for empty input", () => {
    expect(accuracy([])).toBe(0);
  });
});

describe("reliabilityBins", () => {
  it("places rows in the expected bins with correct stats and keeps empty bins", () => {
    // nBins=4 -> edges [0,0.25),[0.25,0.5),[0.5,0.75),[0.75,1.0]
    const data: LabeledPrediction[] = [
      { p: 0.1, y: 0 }, // bin0
      { p: 0.2, y: 1 }, // bin0
      // bin1 intentionally empty
      { p: 0.6, y: 1 }, // bin2
      { p: 0.95, y: 1 }, // bin3
      { p: 1.0, y: 0 }, // bin3 (1.0 included in last bin)
    ];
    const bins = reliabilityBins(data, 4);
    expect(bins).toHaveLength(4);

    // bin0
    expect(bins[0]!.count).toBe(2);
    expect(bins[0]!.lo).toBeCloseTo(0, 12);
    expect(bins[0]!.hi).toBeCloseTo(0.25, 12);
    expect(bins[0]!.meanPredicted).toBeCloseTo(0.15, 12);
    expect(bins[0]!.observedFrequency).toBeCloseTo(0.5, 12);

    // bin1 empty
    expect(bins[1]!.count).toBe(0);
    expect(bins[1]!.meanPredicted).toBe(0);
    expect(bins[1]!.observedFrequency).toBe(0);

    // bin2
    expect(bins[2]!.count).toBe(1);
    expect(bins[2]!.meanPredicted).toBeCloseTo(0.6, 12);
    expect(bins[2]!.observedFrequency).toBe(1);

    // bin3 includes p=1.0
    expect(bins[3]!.count).toBe(2);
    expect(bins[3]!.hi).toBe(1);
    expect(bins[3]!.meanPredicted).toBeCloseTo((0.95 + 1.0) / 2, 12);
    expect(bins[3]!.observedFrequency).toBe(0.5);
  });

  it("never produces more bins than requested and handles n<bins", () => {
    const bins = reliabilityBins([{ p: 0.42, y: 1 }], 10);
    expect(bins).toHaveLength(10);
    const totalCount = bins.reduce((s, b) => s + b.count, 0);
    expect(totalCount).toBe(1);
    for (const b of bins) {
      expect(Number.isFinite(b.meanPredicted)).toBe(true);
      expect(Number.isFinite(b.observedFrequency)).toBe(true);
    }
  });
});

describe("expectedCalibrationError", () => {
  it("matches a hand-computed ECE on a known mis-calibrated set", () => {
    // nBins=2 -> [0,0.5) and [0.5,1.0]
    const data: LabeledPrediction[] = [
      { p: 0.1, y: 0 },
      { p: 0.2, y: 1 },
      { p: 0.3, y: 0 },
      { p: 0.7, y: 1 },
      { p: 0.8, y: 0 },
      { p: 0.9, y: 1 },
    ];
    // bin0: meanP=0.2, obs=1/3 -> |diff|=0.13333...
    // bin1: meanP=0.8, obs=2/3 -> |diff|=0.13333...
    // ECE = 0.5*0.13333... + 0.5*0.13333... = 0.13333...
    expect(expectedCalibrationError(data, 2)).toBeCloseTo(
      0.13333333333333333,
      9,
    );
  });

  it("ranks the well-calibrated synthetic sample below the overconfident one", () => {
    const over = SYNTHETIC_SAMPLES.find((s) => s.id === "overconfident")!;
    const well = SYNTHETIC_SAMPLES.find((s) => s.id === "wellcalibrated")!;
    const eceOver = expectedCalibrationError(over.data, 10);
    const eceWell = expectedCalibrationError(well.data, 10);
    expect(eceWell).toBeLessThan(eceOver);
    // "materially lower": at least a third lower.
    expect(eceWell).toBeLessThan(eceOver * 0.66);
  });

  it("returns 0 for empty input", () => {
    expect(expectedCalibrationError([])).toBe(0);
  });
});

describe("computeMetrics", () => {
  it("bundles finite metrics and preserves n", () => {
    const data: LabeledPrediction[] = [
      { p: 0.7, y: 1 },
      { p: 0.3, y: 0 },
      { p: 0.6, y: 0 },
    ];
    const m = computeMetrics(data);
    expect(m.n).toBe(3);
    for (const v of [m.logLoss, m.brier, m.ece, m.accuracy]) {
      expect(Number.isFinite(v)).toBe(true);
    }
  });
});

describe("isotonicRegressionPAV", () => {
  it("pools an adjacent violation into a monotone step map", () => {
    // sorted p: 0.1,0.2,0.3,0.4 with y 1,0,1,1
    // PAV pools 0.1/0.2 (means 1 then 0) -> mean 0.5, keyed by the LEFT edge
    // 0.1; then 0.3 -> 1, 0.4 -> 1.
    const model = isotonicRegressionPAV([
      { p: 0.1, y: 1 },
      { p: 0.2, y: 0 },
      { p: 0.3, y: 1 },
      { p: 0.4, y: 1 },
    ]);
    expect(model.x).toEqual([0.1, 0.3, 0.4]);
    expect(model.y).toEqual([0.5, 1, 1]);
  });

  it("produces a non-decreasing output sequence on a noisy set", () => {
    const data: LabeledPrediction[] = [
      { p: 0.05, y: 0 },
      { p: 0.15, y: 1 },
      { p: 0.25, y: 0 },
      { p: 0.35, y: 1 },
      { p: 0.45, y: 0 },
      { p: 0.55, y: 1 },
      { p: 0.65, y: 1 },
      { p: 0.75, y: 0 },
      { p: 0.85, y: 1 },
      { p: 0.95, y: 1 },
    ];
    const model = isotonicRegressionPAV(data);
    for (let i = 1; i < model.y.length; i++) {
      expect(model.y[i]!).toBeGreaterThanOrEqual(model.y[i - 1]!);
    }
  });

  it("is idempotent (applyCalibration) on already-isotonic data", () => {
    // Already monotone non-decreasing in (p,y).
    const data: LabeledPrediction[] = [
      { p: 0.1, y: 0 },
      { p: 0.3, y: 0 },
      { p: 0.6, y: 1 },
      { p: 0.9, y: 1 },
    ];
    const model = isotonicRegressionPAV(data);
    const ps = data.map((d) => d.p);
    const cal1 = applyCalibration(model, ps);
    // Re-fit on the calibrated values + same labels and re-apply: stable.
    const model2 = isotonicRegressionPAV(
      data.map((d, i) => ({ p: cal1[i]!, y: d.y })),
    );
    const cal2 = applyCalibration(model2, cal1);
    expect(cal2).toEqual(cal1);
  });

  it("handles single-class (all-positive) data without NaN", () => {
    const model = isotonicRegressionPAV([
      { p: 0.2, y: 1 },
      { p: 0.5, y: 1 },
      { p: 0.8, y: 1 },
    ]);
    for (const v of model.y) {
      expect(Number.isFinite(v)).toBe(true);
      expect(v).toBe(1);
    }
  });

  it("handles duplicate p values", () => {
    const model = isotonicRegressionPAV([
      { p: 0.5, y: 0 },
      { p: 0.5, y: 1 },
      { p: 0.5, y: 1 },
    ]);
    // All collapse to one threshold with the pooled mean 2/3.
    expect(model.x).toEqual([0.5]);
    expect(model.y[0]!).toBeCloseTo(2 / 3, 12);
  });

  it("returns empty arrays for empty input", () => {
    const model = isotonicRegressionPAV([]);
    expect(model.x).toEqual([]);
    expect(model.y).toEqual([]);
  });
});

describe("plattScale", () => {
  it("is deterministic: identical (a,b) across runs", () => {
    const data: LabeledPrediction[] = [
      { p: 0.95, y: 0 },
      { p: 0.9, y: 1 },
      { p: 0.1, y: 0 },
      { p: 0.05, y: 1 },
      { p: 0.8, y: 1 },
      { p: 0.2, y: 0 },
    ];
    const a = plattScale(data);
    const b = plattScale(data);
    expect(a).toEqual(b);
    expect(Number.isFinite(a.a)).toBe(true);
    expect(Number.isFinite(a.b)).toBe(true);
  });

  it("reduces log-loss on an overconfident set", () => {
    const over = SYNTHETIC_SAMPLES.find((s) => s.id === "overconfident")!;
    const before = logLoss(over.data);
    const params = plattScale(over.data);
    const calibrated = applyCalibration(
      params,
      over.data.map((d) => d.p),
    );
    const after = logLoss(
      over.data.map((d, i) => ({ p: calibrated[i]!, y: d.y })),
    );
    expect(after).toBeLessThan(before);
  });

  it("returns identity-ish defaults for empty input", () => {
    expect(plattScale([])).toEqual({ a: 1, b: 0 });
  });
});

describe("recalibrate", () => {
  const samples = SYNTHETIC_SAMPLES.filter((s) => s.id !== "wellcalibrated");

  for (const sample of samples) {
    it(`platt does not worsen log-loss on the ${sample.id} sample`, () => {
      const r = recalibrate(sample.data, "platt");
      expect(r.after.logLoss).toBeLessThanOrEqual(r.before.logLoss + 1e-9);
      expect(r.after.n).toBe(r.before.n);
      expect(r.calibrated).toHaveLength(sample.data.length);
    });

    it(`isotonic does not worsen log-loss on the ${sample.id} sample`, () => {
      const r = recalibrate(sample.data, "isotonic");
      expect(r.after.logLoss).toBeLessThanOrEqual(r.before.logLoss + 1e-9);
      expect(r.after.n).toBe(r.before.n);
    });
  }

  it("preserves outcome labels one-to-one", () => {
    const sample = SYNTHETIC_SAMPLES.find((s) => s.id === "overconfident")!;
    const r = recalibrate(sample.data, "isotonic");
    for (let i = 0; i < sample.data.length; i++) {
      expect(r.calibrated[i]!.y).toBe(sample.data[i]!.y);
    }
  });

  it("returns finite metrics on single-class data", () => {
    const data: LabeledPrediction[] = [
      { p: 0.3, y: 1 },
      { p: 0.6, y: 1 },
      { p: 0.9, y: 1 },
    ];
    for (const method of ["platt", "isotonic"] as const) {
      const r = recalibrate(data, method);
      for (const v of [r.after.logLoss, r.after.brier, r.after.ece]) {
        expect(Number.isFinite(v)).toBe(true);
      }
    }
  });
});

describe("parseCalibrationInput", () => {
  it('parses comma-separated "p,y" rows', () => {
    const { rows, errors } = parseCalibrationInput("0.9,1\n0.2,0\n0.5,1");
    expect(errors).toEqual([]);
    expect(rows).toEqual([
      { p: 0.9, y: 1 },
      { p: 0.2, y: 0 },
      { p: 0.5, y: 1 },
    ]);
  });

  it("tolerates whitespace separators", () => {
    const { rows, errors } = parseCalibrationInput("0.9 1\n0.2\t0");
    expect(errors).toEqual([]);
    expect(rows).toEqual([
      { p: 0.9, y: 1 },
      { p: 0.2, y: 0 },
    ]);
  });

  it("tolerates a header row without error", () => {
    const { rows, errors } = parseCalibrationInput("p,y\n0.9,1\n0.2,0");
    expect(errors).toEqual([]);
    expect(rows).toEqual([
      { p: 0.9, y: 1 },
      { p: 0.2, y: 0 },
    ]);
  });

  it("skips blank lines silently", () => {
    const { rows, errors } = parseCalibrationInput("\n0.9,1\n\n  \n0.2,0\n");
    expect(errors).toEqual([]);
    expect(rows).toHaveLength(2);
  });

  it("flags out-of-range probability with the correct line number", () => {
    const { rows, errors } = parseCalibrationInput("0.5,1\n1.5,0\n0.3,1");
    expect(rows).toEqual([
      { p: 0.5, y: 1 },
      { p: 0.3, y: 1 },
    ]);
    expect(errors).toHaveLength(1);
    expect(errors[0]!.line).toBe(2);
  });

  it("flags an invalid outcome label with the correct line number", () => {
    const { rows, errors } = parseCalibrationInput("0.5,2");
    expect(rows).toEqual([]);
    expect(errors).toHaveLength(1);
    expect(errors[0]!.line).toBe(1);
  });

  it("flags non-numeric data rows (after a header)", () => {
    const { rows, errors } = parseCalibrationInput("p,y\n0.5,1\nabc,def");
    expect(rows).toEqual([{ p: 0.5, y: 1 }]);
    expect(errors).toHaveLength(1);
    expect(errors[0]!.line).toBe(3);
  });

  it("returns empty result for empty input", () => {
    expect(parseCalibrationInput("")).toEqual({ rows: [], errors: [] });
  });
});

describe("SYNTHETIC_SAMPLES", () => {
  it("exposes exactly the three regimes, all flagged synthetic", () => {
    const ids = SYNTHETIC_SAMPLES.map((s) => s.id);
    expect(ids).toEqual(["overconfident", "wellcalibrated", "underconfident"]);
    for (const s of SYNTHETIC_SAMPLES) {
      expect(s.synthetic).toBe(true);
      expect(s.data.length).toBeGreaterThan(0);
    }
  });

  it("labels and descriptions disclose the synthetic nature without em-dashes", () => {
    for (const s of SYNTHETIC_SAMPLES) {
      const text = `${s.label} ${s.description}`.toLowerCase();
      expect(text).toContain("synthetic");
      // Owner copy rule: no em-dashes in user-visible strings.
      expect(s.label).not.toContain("—");
      expect(s.description).not.toContain("—");
    }
  });

  it("is deterministic: regenerating with the fixed seed reproduces identical arrays", () => {
    // Independently re-derive each sample using the SAME documented seed, PRNG,
    // and distortions, then assert byte-equality with the published arrays.
    // This is the real reproducibility proof (not a clone-vs-clone check).
    const SAMPLE_SIZE = 300;
    const SEED = 0x5ca1ab1e;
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
    const distorts: Record<string, (t: number) => number> = {
      wellcalibrated: (t) => t,
      overconfident: (t) => {
        const half = (t - 0.5) / 0.5;
        return 0.5 + Math.sign(half) * 0.5 * Math.pow(Math.abs(half), 0.3);
      },
      underconfident: (t) => 0.5 + (t - 0.5) * 0.5,
    };
    function regenerate(distort: (t: number) => number): LabeledPrediction[] {
      const rng = mulberry32(SEED);
      const out: LabeledPrediction[] = [];
      for (let i = 0; i < SAMPLE_SIZE; i++) {
        const t = rng();
        const u = rng();
        const y: 0 | 1 = u < t ? 1 : 0;
        let p = distort(t);
        if (p < 0) p = 0;
        if (p > 1) p = 1;
        out.push({ p, y });
      }
      return out;
    }
    for (const s of SYNTHETIC_SAMPLES) {
      expect(s.data).toEqual(regenerate(distorts[s.id]!));
    }
  });

  it("every generated row is finite and in range", () => {
    for (const s of SYNTHETIC_SAMPLES) {
      for (const d of s.data) {
        expect(Number.isFinite(d.p)).toBe(true);
        expect(d.p).toBeGreaterThanOrEqual(0);
        expect(d.p).toBeLessThanOrEqual(1);
        expect(d.y === 0 || d.y === 1).toBe(true);
      }
    }
  });
});
