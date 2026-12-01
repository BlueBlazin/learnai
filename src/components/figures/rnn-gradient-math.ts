/**
 * Unrolled 4-step tanh RNN gradient-path math behind the `rnn-gradient-paths`
 * interactive figure, matching `problems/backprop-by-hand/bptt`.
 *
 * At step `t`, the gradient entering `h_t` splits into two paths:
 *   1. Direct loss path:     `dh_out,t  = |dL_t / dh_t|`
 *   2. Recurrent path:       `dh_next,t = sum_{k=t+1}^{T-1} |dL_k / dh_t|`
 * where each recurrent hop from `h_j` back to `h_{j-1}` multiplies by
 * `|w| * (1 - h_j^2)` (the spectral scale of `W_hh^T` times the tanh derivative).
 */

export type SpectralRegimeId = "vanishing" | "balanced" | "exploding";

export const RNN_STEPS = 4;

/** Representative unsaturated hidden activations `h_0..h_3` across the 4 unrolled steps. */
export const HIDDEN_STATES: readonly number[] = [0.2, -0.25, 0.2, -0.15];

/** Local tanh derivatives `1 - h_k^2` at each step `k = 0..3`. */
export const TANH_DERIVS: readonly number[] = HIDDEN_STATES.map((h) => Number((1 - h * h).toFixed(4)));

/** Unit direct loss gradient `|dL_k / dh_k| = 1.0` at every step `k`. */
export const DIRECT_LOSS_GRAD = 1;

export interface SpectralRegime {
  id: SpectralRegimeId;
  label: string;
  scale: number;
  summary: string;
}

export const SPECTRAL_REGIMES: readonly [SpectralRegime, SpectralRegime, SpectralRegime] = [
  {
    id: "vanishing",
    label: "Vanishing (|w| = 0.5)",
    scale: 0.5,
    summary:
      "Each recurrent hop multiplies by ~0.48, so distant losses decay exponentially before reaching early steps.",
  },
  {
    id: "balanced",
    label: "Balanced (|w| = 1.0)",
    scale: 1.0,
    summary: "Near-unit recurrent scale preserves gradient magnitude across steps (gently damped by 1 − h²).",
  },
  {
    id: "exploding",
    label: "Exploding (|w| = 1.8)",
    scale: 1.8,
    summary:
      "Each recurrent hop amplifies gradients by ~1.7×, so later losses dominate early hidden states exponentially.",
  },
];

export function getSpectralRegime(id: SpectralRegimeId): SpectralRegime {
  return SPECTRAL_REGIMES.find((regime) => regime.id === id) ?? SPECTRAL_REGIMES[1];
}

export interface StepContribution {
  /** Loss step `k` (0..3). */
  k: number;
  /** Number of recurrent hops from `L_k` back to `h_t` (`k - t`, or null if `k < t`). */
  hops: number | null;
  /** Role of step `k` relative to target `t`. */
  role: "past" | "direct" | "recurrent";
  /** Magnitude `|dL_k / dh_t|`. */
  magnitude: number;
  /** Single-step Jacobian factor `|w| * (1 - h_k^2)` entering step `k - 1` from `k`. */
  hopFactor: number;
}

export interface RnnGradientAnalysis {
  regime: SpectralRegime;
  targetStep: number;
  contributions: readonly StepContribution[];
  directGrad: number;
  recurrentGrad: number;
  totalGrad: number;
  /** Ratio `|dL_{T-1} / dh_t| / |dL_t / dh_t|` measuring long-range attenuation or growth. */
  farthestRatio: number;
  /** Suggested vertical scale ceiling for the per-step magnitude bar chart. */
  chartMax: number;
  note: string;
}

/**
 * Compute per-step gradient contributions `|dL_k / dh_t|` into target hidden
 * state `h_t` under recurrent spectral scale `regimeId`.
 */
export function computeRnnGradients(regimeId: SpectralRegimeId, rawTarget: number): RnnGradientAnalysis {
  const regime = getSpectralRegime(regimeId);
  const targetStep = Math.max(0, Math.min(RNN_STEPS - 1, Math.trunc(rawTarget)));

  const contributions: StepContribution[] = [];
  let running = DIRECT_LOSS_GRAD;

  for (let k = 0; k < RNN_STEPS; k += 1) {
    const tanhDeriv = TANH_DERIVS[k] ?? 1;
    const hopFactor = regime.scale * tanhDeriv;
    if (k < targetStep) {
      contributions.push({
        k,
        hops: null,
        role: "past",
        magnitude: 0,
        hopFactor,
      });
    } else if (k === targetStep) {
      running = DIRECT_LOSS_GRAD;
      contributions.push({
        k,
        hops: 0,
        role: "direct",
        magnitude: DIRECT_LOSS_GRAD,
        hopFactor,
      });
    } else {
      running *= hopFactor;
      contributions.push({
        k,
        hops: k - targetStep,
        role: "recurrent",
        magnitude: running,
        hopFactor,
      });
    }
  }

  const directGrad = DIRECT_LOSS_GRAD;
  const recurrentGrad = contributions
    .filter((c) => c.role === "recurrent")
    .reduce((sum, c) => sum + c.magnitude, 0);
  const totalGrad = directGrad + recurrentGrad;
  const farthest = contributions[RNN_STEPS - 1]?.magnitude ?? directGrad;
  const farthestRatio = farthest / directGrad;

  const peak = Math.max(...contributions.map((c) => c.magnitude), DIRECT_LOSS_GRAD);
  const chartMax = peak <= 1.1 ? 1.25 : Math.ceil(peak * 1.1 * 2) / 2;

  let note: string;
  if (targetStep === RNN_STEPS - 1) {
    note = `At the final step h_${targetStep}, no later state exists: dh_next = 0, so only the direct loss term dh_out = 1.00 enters h_${targetStep}.`;
  } else {
    const hops = RNN_STEPS - 1 - targetStep;
    note = `${regime.summary} Into h_${targetStep}, dh_total = ${directGrad.toFixed(2)} (direct) + ${recurrentGrad.toFixed(2)} (recurrent over ${hops} ${hops === 1 ? "hop" : "hops"}) = ${totalGrad.toFixed(2)}.`;
  }

  return {
    regime,
    targetStep,
    contributions,
    directGrad,
    recurrentGrad,
    totalGrad,
    farthestRatio,
    chartMax,
    note,
  };
}
