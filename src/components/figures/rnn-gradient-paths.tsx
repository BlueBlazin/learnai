import { useState } from "react";
import { FigureDrawing } from "@/components/prose/figure";
import { cappedFontSize } from "@/components/prose/figure-text";
import { FigureChoice, FigureNumber, FigureNumbers, FigureReadout } from "./controls";
import type { InteractiveFigureProps } from "./registry";
import {
  computeRnnGradients,
  RNN_STEPS,
  SPECTRAL_REGIMES,
  type SpectralRegimeId,
  TANH_DERIVS,
} from "./rnn-gradient-math";

const CHART = { width: 480, height: 274 };

const REGIME_OPTIONS: readonly { value: SpectralRegimeId; label: string }[] = SPECTRAL_REGIMES.map(
  (regime) => ({ value: regime.id, label: regime.label }),
);

const STEP_OPTIONS: readonly { value: "0" | "1" | "2" | "3"; label: string }[] = [
  { value: "0", label: "h₀ (t=0)" },
  { value: "1", label: "h₁ (t=1)" },
  { value: "2", label: "h₂ (t=2)" },
  { value: "3", label: "h₃ (t=3)" },
];

const SUBSCRIPTS = ["₀", "₁", "₂", "₃"] as const;
const colX = (k: number) => 76 + k * 112;

const LOSS_Y = 20;
const LOSS_W = 46;
const LOSS_H = 22;
const HIDDEN_Y = 74;
const HIDDEN_W = 54;
const HIDDEN_H = 28;

const BAR_TOP = 176;
const BAR_BASE = 244;
const BAR_HEIGHT = BAR_BASE - BAR_TOP;
const BAR_W = 44;

/**
 * `rnn-gradient-paths`: interactive unrolled 4-step tanh RNN contrasting the
 * direct loss path (`L_t -> h_t`) and the recurrent backward path
 * (`h_{t+1} -> h_t` scaled by `W_hh^T · (1 - h^2)`), with a live per-step
 * magnitude chart (`|dL_k / dh_t|`) showing vanishing vs exploding regimes.
 */
export default function RnnGradientPaths({ label }: InteractiveFigureProps) {
  const [regimeId, setRegimeId] = useState<SpectralRegimeId>("vanishing");
  const [targetStep, setTargetStep] = useState<number>(0);

  const analysis = computeRnnGradients(regimeId, targetStep);
  const { contributions, chartMax, directGrad, recurrentGrad, totalGrad, farthestRatio } = analysis;

  const yOfMag = (mag: number) => BAR_BASE - Math.min(1, mag / chartMax) * BAR_HEIGHT;
  const refOneY = yOfMag(1.0);

  return (
    <>
      <FigureDrawing label={label}>
        <svg
          viewBox={`0 0 ${CHART.width} ${CHART.height}`}
          style={{ maxWidth: "var(--container-measure)" }}
          aria-hidden="true"
        >
          {/* Row labels on left */}
          <text
            x={14}
            y={LOSS_Y + LOSS_H / 2}
            textAnchor="start"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(9.5),
              fill: "var(--figure-muted)",
            }}
          >
            loss
          </text>
          <text
            x={14}
            y={HIDDEN_Y + HIDDEN_H / 2}
            textAnchor="start"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(9.5),
              fill: "var(--figure-ink)",
            }}
          >
            state
          </text>

          {/* Forward horizontal arrows h_k -> h_{k+1} */}
          {[0, 1, 2].map((k) => {
            const x1 = colX(k) + HIDDEN_W / 2 + 2;
            const x2 = colX(k + 1) - HIDDEN_W / 2 - 4;
            const y = HIDDEN_Y + 9;
            return (
              <g key={`fwd-h-${k}`} style={{ opacity: 0.45 }}>
                <line
                  x1={x1}
                  y1={y}
                  x2={x2 - 5}
                  y2={y}
                  style={{ stroke: "var(--figure-faint)", strokeWidth: 1.1 }}
                />
                <polygon
                  points={`${x2},${y} ${x2 - 5.5},${y - 2.5} ${x2 - 5.5},${y + 2.5}`}
                  style={{ fill: "var(--figure-faint)" }}
                />
              </g>
            );
          })}

          {/* Backward recurrent path arrows h_{k} -> h_{k-1} for k > targetStep */}
          {[1, 2, 3].map((k) => {
            const isActiveRecurrent = k > targetStep;
            const x1 = colX(k) - HIDDEN_W / 2 - 2;
            const x2 = colX(k - 1) + HIDDEN_W / 2 + 4;
            const y = HIDDEN_Y + 21;
            const contrib = contributions[k];
            const factor = contrib?.hopFactor ?? 0;
            return (
              <g key={`bwd-h-${k}`} style={{ opacity: isActiveRecurrent ? 1 : 0.2 }}>
                <line
                  x1={x1}
                  y1={y}
                  x2={x2 + 6}
                  y2={y}
                  strokeDasharray={isActiveRecurrent ? undefined : "2 3"}
                  style={{
                    stroke: isActiveRecurrent ? "var(--figure-straw)" : "var(--figure-faint)",
                    strokeWidth: isActiveRecurrent ? 2.2 : 1,
                  }}
                />
                <polygon
                  points={`${x2},${y} ${x2 + 6.5},${y - 3} ${x2 + 6.5},${y + 3}`}
                  style={{ fill: isActiveRecurrent ? "var(--figure-straw)" : "var(--figure-faint)" }}
                />
                {isActiveRecurrent ? (
                  <text
                    x={(x1 + x2) / 2}
                    y={y + 13}
                    textAnchor="middle"
                    dominantBaseline="central"
                    style={{
                      fontFamily: "var(--figure-mono)",
                      fontSize: cappedFontSize(8),
                      fontWeight: 600,
                      fill: "var(--figure-straw)",
                    }}
                  >
                    ×{factor.toFixed(2)}
                  </text>
                ) : null}
              </g>
            );
          })}

          {/* Per-step Loss nodes, vertical forward/backward arrows, and clickable Hidden State nodes */}
          {contributions.map((contrib) => {
            const k = contrib.k;
            const cx = colX(k);
            const sub = SUBSCRIPTS[k] ?? String(k);
            const isPast = k < targetStep;
            const isTarget = k === targetStep;
            const isFuture = k > targetStep;
            const selectStep = () => setTargetStep(k);
            const deriv = TANH_DERIVS[k] ?? 1;

            return (
              <g key={`step-${k}`} style={{ opacity: isPast ? 0.35 : 1 }}>
                {/* Forward upward arrow h_k -> L_k (faint, offset left) */}
                <line
                  x1={cx - 8}
                  y1={HIDDEN_Y - 2}
                  x2={cx - 8}
                  y2={LOSS_Y + LOSS_H + 6}
                  style={{ stroke: "var(--figure-faint)", strokeWidth: 1, opacity: 0.55 }}
                />
                <polygon
                  points={`${cx - 8},${LOSS_Y + LOSS_H + 2} ${cx - 10.5},${LOSS_Y + LOSS_H + 7} ${cx - 5.5},${LOSS_Y + LOSS_H + 7}`}
                  style={{ fill: "var(--figure-faint)", opacity: 0.55 }}
                />

                {/* Backward downward arrow L_k -> h_k (direct on target, recurrent source on future) */}
                {!isPast ? (
                  <g>
                    <line
                      x1={cx + 6}
                      y1={LOSS_Y + LOSS_H + 2}
                      x2={cx + 6}
                      y2={HIDDEN_Y - 7}
                      style={{
                        stroke: isTarget ? "var(--figure-accent)" : "var(--figure-straw)",
                        strokeWidth: isTarget ? 2.3 : 1.7,
                      }}
                    />
                    <polygon
                      points={`${cx + 6},${HIDDEN_Y - 1} ${cx + 2.8},${HIDDEN_Y - 7.5} ${cx + 9.2},${HIDDEN_Y - 7.5}`}
                      style={{ fill: isTarget ? "var(--figure-accent)" : "var(--figure-straw)" }}
                    />
                    <text
                      x={cx + 12}
                      y={(LOSS_Y + LOSS_H + HIDDEN_Y) / 2}
                      textAnchor="start"
                      dominantBaseline="central"
                      style={{
                        fontFamily: "var(--figure-mono)",
                        fontSize: cappedFontSize(8),
                        fontWeight: 600,
                        fill: isTarget ? "var(--figure-accent)" : "var(--figure-straw)",
                      }}
                    >
                      {isTarget ? "dh_out" : "dL"}
                    </text>
                  </g>
                ) : null}

                {/* Loss box L_k */}
                <rect
                  x={cx - LOSS_W / 2}
                  y={LOSS_Y}
                  width={LOSS_W}
                  height={LOSS_H}
                  rx={4}
                  style={{
                    fill: isTarget
                      ? "var(--figure-mlp)"
                      : isFuture
                        ? "var(--figure-attn)"
                        : "var(--figure-panel)",
                    stroke: isTarget
                      ? "var(--figure-accent)"
                      : isFuture
                        ? "var(--figure-straw)"
                        : "var(--border)",
                    strokeWidth: isTarget ? 1.8 : 1,
                  }}
                />
                <text
                  x={cx}
                  y={LOSS_Y + LOSS_H / 2}
                  textAnchor="middle"
                  dominantBaseline="central"
                  style={{
                    fontFamily: "var(--figure-mono)",
                    fontSize: cappedFontSize(10),
                    fontWeight: isTarget ? 700 : 500,
                    fill: "var(--figure-ink)",
                  }}
                >
                  L{sub}
                </text>

                {/* Clickable hidden state h_k */}
                {/* biome-ignore lint/a11y/useSemanticElements: SVG <g> cannot be an HTML <button>. */}
                <g
                  role="button"
                  tabIndex={0}
                  style={{ cursor: "pointer" }}
                  onClick={selectStep}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      selectStep();
                    }
                  }}
                >
                  <rect
                    x={cx - HIDDEN_W / 2}
                    y={HIDDEN_Y}
                    width={HIDDEN_W}
                    height={HIDDEN_H}
                    rx={6}
                    style={{
                      fill: isTarget
                        ? "var(--figure-mlp)"
                        : isFuture
                          ? "var(--figure-panel)"
                          : "var(--figure-panel)",
                      stroke: isTarget
                        ? "var(--figure-accent)"
                        : isFuture
                          ? "var(--figure-straw)"
                          : "var(--border)",
                      strokeWidth: isTarget ? 2.3 : 1.1,
                    }}
                  />
                  <text
                    x={cx}
                    y={HIDDEN_Y + HIDDEN_H / 2}
                    textAnchor="middle"
                    dominantBaseline="central"
                    style={{
                      fontFamily: "var(--figure-mono)",
                      fontSize: cappedFontSize(11),
                      fontWeight: isTarget ? 700 : 500,
                      fill: "var(--figure-ink)",
                    }}
                  >
                    h{sub}
                  </text>
                  {isTarget && k < RNN_STEPS - 1 ? (
                    <g>
                      <circle
                        cx={cx + HIDDEN_W / 2}
                        cy={HIDDEN_Y + 3}
                        r={7}
                        style={{ fill: "var(--paper)", stroke: "var(--figure-accent)", strokeWidth: 1.4 }}
                      />
                      <text
                        x={cx + HIDDEN_W / 2}
                        y={HIDDEN_Y + 3}
                        textAnchor="middle"
                        dominantBaseline="central"
                        style={{
                          fontFamily: "var(--figure-mono)",
                          fontSize: cappedFontSize(9.5),
                          fontWeight: 700,
                          fill: "var(--figure-accent)",
                        }}
                      >
                        +
                      </text>
                    </g>
                  ) : null}
                </g>

                {/* Local tanh derivative under h_k */}
                <text
                  x={cx}
                  y={HIDDEN_Y + HIDDEN_H + 12}
                  textAnchor="middle"
                  dominantBaseline="central"
                  style={{
                    fontFamily: "var(--figure-mono)",
                    fontSize: cappedFontSize(7.8),
                    fill: "var(--figure-muted)",
                  }}
                >
                  1−h²={deriv.toFixed(2)}
                </text>
              </g>
            );
          })}

          {/* Horizontal divider */}
          <line x1={14} y1={134} x2={466} y2={134} style={{ stroke: "var(--border)", strokeWidth: 1 }} />

          {/* Bottom: Live per-step gradient magnitude bar chart */}
          <text
            x={16}
            y={149}
            textAnchor="start"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-sans)",
              fontSize: cappedFontSize(9.5),
              fontWeight: 600,
              fill: "var(--figure-ink)",
            }}
          >
            gradient magnitude |∂Lₖ / ∂h{SUBSCRIPTS[targetStep] ?? targetStep}|
          </text>

          {/* Compact color legend */}
          <rect
            x={330}
            y={145}
            width={8}
            height={8}
            rx={1.5}
            style={{ fill: "var(--figure-mlp)", stroke: "var(--figure-accent)", strokeWidth: 1 }}
          />
          <text
            x={342}
            y={149}
            textAnchor="start"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-sans)",
              fontSize: cappedFontSize(8.2),
              fill: "var(--figure-muted)",
            }}
          >
            direct
          </text>
          <rect
            x={386}
            y={145}
            width={8}
            height={8}
            rx={1.5}
            style={{ fill: "var(--figure-attn)", stroke: "var(--figure-straw)", strokeWidth: 1 }}
          />
          <text
            x={398}
            y={149}
            textAnchor="start"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-sans)",
              fontSize: cappedFontSize(8.2),
              fill: "var(--figure-muted)",
            }}
          >
            recurrent
          </text>

          {/* Reference 1.0 dashed guide line */}
          <line
            x1={38}
            y1={refOneY}
            x2={460}
            y2={refOneY}
            strokeDasharray="3 3"
            style={{ stroke: "var(--figure-faint)", strokeWidth: 1 }}
          />
          <text
            x={33}
            y={refOneY}
            textAnchor="end"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(8.2),
              fill: "var(--figure-muted)",
            }}
          >
            1.0
          </text>

          {/* Baseline axis */}
          <line
            x1={38}
            y1={BAR_BASE}
            x2={460}
            y2={BAR_BASE}
            style={{ stroke: "var(--figure-ink)", strokeWidth: 1.2 }}
          />
          <text
            x={33}
            y={BAR_BASE}
            textAnchor="end"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(8.2),
              fill: "var(--figure-muted)",
            }}
          >
            0
          </text>

          {/* Bars for k = 0..3 */}
          {contributions.map((c) => {
            const cx = colX(c.k);
            const barY = yOfMag(c.magnitude);
            const barH = Math.max(0, BAR_BASE - barY);
            const isDirect = c.role === "direct";
            const isRecurrent = c.role === "recurrent";
            const roleLabel = isDirect
              ? "direct"
              : isRecurrent
                ? `${c.hops} ${c.hops === 1 ? "hop" : "hops"}`
                : "past (0)";

            return (
              <g key={`bar-${c.k}`}>
                {barH > 0 ? (
                  <rect
                    x={cx - BAR_W / 2}
                    y={barY}
                    width={BAR_W}
                    height={barH}
                    rx={3}
                    style={{
                      fill: isDirect ? "var(--figure-mlp)" : "var(--figure-attn)",
                      stroke: isDirect ? "var(--figure-accent)" : "var(--figure-straw)",
                      strokeWidth: isDirect ? 1.8 : 1.4,
                    }}
                  />
                ) : null}
                <text
                  x={cx}
                  y={barH > 0 ? Math.max(BAR_TOP - 10, barY - 8) : BAR_BASE - 8}
                  textAnchor="middle"
                  dominantBaseline="central"
                  style={{
                    fontFamily: "var(--figure-mono)",
                    fontSize: cappedFontSize(9.5),
                    fontWeight: isDirect || isRecurrent ? 700 : 400,
                    fill: isDirect
                      ? "var(--figure-accent)"
                      : isRecurrent
                        ? "var(--figure-straw)"
                        : "var(--figure-faint)",
                  }}
                >
                  {c.magnitude > 0 ? c.magnitude.toFixed(2) : "0"}
                </text>
                <text
                  x={cx}
                  y={BAR_BASE + 14}
                  textAnchor="middle"
                  dominantBaseline="central"
                  style={{
                    fontFamily: "var(--figure-mono)",
                    fontSize: cappedFontSize(8.4),
                    fill: c.role === "past" ? "var(--figure-faint)" : "var(--figure-muted)",
                  }}
                >
                  k={c.k} · {roleLabel}
                </text>
              </g>
            );
          })}
        </svg>
      </FigureDrawing>

      <FigureChoice
        name="Scale |w|"
        label="Recurrent spectral scale"
        value={regimeId}
        options={REGIME_OPTIONS}
        onChange={setRegimeId}
      />
      <FigureChoice
        name="Target"
        label="Target hidden state h_t"
        value={String(targetStep) as "0" | "1" | "2" | "3"}
        options={STEP_OPTIONS}
        onChange={(next) => setTargetStep(Number(next))}
      />

      <FigureNumbers>
        <FigureNumber name="Direct (dh_out)">{directGrad.toFixed(2)}</FigureNumber>
        <FigureNumber name="Recurrent (dh_next)">{recurrentGrad.toFixed(2)}</FigureNumber>
        <FigureNumber name="Total (dh_total)">{totalGrad.toFixed(2)}</FigureNumber>
        <FigureNumber name={`|∂L₃/∂h${SUBSCRIPTS[targetStep] ?? targetStep}|`}>
          {farthestRatio.toFixed(2)}×
        </FigureNumber>
      </FigureNumbers>
      <FigureReadout>{analysis.note}</FigureReadout>
    </>
  );
}
