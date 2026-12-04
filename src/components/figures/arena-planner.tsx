import { useMemo, useState } from "react";
import { FigureDrawing } from "@/components/prose/figure";
import { cappedFontSize } from "@/components/prose/figure-text";
import {
  ARENA_BUFFERS,
  ARENA_CHART_MAX_BYTES,
  ARENA_NUM_STEPS,
  type ArenaAlign,
  type ArenaPolicy,
  type BufferRole,
  planArena,
} from "./arena-planner-math";
import { FigureChoice, FigureNumber, FigureNumbers, FigureReadout } from "./controls";
import type { InteractiveFigureProps } from "./registry";

const CHART = { width: 480, height: 266, left: 52, right: 414, top: 28, bottom: 230 };
const PLOT_W = CHART.right - CHART.left;
const PLOT_H = CHART.bottom - CHART.top;
const Y_TICKS = [0, 1024, 2048, 3072, 4096] as const;
const STEP_TICKS = [0, 1, 2, 3, 4, 5] as const;

const ROLE_FILL: Readonly<Record<BufferRole, string>> = {
  norm: "var(--figure-norm)",
  linear: "var(--figure-linear)",
  attn: "var(--figure-attn)",
  cache: "var(--figure-cache)",
  mlp: "var(--figure-mlp)",
  softmax: "var(--figure-softmax)",
};

const POLICY_OPTIONS = [
  { value: "best-fit", label: "Best-fit arena" },
  { value: "naive", label: "Naive bump" },
] as const;

const ALIGN_OPTIONS = [
  { value: "64", label: "64 B" },
  { value: "256", label: "256 B" },
] as const;

const xStepStart = (step: number) => CHART.left + (step / ARENA_NUM_STEPS) * PLOT_W;
const xStepEnd = (step: number) => CHART.left + ((step + 1) / ARENA_NUM_STEPS) * PLOT_W;
const yOfByte = (bytes: number) => CHART.bottom - (bytes / ARENA_CHART_MAX_BYTES) * PLOT_H;

/**
 * `arena-planner`: static workspace arena packing of six activation buffers
 * across steps `t = 0..5`, comparing decreasing-size best-fit reuse against
 * naive bump allocation under 64 B and 256 B alignment.
 */
export default function ArenaPlanner({ label }: InteractiveFigureProps) {
  const [policy, setPolicy] = useState<ArenaPolicy>("best-fit");
  const [alignChoice, setAlignChoice] = useState<"64" | "256">("256");

  const align: ArenaAlign = alignChoice === "64" ? 64 : 256;
  const plan = useMemo(() => planArena(ARENA_BUFFERS, policy, align), [policy, align]);

  const peakY = yOfByte(plan.totalBytes);
  const naiveY = yOfByte(plan.naiveBytes);
  const showSavingsBracket = policy === "best-fit" && plan.savedBytes > 0;

  const summaryNote =
    policy === "best-fit"
      ? align === 256
        ? "mlp_up and qkv share floor offset 0; scores drops into the exact 512 B gap [1536, 2048), matching the aligned peak at t = 4."
        : "With 64 B alignment, slot padding drops from 724 B to 148 B and x_norm packs cleanly into [1472, 1792) below attn_out."
      : `Without interval reuse, all six buffers stack to ${plan.naiveBytes} B even though peak live memory at t = ${plan.peakStep} is only ${plan.peakLiveAlignedBytes} B.`;

  return (
    <>
      <FigureDrawing label={label}>
        <svg
          viewBox={`0 0 ${CHART.width} ${CHART.height}`}
          style={{ maxWidth: "var(--container-measure)" }}
          aria-hidden="true"
        >
          {/* Top header */}
          <text
            x={CHART.left - 6}
            y={13}
            textAnchor="end"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-sans)",
              fontSize: cappedFontSize(8.5),
              fill: "var(--figure-muted)",
            }}
          >
            offset (B)
          </text>
          <text
            x={CHART.left}
            y={13}
            textAnchor="start"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-sans)",
              fontSize: cappedFontSize(9.5),
              fontWeight: 600,
              fill: "var(--figure-ink)",
            }}
          >
            {policy === "best-fit" ? "Decreasing-size best-fit arena" : "Naive bump allocator (no reuse)"} ·{" "}
            {align} B align
          </text>

          {/* Plot ground */}
          <rect
            x={CHART.left}
            y={CHART.top}
            width={PLOT_W}
            height={PLOT_H}
            style={{ fill: "var(--figure-panel)" }}
          />

          {/* Horizontal byte gridlines and Y ticks */}
          {Y_TICKS.map((tick) => {
            const y = yOfByte(tick);
            return (
              <g key={tick}>
                <line
                  x1={CHART.left}
                  y1={y}
                  x2={CHART.right}
                  y2={y}
                  style={{
                    stroke: "var(--figure-faint)",
                    strokeWidth: tick === 0 ? 1 : 0.75,
                    strokeOpacity: tick === 0 ? 0.9 : 0.35,
                  }}
                />
                <text
                  x={CHART.left - 6}
                  y={y}
                  textAnchor="end"
                  dominantBaseline="central"
                  style={{
                    fontFamily: "var(--figure-mono)",
                    fontSize: cappedFontSize(8.5),
                    fill: "var(--figure-muted)",
                  }}
                >
                  {tick}
                </text>
              </g>
            );
          })}

          {/* Vertical kernel-step columns */}
          {STEP_TICKS.map((step) => {
            const x0 = xStepStart(step);
            const xMid = (x0 + xStepEnd(step)) / 2;
            return (
              <g key={step}>
                {step > 0 ? (
                  <line
                    x1={x0}
                    y1={CHART.top}
                    x2={x0}
                    y2={CHART.bottom}
                    style={{ stroke: "var(--figure-faint)", strokeWidth: 0.75, strokeOpacity: 0.3 }}
                  />
                ) : null}
                <text
                  x={xMid}
                  y={CHART.bottom + 14}
                  textAnchor="middle"
                  dominantBaseline="central"
                  style={{
                    fontFamily: "var(--figure-mono)",
                    fontSize: cappedFontSize(9),
                    fill: "var(--figure-muted)",
                  }}
                >
                  t={step}
                </text>
              </g>
            );
          })}

          <text
            x={(CHART.left + CHART.right) / 2}
            y={CHART.bottom + 28}
            textAnchor="middle"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-sans)",
              fontSize: cappedFontSize(8.5),
              fill: "var(--figure-muted)",
            }}
          >
            execution step (closed liveness interval [birth, death])
          </text>

          {/* Axes */}
          <line
            x1={CHART.left}
            y1={CHART.top}
            x2={CHART.left}
            y2={CHART.bottom}
            style={{ stroke: "var(--figure-ink)", strokeWidth: 1 }}
          />
          <line
            x1={CHART.left}
            y1={CHART.bottom}
            x2={CHART.right}
            y2={CHART.bottom}
            style={{ stroke: "var(--figure-ink)", strokeWidth: 1 }}
          />

          {/* Naive reference waterline when viewing best-fit */}
          {showSavingsBracket ? (
            <g>
              <line
                x1={CHART.left}
                y1={naiveY}
                x2={CHART.right + 4}
                y2={naiveY}
                strokeDasharray="2 3"
                style={{ stroke: "var(--figure-muted)", strokeWidth: 1, strokeOpacity: 0.75 }}
              />
              <text
                x={CHART.right + 8}
                y={naiveY}
                textAnchor="start"
                dominantBaseline="central"
                style={{
                  fontFamily: "var(--figure-mono)",
                  fontSize: cappedFontSize(8),
                  fill: "var(--figure-muted)",
                }}
              >
                {plan.naiveBytes} B
              </text>
              {/* Vertical savings indicator between naive and best-fit */}
              <line
                x1={CHART.right + 28}
                y1={naiveY + 8}
                x2={CHART.right + 28}
                y2={peakY - 8}
                style={{ stroke: "var(--figure-accent)", strokeWidth: 1.25 }}
              />
              <text
                x={CHART.right + 28}
                y={(naiveY + peakY) / 2}
                textAnchor="middle"
                dominantBaseline="central"
                style={{
                  fontFamily: "var(--figure-mono)",
                  fontSize: cappedFontSize(8.2),
                  fontWeight: 600,
                  fill: "var(--figure-accent)",
                }}
              >
                -{plan.savedPercent.toFixed(0)}%
              </text>
            </g>
          ) : null}

          {/* Placed buffer rectangles */}
          {plan.placements.map((item) => {
            const x = xStepStart(item.birth) + 2;
            const w = xStepEnd(item.death) - xStepStart(item.birth) - 4;
            const yTop = yOfByte(item.endOffset);
            const yBottom = yOfByte(item.offset);
            const h = yBottom - yTop;
            const yLogicalTop = yOfByte(item.offset + item.nbytes);
            const padH = yLogicalTop - yTop;
            const showTwoLines = h >= 24;

            return (
              <g key={item.name}>
                <rect
                  x={x}
                  y={yTop}
                  width={w}
                  height={h}
                  rx={2.5}
                  style={{
                    fill: ROLE_FILL[item.role],
                    stroke: "var(--figure-ink)",
                    strokeWidth: 1,
                  }}
                />
                {/* Alignment padding cap when slotSize > nbytes */}
                {padH > 1 ? (
                  <>
                    <rect
                      x={x + 0.5}
                      y={yTop + 0.5}
                      width={w - 1}
                      height={Math.max(0, padH - 0.5)}
                      rx={1.5}
                      style={{ fill: "var(--figure-ink)", fillOpacity: 0.09 }}
                    />
                    <line
                      x1={x + 1}
                      y1={yLogicalTop}
                      x2={x + w - 1}
                      y2={yLogicalTop}
                      strokeDasharray="2 2"
                      style={{ stroke: "var(--figure-ink)", strokeWidth: 0.65, strokeOpacity: 0.45 }}
                    />
                  </>
                ) : null}
                {showTwoLines ? (
                  <>
                    <text
                      x={x + w / 2}
                      y={yTop + h / 2 - 5}
                      textAnchor="middle"
                      dominantBaseline="central"
                      style={{
                        fontFamily: "var(--figure-mono)",
                        fontSize: cappedFontSize(9),
                        fontWeight: 600,
                        fill: "var(--figure-ink)",
                      }}
                    >
                      {item.name}
                    </text>
                    <text
                      x={x + w / 2}
                      y={yTop + h / 2 + 6}
                      textAnchor="middle"
                      dominantBaseline="central"
                      style={{
                        fontFamily: "var(--figure-mono)",
                        fontSize: cappedFontSize(7.8),
                        fill: "var(--figure-muted)",
                      }}
                    >
                      {item.slotSize} B{item.paddingBytes > 0 ? ` (+${item.paddingBytes})` : ""}
                    </text>
                  </>
                ) : (
                  <text
                    x={x + w / 2}
                    y={yTop + h / 2}
                    textAnchor="middle"
                    dominantBaseline="central"
                    style={{
                      fontFamily: "var(--figure-mono)",
                      fontSize: cappedFontSize(8),
                      fontWeight: 600,
                      fill: "var(--figure-ink)",
                    }}
                  >
                    {item.name} · {item.slotSize} B
                  </text>
                )}
              </g>
            );
          })}

          {/* Peak arena waterline */}
          <line
            x1={CHART.left}
            y1={peakY}
            x2={CHART.right + 4}
            y2={peakY}
            strokeDasharray="4 3"
            style={{ stroke: "var(--figure-accent)", strokeWidth: 1.5 }}
          />
          <text
            x={CHART.right + 8}
            y={peakY - 4}
            textAnchor="start"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(8.5),
              fontWeight: 700,
              fill: "var(--figure-accent)",
            }}
          >
            {plan.totalBytes} B
          </text>
          <text
            x={CHART.right + 8}
            y={peakY + 7}
            textAnchor="start"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-sans)",
              fontSize: cappedFontSize(7.5),
              fill: "var(--figure-accent)",
            }}
          >
            peak
          </text>
        </svg>
      </FigureDrawing>

      <FigureChoice
        name="Policy"
        label="Arena allocation policy"
        value={policy}
        options={POLICY_OPTIONS}
        onChange={setPolicy}
      />
      <FigureChoice
        name="Alignment"
        label="Hardware byte alignment"
        value={alignChoice}
        options={ALIGN_OPTIONS}
        onChange={setAlignChoice}
      />

      <FigureNumbers>
        <FigureNumber name="Peak arena">{plan.totalBytes} B</FigureNumber>
        <FigureNumber name="Naive bump">{plan.naiveBytes} B</FigureNumber>
        <FigureNumber name="Saved">{plan.savedPercent.toFixed(1)}%</FigureNumber>
        <FigureNumber name="Align padding">{plan.totalPaddingBytes} B</FigureNumber>
      </FigureNumbers>
      <FigureReadout>{summaryNote}</FigureReadout>
    </>
  );
}
