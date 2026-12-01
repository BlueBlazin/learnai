import { useState } from "react";
import { FigureDrawing } from "@/components/prose/figure";
import { cappedFontSize } from "@/components/prose/figure-text";
import { Button } from "@/components/ui/button";
import { FigureChoice, FigureNumber, FigureNumbers, FigureReadout } from "./controls";
import {
  ODOMETER_PRESETS,
  ODOMETER_STORAGE_CELLS,
  type OdometerPresetId,
  stepIndexForCoord,
  traceOdometer,
} from "./odometer-loop-math";
import type { InteractiveFigureProps } from "./registry";

const CHART = { width: 480, height: 266 };

const PRESET_OPTIONS: readonly { value: OdometerPresetId; label: string }[] = ODOMETER_PRESETS.map(
  (preset) => ({ value: preset.id, label: preset.label }),
);

const STRIP_W = 33;
const STRIP_GAP = 4;
const stripX = (slot: number) => 20 + slot * (STRIP_W + STRIP_GAP);
const stripCenterX = (slot: number) => stripX(slot) + STRIP_W / 2;

/**
 * `odometer-loop`: interactive coordinate odometer walking a strided,
 * transposed, or broadcast view in row-major order. Shows the rolling `coords`
 * wheels, the reset-and-carry arithmetic, the running position `pos`, and
 * cells visited so far in flat storage.
 */
export default function OdometerLoop({ label }: InteractiveFigureProps) {
  const [presetId, setPresetId] = useState<OdometerPresetId>("sliced");
  const [stepIndex, setStepIndex] = useState<number>(3);

  const trace = traceOdometer(presetId);
  const { preset, steps } = trace;
  const clampedStep = Math.max(0, Math.min(steps.length - 1, stepIndex));
  const current = steps[clampedStep] ?? steps[0];
  if (!current) return null;
  const [n0, n1] = preset.shape;
  const [s0, s1] = preset.strides;
  const [curI, curJ] = current.coords;

  const visitedSteps = steps.slice(0, clampedStep + 1);
  const visitsBySlot = new Map<number, number[]>();
  for (const s of visitedSteps) {
    const list = visitsBySlot.get(s.pos) ?? [];
    list.push(s.stepIndex);
    visitsBySlot.set(s.pos, list);
  }

  const handlePresetChange = (next: OdometerPresetId) => {
    setPresetId(next);
    setStepIndex(0);
  };

  const cellW = 42;
  const cellH = 30;
  const cellGap = 6;
  const gridW = n1 * cellW + (n1 - 1) * cellGap;
  const gridStartX = 112 - gridW / 2;
  const gridStartY = 44;

  const isCarry = current.transition.kind === "carry";
  const isAdvance = current.transition.kind === "advance";

  return (
    <>
      <FigureDrawing label={label}>
        <svg
          viewBox={`0 0 ${CHART.width} ${CHART.height}`}
          style={{ maxWidth: "var(--container-measure)" }}
          aria-hidden="true"
        >
          {/* Top-left: 2-D View visit grid */}
          <text
            x={112}
            y={14}
            textAnchor="middle"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-sans)",
              fontSize: cappedFontSize(10),
              fontWeight: 600,
              fill: "var(--figure-ink)",
            }}
          >
            view ({n0}, {n1}): click to jump
          </text>
          {Array.from({ length: n1 }, (_, c) => (
            <text
              // biome-ignore lint/suspicious/noArrayIndexKey: fixed column indices.
              key={`c-${c}`}
              x={gridStartX + c * (cellW + cellGap) + cellW / 2}
              y={32}
              textAnchor="middle"
              dominantBaseline="central"
              style={{
                fontFamily: "var(--figure-mono)",
                fontSize: cappedFontSize(9),
                fontWeight: c === curJ ? 700 : 400,
                fill: c === curJ ? "var(--figure-accent)" : "var(--figure-muted)",
              }}
            >
              {c}
            </text>
          ))}
          {Array.from({ length: n0 }, (_, r) => {
            const y = gridStartY + r * (cellH + cellGap);
            return (
              // biome-ignore lint/suspicious/noArrayIndexKey: fixed row indices.
              <g key={`r-${r}`}>
                <text
                  x={gridStartX - 10}
                  y={y + cellH / 2}
                  textAnchor="end"
                  dominantBaseline="central"
                  style={{
                    fontFamily: "var(--figure-mono)",
                    fontSize: cappedFontSize(9),
                    fontWeight: r === curI ? 700 : 400,
                    fill: r === curI ? "var(--figure-accent)" : "var(--figure-muted)",
                  }}
                >
                  {r}
                </text>
                {Array.from({ length: n1 }, (_, c) => {
                  const idx = stepIndexForCoord(preset.shape, r, c);
                  const step = steps[idx];
                  if (!step) return null;
                  const x = gridStartX + c * (cellW + cellGap);
                  const isCurrent = idx === clampedStep;
                  const isVisited = idx < clampedStep;
                  const jumpTo = () => setStepIndex(idx);
                  return (
                    // biome-ignore lint/a11y/useSemanticElements: SVG <g> cannot be an HTML <button>.
                    <g
                      key={step.stepIndex}
                      role="button"
                      tabIndex={0}
                      style={{ cursor: "pointer" }}
                      onClick={jumpTo}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" || e.key === " ") {
                          e.preventDefault();
                          jumpTo();
                        }
                      }}
                    >
                      <rect
                        x={x}
                        y={y}
                        width={cellW}
                        height={cellH}
                        rx={4}
                        style={{
                          fill: isCurrent
                            ? "var(--figure-mlp)"
                            : isVisited
                              ? "var(--figure-softmax)"
                              : "var(--figure-panel)",
                          stroke: isCurrent
                            ? "var(--figure-accent)"
                            : isVisited
                              ? "var(--figure-ink)"
                              : "var(--border)",
                          strokeWidth: isCurrent ? 2.2 : 1,
                        }}
                      />
                      <text
                        x={x + cellW / 2}
                        y={y + 11}
                        textAnchor="middle"
                        dominantBaseline="central"
                        style={{
                          fontFamily: "var(--figure-mono)",
                          fontSize: cappedFontSize(10.5),
                          fontWeight: isCurrent ? 700 : 500,
                          fill: isCurrent || isVisited ? "var(--figure-ink)" : "var(--figure-muted)",
                        }}
                      >
                        {step.pos}
                      </text>
                      <text
                        x={x + cellW / 2}
                        y={y + 23}
                        textAnchor="middle"
                        dominantBaseline="central"
                        style={{
                          fontFamily: "var(--figure-mono)",
                          fontSize: cappedFontSize(7.8),
                          fill: isCurrent
                            ? "var(--figure-accent)"
                            : isVisited
                              ? "var(--figure-muted)"
                              : "var(--figure-faint)",
                        }}
                      >
                        #{idx}
                      </text>
                    </g>
                  );
                })}
              </g>
            );
          })}

          {/* Top-right: Odometer wheels + carry rule */}
          <text
            x={344}
            y={14}
            textAnchor="middle"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-sans)",
              fontSize: cappedFontSize(10),
              fontWeight: 600,
              fill: "var(--figure-ink)",
            }}
          >
            odometer wheels (rightmost fastest)
          </text>
          <rect
            x={222}
            y={26}
            width={244}
            height={120}
            rx={6}
            style={{ fill: "var(--figure-panel)", stroke: "var(--border)", strokeWidth: 1 }}
          />

          {/* Carry arc from axis 1 to axis 0 */}
          {isCarry ? (
            <g>
              <path
                d="M 401 44 C 401 30, 287 30, 287 44"
                style={{ fill: "none", stroke: "var(--figure-straw)", strokeWidth: 1.6 }}
              />
              <polygon points="287,46 283.5,39.5 290.5,39.5" style={{ fill: "var(--figure-straw)" }} />
              <text
                x={344}
                y={35}
                textAnchor="middle"
                dominantBaseline="central"
                style={{
                  fontFamily: "var(--figure-sans)",
                  fontSize: cappedFontSize(8.2),
                  fontWeight: 600,
                  fill: "var(--figure-straw)",
                }}
              >
                reset + carry
              </text>
            </g>
          ) : null}

          {/* Axis 0 wheel */}
          <rect
            x={244}
            y={46}
            width={86}
            height={48}
            rx={5}
            style={{
              fill: isCarry ? "var(--figure-attn)" : "var(--paper)",
              stroke: isCarry ? "var(--figure-straw)" : "var(--border)",
              strokeWidth: isCarry ? 1.8 : 1,
            }}
          />
          <text
            x={287}
            y={56}
            textAnchor="middle"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(8.2),
              fill: "var(--figure-muted)",
            }}
          >
            axis 0 (s₀={s0})
          </text>
          <text
            x={287}
            y={74}
            textAnchor="middle"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(14),
              fontWeight: 700,
              fill: "var(--figure-ink)",
            }}
          >
            {curI}
          </text>
          <text
            x={287}
            y={87}
            textAnchor="middle"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(7.5),
              fill: "var(--figure-muted)",
            }}
          >
            size {n0}
          </text>

          {/* Axis 1 wheel */}
          <rect
            x={358}
            y={46}
            width={86}
            height={48}
            rx={5}
            style={{
              fill: isAdvance ? "var(--figure-mlp)" : isCarry ? "var(--figure-norm)" : "var(--paper)",
              stroke: isAdvance ? "var(--figure-accent)" : isCarry ? "var(--figure-straw)" : "var(--border)",
              strokeWidth: isAdvance || isCarry ? 1.8 : 1,
            }}
          />
          <text
            x={401}
            y={56}
            textAnchor="middle"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(8.2),
              fill: "var(--figure-muted)",
            }}
          >
            axis 1 (s₁={s1})
          </text>
          <text
            x={401}
            y={74}
            textAnchor="middle"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(14),
              fontWeight: 700,
              fill: "var(--figure-ink)",
            }}
          >
            {curJ}
          </text>
          <text
            x={401}
            y={87}
            textAnchor="middle"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(7.5),
              fill: "var(--figure-muted)",
            }}
          >
            size {n1}
          </text>

          {/* Running position update rule */}
          <line x1={234} y1={103} x2={454} y2={103} style={{ stroke: "var(--border)", strokeWidth: 1 }} />
          <text
            x={344}
            y={117}
            textAnchor="middle"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(9.5),
              fontWeight: 600,
              fill: isCarry ? "var(--figure-straw)" : "var(--figure-accent)",
            }}
          >
            {current.transition.math}
          </text>
          <text
            x={344}
            y={134}
            textAnchor="middle"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-sans)",
              fontSize: cappedFontSize(8.5),
              fill: "var(--figure-muted)",
            }}
          >
            {current.transition.kind === "start"
              ? "initialize at offset"
              : isCarry
                ? `axis 1 hit ${n1}: −${n1 * s1}, carry +${s0}`
                : `advance last axis: +${s1}`}
          </text>

          {/* Bottom: Flat storage strip */}
          <text
            x={20}
            y={166}
            textAnchor="start"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-sans)",
              fontSize: cappedFontSize(9.5),
              fontWeight: 600,
              fill: "var(--figure-ink)",
            }}
          >
            flat storage (visited cells)
          </text>
          <text
            x={460}
            y={166}
            textAnchor="end"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(9),
              fontWeight: 600,
              fill: "var(--figure-accent)",
            }}
          >
            step #{clampedStep} → pos {current.pos}
          </text>

          {ODOMETER_STORAGE_CELLS.map((slot) => {
            const x = stripX(slot);
            const cx = stripCenterX(slot);
            const visits = visitsBySlot.get(slot) ?? [];
            const isCurrent = slot === current.pos;
            const isVisited = visits.length > 0;
            return (
              <g key={`odom-slot-${slot}`}>
                <text
                  x={cx}
                  y={182}
                  textAnchor="middle"
                  dominantBaseline="central"
                  style={{
                    fontFamily: "var(--figure-mono)",
                    fontSize: cappedFontSize(8),
                    fontWeight: isCurrent ? 700 : 400,
                    fill: isCurrent ? "var(--figure-accent)" : "var(--figure-muted)",
                  }}
                >
                  {slot}
                </text>
                <rect
                  x={x}
                  y={192}
                  width={STRIP_W}
                  height={28}
                  rx={4}
                  style={{
                    fill: isCurrent
                      ? "var(--figure-mlp)"
                      : isVisited
                        ? "var(--figure-softmax)"
                        : "var(--figure-panel)",
                    fillOpacity: isCurrent ? 1 : isVisited ? 0.72 : 0.4,
                    stroke: isCurrent
                      ? "var(--figure-accent)"
                      : isVisited
                        ? "var(--figure-ink)"
                        : "var(--border)",
                    strokeWidth: isCurrent ? 2.2 : 0.9,
                  }}
                />
                <text
                  x={cx}
                  y={206}
                  textAnchor="middle"
                  dominantBaseline="central"
                  style={{
                    fontFamily: "var(--figure-mono)",
                    fontSize: cappedFontSize(10),
                    fontWeight: isCurrent ? 700 : isVisited ? 500 : 400,
                    fill: isVisited ? "var(--figure-ink)" : "var(--figure-faint)",
                  }}
                >
                  {slot}
                </text>
                {visits.length > 0 ? (
                  <text
                    x={cx}
                    y={230}
                    textAnchor="middle"
                    dominantBaseline="central"
                    style={{
                      fontFamily: "var(--figure-mono)",
                      fontSize: cappedFontSize(7.8),
                      fontWeight: isCurrent ? 700 : 500,
                      fill: isCurrent ? "var(--figure-accent)" : "var(--figure-muted)",
                    }}
                  >
                    {visits.map((v) => `#${v}`).join(",")}
                  </text>
                ) : null}
              </g>
            );
          })}

          {/* Hop arrow from previous pos to current pos */}
          {current.prevPos !== null && current.prevPos !== current.pos ? (
            <g>
              <path
                d={`M ${stripCenterX(current.prevPos)} 240 Q ${(stripCenterX(current.prevPos) + stripCenterX(current.pos)) / 2} 258 ${stripCenterX(current.pos)} 240`}
                style={{
                  fill: "none",
                  stroke: isCarry ? "var(--figure-straw)" : "var(--figure-accent)",
                  strokeWidth: 1.6,
                }}
              />
              <circle
                cx={stripCenterX(current.pos)}
                cy={240}
                r={2.8}
                style={{ fill: isCarry ? "var(--figure-straw)" : "var(--figure-accent)" }}
              />
            </g>
          ) : null}
        </svg>
      </FigureDrawing>

      <FigureChoice
        name="View"
        label="Odometer view preset"
        value={presetId}
        options={PRESET_OPTIONS}
        onChange={handlePresetChange}
      />

      <div className="mt-3 flex flex-wrap items-center gap-2 font-sans">
        <Button
          variant="outline"
          size="sm"
          disabled={clampedStep === 0}
          onClick={() => setStepIndex((s) => Math.max(0, s - 1))}
        >
          Previous
        </Button>
        <Button
          variant="outline"
          size="sm"
          disabled={clampedStep === steps.length - 1}
          onClick={() => setStepIndex((s) => Math.min(steps.length - 1, s + 1))}
        >
          Next
        </Button>
        <Button variant="outline" size="sm" disabled={clampedStep === 0} onClick={() => setStepIndex(0)}>
          Reset
        </Button>
        <span className="ml-1 text-sm text-muted-foreground tabular-nums">
          Step {clampedStep + 1} of {steps.length}
        </span>
      </div>

      <FigureNumbers>
        <FigureNumber name="coords">
          ({curI}, {curJ})
        </FigureNumber>
        <FigureNumber name="pos">{current.pos}</FigureNumber>
        <FigureNumber name="Yielded">[{visitedSteps.map((s) => s.pos).join(", ")}]</FigureNumber>
      </FigureNumbers>
      <FigureReadout>
        {current.transition.note}
        {current.isLast ? " Next advance overflows axis 0 and ends the loop." : ""}
      </FigureReadout>
    </>
  );
}
