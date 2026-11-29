import { useState } from "react";
import { FigureDrawing } from "@/components/prose/figure";
import { cappedFontSize } from "@/components/prose/figure-text";
import {
  BROADCAST_PRESETS,
  type BroadcastPresetId,
  evaluateBroadcast,
  formatShape,
  getPreset,
} from "./broadcast-math";
import { FigureChoice, FigureNumber, FigureNumbers, FigureReadout } from "./controls";
import type { InteractiveFigureProps } from "./registry";

const CHART = { width: 480, height: 222, colWidth: 68, colStep: 86, rightColX: 390, labelX: 196 };

const PRESET_OPTIONS: readonly { value: BroadcastPresetId; label: string }[] = BROADCAST_PRESETS.map(
  (preset) => ({ value: preset.id, label: preset.label }),
);

const colX = (index: number, rank: number) => CHART.rightColX - (rank - 1 - index) * CHART.colStep;

function formatBoxText(size: number, label: string, implicit: boolean): string {
  if (implicit) return "1";
  if (label !== "1" && label !== String(size)) return `${size} (${label})`;
  return String(size);
}

/**
 * `broadcast-align`: right-aligned broadcasting and `None` axis insertion.
 * Shows how NumPy/PyTorch/JAX/MLX line shapes up from the right, left-pad
 * missing axes with implicit 1s, stretch size-1 axes, and silently succeed
 * on the wrong axis whenever two semantically different axes share a size.
 */
export default function BroadcastAlign({ label }: InteractiveFigureProps) {
  const [presetId, setPresetId] = useState<BroadcastPresetId>("scale_rows");
  const [optionId, setOptionId] = useState<string>(getPreset("scale_rows").defaultOptionId);

  const preset = getPreset(presetId);
  const evaluation = evaluateBroadcast(presetId, optionId);
  const { option, axes, outShape, outcome } = evaluation;
  const rank = axes.length;

  const handlePresetChange = (next: BroadcastPresetId) => {
    setPresetId(next);
    setOptionId(getPreset(next).defaultOptionId);
  };

  const alignmentOptions = preset.options.map((item) => ({ value: item.id, label: item.label }));
  const firstX = colX(0, rank);
  const lastX = colX(rank - 1, rank) + CHART.colWidth;

  return (
    <>
      <FigureDrawing label={label}>
        <svg
          viewBox={`0 0 ${CHART.width} ${CHART.height}`}
          style={{ maxWidth: "var(--container-measure)" }}
          aria-hidden="true"
        >
          {/* Right-alignment cue and column headers */}
          <text
            x={CHART.labelX}
            y={14}
            textAnchor="end"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-sans)",
              fontSize: cappedFontSize(9.5),
              fill: "var(--figure-muted)",
            }}
          >
            aligned from right →
          </text>
          {axes.map((axis) => {
            const cx = colX(axis.index, rank) + CHART.colWidth / 2;
            return (
              <g key={axis.index}>
                <text
                  x={cx}
                  y={14}
                  textAnchor="middle"
                  dominantBaseline="central"
                  style={{
                    fontFamily: "var(--figure-mono)",
                    fontSize: cappedFontSize(9.5),
                    fill: "var(--figure-muted)",
                  }}
                >
                  axis {axis.index}
                </text>
                <line
                  x1={cx}
                  y1={24}
                  x2={cx}
                  y2={198}
                  strokeDasharray="2 4"
                  style={{ stroke: "var(--figure-faint)", strokeWidth: 1, fill: "none" }}
                />
              </g>
            );
          })}

          {/* Row A label */}
          <text
            x={CHART.labelX}
            y={41}
            textAnchor="end"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(11),
              fill: "var(--figure-ink)",
            }}
          >
            {option.aExpr}
          </text>
          <text
            x={CHART.labelX}
            y={55}
            textAnchor="end"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(9),
              fill: "var(--figure-muted)",
            }}
          >
            {formatShape(option.aShape)}
          </text>

          {/* Row B label */}
          <text
            x={CHART.labelX}
            y={94}
            textAnchor="end"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(11),
              fill: "var(--figure-ink)",
            }}
          >
            {option.bExpr}
          </text>
          <text
            x={CHART.labelX}
            y={108}
            textAnchor="end"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(9),
              fill: "var(--figure-muted)",
            }}
          >
            {formatShape(option.bShape)}
          </text>

          {/* Result label */}
          <text
            x={CHART.labelX}
            y={178}
            textAnchor="end"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-sans)",
              fontSize: cappedFontSize(11),
              fontWeight: 600,
              fill: "var(--figure-ink)",
            }}
          >
            result
          </text>
          <text
            x={CHART.labelX}
            y={192}
            textAnchor="end"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(9.5),
              fill:
                outcome === "error"
                  ? "var(--fail)"
                  : outcome === "silent_trap"
                    ? "var(--figure-straw)"
                    : "var(--figure-muted)",
            }}
          >
            {outShape ? formatShape(outShape) : "error"}
          </text>

          {/* Horizontal arithmetic rule above result */}
          <line
            x1={firstX - 6}
            y1={156}
            x2={lastX + 6}
            y2={156}
            style={{ stroke: "var(--figure-ink)", strokeWidth: 1.2 }}
          />

          {/* Per-axis cells and connectors */}
          {axes.map((axis) => {
            const x = colX(axis.index, rank);
            const cx = x + CHART.colWidth / 2;
            const isMismatch = axis.status === "mismatch";
            const isTrap = axis.semanticMismatch;
            const isStretch = axis.status === "stretch_a" || axis.status === "stretch_b";

            const aFill = axis.aImplicit
              ? "var(--paper)"
              : isTrap
                ? "var(--figure-attn)"
                : isMismatch
                  ? "var(--fail-subtle)"
                  : axis.status === "match"
                    ? "var(--figure-norm)"
                    : "var(--figure-panel)";
            const aStroke = axis.aImplicit
              ? "var(--figure-faint)"
              : isTrap
                ? "var(--figure-straw)"
                : isMismatch
                  ? "var(--fail)"
                  : axis.status === "stretch_a"
                    ? "var(--figure-accent)"
                    : "var(--figure-ink)";

            const bFill = axis.bImplicit
              ? "var(--paper)"
              : isTrap
                ? "var(--figure-attn)"
                : isMismatch
                  ? "var(--fail-subtle)"
                  : axis.status === "match"
                    ? "var(--figure-norm)"
                    : "var(--figure-panel)";
            const bStroke = axis.bImplicit
              ? "var(--figure-faint)"
              : isTrap
                ? "var(--figure-straw)"
                : isMismatch
                  ? "var(--fail)"
                  : axis.status === "stretch_b"
                    ? "var(--figure-accent)"
                    : "var(--figure-ink)";

            const resFill = isMismatch
              ? "var(--fail-subtle)"
              : isTrap
                ? "var(--figure-attn)"
                : "var(--figure-softmax)";
            const resStroke = isMismatch
              ? "var(--fail)"
              : isTrap
                ? "var(--figure-straw)"
                : "var(--figure-ink)";

            return (
              <g key={axis.index}>
                {/* Row A cell */}
                <rect
                  x={x}
                  y={32}
                  width={CHART.colWidth}
                  height={28}
                  rx={5}
                  strokeDasharray={axis.aImplicit ? "2 3" : axis.status === "stretch_a" ? "4 3" : undefined}
                  style={{
                    fill: aFill,
                    stroke: aStroke,
                    strokeWidth: axis.aImplicit ? 1 : 1.4,
                  }}
                />
                <text
                  x={cx}
                  y={axis.aImplicit ? 43 : 46}
                  textAnchor="middle"
                  dominantBaseline="central"
                  style={{
                    fontFamily: "var(--figure-mono)",
                    fontSize: cappedFontSize(11),
                    fill: axis.aImplicit ? "var(--figure-faint)" : "var(--figure-ink)",
                  }}
                >
                  {formatBoxText(axis.aSize, axis.aLabel, axis.aImplicit)}
                </text>
                {axis.aImplicit ? (
                  <text
                    x={cx}
                    y={54}
                    textAnchor="middle"
                    dominantBaseline="central"
                    style={{
                      fontFamily: "var(--figure-sans)",
                      fontSize: cappedFontSize(7.5),
                      fill: "var(--figure-faint)",
                    }}
                  >
                    pad
                  </text>
                ) : null}

                {/* Row B cell */}
                <rect
                  x={x}
                  y={85}
                  width={CHART.colWidth}
                  height={28}
                  rx={5}
                  strokeDasharray={axis.bImplicit ? "2 3" : axis.status === "stretch_b" ? "4 3" : undefined}
                  style={{
                    fill: bFill,
                    stroke: bStroke,
                    strokeWidth: axis.bImplicit ? 1 : 1.4,
                  }}
                />
                <text
                  x={cx}
                  y={axis.bImplicit ? 96 : 99}
                  textAnchor="middle"
                  dominantBaseline="central"
                  style={{
                    fontFamily: "var(--figure-mono)",
                    fontSize: cappedFontSize(11),
                    fill: axis.bImplicit ? "var(--figure-faint)" : "var(--figure-ink)",
                  }}
                >
                  {formatBoxText(axis.bSize, axis.bLabel, axis.bImplicit)}
                </text>
                {axis.bImplicit ? (
                  <text
                    x={cx}
                    y={107}
                    textAnchor="middle"
                    dominantBaseline="central"
                    style={{
                      fontFamily: "var(--figure-sans)",
                      fontSize: cappedFontSize(7.5),
                      fill: "var(--figure-faint)",
                    }}
                  >
                    pad
                  </text>
                ) : null}

                {/* Connector verdict between Row B and Result */}
                {isStretch ? (
                  <g>
                    <line
                      x1={cx}
                      y1={116}
                      x2={cx}
                      y2={148}
                      style={{ stroke: "var(--figure-accent)", strokeWidth: 1.5 }}
                    />
                    <polygon
                      points={`${cx},152 ${cx - 3.5},145 ${cx + 3.5},145`}
                      style={{ fill: "var(--figure-accent)" }}
                    />
                    <rect
                      x={cx - 24}
                      y={124}
                      width={48}
                      height={15}
                      rx={3}
                      style={{ fill: "var(--paper)" }}
                    />
                    <text
                      x={cx}
                      y={132}
                      textAnchor="middle"
                      dominantBaseline="central"
                      style={{
                        fontFamily: "var(--figure-mono)",
                        fontSize: cappedFontSize(9.5),
                        fontWeight: 600,
                        fill: "var(--figure-accent)",
                      }}
                    >
                      1 → {axis.outSize}
                    </text>
                  </g>
                ) : null}

                {isMismatch ? (
                  <g>
                    <rect
                      x={x - 2}
                      y={123}
                      width={CHART.colWidth + 4}
                      height={18}
                      rx={3}
                      style={{ fill: "var(--fail-subtle)", stroke: "var(--fail)", strokeWidth: 1 }}
                    />
                    <text
                      x={cx}
                      y={132}
                      textAnchor="middle"
                      dominantBaseline="central"
                      style={{
                        fontFamily: "var(--figure-mono)",
                        fontSize: cappedFontSize(9.5),
                        fontWeight: 600,
                        fill: "var(--fail)",
                      }}
                    >
                      ✗ {axis.aSize} ≠ {axis.bSize}
                    </text>
                  </g>
                ) : null}

                {axis.status === "match" && !isTrap ? (
                  <text
                    x={cx}
                    y={134}
                    textAnchor="middle"
                    dominantBaseline="central"
                    style={{
                      fontFamily: "var(--figure-mono)",
                      fontSize: cappedFontSize(9.5),
                      fill: "var(--figure-muted)",
                    }}
                  >
                    = match
                  </text>
                ) : null}

                {isTrap ? (
                  <g>
                    <rect
                      x={x - 5}
                      y={123}
                      width={CHART.colWidth + 10}
                      height={18}
                      rx={3}
                      style={{
                        fill: "var(--figure-attn)",
                        stroke: "var(--figure-straw)",
                        strokeWidth: 1.2,
                      }}
                    />
                    <text
                      x={cx}
                      y={132}
                      textAnchor="middle"
                      dominantBaseline="central"
                      style={{
                        fontFamily: "var(--figure-sans)",
                        fontSize: cappedFontSize(9),
                        fontWeight: 600,
                        fill: "var(--figure-ink)",
                      }}
                    >
                      ! {axis.bLabel} meets {axis.aLabel}
                    </text>
                  </g>
                ) : null}

                {/* Result cell */}
                <rect
                  x={x}
                  y={166}
                  width={CHART.colWidth}
                  height={30}
                  rx={5}
                  strokeDasharray={isMismatch ? "4 3" : undefined}
                  style={{
                    fill: resFill,
                    stroke: resStroke,
                    strokeWidth: isTrap || isMismatch ? 1.6 : 1.4,
                  }}
                />
                <text
                  x={cx}
                  y={181}
                  textAnchor="middle"
                  dominantBaseline="central"
                  style={{
                    fontFamily: "var(--figure-mono)",
                    fontSize: cappedFontSize(11.5),
                    fontWeight: 600,
                    fill: isMismatch ? "var(--fail)" : "var(--figure-ink)",
                  }}
                >
                  {axis.outSize === null ? "err" : String(axis.outSize)}
                </text>
                {isTrap ? (
                  <text
                    x={cx}
                    y={210}
                    textAnchor="middle"
                    dominantBaseline="central"
                    style={{
                      fontFamily: "var(--figure-sans)",
                      fontSize: cappedFontSize(9),
                      fontWeight: 600,
                      fill: "var(--figure-straw)",
                    }}
                  >
                    wrong axis (silent)
                  </text>
                ) : null}
              </g>
            );
          })}
        </svg>
      </FigureDrawing>
      <FigureChoice
        name="Preset"
        label="Broadcasting scenario"
        value={presetId}
        options={PRESET_OPTIONS}
        onChange={handlePresetChange}
      />
      <FigureChoice
        name="Alignment"
        label="Axis insertion with None"
        value={option.id}
        options={alignmentOptions}
        onChange={setOptionId}
      />
      <FigureNumbers>
        <FigureNumber name="Result shape">{outShape ? formatShape(outShape) : "error"}</FigureNumber>
        <FigureNumber name="Status">{evaluation.statusText}</FigureNumber>
      </FigureNumbers>
      <FigureReadout>{evaluation.detailText}</FigureReadout>
    </>
  );
}
