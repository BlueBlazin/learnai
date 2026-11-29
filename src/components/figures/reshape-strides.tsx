import { useState } from "react";
import { FigureDrawing } from "@/components/prose/figure";
import { cappedFontSize } from "@/components/prose/figure-text";
import { FigureChoice, FigureNumber, FigureNumbers, FigureReadout } from "./controls";
import type { InteractiveFigureProps } from "./registry";
import {
  computeReshape,
  FLAT_MEMORY,
  geometricPatchOf,
  isContiguousRun,
  type ReshapeModeId,
  SOURCE_IMAGE,
} from "./reshape-math";

const CHART = { width: 480, height: 256 };

const MODE_OPTIONS: readonly { value: ReshapeModeId; label: string }[] = [
  { value: "original", label: "Original" },
  { value: "naive_reshape", label: "Naive reshape" },
  { value: "patchify", label: "Patchify" },
  { value: "transpose", label: "Transpose (0, 1)" },
];

const ROW_OPTIONS: readonly { value: "0" | "1" | "2" | "3"; label: string }[] = [
  { value: "0", label: "row 0" },
  { value: "1", label: "row 1" },
  { value: "2", label: "row 2" },
  { value: "3", label: "row 3" },
];

/** Four role colors for the four geometric 2x2 quadrants of the 4x4 image. */
const PATCH_FILLS = [
  "var(--figure-attn)",
  "var(--figure-mlp)",
  "var(--figure-norm)",
  "var(--figure-softmax)",
] as const;

const patchFill = (value: number) => PATCH_FILLS[geometricPatchOf(value)] ?? "var(--figure-panel)";

/** Grid coordinates for the 4x4 source image (extra 4px gap between the 2x2 patches). */
const srcCellX = (c: number) => 24 + c * 32 + (c >= 2 ? 4 : 0);
const srcCellY = (r: number) => 28 + r * 30 + (r >= 2 ? 4 : 0);

/** Grid coordinates for the 4x4 output rows. */
const outCellX = (c: number) => 256 + c * 34;
const outRowY = (r: number) => 28 + r * 31;

/** Strip coordinates for 1D flat memory addresses 0..15. */
const memCellX = (i: number) => 20 + i * 27.6;

/**
 * `reshape-strides`: row-major flat memory order under `reshape` vs `transpose`
 * on a 4x4 image `0..15` partitioned into four 2x2 geometric patches.
 * Hovering or selecting any output row highlights both its spatial footprint on
 * the 4x4 grid and the exact addresses it pulls from the 1D flat memory strip.
 */
export default function ReshapeStrides({ label }: InteractiveFigureProps) {
  const [mode, setMode] = useState<ReshapeModeId>("naive_reshape");
  const [selectedRow, setSelectedRow] = useState<number>(0);

  const result = computeReshape(mode);
  const activeValues = result.outputRows[selectedRow] ?? [];
  const activeSet = new Set(activeValues);
  const activeContiguous = isContiguousRun(activeValues);

  return (
    <>
      <FigureDrawing label={label}>
        <svg
          viewBox={`0 0 ${CHART.width} ${CHART.height}`}
          style={{ maxWidth: "var(--container-measure)" }}
          aria-hidden="true"
        >
          {/* Top-left: 4x4 source image x */}
          <text
            x={90}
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
            x (4, 4), 2×2 patches
          </text>
          {/* Quadrant divider guides */}
          <line
            x1={88}
            y1={26}
            x2={88}
            y2={150}
            strokeDasharray="2 3"
            style={{ stroke: "var(--figure-faint)", strokeWidth: 1 }}
          />
          <line
            x1={22}
            y1={88}
            x2={158}
            y2={88}
            strokeDasharray="2 3"
            style={{ stroke: "var(--figure-faint)", strokeWidth: 1 }}
          />
          {SOURCE_IMAGE.map((row, r) =>
            row.map((val, c) => {
              const x = srcCellX(c);
              const y = srcCellY(r);
              const isSelected = activeSet.has(val);
              return (
                <g key={`src-${val}`} style={{ opacity: isSelected ? 1 : 0.4 }}>
                  <rect
                    x={x}
                    y={y}
                    width={28}
                    height={26}
                    rx={4}
                    style={{
                      fill: patchFill(val),
                      stroke: isSelected ? "var(--figure-accent)" : "var(--figure-ink)",
                      strokeWidth: isSelected ? 2 : 0.9,
                    }}
                  />
                  <text
                    x={x + 14}
                    y={y + 13}
                    textAnchor="middle"
                    dominantBaseline="central"
                    style={{
                      fontFamily: "var(--figure-mono)",
                      fontSize: cappedFontSize(10.5),
                      fontWeight: isSelected ? 700 : 400,
                      fill: "var(--figure-ink)",
                    }}
                  >
                    {val}
                  </text>
                </g>
              );
            }),
          )}

          {/* Middle arrow between 4x4 grid and output rows */}
          <g>
            <line
              x1={170}
              y1={88}
              x2={208}
              y2={88}
              style={{ stroke: "var(--figure-muted)", strokeWidth: 1.4 }}
            />
            <polygon points="214,88 206,84.5 206,91.5" style={{ fill: "var(--figure-muted)" }} />
            <text
              x={192}
              y={75}
              textAnchor="middle"
              dominantBaseline="central"
              style={{
                fontFamily: "var(--figure-sans)",
                fontSize: cappedFontSize(8.8),
                fill: result.preservesFlatOrder ? "var(--figure-muted)" : "var(--figure-accent)",
              }}
            >
              {result.preservesFlatOrder ? "same order" : "reorders"}
            </text>
          </g>

          {/* Top-right: 4x4 output rows */}
          <text
            x={338}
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
            output (4, 4) — hover or click row
          </text>
          {result.outputRows.map((row, r) => {
            const y = outRowY(r);
            const isSelected = r === selectedRow;
            const tag = result.rowTag(r);
            const isMixed = tag === "mixed";
            const selectRow = () => setSelectedRow(r);
            return (
              // biome-ignore lint/a11y/useSemanticElements: SVG <g> cannot be an HTML <button>.
              <g
                // biome-ignore lint/suspicious/noArrayIndexKey: fixed 4 output rows.
                key={r}
                role="button"
                tabIndex={0}
                style={{ cursor: "pointer" }}
                onMouseEnter={selectRow}
                onClick={selectRow}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    selectRow();
                  }
                }}
              >
                {isSelected ? (
                  <rect
                    x={252}
                    y={y - 2.5}
                    width={140}
                    height={31}
                    rx={6}
                    style={{ fill: "none", stroke: "var(--figure-accent)", strokeWidth: 1.7 }}
                  />
                ) : null}
                <text
                  x={245}
                  y={y + 13}
                  textAnchor="end"
                  dominantBaseline="central"
                  style={{
                    fontFamily: "var(--figure-mono)",
                    fontSize: cappedFontSize(9.5),
                    fontWeight: isSelected ? 700 : 400,
                    fill: isSelected ? "var(--figure-accent)" : "var(--figure-muted)",
                  }}
                >
                  r{r}
                </text>
                {row.map((val, c) => {
                  const x = outCellX(c);
                  return (
                    <g key={`out-${val}`} style={{ opacity: isSelected ? 1 : 0.72 }}>
                      <rect
                        x={x}
                        y={y}
                        width={30}
                        height={26}
                        rx={4}
                        style={{
                          fill: patchFill(val),
                          stroke: "var(--figure-ink)",
                          strokeWidth: isSelected ? 1.2 : 0.85,
                        }}
                      />
                      <text
                        x={x + 15}
                        y={y + 13}
                        textAnchor="middle"
                        dominantBaseline="central"
                        style={{
                          fontFamily: "var(--figure-mono)",
                          fontSize: cappedFontSize(10.5),
                          fontWeight: isSelected ? 700 : 400,
                          fill: "var(--figure-ink)",
                        }}
                      >
                        {val}
                      </text>
                    </g>
                  );
                })}
                <text
                  x={400}
                  y={y + 13}
                  textAnchor="start"
                  dominantBaseline="central"
                  style={{
                    fontFamily: "var(--figure-sans)",
                    fontSize: cappedFontSize(9),
                    fontWeight: isSelected || isMixed ? 600 : 400,
                    fill: isMixed
                      ? "var(--figure-straw)"
                      : result.allRowsPurePatches
                        ? "var(--figure-ink)"
                        : "var(--figure-muted)",
                  }}
                >
                  {tag}
                </text>
              </g>
            );
          })}

          {/* Bottom: 1D flat memory strip 0..15 */}
          <text
            x={20}
            y={175}
            textAnchor="start"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-sans)",
              fontSize: cappedFontSize(9.5),
              fontWeight: 600,
              fill: "var(--figure-ink)",
            }}
          >
            1D flat memory (row-major storage)
          </text>
          <text
            x={460}
            y={175}
            textAnchor="end"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-sans)",
              fontSize: cappedFontSize(9),
              fontWeight: 600,
              fill: activeContiguous ? "var(--figure-muted)" : "var(--figure-accent)",
            }}
          >
            {activeContiguous
              ? `row ${selectedRow}: contiguous slice`
              : `row ${selectedRow}: non-contiguous jumps`}
          </text>
          {FLAT_MEMORY.map((addr) => {
            const x = memCellX(addr);
            const isSelected = activeSet.has(addr);
            const orderInRow = activeValues.indexOf(addr);
            return (
              <g key={`mem-${addr}`}>
                <rect
                  x={x}
                  y={188}
                  width={25}
                  height={26}
                  rx={3}
                  style={{
                    fill: patchFill(addr),
                    stroke: isSelected ? "var(--figure-accent)" : "var(--figure-ink)",
                    strokeWidth: isSelected ? 2 : 0.8,
                    opacity: isSelected ? 1 : 0.35,
                  }}
                />
                <text
                  x={x + 12.5}
                  y={201}
                  textAnchor="middle"
                  dominantBaseline="central"
                  style={{
                    fontFamily: "var(--figure-mono)",
                    fontSize: cappedFontSize(9.5),
                    fontWeight: isSelected ? 700 : 400,
                    fill: "var(--figure-ink)",
                    opacity: isSelected ? 1 : 0.55,
                  }}
                >
                  {addr}
                </text>
                {isSelected ? (
                  <circle cx={x + 12.5} cy={222} r={2.5} style={{ fill: "var(--figure-accent)" }} />
                ) : null}
                {isSelected && orderInRow >= 0 ? (
                  <text
                    x={x + 12.5}
                    y={234}
                    textAnchor="middle"
                    dominantBaseline="central"
                    style={{
                      fontFamily: "var(--figure-mono)",
                      fontSize: cappedFontSize(8),
                      fontWeight: 600,
                      fill: "var(--figure-accent)",
                    }}
                  >
                    #{orderInRow}
                  </text>
                ) : null}
              </g>
            );
          })}
          <text
            x={CHART.width / 2}
            y={249}
            textAnchor="middle"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(9.5),
              fill: "var(--figure-muted)",
            }}
          >
            {result.expression}
          </text>
        </svg>
      </FigureDrawing>
      <FigureChoice
        name="Operation"
        label="Reshape or transpose operation"
        value={mode}
        options={MODE_OPTIONS}
        onChange={setMode}
      />
      <FigureChoice
        name="Inspect"
        label="Output row to highlight"
        value={String(selectedRow) as "0" | "1" | "2" | "3"}
        options={ROW_OPTIONS}
        onChange={(next) => setSelectedRow(Number(next))}
      />
      <FigureNumbers>
        <FigureNumber name={`Row ${selectedRow}`}>[{activeValues.join(", ")}]</FigureNumber>
        <FigureNumber name="Flat order">
          {result.preservesFlatOrder ? "unchanged (0..15)" : "reordered"}
        </FigureNumber>
        <FigureNumber name="2×2 patches">
          {result.allRowsPurePatches ? "intact (pure)" : "split across rows"}
        </FigureNumber>
      </FigureNumbers>
      <FigureReadout>{result.note}</FigureReadout>
    </>
  );
}
