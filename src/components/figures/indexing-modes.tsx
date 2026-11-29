import { useState } from "react";
import { FigureDrawing } from "@/components/prose/figure";
import { cappedFontSize } from "@/components/prose/figure-text";
import { formatShape } from "./broadcast-math";
import { FigureChoice, FigureNumber, FigureNumbers } from "./controls";
import {
  computeIndexing,
  formatCoordValue,
  formatIndexFormula,
  type IndexingModeId,
  SOURCE_MATRIX,
  sourceReadCounts,
} from "./indexing-math";
import type { InteractiveFigureProps } from "./registry";

const CHART = { width: 480, height: 196 };

const MODES: readonly { value: IndexingModeId; label: string }[] = [
  { value: "paired", label: "Paired" },
  { value: "outer", label: "Outer / Block" },
  { value: "slice", label: "Slice + index" },
  { value: "per_row", label: "Per-row" },
];

const SRC = { left: 26, top: 44, cellW: 28, cellH: 28, gap: 4 };
const MID = { left: 190, centerY: 96, cellW: 54, cellH: 28, gap: 6 };
const OUT = { left: 360, centerY: 96, cellW: 42, cellH: 28, gap: 6 };

/**
 * `indexing-modes`: contrasting cases for multi-axis advanced indexing on a
 * fixed 3x4 matrix `x[i, j] = 10*i + j`. Hovering or clicking any output cell
 * traces its broadcast `(i, j)` pair back to the exact source entry in `x`.
 */
export default function IndexingModes({ label }: InteractiveFigureProps) {
  const [mode, setMode] = useState<IndexingModeId>("outer");
  const [selected, setSelected] = useState<{ row: number; col: number }>({ row: 0, col: 0 });

  const spec = computeIndexing(mode);
  const counts = sourceReadCounts(spec);

  const clampedRow = Math.min(selected.row, spec.grid.length - 1);
  const activeRow = spec.grid[clampedRow] ?? spec.grid[0] ?? [];
  const clampedCol = Math.min(selected.col, activeRow.length - 1);
  const activeCell = activeRow[clampedCol] ?? { outRow: 0, outCol: 0, srcRow: 0, srcCol: 0, value: 0 };

  const numRows = spec.grid.length;
  const gridHeight = numRows * MID.cellH + (numRows - 1) * MID.gap;
  const gridTop = MID.centerY - gridHeight / 2;

  const handleModeChange = (next: IndexingModeId) => {
    setMode(next);
    setSelected({ row: 0, col: 0 });
  };

  return (
    <>
      <FigureDrawing label={label}>
        <svg
          viewBox={`0 0 ${CHART.width} ${CHART.height}`}
          style={{ maxWidth: "var(--container-measure)" }}
          aria-hidden="true"
        >
          {/* Left panel: source 3x4 matrix x */}
          <text
            x={SRC.left + (4 * SRC.cellW + 3 * SRC.gap) / 2}
            y={14}
            textAnchor="middle"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(10.5),
              fontWeight: 600,
              fill: "var(--figure-ink)",
            }}
          >
            x (3, 4)
          </text>
          {[0, 1, 2, 3].map((c) => (
            <text
              key={c}
              x={SRC.left + c * (SRC.cellW + SRC.gap) + SRC.cellW / 2}
              y={32}
              textAnchor="middle"
              dominantBaseline="central"
              style={{
                fontFamily: "var(--figure-mono)",
                fontSize: cappedFontSize(9),
                fill: "var(--figure-muted)",
              }}
            >
              {c}
            </text>
          ))}
          {SOURCE_MATRIX.map((row, r) => (
            // biome-ignore lint/suspicious/noArrayIndexKey: fixed 3x4 source matrix.
            <g key={r}>
              <text
                x={SRC.left - 10}
                y={SRC.top + r * (SRC.cellH + SRC.gap) + SRC.cellH / 2}
                textAnchor="end"
                dominantBaseline="central"
                style={{
                  fontFamily: "var(--figure-mono)",
                  fontSize: cappedFontSize(9),
                  fill: "var(--figure-muted)",
                }}
              >
                {r}
              </text>
              {row.map((val, c) => {
                const x = SRC.left + c * (SRC.cellW + SRC.gap);
                const y = SRC.top + r * (SRC.cellH + SRC.gap);
                const readCount = counts[r]?.[c] ?? 0;
                const isActive = r === activeCell.srcRow && c === activeCell.srcCol;
                return (
                  // biome-ignore lint/suspicious/noArrayIndexKey: fixed 3x4 source matrix.
                  <g key={c}>
                    <rect
                      x={x}
                      y={y}
                      width={SRC.cellW}
                      height={SRC.cellH}
                      rx={4}
                      style={{
                        fill: isActive
                          ? "var(--figure-mlp)"
                          : readCount > 0
                            ? "var(--figure-attn)"
                            : "var(--figure-panel)",
                        stroke: isActive
                          ? "var(--figure-accent)"
                          : readCount > 0
                            ? "var(--figure-ink)"
                            : "var(--border)",
                        strokeWidth: isActive ? 2.2 : 1,
                      }}
                    />
                    <text
                      x={x + SRC.cellW / 2}
                      y={y + SRC.cellH / 2}
                      textAnchor="middle"
                      dominantBaseline="central"
                      style={{
                        fontFamily: "var(--figure-mono)",
                        fontSize: cappedFontSize(10.5),
                        fontWeight: isActive ? 700 : 400,
                        fill: readCount > 0 || isActive ? "var(--figure-ink)" : "var(--figure-muted)",
                      }}
                    >
                      {formatCoordValue(val)}
                    </text>
                    {readCount > 1 ? (
                      <text
                        x={x + SRC.cellW - 2}
                        y={y + 6.5}
                        textAnchor="end"
                        dominantBaseline="central"
                        style={{
                          fontFamily: "var(--figure-mono)",
                          fontSize: cappedFontSize(7),
                          fontWeight: 700,
                          fill: "var(--figure-accent)",
                        }}
                      >
                        ×{readCount}
                      </text>
                    ) : null}
                  </g>
                );
              })}
            </g>
          ))}

          {/* Arrow: x -> broadcast (i, j) */}
          <g>
            <line
              x1={158}
              y1={96}
              x2={178}
              y2={96}
              style={{ stroke: "var(--figure-muted)", strokeWidth: 1.3 }}
            />
            <polygon points="183,96 176,92.5 176,99.5" style={{ fill: "var(--figure-muted)" }} />
          </g>

          {/* Middle panel: broadcast (i, j) pairs */}
          <text
            x={MID.left + MID.cellW + MID.gap / 2}
            y={14}
            textAnchor="middle"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-sans)",
              fontSize: cappedFontSize(10.5),
              fontWeight: 600,
              fill: "var(--figure-ink)",
            }}
          >
            broadcast (i, j)
          </text>
          <text
            x={MID.left + MID.cellW + MID.gap / 2}
            y={29}
            textAnchor="middle"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(8.8),
              fill: "var(--figure-muted)",
            }}
          >
            {spec.iShape} &amp; {spec.jShape}
          </text>
          {spec.grid.map((row) =>
            row.map((cell) => {
              const x = MID.left + cell.outCol * (MID.cellW + MID.gap);
              const y = gridTop + cell.outRow * (MID.cellH + MID.gap);
              const isActive = cell.outRow === clampedRow && cell.outCol === clampedCol;
              const selectCell = () => setSelected({ row: cell.outRow, col: cell.outCol });
              return (
                // biome-ignore lint/a11y/useSemanticElements: SVG <g> cannot be an HTML <button>.
                <g
                  key={`mid-${cell.outRow}-${cell.outCol}`}
                  role="button"
                  tabIndex={0}
                  style={{ cursor: "pointer" }}
                  onMouseEnter={selectCell}
                  onClick={selectCell}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      selectCell();
                    }
                  }}
                >
                  <rect
                    x={x}
                    y={y}
                    width={MID.cellW}
                    height={MID.cellH}
                    rx={4}
                    strokeDasharray={isActive ? undefined : "3 2"}
                    style={{
                      fill: isActive ? "var(--figure-mlp)" : "var(--figure-panel)",
                      stroke: isActive ? "var(--figure-accent)" : "var(--figure-muted)",
                      strokeWidth: isActive ? 2.2 : 1,
                    }}
                  />
                  <text
                    x={x + MID.cellW / 2}
                    y={y + MID.cellH / 2}
                    textAnchor="middle"
                    dominantBaseline="central"
                    style={{
                      fontFamily: "var(--figure-mono)",
                      fontSize: cappedFontSize(10),
                      fontWeight: isActive ? 700 : 400,
                      fill: "var(--figure-ink)",
                    }}
                  >
                    ({cell.srcRow}, {cell.srcCol})
                  </text>
                </g>
              );
            }),
          )}

          {/* Arrow: broadcast (i, j) -> out */}
          <g>
            <line
              x1={314}
              y1={96}
              x2={344}
              y2={96}
              style={{ stroke: "var(--figure-accent)", strokeWidth: 1.4 }}
            />
            <polygon points="349,96 342,92.5 342,99.5" style={{ fill: "var(--figure-accent)" }} />
          </g>

          {/* Right panel: output tensor */}
          <text
            x={OUT.left + OUT.cellW + OUT.gap / 2}
            y={14}
            textAnchor="middle"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(10.5),
              fontWeight: 600,
              fill: "var(--figure-ink)",
            }}
          >
            out {formatShape(spec.outShape)}
          </text>
          <text
            x={OUT.left + OUT.cellW + OUT.gap / 2}
            y={29}
            textAnchor="middle"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-sans)",
              fontSize: cappedFontSize(8.8),
              fill: "var(--figure-muted)",
            }}
          >
            hover or click cell
          </text>
          {spec.grid.map((row) =>
            row.map((cell) => {
              const x = OUT.left + cell.outCol * (OUT.cellW + OUT.gap);
              const y = gridTop + cell.outRow * (OUT.cellH + OUT.gap);
              const isActive = cell.outRow === clampedRow && cell.outCol === clampedCol;
              const selectCell = () => setSelected({ row: cell.outRow, col: cell.outCol });
              return (
                // biome-ignore lint/a11y/useSemanticElements: SVG <g> cannot be an HTML <button>.
                <g
                  key={`out-${cell.outRow}-${cell.outCol}`}
                  role="button"
                  tabIndex={0}
                  style={{ cursor: "pointer" }}
                  onMouseEnter={selectCell}
                  onClick={selectCell}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      selectCell();
                    }
                  }}
                >
                  <rect
                    x={x}
                    y={y}
                    width={OUT.cellW}
                    height={OUT.cellH}
                    rx={4}
                    style={{
                      fill: isActive ? "var(--figure-mlp)" : "var(--figure-softmax)",
                      stroke: isActive ? "var(--figure-accent)" : "var(--figure-ink)",
                      strokeWidth: isActive ? 2.2 : 1.2,
                    }}
                  />
                  <text
                    x={x + OUT.cellW / 2}
                    y={y + OUT.cellH / 2}
                    textAnchor="middle"
                    dominantBaseline="central"
                    style={{
                      fontFamily: "var(--figure-mono)",
                      fontSize: cappedFontSize(11),
                      fontWeight: isActive ? 700 : 500,
                      fill: "var(--figure-ink)",
                    }}
                  >
                    {formatCoordValue(cell.value)}
                  </text>
                </g>
              );
            }),
          )}

          {/* Bottom expression bar */}
          <text
            x={CHART.width / 2}
            y={178}
            textAnchor="middle"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(10.5),
              fill: "var(--figure-muted)",
            }}
          >
            {spec.expression}
          </text>
        </svg>
      </FigureDrawing>
      <FigureChoice
        name="Mode"
        label="Indexing mode"
        value={mode}
        options={MODES}
        onChange={handleModeChange}
      />
      <FigureNumbers>
        <FigureNumber name="i shape">{spec.iShape}</FigureNumber>
        <FigureNumber name="j shape">{spec.jShape}</FigureNumber>
        <FigureNumber name="Output shape">{formatShape(spec.outShape)}</FigureNumber>
        <FigureNumber name="Active">{formatIndexFormula(spec, activeCell)}</FigureNumber>
      </FigureNumbers>
    </>
  );
}
