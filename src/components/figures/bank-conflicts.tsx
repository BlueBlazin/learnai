import { useMemo, useState } from "react";
import { FigureDrawing } from "@/components/prose/figure";
import { cappedFontSize } from "@/components/prose/figure-text";
import {
  type AccessMode,
  analyzeBankAccess,
  NUM_BANKS,
  PREVIEW_DIM,
  TARGET_INDEX,
  type TileLayout,
} from "./bank-conflicts-math";
import { FigureChoice, FigureNumber, FigureNumbers, FigureReadout } from "./controls";
import type { InteractiveFigureProps } from "./registry";

const CHART = { width: 480, height: 292 };
const GRID = { x: 28, y: 34, cellW: 24, cellH: 16, gap: 2 };
const BARS = { left: 28, right: 468, top: 206, bottom: 266, oneWayHeight: 12 };

const LAYOUT_OPTIONS = [
  { value: "naive", label: "Naive (stride 32)" },
  { value: "padded", label: "+1 Padded (stride 33)" },
  { value: "swizzle", label: "XOR Swizzle<5,0,5>" },
] as const;

const ACCESS_OPTIONS = [
  { value: "row", label: "Row read" },
  { value: "col", label: "Column read" },
] as const;

const BANK_TICKS = new Set([0, 4, 8, 12, 16, 20, 24, 28, 31]);
const PREVIEW_COLS = [0, 1, 2, 3, 4, 5, 6, 7] as const;

function barHeightForHits(hits: number): number {
  if (hits <= 0) return 0;
  if (hits === 1) return BARS.oneWayHeight;
  const extraHeight = BARS.bottom - BARS.top - BARS.oneWayHeight;
  return BARS.oneWayHeight + ((hits - 1) / (NUM_BANKS - 1)) * extraHeight;
}

/**
 * `bank-conflicts`: 32-bank shared-memory tile layout and warp bank-conflict
 * histogram comparing naive stride-32, +1 padded stride-33, and CUTLASS
 * `Swizzle<5, 0, 5>` under row reads and column reads.
 */
export default function BankConflicts({ label }: InteractiveFigureProps) {
  const [layout, setLayout] = useState<TileLayout>("naive");
  const [access, setAccess] = useState<AccessMode>("col");

  const analysis = useMemo(() => analyzeBankAccess(layout, access, TARGET_INDEX), [layout, access]);
  const hasConflict = analysis.ways > 1;
  const gridWidth = PREVIEW_DIM * (GRID.cellW + GRID.gap) - GRID.gap;
  const gridHeight = PREVIEW_DIM * (GRID.cellH + GRID.gap) - GRID.gap;
  const barStep = (BARS.right - BARS.left) / NUM_BANKS;
  const barWidth = Math.max(6, barStep - 3.5);

  let summaryNote: string;
  if (layout === "naive" && access === "col") {
    summaryNote =
      "Every lane in column 1 lands on bank 1 (32*r + 1 mod 32 = 1), serializing one warp load into 32 sequential shared-memory cycles.";
  } else if (layout === "naive" && access === "row") {
    summaryNote =
      "Row 1 spreads lanes 0..31 across banks 0..31 with 1-way access, and row 1 begins at byte 128 (16-byte aligned).";
  } else if (layout === "padded") {
    summaryNote =
      "Stride 33 shifts each row by +1 bank so both row and column reads are 1-way, but costs 32 extra words and puts row 1 at byte 132 (breaking 16-byte vec4/TMA alignment).";
  } else {
    summaryNote =
      "XOR Swizzle<5,0,5> permutes column bits with row bits for 1-way row and column reads with 0 padding words and 128-byte rows (raise M to 2 for 16-byte vec4 atoms).";
  }

  return (
    <>
      <FigureDrawing label={label}>
        <svg
          viewBox={`0 0 ${CHART.width} ${CHART.height}`}
          style={{ maxWidth: "var(--container-measure)" }}
          aria-hidden="true"
        >
          {/* Header */}
          <text
            x={12}
            y={12}
            textAnchor="start"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-sans)",
              fontSize: cappedFontSize(9.2),
              fontWeight: 600,
              fill: "var(--figure-ink)",
            }}
          >
            tile[32][{analysis.rowStrideWords}] (top-left 8x8 words, cell = bank 0..31)
          </text>
          <text
            x={468}
            y={12}
            textAnchor="end"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(9),
              fontWeight: 700,
              fill: hasConflict ? "var(--figure-straw)" : "var(--figure-accent)",
            }}
          >
            {analysis.ways}-way ({hasConflict ? "conflict" : "conflict-free"})
          </text>

          {/* Column indices */}
          {PREVIEW_COLS.map((col) => (
            <text
              key={`c-${col}`}
              x={GRID.x + col * (GRID.cellW + GRID.gap) + GRID.cellW / 2}
              y={GRID.y - 8}
              textAnchor="middle"
              dominantBaseline="central"
              style={{
                fontFamily: "var(--figure-mono)",
                fontSize: cappedFontSize(7.8),
                fontWeight: access === "col" && col === TARGET_INDEX ? 700 : 400,
                fill:
                  access === "col" && col === TARGET_INDEX
                    ? hasConflict
                      ? "var(--figure-straw)"
                      : "var(--figure-accent)"
                    : "var(--figure-muted)",
              }}
            >
              c{col}
            </text>
          ))}

          {/* Row indices and 8x8 cells */}
          {analysis.previewGrid.map((rowCells) => {
            const row = rowCells[0]?.row ?? 0;
            const cellY = GRID.y + row * (GRID.cellH + GRID.gap);
            const activeRow = access === "row" && row === TARGET_INDEX;
            return (
              <g key={`r-${row}`}>
                <text
                  x={GRID.x - 5}
                  y={cellY + GRID.cellH / 2}
                  textAnchor="end"
                  dominantBaseline="central"
                  style={{
                    fontFamily: "var(--figure-mono)",
                    fontSize: cappedFontSize(7.8),
                    fontWeight: activeRow ? 700 : 400,
                    fill: activeRow ? "var(--figure-accent)" : "var(--figure-muted)",
                  }}
                >
                  r{row}
                </text>
                {rowCells.map((cell) => {
                  const cellX = GRID.x + cell.col * (GRID.cellW + GRID.gap);
                  const fill = cell.active
                    ? hasConflict
                      ? "var(--figure-embed)"
                      : "var(--figure-softmax)"
                    : "var(--figure-panel)";
                  const stroke = cell.active
                    ? hasConflict
                      ? "var(--figure-straw)"
                      : "var(--figure-accent)"
                    : "var(--figure-faint)";
                  return (
                    <g key={`${cell.row}-${cell.col}`}>
                      <rect
                        x={cellX}
                        y={cellY}
                        width={GRID.cellW}
                        height={GRID.cellH}
                        rx={2}
                        style={{
                          fill,
                          stroke,
                          strokeWidth: cell.active ? 1.4 : 0.75,
                          strokeOpacity: cell.active ? 1 : 0.45,
                        }}
                      />
                      <text
                        x={cellX + GRID.cellW / 2}
                        y={cellY + GRID.cellH / 2}
                        textAnchor="middle"
                        dominantBaseline="central"
                        style={{
                          fontFamily: "var(--figure-mono)",
                          fontSize: cappedFontSize(8.2),
                          fontWeight: cell.active ? 700 : 400,
                          fill: cell.active ? "var(--figure-ink)" : "var(--figure-muted)",
                        }}
                      >
                        {cell.bank}
                      </text>
                    </g>
                  );
                })}
              </g>
            );
          })}

          {/* Visible +1 padding column strip when stride 33 is active */}
          {layout === "padded" ? (
            <g>
              <rect
                x={GRID.x + gridWidth + 5}
                y={GRID.y}
                width={15}
                height={gridHeight}
                rx={2}
                strokeDasharray="2 2"
                style={{
                  fill: "var(--figure-norm)",
                  fillOpacity: 0.65,
                  stroke: "var(--figure-straw)",
                  strokeWidth: 1,
                }}
              />
              <text
                x={GRID.x + gridWidth + 12.5}
                y={GRID.y + gridHeight / 2}
                textAnchor="middle"
                dominantBaseline="central"
                style={{
                  fontFamily: "var(--figure-mono)",
                  fontSize: cappedFontSize(7.5),
                  fontWeight: 700,
                  fill: "var(--figure-ink)",
                }}
              >
                +1
              </text>
            </g>
          ) : null}

          {/* Right-side warp lane trace panel */}
          <rect
            x={262}
            y={GRID.y}
            width={206}
            height={gridHeight}
            rx={4}
            style={{
              fill: "var(--figure-panel)",
              stroke: "var(--figure-faint)",
              strokeWidth: 0.85,
              strokeOpacity: 0.6,
            }}
          />
          <text
            x={272}
            y={GRID.y + 13}
            textAnchor="start"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(8.8),
              fontWeight: 700,
              fill: "var(--figure-ink)",
            }}
          >
            {analysis.formula}
          </text>
          <text
            x={272}
            y={GRID.y + 27}
            textAnchor="start"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(7.8),
              fill: analysis.row1Aligned16 ? "var(--figure-accent)" : "var(--figure-straw)",
            }}
          >
            row 1 start: {analysis.row1ByteOffset} B ({analysis.row1Aligned16 ? "16 B aligned" : "misaligned"}
            )
          </text>
          <line
            x1={270}
            y1={GRID.y + 37}
            x2={460}
            y2={GRID.y + 37}
            style={{ stroke: "var(--figure-faint)", strokeWidth: 0.75, strokeOpacity: 0.5 }}
          />
          <text
            x={272}
            y={GRID.y + 47}
            textAnchor="start"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-sans)",
              fontSize: cappedFontSize(7.8),
              fill: "var(--figure-muted)",
            }}
          >
            {access === "row" ? "row 1 warp read" : "column 1 warp read"} (lanes 0..5 of 32)
          </text>
          {analysis.lanes.slice(0, 6).map((item, idx) => {
            const rowY = GRID.y + 61 + idx * 13.5;
            return (
              <g key={item.lane}>
                <text
                  x={272}
                  y={rowY}
                  textAnchor="start"
                  dominantBaseline="central"
                  style={{
                    fontFamily: "var(--figure-mono)",
                    fontSize: cappedFontSize(8),
                    fill: "var(--figure-muted)",
                  }}
                >
                  L{item.lane} ({item.row},{item.col}) -&gt; w{item.physWord}
                </text>
                <text
                  x={458}
                  y={rowY}
                  textAnchor="end"
                  dominantBaseline="central"
                  style={{
                    fontFamily: "var(--figure-mono)",
                    fontSize: cappedFontSize(8.2),
                    fontWeight: 700,
                    fill: hasConflict ? "var(--figure-straw)" : "var(--figure-accent)",
                  }}
                >
                  bank {item.bank}
                </text>
              </g>
            );
          })}

          {/* Divider before 32-bank histogram */}
          <line
            x1={12}
            y1={184}
            x2={468}
            y2={184}
            style={{ stroke: "var(--figure-faint)", strokeWidth: 0.75, strokeOpacity: 0.45 }}
          />

          {/* 32-bank hit histogram */}
          <text
            x={12}
            y={195}
            textAnchor="start"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-sans)",
              fontSize: cappedFontSize(8.8),
              fontWeight: 600,
              fill: "var(--figure-ink)",
            }}
          >
            hits per shared-memory bank across 32 warp lanes (banks 0..31)
          </text>

          {/* Reference lines at 1-way and 32-way */}
          <line
            x1={BARS.left}
            y1={BARS.top}
            x2={BARS.right}
            y2={BARS.top}
            strokeDasharray="2 3"
            style={{ stroke: "var(--figure-faint)", strokeWidth: 0.75, strokeOpacity: 0.45 }}
          />
          <text
            x={BARS.left - 5}
            y={BARS.top}
            textAnchor="end"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(7.8),
              fill: "var(--figure-muted)",
            }}
          >
            32
          </text>

          <line
            x1={BARS.left}
            y1={BARS.bottom - BARS.oneWayHeight}
            x2={BARS.right}
            y2={BARS.bottom - BARS.oneWayHeight}
            strokeDasharray="2 3"
            style={{ stroke: "var(--figure-faint)", strokeWidth: 0.75, strokeOpacity: 0.6 }}
          />
          <text
            x={BARS.left - 5}
            y={BARS.bottom - BARS.oneWayHeight}
            textAnchor="end"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(7.8),
              fill: "var(--figure-muted)",
            }}
          >
            1
          </text>

          <line
            x1={BARS.left}
            y1={BARS.bottom}
            x2={BARS.right}
            y2={BARS.bottom}
            style={{ stroke: "var(--figure-ink)", strokeWidth: 1 }}
          />

          {analysis.bankHits.map((hits, bank) => {
            const x = BARS.left + bank * barStep + (barStep - barWidth) / 2;
            const h = barHeightForHits(hits);
            const y = BARS.bottom - h;
            const conflictBar = hits > 1;
            const showTick = BANK_TICKS.has(bank) || (conflictBar && bank === analysis.hottestBank);
            return (
              // biome-ignore lint/suspicious/noArrayIndexKey: fixed 32 hardware banks 0..31.
              <g key={bank}>
                {h > 0 ? (
                  <rect
                    x={x}
                    y={y}
                    width={barWidth}
                    height={h}
                    rx={1.5}
                    style={{
                      fill: conflictBar ? "var(--figure-embed)" : "var(--figure-softmax)",
                      stroke: conflictBar ? "var(--figure-straw)" : "var(--figure-accent)",
                      strokeWidth: conflictBar ? 1.4 : 0.9,
                    }}
                  />
                ) : (
                  <rect
                    x={x}
                    y={BARS.bottom - 2}
                    width={barWidth}
                    height={2}
                    style={{ fill: "var(--figure-faint)", fillOpacity: 0.35 }}
                  />
                )}
                {conflictBar ? (
                  <text
                    x={x + barWidth / 2}
                    y={y - 7}
                    textAnchor="middle"
                    dominantBaseline="central"
                    style={{
                      fontFamily: "var(--figure-mono)",
                      fontSize: cappedFontSize(8.2),
                      fontWeight: 700,
                      fill: "var(--figure-straw)",
                    }}
                  >
                    {hits}
                  </text>
                ) : null}
                {showTick ? (
                  <text
                    x={x + barWidth / 2}
                    y={BARS.bottom + 11}
                    textAnchor="middle"
                    dominantBaseline="central"
                    style={{
                      fontFamily: "var(--figure-mono)",
                      fontSize: cappedFontSize(7.6),
                      fontWeight: conflictBar ? 700 : 400,
                      fill: conflictBar ? "var(--figure-straw)" : "var(--figure-muted)",
                    }}
                  >
                    {bank}
                  </text>
                ) : null}
              </g>
            );
          })}
        </svg>
      </FigureDrawing>

      <FigureChoice
        name="Layout"
        label="Shared-memory tile layout"
        value={layout}
        options={LAYOUT_OPTIONS}
        onChange={setLayout}
      />
      <FigureChoice
        name="Access"
        label="Warp tile access direction"
        value={access}
        options={ACCESS_OPTIONS}
        onChange={setAccess}
      />

      <FigureNumbers>
        <FigureNumber name="Bank conflicts">{analysis.ways}-way</FigureNumber>
        <FigureNumber name="Padding words">{analysis.paddingWords}</FigureNumber>
        <FigureNumber name="16 B alignment">{analysis.alignmentLabel}</FigureNumber>
      </FigureNumbers>
      <FigureReadout>{summaryNote}</FigureReadout>
    </>
  );
}
