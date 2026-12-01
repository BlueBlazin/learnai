import { useState } from "react";
import { FigureDrawing } from "@/components/prose/figure";
import { cappedFontSize } from "@/components/prose/figure-text";
import { FigureChoice, FigureNumber, FigureNumbers, FigureReadout } from "./controls";
import type { InteractiveFigureProps } from "./registry";
import {
  computeStridedView,
  getStridedPreset,
  STORAGE_CELLS,
  STRIDED_PRESETS,
  type StridedPresetId,
} from "./strided-address-math";

const CHART = { width: 480, height: 258 };

const PRESET_OPTIONS: readonly { value: StridedPresetId; label: string }[] = STRIDED_PRESETS.map(
  (preset) => ({ value: preset.id, label: preset.label }),
);

const ROW_FILLS = ["var(--figure-attn)", "var(--figure-mlp)", "var(--figure-softmax)"] as const;
const rowFill = (r: number) => ROW_FILLS[r % ROW_FILLS.length] ?? "var(--figure-panel)";

/** 12 storage slots spanning x = 20..460 cleanly. */
const STRIP_W = 33;
const STRIP_GAP = 4;
const stripX = (slot: number) => 20 + slot * (STRIP_W + STRIP_GAP);
const stripCenterX = (slot: number) => stripX(slot) + STRIP_W / 2;

/**
 * `strided-address`: interactive address formula `offset + i*s0 + j*s1` on a
 * strided 2-D view over a 12-cell flat storage buffer. Selecting a preset or
 * coordinate `(i, j)` highlights the live term-by-term arithmetic and the
 * exact slot (and jump spans) in flat storage.
 */
export default function StridedAddress({ label }: InteractiveFigureProps) {
  const [presetId, setPresetId] = useState<StridedPresetId>("sliced");
  const [coord, setCoord] = useState<{ i: number; j: number }>({ i: 1, j: 2 });

  const state = computeStridedView(presetId, coord.i, coord.j);
  const { preset, i, j, grid, coveredCounts, terms } = state;
  const [rows, cols] = preset.shape;

  const handlePresetChange = (next: StridedPresetId) => {
    setPresetId(next);
    const nextPreset = getStridedPreset(next);
    setCoord({ i: nextPreset.defaultCoord[0], j: nextPreset.defaultCoord[1] });
  };

  const rowOptions = Array.from({ length: rows }, (_, idx) => ({
    value: String(idx),
    label: `i = ${idx}`,
  }));
  const colOptions = Array.from({ length: cols }, (_, idx) => ({
    value: String(idx),
    label: `j = ${idx}`,
  }));

  const cellW = 40;
  const cellH = 28;
  const cellGap = 6;
  const gridW = cols * cellW + (cols - 1) * cellGap;
  const gridStartX = 114 - gridW / 2;
  const gridStartY = 44;

  const activeAliasCount = coveredCounts[terms.address] ?? 0;

  return (
    <>
      <FigureDrawing label={label}>
        <svg
          viewBox={`0 0 ${CHART.width} ${CHART.height}`}
          style={{ maxWidth: "var(--container-measure)" }}
          aria-hidden="true"
        >
          {/* Top-left: 2-D strided view */}
          <text
            x={114}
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
            view ({rows}, {cols}): click cell
          </text>
          {Array.from({ length: cols }, (_, c) => (
            <text
              // biome-ignore lint/suspicious/noArrayIndexKey: fixed column indices 0..cols-1.
              key={`col-${c}`}
              x={gridStartX + c * (cellW + cellGap) + cellW / 2}
              y={32}
              textAnchor="middle"
              dominantBaseline="central"
              style={{
                fontFamily: "var(--figure-mono)",
                fontSize: cappedFontSize(9),
                fontWeight: c === j ? 700 : 400,
                fill: c === j ? "var(--figure-accent)" : "var(--figure-muted)",
              }}
            >
              j={c}
            </text>
          ))}
          {grid.map((row, r) => {
            const y = gridStartY + r * (cellH + cellGap);
            return (
              // biome-ignore lint/suspicious/noArrayIndexKey: fixed row indices 0..rows-1.
              <g key={`row-${r}`}>
                <text
                  x={gridStartX - 8}
                  y={y + cellH / 2}
                  textAnchor="end"
                  dominantBaseline="central"
                  style={{
                    fontFamily: "var(--figure-mono)",
                    fontSize: cappedFontSize(9),
                    fontWeight: r === i ? 700 : 400,
                    fill: r === i ? "var(--figure-accent)" : "var(--figure-muted)",
                  }}
                >
                  i={r}
                </text>
                {row.map((cell) => {
                  const x = gridStartX + cell.j * (cellW + cellGap);
                  const isActive = cell.i === i && cell.j === j;
                  const isAliasedWithActive = !isActive && cell.address === terms.address;
                  const selectCell = () => setCoord({ i: cell.i, j: cell.j });
                  return (
                    // biome-ignore lint/a11y/useSemanticElements: SVG <g> cannot be an HTML <button>.
                    <g
                      key={`cell-${cell.i}-${cell.j}`}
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
                        width={cellW}
                        height={cellH}
                        rx={4}
                        strokeDasharray={isAliasedWithActive ? "3 2" : undefined}
                        style={{
                          fill: rowFill(cell.i),
                          fillOpacity: isActive ? 1 : isAliasedWithActive ? 0.8 : 0.45,
                          stroke: isActive
                            ? "var(--figure-accent)"
                            : isAliasedWithActive
                              ? "var(--figure-straw)"
                              : "var(--figure-ink)",
                          strokeWidth: isActive ? 2.2 : isAliasedWithActive ? 1.5 : 0.9,
                        }}
                      />
                      <text
                        x={x + cellW / 2}
                        y={y + cellH / 2}
                        textAnchor="middle"
                        dominantBaseline="central"
                        style={{
                          fontFamily: "var(--figure-mono)",
                          fontSize: cappedFontSize(11),
                          fontWeight: isActive ? 700 : 500,
                          fill: "var(--figure-ink)",
                        }}
                      >
                        {cell.address}
                      </text>
                    </g>
                  );
                })}
              </g>
            );
          })}

          {/* Top-right: Live term-by-term address formula card */}
          <text
            x={345}
            y={14}
            textAnchor="middle"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(9.5),
              fontWeight: 600,
              fill: "var(--figure-ink)",
            }}
          >
            offset + i·s₀ + j·s₁
          </text>
          <rect
            x={224}
            y={26}
            width={242}
            height={118}
            rx={6}
            style={{ fill: "var(--figure-panel)", stroke: "var(--border)", strokeWidth: 1 }}
          />
          <text
            x={238}
            y={43}
            textAnchor="start"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(9.5),
              fill: "var(--figure-muted)",
            }}
          >
            offset
          </text>
          <text
            x={452}
            y={43}
            textAnchor="end"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(10),
              fontWeight: 600,
              fill: "var(--figure-ink)",
            }}
          >
            {terms.offset}
          </text>

          <text
            x={238}
            y={63}
            textAnchor="start"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(9.5),
              fill: terms.rowTerm > 0 ? "var(--figure-straw)" : "var(--figure-muted)",
            }}
          >
            + i·s₀ ({terms.i}·{terms.s0})
          </text>
          <text
            x={452}
            y={63}
            textAnchor="end"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(10),
              fontWeight: terms.rowTerm > 0 ? 700 : 400,
              fill: terms.rowTerm > 0 ? "var(--figure-straw)" : "var(--figure-muted)",
            }}
          >
            + {terms.rowTerm}
          </text>

          <text
            x={238}
            y={83}
            textAnchor="start"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(9.5),
              fill: terms.colTerm > 0 ? "var(--figure-accent)" : "var(--figure-muted)",
            }}
          >
            + j·s₁ ({terms.j}·{terms.s1})
          </text>
          <text
            x={452}
            y={83}
            textAnchor="end"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(10),
              fontWeight: terms.colTerm > 0 ? 700 : 400,
              fill: terms.colTerm > 0 ? "var(--figure-accent)" : "var(--figure-muted)",
            }}
          >
            + {terms.colTerm}
          </text>

          <line x1={236} y1={96} x2={454} y2={96} style={{ stroke: "var(--border)", strokeWidth: 1 }} />
          <text
            x={238}
            y={112}
            textAnchor="start"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-sans)",
              fontSize: cappedFontSize(9.5),
              fontWeight: 600,
              fill: "var(--figure-ink)",
            }}
          >
            storage pos
          </text>
          <text
            x={452}
            y={112}
            textAnchor="end"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(12),
              fontWeight: 700,
              fill: "var(--figure-accent)",
            }}
          >
            = {terms.address}
          </text>

          <text
            x={238}
            y={131}
            textAnchor="start"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(8.5),
              fill: "var(--figure-muted)",
            }}
          >
            strides ({terms.s0}, {terms.s1})
          </text>
          {activeAliasCount > 1 ? (
            <text
              x={452}
              y={131}
              textAnchor="end"
              dominantBaseline="central"
              style={{
                fontFamily: "var(--figure-sans)",
                fontSize: cappedFontSize(8.5),
                fontWeight: 600,
                fill: "var(--figure-straw)",
              }}
            >
              aliased ×{activeAliasCount}
            </text>
          ) : null}

          {/* Bottom: 1-D flat storage buffer 0..11 */}
          <text
            x={20}
            y={164}
            textAnchor="start"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-sans)",
              fontSize: cappedFontSize(9.5),
              fontWeight: 600,
              fill: "var(--figure-ink)",
            }}
          >
            flat storage (12 cells)
          </text>
          <text
            x={460}
            y={164}
            textAnchor="end"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(9),
              fontWeight: 600,
              fill: "var(--figure-accent)",
            }}
          >
            v[{i}, {j}] → cell {terms.address}
          </text>

          {STORAGE_CELLS.map((slot) => {
            const x = stripX(slot);
            const cx = stripCenterX(slot);
            const count = coveredCounts[slot] ?? 0;
            const isActive = slot === terms.address;
            const isOffset = slot === terms.offset;
            const isCovered = count > 0;
            return (
              <g key={`slot-${slot}`}>
                <text
                  x={cx}
                  y={180}
                  textAnchor="middle"
                  dominantBaseline="central"
                  style={{
                    fontFamily: "var(--figure-mono)",
                    fontSize: cappedFontSize(8),
                    fontWeight: isActive ? 700 : 400,
                    fill: isActive ? "var(--figure-accent)" : "var(--figure-muted)",
                  }}
                >
                  {slot}
                </text>
                <rect
                  x={x}
                  y={190}
                  width={STRIP_W}
                  height={28}
                  rx={4}
                  style={{
                    fill: isActive ? rowFill(i) : isCovered ? "var(--figure-cache)" : "var(--figure-panel)",
                    fillOpacity: isActive ? 1 : isCovered ? 0.55 : 0.4,
                    stroke: isActive
                      ? "var(--figure-accent)"
                      : isCovered
                        ? "var(--figure-ink)"
                        : "var(--border)",
                    strokeWidth: isActive ? 2.2 : 0.9,
                  }}
                />
                <text
                  x={cx}
                  y={204}
                  textAnchor="middle"
                  dominantBaseline="central"
                  style={{
                    fontFamily: "var(--figure-mono)",
                    fontSize: cappedFontSize(10),
                    fontWeight: isActive ? 700 : isCovered ? 500 : 400,
                    fill: isCovered ? "var(--figure-ink)" : "var(--figure-faint)",
                  }}
                >
                  {slot}
                </text>
                {isOffset ? (
                  <text
                    x={cx}
                    y={227}
                    textAnchor="middle"
                    dominantBaseline="central"
                    style={{
                      fontFamily: "var(--figure-mono)",
                      fontSize: cappedFontSize(8),
                      fill: "var(--figure-muted)",
                    }}
                  >
                    off
                  </text>
                ) : null}
              </g>
            );
          })}

          {/* Stride jump arcs beneath the storage strip */}
          {terms.rowTerm > 0 ? (
            <g>
              <path
                d={`M ${stripCenterX(terms.offset)} 222 Q ${(stripCenterX(terms.offset) + stripCenterX(terms.afterRow)) / 2} 240 ${stripCenterX(terms.afterRow)} 222`}
                style={{ fill: "none", stroke: "var(--figure-straw)", strokeWidth: 1.5 }}
              />
              <text
                x={(stripCenterX(terms.offset) + stripCenterX(terms.afterRow)) / 2}
                y={246}
                textAnchor="middle"
                dominantBaseline="central"
                style={{
                  fontFamily: "var(--figure-mono)",
                  fontSize: cappedFontSize(8.5),
                  fontWeight: 600,
                  fill: "var(--figure-straw)",
                }}
              >
                +{terms.rowTerm} (i·s₀)
              </text>
            </g>
          ) : null}
          {terms.colTerm > 0 ? (
            <g>
              <path
                d={`M ${stripCenterX(terms.afterRow)} 222 Q ${(stripCenterX(terms.afterRow) + stripCenterX(terms.address)) / 2} 244 ${stripCenterX(terms.address)} 222`}
                style={{ fill: "none", stroke: "var(--figure-accent)", strokeWidth: 1.7 }}
              />
              <text
                x={(stripCenterX(terms.afterRow) + stripCenterX(terms.address)) / 2}
                y={terms.rowTerm > 0 ? 252 : 246}
                textAnchor="middle"
                dominantBaseline="central"
                style={{
                  fontFamily: "var(--figure-mono)",
                  fontSize: cappedFontSize(8.5),
                  fontWeight: 600,
                  fill: "var(--figure-accent)",
                }}
              >
                +{terms.colTerm} (j·s₁)
              </text>
            </g>
          ) : null}
          {terms.rowTerm === 0 && terms.colTerm === 0 ? (
            <text
              x={stripCenterX(terms.address)}
              y={244}
              textAnchor="middle"
              dominantBaseline="central"
              style={{
                fontFamily: "var(--figure-mono)",
                fontSize: cappedFontSize(8.5),
                fontWeight: 600,
                fill: "var(--figure-accent)",
              }}
            >
              pos = {terms.address}
            </text>
          ) : null}
        </svg>
      </FigureDrawing>
      <FigureChoice
        name="View"
        label="Strided view preset"
        value={presetId}
        options={PRESET_OPTIONS}
        onChange={handlePresetChange}
      />
      <div className="flex flex-wrap gap-x-6">
        <FigureChoice
          name="Row"
          label="Row coordinate i"
          value={String(i)}
          options={rowOptions}
          onChange={(next) => setCoord((prev) => ({ ...prev, i: Number(next) }))}
        />
        <FigureChoice
          name="Col"
          label="Column coordinate j"
          value={String(j)}
          options={colOptions}
          onChange={(next) => setCoord((prev) => ({ ...prev, j: Number(next) }))}
        />
      </div>
      <FigureNumbers>
        <FigureNumber name="Address">{terms.formula}</FigureNumber>
        <FigureNumber name="Layout">{state.layoutTag}</FigureNumber>
      </FigureNumbers>
      <FigureReadout>{preset.note}</FigureReadout>
    </>
  );
}
