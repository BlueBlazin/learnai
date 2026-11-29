import { useState } from "react";
import { FigureDrawing } from "@/components/prose/figure";
import { cappedFontSize } from "@/components/prose/figure-text";
import { formatShape } from "./broadcast-math";
import { FigureChoice, FigureNumber, FigureNumbers } from "./controls";
import {
  computeGather3D,
  computeScatter2D,
  GATHER_PERM,
  GATHER_X,
  type GatherExpansion,
  type GatherScatterOp,
  SCATTER_IDX,
  SCATTER_SRC,
  SCATTER_X,
} from "./gather-math";
import type { InteractiveFigureProps } from "./registry";

const CHART = { width: 480, height: 238 };

const OP_OPTIONS: readonly { value: GatherScatterOp; label: string }[] = [
  { value: "gather", label: "Gather (3D reorder)" },
  { value: "scatter", label: "Scatter (write_at)" },
];

const EXPANSION_OPTIONS: readonly { value: GatherExpansion; label: string }[] = [
  { value: "expanded", label: "Expanded (2, 3, 2)" },
  { value: "unexpanded", label: "Unexpanded (2, 3, 1)" },
];

const BATCH_OPTIONS: readonly { value: "0" | "1"; label: string }[] = [
  { value: "0", label: "b = 0" },
  { value: "1", label: "b = 1" },
];

/** Compute a small rotated triangular arrowhead whose tip sits at `(x2, y2)`. */
function arrowHead(x1: number, y1: number, x2: number, y2: number, length = 7, half = 3) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const dist = Math.hypot(dx, dy) || 1;
  const ux = dx / dist;
  const uy = dy / dist;
  const bx = x2 - ux * length;
  const by = y2 - uy * length;
  const px = -uy * half;
  const py = ux * half;
  return {
    lineEndX: bx,
    lineEndY: by,
    points: `${x2},${y2} ${bx + px},${by + py} ${bx - px},${by - py}`,
  };
}

/** Coordinates for the 3D gather layout (`t = 0..2`, `d = 0..1`). */
const G_GROUP_X = (t: number) => 104 + t * 124;
const G_CELL_X = (t: number, d: number) => G_GROUP_X(t) + 6 + d * 46;
const G_CELL_W = 40;
const G_CELL_H = 26;
const G_GROUP_W = 98;
const G_X_Y = 34;
const G_OUT_Y = 132;
const G_IDX_Y = 186;

/** Coordinates for the 2D scatter layout (`k = 0..1`, `v = 0..3`). */
const S_SRC_X = (k: number) => 184 + k * 116;
const S_SRC_W = 72;
const S_COL_X = (v: number) => 116 + v * 86;
const S_COL_W = 68;

/**
 * `gather-scatter`: contrasts 3D `gather` (including the PyTorch unexpanded
 * `(B, T, 1)` trap where feature `d = 1` is silently dropped) against 2D
 * `scatter` (`write_at`), where the index moves from the right-hand side to the
 * left-hand side and arrows reverse direction from `src` into `out`.
 */
export default function GatherScatter({ label }: InteractiveFigureProps) {
  const [op, setOp] = useState<GatherScatterOp>("gather");
  const [expansion, setExpansion] = useState<GatherExpansion>("expanded");
  const [batchStr, setBatchStr] = useState<"0" | "1">("0");
  const [activeGather, setActiveGather] = useState<{ t: number; d: number }>({ t: 0, d: 1 });
  const [activeScatterK, setActiveScatterK] = useState<number>(0);

  const b = batchStr === "1" ? 1 : 0;
  const gather = computeGather3D(GATHER_X, GATHER_PERM, expansion);
  const scatter = computeScatter2D(SCATTER_X, SCATTER_IDX, SCATTER_SRC);

  const clampedD = expansion === "unexpanded" ? 0 : activeGather.d;
  const gatherSrcT = gather.index[b]?.[activeGather.t]?.[clampedD] ?? 0;
  const gatherVal = gather.output[b]?.[activeGather.t]?.[clampedD] ?? 0;

  const scatterDestV = SCATTER_IDX[b]?.[activeScatterK] ?? 0;
  const scatterVal = SCATTER_SRC[b]?.[activeScatterK] ?? 0;

  return (
    <>
      <FigureDrawing label={label}>
        <svg
          viewBox={`0 0 ${CHART.width} ${CHART.height}`}
          style={{ maxWidth: "var(--container-measure)" }}
          aria-hidden="true"
        >
          {op === "gather" ? (
            <g>
              {/* Left row labels */}
              <text
                x={88}
                y={G_X_Y + G_CELL_H / 2}
                textAnchor="end"
                dominantBaseline="central"
                style={{
                  fontFamily: "var(--figure-mono)",
                  fontSize: cappedFontSize(11),
                  fill: "var(--figure-ink)",
                }}
              >
                x[{b}]
              </text>
              <text
                x={88}
                y={G_OUT_Y + G_CELL_H / 2}
                textAnchor="end"
                dominantBaseline="central"
                style={{
                  fontFamily: "var(--figure-mono)",
                  fontSize: cappedFontSize(11),
                  fill: "var(--figure-ink)",
                }}
              >
                out[{b}]
              </text>
              <text
                x={88}
                y={G_IDX_Y + G_CELL_H / 2}
                textAnchor="end"
                dominantBaseline="central"
                style={{
                  fontFamily: "var(--figure-mono)",
                  fontSize: cappedFontSize(11),
                  fill: "var(--figure-accent)",
                }}
              >
                idx[{b}]
              </text>

              {/* Step headers & input x[b] cells */}
              {[0, 1, 2].map((t) => {
                const gx = G_GROUP_X(t);
                return (
                  <g key={`x-step-${t}`}>
                    <text
                      x={gx + G_GROUP_W / 2}
                      y={12}
                      textAnchor="middle"
                      dominantBaseline="central"
                      style={{
                        fontFamily: "var(--figure-mono)",
                        fontSize: cappedFontSize(9.5),
                        fill: "var(--figure-muted)",
                      }}
                    >
                      t = {t}
                    </text>
                    <rect
                      x={gx}
                      y={G_X_Y - 4}
                      width={G_GROUP_W}
                      height={G_CELL_H + 8}
                      rx={6}
                      style={{ fill: "none", stroke: "var(--border)", strokeWidth: 1 }}
                    />
                    {[0, 1].map((d) => {
                      const cx = G_CELL_X(t, d);
                      const val = GATHER_X[b]?.[t]?.[d] ?? 0;
                      const isUnread = expansion === "unexpanded" && d === 1;
                      const isActiveSrc = t === gatherSrcT && d === clampedD;
                      return (
                        <g key={`x-${t}-${d}`}>
                          <text
                            x={cx + G_CELL_W / 2}
                            y={24}
                            textAnchor="middle"
                            dominantBaseline="central"
                            style={{
                              fontFamily: "var(--figure-mono)",
                              fontSize: cappedFontSize(8),
                              fill: isUnread ? "var(--figure-faint)" : "var(--figure-muted)",
                            }}
                          >
                            d={d}
                          </text>
                          <rect
                            x={cx}
                            y={G_X_Y}
                            width={G_CELL_W}
                            height={G_CELL_H}
                            rx={4}
                            strokeDasharray={isUnread ? "2 3" : undefined}
                            style={{
                              fill: isActiveSrc ? "var(--figure-mlp)" : "var(--figure-panel)",
                              stroke: isActiveSrc
                                ? "var(--figure-accent)"
                                : isUnread
                                  ? "var(--figure-faint)"
                                  : "var(--figure-ink)",
                              strokeWidth: isActiveSrc ? 2 : 1.1,
                              opacity: isUnread ? 0.5 : 1,
                            }}
                          />
                          <text
                            x={cx + G_CELL_W / 2}
                            y={G_X_Y + G_CELL_H / 2}
                            textAnchor="middle"
                            dominantBaseline="central"
                            style={{
                              fontFamily: "var(--figure-mono)",
                              fontSize: cappedFontSize(10.5),
                              fontWeight: isActiveSrc ? 700 : 400,
                              fill: isUnread ? "var(--figure-faint)" : "var(--figure-ink)",
                            }}
                          >
                            {val}
                          </text>
                        </g>
                      );
                    })}
                  </g>
                );
              })}

              {/* Non-active gather arrows first, then active arrow on top */}
              {[0, 1, 2].map((t) =>
                (expansion === "expanded" ? [0, 1] : [0]).map((d) => {
                  const isActive = t === activeGather.t && d === clampedD;
                  if (isActive) return null;
                  const srcT = gather.index[b]?.[t]?.[d] ?? 0;
                  const x1 = G_CELL_X(srcT, d) + G_CELL_W / 2;
                  const y1 = G_X_Y + G_CELL_H + 5;
                  const x2 = G_CELL_X(t, d) + G_CELL_W / 2;
                  const y2 = G_OUT_Y - 5;
                  const head = arrowHead(x1, y1, x2, y2, 6, 2.5);
                  return (
                    <g key={`arrow-bg-${t}-${d}`} style={{ opacity: 0.45 }}>
                      <line
                        x1={x1}
                        y1={y1}
                        x2={head.lineEndX}
                        y2={head.lineEndY}
                        style={{ stroke: "var(--figure-muted)", strokeWidth: 1.1 }}
                      />
                      <polygon points={head.points} style={{ fill: "var(--figure-muted)" }} />
                    </g>
                  );
                }),
              )}
              {(() => {
                const x1 = G_CELL_X(gatherSrcT, clampedD) + G_CELL_W / 2;
                const y1 = G_X_Y + G_CELL_H + 5;
                const x2 = G_CELL_X(activeGather.t, clampedD) + G_CELL_W / 2;
                const y2 = G_OUT_Y - 5;
                const head = arrowHead(x1, y1, x2, y2, 8, 3.3);
                return (
                  <g>
                    <line
                      x1={x1}
                      y1={y1}
                      x2={head.lineEndX}
                      y2={head.lineEndY}
                      style={{ stroke: "var(--figure-accent)", strokeWidth: 2 }}
                    />
                    <polygon points={head.points} style={{ fill: "var(--figure-accent)" }} />
                  </g>
                );
              })()}

              {/* Output out[b] and Index idx[b] rows */}
              {[0, 1, 2].map((t) => {
                const gx = G_GROUP_X(t);
                return (
                  <g key={`out-step-${t}`}>
                    <rect
                      x={gx}
                      y={G_OUT_Y - 4}
                      width={G_GROUP_W}
                      height={G_CELL_H + 8}
                      rx={6}
                      style={{ fill: "none", stroke: "var(--border)", strokeWidth: 1 }}
                    />
                    {[0, 1].map((d) => {
                      const cx = G_CELL_X(t, d);
                      const isDropped = expansion === "unexpanded" && d === 1;
                      if (isDropped) {
                        return (
                          <g key={`dropped-${t}-${d}`}>
                            <rect
                              x={cx}
                              y={G_OUT_Y}
                              width={G_CELL_W}
                              height={G_CELL_H}
                              rx={4}
                              strokeDasharray="3 3"
                              style={{
                                fill: "var(--figure-attn)",
                                fillOpacity: 0.35,
                                stroke: "var(--figure-straw)",
                                strokeWidth: 1.2,
                              }}
                            />
                            <text
                              x={cx + G_CELL_W / 2}
                              y={G_OUT_Y + G_CELL_H / 2}
                              textAnchor="middle"
                              dominantBaseline="central"
                              style={{
                                fontFamily: "var(--figure-sans)",
                                fontSize: cappedFontSize(8.2),
                                fontWeight: 600,
                                fill: "var(--figure-straw)",
                              }}
                            >
                              drop
                            </text>
                            <rect
                              x={cx}
                              y={G_IDX_Y}
                              width={G_CELL_W}
                              height={G_CELL_H}
                              rx={4}
                              strokeDasharray="2 3"
                              style={{ fill: "none", stroke: "var(--figure-faint)", strokeWidth: 1 }}
                            />
                            <text
                              x={cx + G_CELL_W / 2}
                              y={G_IDX_Y + G_CELL_H / 2}
                              textAnchor="middle"
                              dominantBaseline="central"
                              style={{
                                fontFamily: "var(--figure-mono)",
                                fontSize: cappedFontSize(9.5),
                                fill: "var(--figure-faint)",
                              }}
                            >
                              —
                            </text>
                          </g>
                        );
                      }

                      const outVal = gather.output[b]?.[t]?.[d] ?? 0;
                      const idxVal = gather.index[b]?.[t]?.[d] ?? 0;
                      const isActive = t === activeGather.t && d === clampedD;
                      const selectGatherCell = () => setActiveGather({ t, d });
                      return (
                        // biome-ignore lint/a11y/useSemanticElements: SVG <g> cannot be an HTML <button>.
                        <g
                          key={`cell-${t}-${d}`}
                          role="button"
                          tabIndex={0}
                          style={{ cursor: "pointer" }}
                          onMouseEnter={selectGatherCell}
                          onClick={selectGatherCell}
                          onKeyDown={(e) => {
                            if (e.key === "Enter" || e.key === " ") {
                              e.preventDefault();
                              selectGatherCell();
                            }
                          }}
                        >
                          <rect
                            x={cx}
                            y={G_OUT_Y}
                            width={G_CELL_W}
                            height={G_CELL_H}
                            rx={4}
                            style={{
                              fill: isActive ? "var(--figure-mlp)" : "var(--figure-softmax)",
                              stroke: isActive ? "var(--figure-accent)" : "var(--figure-ink)",
                              strokeWidth: isActive ? 2 : 1.1,
                            }}
                          />
                          <text
                            x={cx + G_CELL_W / 2}
                            y={G_OUT_Y + G_CELL_H / 2}
                            textAnchor="middle"
                            dominantBaseline="central"
                            style={{
                              fontFamily: "var(--figure-mono)",
                              fontSize: cappedFontSize(10.5),
                              fontWeight: isActive ? 700 : 500,
                              fill: "var(--figure-ink)",
                            }}
                          >
                            {outVal}
                          </text>
                          {/* idx cell directly beneath out */}
                          <rect
                            x={cx}
                            y={G_IDX_Y}
                            width={G_CELL_W}
                            height={G_CELL_H}
                            rx={4}
                            strokeDasharray="4 3"
                            style={{
                              fill: isActive ? "var(--figure-mlp)" : "none",
                              stroke: "var(--figure-accent)",
                              strokeWidth: isActive ? 1.8 : 1.2,
                            }}
                          />
                          <text
                            x={cx + G_CELL_W / 2}
                            y={G_IDX_Y + G_CELL_H / 2}
                            textAnchor="middle"
                            dominantBaseline="central"
                            style={{
                              fontFamily: "var(--figure-mono)",
                              fontSize: cappedFontSize(10.5),
                              fontWeight: isActive ? 700 : 500,
                              fill: "var(--figure-ink)",
                            }}
                          >
                            {idxVal}
                          </text>
                        </g>
                      );
                    })}
                  </g>
                );
              })}

              {/* Bottom caption inside SVG */}
              <text
                x={276}
                y={228}
                textAnchor="middle"
                dominantBaseline="central"
                style={{
                  fontFamily: "var(--figure-sans)",
                  fontSize: cappedFontSize(9.5),
                  fontWeight: expansion === "unexpanded" ? 600 : 400,
                  fill: expansion === "unexpanded" ? "var(--figure-straw)" : "var(--figure-muted)",
                }}
              >
                {expansion === "unexpanded"
                  ? "Unexpanded (2, 3, 1): PyTorch does not broadcast idx — d = 1 is dropped"
                  : "Expanded (2, 3, 2): idx supplies every d — hover or click any out cell"}
              </text>
            </g>
          ) : (
            <g>
              {/* Scatter mode: idx[b] and src[b] at top -> arrows down into out[b], with base x[b] below */}
              <text
                x={98}
                y={30}
                textAnchor="end"
                dominantBaseline="central"
                style={{
                  fontFamily: "var(--figure-mono)",
                  fontSize: cappedFontSize(11),
                  fill: "var(--figure-accent)",
                }}
              >
                idx[{b}]
              </text>
              <text
                x={98}
                y={72}
                textAnchor="end"
                dominantBaseline="central"
                style={{
                  fontFamily: "var(--figure-mono)",
                  fontSize: cappedFontSize(11),
                  fill: "var(--figure-ink)",
                }}
              >
                src[{b}]
              </text>
              <text
                x={98}
                y={166}
                textAnchor="end"
                dominantBaseline="central"
                style={{
                  fontFamily: "var(--figure-mono)",
                  fontSize: cappedFontSize(11),
                  fill: "var(--figure-ink)",
                }}
              >
                out[{b}]
              </text>
              <text
                x={98}
                y={212}
                textAnchor="end"
                dominantBaseline="central"
                style={{
                  fontFamily: "var(--figure-mono)",
                  fontSize: cappedFontSize(10),
                  fill: "var(--figure-muted)",
                }}
              >
                x[{b}] (base)
              </text>

              {/* Top: idx[b, k] and src[b, k] */}
              {[0, 1].map((k) => {
                const x = S_SRC_X(k);
                const cx = x + S_SRC_W / 2;
                const destV = SCATTER_IDX[b]?.[k] ?? 0;
                const val = SCATTER_SRC[b]?.[k] ?? 0;
                const isActive = k === activeScatterK;
                const selectK = () => setActiveScatterK(k);
                return (
                  // biome-ignore lint/a11y/useSemanticElements: SVG <g> cannot be an HTML <button>.
                  <g
                    key={`src-${k}`}
                    role="button"
                    tabIndex={0}
                    style={{ cursor: "pointer" }}
                    onMouseEnter={selectK}
                    onClick={selectK}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        selectK();
                      }
                    }}
                  >
                    <text
                      x={cx}
                      y={9}
                      textAnchor="middle"
                      dominantBaseline="central"
                      style={{
                        fontFamily: "var(--figure-mono)",
                        fontSize: cappedFontSize(8.8),
                        fill: "var(--figure-muted)",
                      }}
                    >
                      k = {k}
                    </text>
                    <rect
                      x={x}
                      y={18}
                      width={S_SRC_W}
                      height={24}
                      rx={4}
                      strokeDasharray="4 3"
                      style={{
                        fill: isActive ? "var(--figure-mlp)" : "none",
                        stroke: "var(--figure-accent)",
                        strokeWidth: isActive ? 1.8 : 1.2,
                      }}
                    />
                    <text
                      x={cx}
                      y={30}
                      textAnchor="middle"
                      dominantBaseline="central"
                      style={{
                        fontFamily: "var(--figure-mono)",
                        fontSize: cappedFontSize(10.5),
                        fontWeight: isActive ? 700 : 500,
                        fill: "var(--figure-ink)",
                      }}
                    >
                      col {destV}
                    </text>
                    <rect
                      x={x}
                      y={58}
                      width={S_SRC_W}
                      height={28}
                      rx={4}
                      style={{
                        fill: isActive ? "var(--figure-mlp)" : "var(--figure-attn)",
                        stroke: isActive ? "var(--figure-accent)" : "var(--figure-ink)",
                        strokeWidth: isActive ? 2 : 1.2,
                      }}
                    />
                    <text
                      x={cx}
                      y={72}
                      textAnchor="middle"
                      dominantBaseline="central"
                      style={{
                        fontFamily: "var(--figure-mono)",
                        fontSize: cappedFontSize(11),
                        fontWeight: isActive ? 700 : 500,
                        fill: "var(--figure-ink)",
                      }}
                    >
                      {val}
                    </text>
                  </g>
                );
              })}

              {/* Scatter arrows: src[b, k] -> out[b, idx[b, k]] */}
              {[0, 1].map((k) => {
                const destV = SCATTER_IDX[b]?.[k] ?? 0;
                const x1 = S_SRC_X(k) + S_SRC_W / 2;
                const y1 = 89;
                const x2 = S_COL_X(destV) + S_COL_W / 2;
                const y2 = 138;
                const isActive = k === activeScatterK;
                const head = arrowHead(x1, y1, x2, y2, isActive ? 8 : 6.5, isActive ? 3.3 : 2.7);
                return (
                  <g key={`scatter-arrow-${k}`} style={{ opacity: isActive ? 1 : 0.45 }}>
                    <line
                      x1={x1}
                      y1={y1}
                      x2={head.lineEndX}
                      y2={head.lineEndY}
                      style={{
                        stroke: isActive ? "var(--figure-accent)" : "var(--figure-muted)",
                        strokeWidth: isActive ? 2 : 1.2,
                      }}
                    />
                    <polygon
                      points={head.points}
                      style={{ fill: isActive ? "var(--figure-accent)" : "var(--figure-muted)" }}
                    />
                  </g>
                );
              })}

              {/* Output out[b, v] and original x[b, v] */}
              {[0, 1, 2, 3].map((v) => {
                const x = S_COL_X(v);
                const cx = x + S_COL_W / 2;
                const outVal = scatter.output[b]?.[v] ?? 0;
                const baseVal = SCATTER_X[b]?.[v] ?? 0;
                const writerK = scatter.writtenFrom[b]?.[v] ?? null;
                const isWritten = writerK !== null;
                const isActiveDest = isWritten && writerK === activeScatterK;
                const selectWriter = () => {
                  if (writerK !== null) setActiveScatterK(writerK);
                };
                const cellContent = (
                  <>
                    <text
                      x={cx}
                      y={145}
                      textAnchor="middle"
                      dominantBaseline="central"
                      style={{
                        fontFamily: "var(--figure-mono)",
                        fontSize: cappedFontSize(8.8),
                        fill: isActiveDest ? "var(--figure-accent)" : "var(--figure-muted)",
                      }}
                    >
                      v = {v}
                    </text>
                    <rect
                      x={x}
                      y={153}
                      width={S_COL_W}
                      height={28}
                      rx={4}
                      style={{
                        fill: isActiveDest
                          ? "var(--figure-mlp)"
                          : isWritten
                            ? "var(--figure-softmax)"
                            : "var(--figure-panel)",
                        stroke: isActiveDest
                          ? "var(--figure-accent)"
                          : isWritten
                            ? "var(--figure-ink)"
                            : "var(--border)",
                        strokeWidth: isActiveDest ? 2.1 : 1.2,
                      }}
                    />
                    <text
                      x={cx}
                      y={167}
                      textAnchor="middle"
                      dominantBaseline="central"
                      style={{
                        fontFamily: "var(--figure-mono)",
                        fontSize: cappedFontSize(11),
                        fontWeight: isWritten ? 600 : 400,
                        fill: isWritten ? "var(--figure-ink)" : "var(--figure-muted)",
                      }}
                    >
                      {outVal}
                    </text>

                    {/* Base x[b] cell below */}
                    <rect
                      x={x}
                      y={200}
                      width={S_COL_W}
                      height={24}
                      rx={4}
                      strokeDasharray={isWritten ? "2 3" : undefined}
                      style={{
                        fill: "var(--paper)",
                        stroke: isWritten ? "var(--figure-faint)" : "var(--border)",
                        strokeWidth: 1,
                      }}
                    />
                    <text
                      x={cx}
                      y={212}
                      textAnchor="middle"
                      dominantBaseline="central"
                      style={{
                        fontFamily: "var(--figure-mono)",
                        fontSize: cappedFontSize(10),
                        fill: isWritten ? "var(--figure-faint)" : "var(--figure-muted)",
                      }}
                    >
                      {baseVal}
                    </text>
                    <text
                      x={cx}
                      y={191}
                      textAnchor="middle"
                      dominantBaseline="central"
                      style={{
                        fontFamily: "var(--figure-sans)",
                        fontSize: cappedFontSize(8),
                        fill: isWritten ? "var(--figure-accent)" : "var(--figure-muted)",
                      }}
                    >
                      {isWritten ? `← src[${writerK}]` : "kept"}
                    </text>
                  </>
                );
                return isWritten ? (
                  // biome-ignore lint/a11y/useSemanticElements: SVG <g> cannot be an HTML <button>.
                  <g
                    key={`col-${v}`}
                    role="button"
                    tabIndex={0}
                    style={{ cursor: "pointer" }}
                    onMouseEnter={selectWriter}
                    onClick={selectWriter}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        selectWriter();
                      }
                    }}
                  >
                    {cellContent}
                  </g>
                ) : (
                  <g key={`col-${v}`}>{cellContent}</g>
                );
              })}
            </g>
          )}
        </svg>
      </FigureDrawing>
      <FigureChoice
        name="Operation"
        label="Gather or scatter operation"
        value={op}
        options={OP_OPTIONS}
        onChange={setOp}
      />
      {op === "gather" ? (
        <FigureChoice
          name="Index"
          label="Gather index expansion"
          value={expansion}
          options={EXPANSION_OPTIONS}
          onChange={setExpansion}
        />
      ) : null}
      <FigureChoice
        name="Batch"
        label="Batch item"
        value={batchStr}
        options={BATCH_OPTIONS}
        onChange={setBatchStr}
      />
      <FigureNumbers>
        <FigureNumber name="Input shape">
          {op === "gather" ? formatShape(gather.inputShape) : formatShape(scatter.inputShape)}
        </FigureNumber>
        <FigureNumber name="Index shape">
          {op === "gather" ? formatShape(gather.indexShape) : formatShape(scatter.indexShape)}
        </FigureNumber>
        <FigureNumber name="Output shape">
          {op === "gather" ? formatShape(gather.outputShape) : formatShape(scatter.outputShape)}
        </FigureNumber>
        <FigureNumber name="Formula">
          {op === "gather"
            ? `out[${b}, ${activeGather.t}, ${clampedD}] = x[${b}, ${gatherSrcT}, ${clampedD}] = ${gatherVal}`
            : `out[${b}, ${scatterDestV}] ← src[${b}, ${activeScatterK}] = ${scatterVal}`}
        </FigureNumber>
      </FigureNumbers>
    </>
  );
}
