import { useMemo, useState } from "react";
import { FigureDrawing } from "@/components/prose/figure";
import { cappedFontSize } from "@/components/prose/figure-text";
import { Button } from "@/components/ui/button";
import { FigureChoice, FigureNumber, FigureNumbers, FigureReadout } from "./controls";
import {
  DIAMOND_EDGES,
  DIAMOND_NODES,
  NODE_BY_ID,
  type NodeId,
  type NodeSnapshot,
  popStepOf,
  simulateReadyQueueBackward,
} from "./ready-queue-math";
import type { InteractiveFigureProps } from "./registry";

const CHART = { width: 480, height: 278 };
const NODE_W = 86;
const NODE_H = 50;

const NODE_POS: Readonly<Record<NodeId, { cx: number; cy: number }>> = {
  x: { cx: 56, cy: 92 },
  h: { cx: 172, cy: 92 },
  a: { cx: 294, cy: 52 },
  b: { cx: 294, cy: 132 },
  y: { cx: 420, cy: 92 },
};

/** Compute a small arrowhead whose tip sits at `(x2, y2)`. */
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

/** Endpoint geometry for a backward edge connecting `from` (right) to `to` (left). */
function edgeEndpoints(from: NodeId, to: NodeId) {
  const src = NODE_POS[from];
  const dst = NODE_POS[to];
  const x1 = src.cx - NODE_W / 2 - 2;
  const y1 = src.cy + (dst.cy < src.cy ? -8 : dst.cy > src.cy ? 8 : 0);
  const x2 = dst.cx + NODE_W / 2 + 2;
  const y2 = dst.cy + (src.cy < dst.cy ? -8 : src.cy > dst.cy ? 8 : 0);
  return { x1, y1, x2, y2, midX: (x1 + x2) / 2, midY: (y1 + y2) / 2 };
}

function formatBuffer(snapshot: NodeSnapshot): string {
  if (snapshot.bufferSlot === null) return "[—]";
  if (snapshot.contributions.length > 1) {
    return `[${snapshot.contributions.join("+")}=${snapshot.bufferSlot}]`;
  }
  return `[${snapshot.bufferSlot}]`;
}

function nodeColors(snapshot: NodeSnapshot) {
  if (snapshot.status === "active") {
    return { fill: "var(--figure-attn)", stroke: "var(--figure-accent)", strokeWidth: 2.2, opacity: 1 };
  }
  if (snapshot.status === "ready") {
    return { fill: "var(--figure-mlp)", stroke: "var(--figure-accent)", strokeWidth: 1.5, opacity: 1 };
  }
  if (snapshot.status === "done") {
    return { fill: "var(--figure-softmax)", stroke: "var(--figure-ink)", strokeWidth: 1, opacity: 0.78 };
  }
  if (snapshot.bufferSlot !== null) {
    return { fill: "var(--figure-norm)", stroke: "var(--figure-straw)", strokeWidth: 1.5, opacity: 1 };
  }
  return { fill: "var(--figure-panel)", stroke: "var(--border)", strokeWidth: 1, opacity: 0.9 };
}

/**
 * `ready-queue-backward`: interactive reverse-mode backward pass through a
 * fan-out diamond graph (`x -> h -> (a, b) -> y`) showing `compute_dependencies`
 * counts, max-`sequence_nr` `ReadyQueue` ordering, `InputBuffer` slot summing,
 * and active backward gradient edges.
 */
export default function ReadyQueueBackward({ label }: InteractiveFigureProps) {
  const trace = useMemo(() => simulateReadyQueueBackward(), []);
  const [stepIndex, setStepIndex] = useState<number>(0);

  const clampedStep = Math.max(0, Math.min(trace.length - 1, stepIndex));
  const snap = trace[clampedStep] ?? trace[0];
  if (!snap) return null;
  const activeDeliveryByEdge = new Map(snap.activeDeliveries.map((d) => [d.edgeId, d]));
  const firedSet = new Set(snap.firedEdges);

  const stepOptions = trace.map((item) => ({
    value: String(item.stepIndex),
    label: item.shortLabel,
  }));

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
            x={14}
            y={12}
            textAnchor="start"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-sans)",
              fontSize: cappedFontSize(9.5),
              fontWeight: 600,
              fill: "var(--figure-ink)",
            }}
          >
            ← backward pass on diamond x → h → (a, b) → y
          </text>
          <text
            x={466}
            y={12}
            textAnchor="end"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-sans)",
              fontSize: cappedFontSize(8.5),
              fill: "var(--figure-muted)",
            }}
          >
            click any node to jump
          </text>

          {/* Backward gradient edges */}
          {DIAMOND_EDGES.map((edge) => {
            const { x1, y1, x2, y2, midX, midY } = edgeEndpoints(edge.from, edge.to);
            const delivery = activeDeliveryByEdge.get(edge.id);
            const isActive = delivery !== undefined;
            const isFired = firedSet.has(edge.id);
            const head = arrowHead(x1, y1, x2, y2, isActive ? 7.5 : 6, isActive ? 3.2 : 2.5);
            const labelOffsetY =
              edge.to === "a" || edge.from === "a" ? -10 : edge.to === "b" || edge.from === "b" ? 11 : -10;
            return (
              <g key={edge.id} style={{ opacity: isActive ? 1 : isFired ? 0.65 : 0.45 }}>
                <line
                  x1={x1}
                  y1={y1}
                  x2={head.lineEndX}
                  y2={head.lineEndY}
                  strokeDasharray={isFired ? undefined : "3 3"}
                  style={{
                    stroke: isActive
                      ? "var(--figure-accent)"
                      : isFired
                        ? "var(--figure-muted)"
                        : "var(--figure-faint)",
                    strokeWidth: isActive ? 2.2 : 1.2,
                  }}
                />
                <polygon
                  points={head.points}
                  style={{
                    fill: isActive
                      ? "var(--figure-accent)"
                      : isFired
                        ? "var(--figure-muted)"
                        : "var(--figure-faint)",
                  }}
                />
                <text
                  x={midX}
                  y={midY + labelOffsetY}
                  textAnchor="middle"
                  dominantBaseline="central"
                  style={{
                    fontFamily: "var(--figure-mono)",
                    fontSize: cappedFontSize(8.2),
                    fontWeight: isActive ? 700 : 400,
                    fill: isActive ? "var(--figure-accent)" : "var(--figure-muted)",
                  }}
                >
                  {isActive ? `+${delivery.delta}` : edge.multiplierLabel.split(" ")[0]}
                </text>
              </g>
            );
          })}

          {/* Graph nodes */}
          {DIAMOND_NODES.map((spec) => {
            const pos = NODE_POS[spec.id];
            const x0 = pos.cx - NODE_W / 2;
            const y0 = pos.cy - NODE_H / 2;
            const nodeSnap = snap.nodes[spec.id];
            const style = nodeColors(nodeSnap);
            const isDone = nodeSnap.status === "done";
            const jumpToNode = () => setStepIndex(popStepOf(trace, spec.id));
            return (
              // biome-ignore lint/a11y/useSemanticElements: SVG <g> cannot be an HTML <button>.
              <g
                key={spec.id}
                role="button"
                tabIndex={0}
                style={{ cursor: "pointer", opacity: style.opacity }}
                onClick={jumpToNode}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    jumpToNode();
                  }
                }}
              >
                <rect
                  x={x0}
                  y={y0}
                  width={NODE_W}
                  height={NODE_H}
                  rx={6}
                  style={{
                    fill: style.fill,
                    stroke: style.stroke,
                    strokeWidth: style.strokeWidth,
                  }}
                />
                {/* Node title */}
                <text
                  x={x0 + 6}
                  y={y0 + 13}
                  textAnchor="start"
                  dominantBaseline="central"
                  style={{
                    fontFamily: "var(--figure-mono)",
                    fontSize: cappedFontSize(9.5),
                    fontWeight: 700,
                    fill: "var(--figure-ink)",
                  }}
                >
                  {spec.label}
                </text>
                {/* Live deps badge */}
                <rect
                  x={x0 + NODE_W - 28}
                  y={y0 + 5}
                  width={23}
                  height={14}
                  rx={7}
                  style={{
                    fill: "var(--paper)",
                    stroke:
                      nodeSnap.deps === 0 && !isDone
                        ? "var(--figure-accent)"
                        : nodeSnap.deps > 0 && nodeSnap.bufferSlot !== null
                          ? "var(--figure-straw)"
                          : "var(--border)",
                    strokeWidth: 1,
                  }}
                />
                <text
                  x={x0 + NODE_W - 16.5}
                  y={y0 + 12}
                  textAnchor="middle"
                  dominantBaseline="central"
                  style={{
                    fontFamily: "var(--figure-mono)",
                    fontSize: cappedFontSize(7.8),
                    fontWeight: 700,
                    fill:
                      nodeSnap.deps === 0 && !isDone
                        ? "var(--figure-accent)"
                        : nodeSnap.deps > 0 && nodeSnap.bufferSlot !== null
                          ? "var(--figure-straw)"
                          : "var(--figure-muted)",
                  }}
                >
                  {isDone ? "✓" : `d=${nodeSnap.deps}`}
                </text>
                {/* sequence_nr + forward value */}
                <text
                  x={x0 + 6}
                  y={y0 + 27}
                  textAnchor="start"
                  dominantBaseline="central"
                  style={{
                    fontFamily: "var(--figure-mono)",
                    fontSize: cappedFontSize(8),
                    fill: "var(--figure-muted)",
                  }}
                >
                  seq={spec.sequenceNr} · {spec.forwardValue}
                </text>
                {/* InputBuffer slot */}
                <text
                  x={x0 + 6}
                  y={y0 + 41}
                  textAnchor="start"
                  dominantBaseline="central"
                  style={{
                    fontFamily: "var(--figure-mono)",
                    fontSize: cappedFontSize(8.2),
                    fontWeight: nodeSnap.bufferSlot !== null ? 600 : 400,
                    fill: nodeSnap.bufferSlot !== null ? "var(--figure-ink)" : "var(--figure-faint)",
                  }}
                >
                  buf {formatBuffer(nodeSnap)}
                </text>
              </g>
            );
          })}

          {/* Horizontal divider */}
          <line x1={14} y1={170} x2={466} y2={170} style={{ stroke: "var(--border)", strokeWidth: 1 }} />

          {/* Bottom-left: ReadyQueue max-heap panel */}
          <rect
            x={14}
            y={180}
            width={220}
            height={88}
            rx={6}
            style={{ fill: "var(--figure-panel)", stroke: "var(--border)", strokeWidth: 1 }}
          />
          <text
            x={24}
            y={194}
            textAnchor="start"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(9),
              fontWeight: 600,
              fill: "var(--figure-ink)",
            }}
          >
            ReadyQueue (max seq first)
          </text>
          {snap.readyQueue.length === 0 ? (
            <text
              x={124}
              y={234}
              textAnchor="middle"
              dominantBaseline="central"
              style={{
                fontFamily: "var(--figure-sans)",
                fontSize: cappedFontSize(9),
                fill: "var(--figure-muted)",
              }}
            >
              empty (backward complete)
            </text>
          ) : (
            snap.readyQueue.map((id, idx) => {
              const spec = NODE_BY_ID[id];
              const nodeSnap = snap.nodes[id];
              const cardX = 24 + idx * 98;
              const isNext = idx === 0;
              return (
                <g key={`rq-${id}`}>
                  <rect
                    x={cardX}
                    y={210}
                    width={90}
                    height={46}
                    rx={5}
                    style={{
                      fill: isNext ? "var(--figure-mlp)" : "var(--paper)",
                      stroke: isNext ? "var(--figure-accent)" : "var(--border)",
                      strokeWidth: isNext ? 1.8 : 1,
                    }}
                  />
                  <text
                    x={cardX + 45}
                    y={222}
                    textAnchor="middle"
                    dominantBaseline="central"
                    style={{
                      fontFamily: "var(--figure-mono)",
                      fontSize: cappedFontSize(9),
                      fontWeight: 700,
                      fill: "var(--figure-ink)",
                    }}
                  >
                    {spec.label}
                  </text>
                  <text
                    x={cardX + 45}
                    y={236}
                    textAnchor="middle"
                    dominantBaseline="central"
                    style={{
                      fontFamily: "var(--figure-mono)",
                      fontSize: cappedFontSize(8),
                      fill: isNext ? "var(--figure-accent)" : "var(--figure-muted)",
                    }}
                  >
                    seq={spec.sequenceNr} · {formatBuffer(nodeSnap)}
                  </text>
                  {isNext ? (
                    <text
                      x={cardX + 45}
                      y={249}
                      textAnchor="middle"
                      dominantBaseline="central"
                      style={{
                        fontFamily: "var(--figure-sans)",
                        fontSize: cappedFontSize(7.5),
                        fontWeight: 600,
                        fill: "var(--figure-accent)",
                      }}
                    >
                      next pop ↑
                    </text>
                  ) : null}
                </g>
              );
            })
          )}

          {/* Bottom-right: not_ready waiting map + InputBuffers */}
          <rect
            x={246}
            y={180}
            width={220}
            height={88}
            rx={6}
            style={{ fill: "var(--figure-panel)", stroke: "var(--border)", strokeWidth: 1 }}
          />
          <text
            x={256}
            y={194}
            textAnchor="start"
            dominantBaseline="central"
            style={{
              fontFamily: "var(--figure-mono)",
              fontSize: cappedFontSize(9),
              fontWeight: 600,
              fill: "var(--figure-ink)",
            }}
          >
            not_ready (deps &gt; 0)
          </text>
          {snap.notReady.length === 0 ? (
            <text
              x={356}
              y={234}
              textAnchor="middle"
              dominantBaseline="central"
              style={{
                fontFamily: "var(--figure-sans)",
                fontSize: cappedFontSize(9),
                fill: "var(--figure-muted)",
              }}
            >
              none waiting
            </text>
          ) : (
            snap.notReady.map((id, rowIdx) => {
              const spec = NODE_BY_ID[id];
              const nodeSnap = snap.nodes[id];
              const rowY = 212 + rowIdx * 14;
              const hasPartial = nodeSnap.bufferSlot !== null;
              return (
                <g key={`nr-${id}`}>
                  <text
                    x={256}
                    y={rowY}
                    textAnchor="start"
                    dominantBaseline="central"
                    style={{
                      fontFamily: "var(--figure-mono)",
                      fontSize: cappedFontSize(8.4),
                      fontWeight: hasPartial ? 700 : 400,
                      fill: hasPartial ? "var(--figure-straw)" : "var(--figure-ink)",
                    }}
                  >
                    {spec.label}
                  </text>
                  <text
                    x={338}
                    y={rowY}
                    textAnchor="middle"
                    dominantBaseline="central"
                    style={{
                      fontFamily: "var(--figure-mono)",
                      fontSize: cappedFontSize(8.2),
                      fill: hasPartial ? "var(--figure-straw)" : "var(--figure-muted)",
                    }}
                  >
                    deps={nodeSnap.deps}
                  </text>
                  <text
                    x={456}
                    y={rowY}
                    textAnchor="end"
                    dominantBaseline="central"
                    style={{
                      fontFamily: "var(--figure-mono)",
                      fontSize: cappedFontSize(8.2),
                      fontWeight: hasPartial ? 700 : 400,
                      fill: hasPartial ? "var(--figure-straw)" : "var(--figure-muted)",
                    }}
                  >
                    {formatBuffer(nodeSnap)}
                  </text>
                </g>
              );
            })
          )}
        </svg>
      </FigureDrawing>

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
          disabled={clampedStep === trace.length - 1}
          onClick={() => setStepIndex((s) => Math.min(trace.length - 1, s + 1))}
        >
          Next
        </Button>
        <Button variant="outline" size="sm" disabled={clampedStep === 0} onClick={() => setStepIndex(0)}>
          Reset
        </Button>
        <span className="ml-1 text-sm text-muted-foreground tabular-nums">
          Step {clampedStep} of {trace.length - 1}
        </span>
      </div>

      <FigureChoice
        name="Jump"
        label="Jump to backward pass step"
        value={String(clampedStep)}
        options={stepOptions}
        onChange={(next) => setStepIndex(Number(next))}
      />

      <FigureNumbers>
        <FigureNumber name="Popped">
          {snap.poppedNode
            ? `${NODE_BY_ID[snap.poppedNode].label} (seq=${NODE_BY_ID[snap.poppedNode].sequenceNr})`
            : "—"}
        </FigureNumber>
        <FigureNumber name="ReadyQueue">
          {snap.readyQueue.length > 0
            ? `[${snap.readyQueue.map((id) => NODE_BY_ID[id].label).join(", ")}]`
            : "[]"}
        </FigureNumber>
        <FigureNumber name="x.grad">{snap.xGrad !== null ? String(snap.xGrad) : "—"}</FigureNumber>
      </FigureNumbers>
      <FigureReadout>{snap.note}</FigureReadout>
    </>
  );
}
