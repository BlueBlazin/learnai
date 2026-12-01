/**
 * Reverse-mode dynamic Kahn's backward scheduler (`compute_dependencies`,
 * `InputBuffer`, max-`sequence_nr` `ReadyQueue`) behind the
 * `ready-queue-backward` interactive figure, matching
 * `problems/nabla-internals/nabla-ready-queue`.
 *
 * Graph: `x = 2`, `h = 3*x = 6`, `a = h + 1 = 7`, `b = 2*h = 12`, `y = a * b = 84`.
 * Analytically: `y(x) = (3x + 1)(6x) = 18x^2 + 6x`, so `dy/dx = 36x + 6 = 78`.
 */

export type NodeId = "x" | "h" | "a" | "b" | "y";

export interface BackwardEdgeSpec {
  id: string;
  from: NodeId;
  to: NodeId;
  /** Local derivative multiplier on this backward edge. */
  multiplier: number;
  /** Human-readable multiplier label (e.g. "×b = 12"). */
  multiplierLabel: string;
  /** InputBuffer slot index on `to`. */
  inputNr: number;
}

export interface GraphNodeSpec {
  id: NodeId;
  label: string;
  opExpr: string;
  forwardValue: number;
  sequenceNr: number;
  numInputs: number;
  isLeaf: boolean;
}

export const DIAMOND_NODES: readonly GraphNodeSpec[] = [
  { id: "x", label: "Acc(x)", opExpr: "x = 2", forwardValue: 2, sequenceNr: 0, numInputs: 1, isLeaf: true },
  {
    id: "h",
    label: "Mul(h)",
    opExpr: "h = 3x = 6",
    forwardValue: 6,
    sequenceNr: 1,
    numInputs: 1,
    isLeaf: false,
  },
  {
    id: "a",
    label: "Add(a)",
    opExpr: "a = h+1 = 7",
    forwardValue: 7,
    sequenceNr: 2,
    numInputs: 1,
    isLeaf: false,
  },
  {
    id: "b",
    label: "Mul(b)",
    opExpr: "b = 2h = 12",
    forwardValue: 12,
    sequenceNr: 3,
    numInputs: 1,
    isLeaf: false,
  },
  {
    id: "y",
    label: "Mul(y)",
    opExpr: "y = a·b = 84",
    forwardValue: 84,
    sequenceNr: 4,
    numInputs: 1,
    isLeaf: false,
  },
];

export const DIAMOND_EDGES: readonly BackwardEdgeSpec[] = [
  { id: "y->a", from: "y", to: "a", multiplier: 12, multiplierLabel: "×b (12)", inputNr: 0 },
  { id: "y->b", from: "y", to: "b", multiplier: 7, multiplierLabel: "×a (7)", inputNr: 0 },
  { id: "b->h", from: "b", to: "h", multiplier: 2, multiplierLabel: "×2", inputNr: 0 },
  { id: "a->h", from: "a", to: "h", multiplier: 1, multiplierLabel: "×1", inputNr: 0 },
  { id: "h->x", from: "h", to: "x", multiplier: 3, multiplierLabel: "×3", inputNr: 0 },
];

export const NODE_BY_ID: Readonly<Record<NodeId, GraphNodeSpec>> = Object.fromEntries(
  DIAMOND_NODES.map((node) => [node.id, node]),
) as Record<NodeId, GraphNodeSpec>;

export type NodeRuntimeStatus = "waiting" | "ready" | "active" | "done";

export interface EdgeDelivery {
  edgeId: string;
  from: NodeId;
  to: NodeId;
  delta: number;
  prevSlot: number | null;
  newSlot: number;
  depsBefore: number;
  depsAfter: number;
  pushedToReady: boolean;
}

export interface NodeSnapshot {
  id: NodeId;
  deps: number;
  status: NodeRuntimeStatus;
  /** Accumulated value in InputBuffer slot 0, or null if untouched. */
  bufferSlot: number | null;
  /** Individual gradient contributions summed into slot 0 so far. */
  contributions: readonly number[];
}

export interface BackwardStepSnapshot {
  stepIndex: number;
  shortLabel: string;
  poppedNode: NodeId | null;
  poppedGrad: number | null;
  /** ReadyQueue ordered highest `sequenceNr` first (next pop is index 0). */
  readyQueue: readonly NodeId[];
  /** Nodes still waiting (`deps > 0`) that have received at least one gradient or are reachable. */
  notReady: readonly NodeId[];
  nodes: Readonly<Record<NodeId, NodeSnapshot>>;
  /** Edges that fired during this step. */
  activeDeliveries: readonly EdgeDelivery[];
  /** All edge ids that have fired in steps `<= stepIndex`. */
  firedEdges: readonly string[];
  xGrad: number | null;
  note: string;
}

/**
 * Iterative `compute_dependencies` on the diamond backward graph starting from
 * `rootId`, expanding each reachable node's outgoing backward edges once.
 */
export function computeDependencies(
  rootId: NodeId,
  edges: readonly BackwardEdgeSpec[] = DIAMOND_EDGES,
): Record<NodeId, number> {
  const deps: Partial<Record<NodeId, number>> = { [rootId]: 0 };
  const visited = new Set<NodeId>();
  const stack: NodeId[] = [rootId];

  while (stack.length > 0) {
    const current = stack.pop();
    if (!current || visited.has(current)) continue;
    visited.add(current);
    for (const edge of edges) {
      if (edge.from !== current) continue;
      deps[edge.to] = (deps[edge.to] ?? 0) + 1;
      if (!visited.has(edge.to)) stack.push(edge.to);
    }
  }

  return deps as Record<NodeId, number>;
}

/**
 * Run the exact dynamic Kahn's backward loop (`compute_dependencies`,
 * `InputBuffer`, max-`sequence_nr` `ReadyQueue`) and return snapshots for step
 * 0 (initialization) through step 5 (completion).
 */
export function simulateReadyQueueBackward(): readonly BackwardStepSnapshot[] {
  const deps = computeDependencies("y");
  const slots: Record<NodeId, number | null> = { x: null, h: null, a: null, b: null, y: 1 };
  const contributions: Record<NodeId, number[]> = { x: [], h: [], a: [], b: [], y: [1] };
  const done = new Set<NodeId>();
  const ready: NodeId[] = ["y"];
  const firedEdges = new Set<string>();
  let xGrad: number | null = null;

  const sortReadyDesc = () => {
    ready.sort((lhs, rhs) => NODE_BY_ID[rhs].sequenceNr - NODE_BY_ID[lhs].sequenceNr);
  };

  const makeNodesRecord = (activeId: NodeId | null): Record<NodeId, NodeSnapshot> => {
    const readySet = new Set(ready);
    const out = {} as Record<NodeId, NodeSnapshot>;
    for (const spec of DIAMOND_NODES) {
      const id = spec.id;
      let status: NodeRuntimeStatus = "waiting";
      if (id === activeId) status = "active";
      else if (done.has(id)) status = "done";
      else if (readySet.has(id)) status = "ready";
      out[id] = {
        id,
        deps: deps[id],
        status,
        bufferSlot: slots[id],
        contributions: [...contributions[id]],
      };
    }
    return out;
  };

  const waitingNodes = () =>
    DIAMOND_NODES.map((n) => n.id)
      .filter((id) => deps[id] > 0)
      .sort((lhs, rhs) => NODE_BY_ID[rhs].sequenceNr - NODE_BY_ID[lhs].sequenceNr);

  const snapshots: BackwardStepSnapshot[] = [
    {
      stepIndex: 0,
      shortLabel: "Init",
      poppedNode: null,
      poppedGrad: null,
      readyQueue: [...ready],
      notReady: waitingNodes(),
      nodes: makeNodesRecord(null),
      activeDeliveries: [],
      firedEdges: [],
      xGrad: null,
      note: "compute_dependencies counts incoming edges: Mul(h) has deps = 2 (fan-out to a and b). Only root Mul(y) starts at deps = 0 and enters ReadyQueue with grad [1].",
    },
  ];

  let stepIndex = 0;
  while (ready.length > 0) {
    sortReadyDesc();
    const current = ready.shift();
    if (!current) break;
    const poppedGrad = slots[current] ?? 0;
    stepIndex += 1;

    const deliveries: EdgeDelivery[] = [];
    if (NODE_BY_ID[current].isLeaf) {
      xGrad = poppedGrad;
    } else {
      for (const edge of DIAMOND_EDGES) {
        if (edge.from !== current) continue;
        const delta = poppedGrad * edge.multiplier;
        const prevSlot = slots[edge.to];
        const newSlot = (prevSlot ?? 0) + delta;
        slots[edge.to] = newSlot;
        contributions[edge.to].push(delta);
        const depsBefore = deps[edge.to];
        const depsAfter = depsBefore - 1;
        deps[edge.to] = depsAfter;
        const pushedToReady = depsAfter === 0;
        if (pushedToReady) {
          ready.push(edge.to);
        }
        firedEdges.add(edge.id);
        deliveries.push({
          edgeId: edge.id,
          from: current,
          to: edge.to,
          delta,
          prevSlot,
          newSlot,
          depsBefore,
          depsAfter,
          pushedToReady,
        });
      }
      sortReadyDesc();
    }

    let note: string;
    if (current === "y") {
      note =
        "Pop Mul(y) (seq 4) with [1]. Both Add(a) (+12) and Mul(b) (+7) drop to deps 0; ReadyQueue orders Mul(b) ahead of Add(a) because seq 3 > seq 2.";
    } else if (current === "b") {
      note =
        "Pop Mul(b) (seq 3) before Add(a) (seq 2). Delivers 7×2 = 14 into Mul(h)'s InputBuffer, dropping deps[Mul(h)] 2 → 1 (stays in not_ready).";
    } else if (current === "a") {
      note =
        "Pop Add(a) (seq 2) with [12]. Adds 12×1 = 12 into Mul(h)'s InputBuffer (14 + 12 = 26) and drops deps[Mul(h)] 1 → 0, pushing Mul(h) to ReadyQueue.";
    } else if (current === "h") {
      note =
        "Pop Mul(h) (seq 1) with merged grad [26]. Delivers 26×3 = 78 to Acc(x), dropping deps[Acc(x)] 1 → 0 and pushing Acc(x) to ReadyQueue.";
    } else {
      note =
        "Pop Acc(x) (seq 0) with [78]. Writes x.grad = 78, matching d((3x+1)(6x))/dx = 36(2) + 6 = 78. ReadyQueue is empty: backward complete.";
    }

    snapshots.push({
      stepIndex,
      shortLabel: `${stepIndex}: ${current}`,
      poppedNode: current,
      poppedGrad,
      readyQueue: [...ready],
      notReady: waitingNodes(),
      nodes: makeNodesRecord(current),
      activeDeliveries: deliveries,
      firedEdges: [...firedEdges],
      xGrad,
      note,
    });

    done.add(current);
  }

  return snapshots;
}

/** Step index at which `nodeId` is popped. */
export function popStepOf(snapshots: readonly BackwardStepSnapshot[], nodeId: NodeId): number {
  const found = snapshots.find((snap) => snap.poppedNode === nodeId);
  return found ? found.stepIndex : 0;
}
