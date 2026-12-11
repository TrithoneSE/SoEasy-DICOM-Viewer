/**
 * The CT brain network's posteriors → labels, as dcv/brain_ct.py postprocess + argmax (mri_synthseg's): posteriors
 * kept only in the largest connected piece of the brain, then of each topological class; argmax; network channel →
 * brain class. Pure (no DOM, no Volume): runs in brainct.worker.ts.
 */

/** Network output channels (sorted FreeSurfer labels) → brain classes (dcv/brain.py CLASSES; CSF → 0). */
export const CH_TO_CLASS = new Uint8Array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 16, 17, 1, 2, 3, 4, 5, 6,
  7, 8, 9, 10, 14, 15, 16, 17]);
/** mri_synthseg's topological classes per channel (left and right apart): the largest piece of each is kept. */
export const TOPOLOGY = [0, 4, 4, 4, 4, 5, 5, 6, 7, 8, 9, 1, 2, 3, 10, 11, 0, 12, 13, 14, 14, 14, 14, 15, 15, 16, 17, 18,
  19, 20, 21, 22, 23];
export const CHANNELS = 33;
const T = 0.25;

/** Python's round(): halves to even (dcv uses it for the box radii). */
export function pyRound(x: number): number {
  const f = Math.floor(x), d = x - f;
  return d > 0.5 ? f + 1 : d < 0.5 ? f : f % 2 === 0 ? f : f + 1;
}

/**
 * The largest 6-connected piece of a 0 / 1 mask (dims x-fastest: n0 × n1 × n2 with index (a·n1 + b)·n2 + c), in place;
 * `lab` is scratch of the same length. Like dcv/segment.py label_regions(mask) == 1 (vtkImageConnectivityFilter).
 */
export function keepLargest(mask: Uint8Array, dims: [number, number, number], lab: Int32Array, queue: Int32Array): void {
  const [n0, n1, n2] = dims, s1 = n2, s0 = n1 * n2, N = mask.length;
  lab.fill(0, 0, N);
  let next = 0, best = 0, bestN = 0;
  for (let i = 0; i < N; i++) {
    if (!mask[i] || lab[i]) continue;
    const id = ++next;
    let head = 0, tail = 0;
    queue[tail++] = i;
    lab[i] = id;
    while (head < tail) {
      const v = queue[head++];
      const c = v % n2, b = ((v - c) / n2) % n1, a = (v - c - b * n2) / s0;
      if (c > 0 && mask[v - 1] && !lab[v - 1]) { lab[v - 1] = id; queue[tail++] = v - 1; }
      if (c < n2 - 1 && mask[v + 1] && !lab[v + 1]) { lab[v + 1] = id; queue[tail++] = v + 1; }
      if (b > 0 && mask[v - s1] && !lab[v - s1]) { lab[v - s1] = id; queue[tail++] = v - s1; }
      if (b < n1 - 1 && mask[v + s1] && !lab[v + s1]) { lab[v + s1] = id; queue[tail++] = v + s1; }
      if (a > 0 && mask[v - s0] && !lab[v - s0]) { lab[v - s0] = id; queue[tail++] = v - s0; }
      if (a < n0 - 1 && mask[v + s0] && !lab[v + s0]) { lab[v + s0] = id; queue[tail++] = v + s0; }
    }
    if (tail > bestN) {
      bestN = tail;
      best = id;
    }
  }
  for (let i = 0; i < N; i++) mask[i] = mask[i] && lab[i] === best ? 1 : 0;
}

/** Posteriors in 32-bit floats, or 16-bit ones (Float16Array, the graphics chip's; not in TypeScript's ES2022 lib). */
export type Posteriors = { [i: number]: number; length: number };

/** numpy's float32 sum of channels 1..32 at voxel i (pairwise: eight running sums, then pairs). */
function brainSum(p: Posteriors, i: number, V: number): number {
  const f = Math.fround;
  const r = [0, 0, 0, 0, 0, 0, 0, 0];
  for (let j = 0; j < 8; j++) r[j] = p[(1 + j) * V + i];
  for (let k = 8; k < 32; k += 8) for (let j = 0; j < 8; j++) r[j] = f(r[j] + p[(1 + k + j) * V + i]);
  return f(f(f(r[0] + r[1]) + f(r[2] + r[3])) + f(f(r[4] + r[5]) + f(r[6] + r[7])));
}

/**
 * Brain classes on the network's grid from its posteriors p ([33][X·Y·Z], channel-major, changed in place).
 * progress(fraction) between the steps.
 */
export function labelsFromPosteriors(p: Posteriors, dims: [number, number, number], progress: (f: number) => void = () => undefined): Uint8Array {
  const V = dims[0] * dims[1] * dims[2];
  const mask = new Uint8Array(V), lab = new Int32Array(V), queue = new Int32Array(V);
  for (let i = 0; i < V; i++) mask[i] = brainSum(p, i, V) > T ? 1 : 0;
  keepLargest(mask, dims, lab, queue);
  for (let c = 1; c < CHANNELS; c++) {
    const o = c * V;
    for (let i = 0; i < V; i++) if (!mask[i]) p[o + i] = 0;
  }
  // m = p > 0.25 once, before any class is cut (dcv: m = p > 0.25, then the loop)
  const over = new Uint8Array(V);           // the class being cut: any of its channels above 0.25
  const classes = [...new Set(TOPOLOGY)].filter((t) => t > 0).sort((a, b) => a - b);
  const above: Uint8Array[] = [];           // per channel: p > 0.25 before the cuts
  for (let c = 0; c < CHANNELS; c++) {
    if (!TOPOLOGY[c]) continue;
    const a = new Uint8Array(V), o = c * V;
    for (let i = 0; i < V; i++) a[i] = p[o + i] > T ? 1 : 0;
    above[c] = a;
  }
  classes.forEach((tc, n) => {
    const idx = TOPOLOGY.map((t, c) => (t === tc ? c : -1)).filter((c) => c >= 0);
    over.fill(0);
    for (const c of idx) {
      const a = above[c];
      for (let i = 0; i < V; i++) if (a[i]) over[i] = 1;
    }
    if (idx.some((c) => above[c].some((v) => v))) keepLargest(over, dims, lab, queue);
    for (const c of idx) {
      const o = c * V;
      for (let i = 0; i < V; i++) if (!over[i]) p[o + i] = 0;
    }
    progress((n + 1) / classes.length);
  });
  const out = new Uint8Array(V);
  for (let i = 0; i < V; i++) {
    let best = 0, bv = p[i];
    for (let c = 1; c < CHANNELS; c++) {
      const v = p[c * V + i];
      if (v > bv) {
        bv = v;
        best = c;
      }
    }
    out[i] = CH_TO_CLASS[best];
  }
  return out;
}
