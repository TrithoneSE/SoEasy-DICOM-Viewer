/**
 * Brain structures of a CT head (white matter, cortex, ventricles, deep grey nuclei, cerebellum, brain stem):
 * SynthSeg-robust 2.0 run in the browser with onnxruntime-web (brainct.worker.ts), a port of dcv/brain_ct.py so the
 * labels are the desktop app's. Computers only: the network needs ~3 GB at once for an adult head on its 1 mm grid,
 * more than Safari gives a page on an iPhone or iPad (tested: an iPhone 17 closed the page), and a coarser grid or
 * pieces of the head make it lose structures (tested on 23 CTs).
 *
 * Pipeline (as the desktop): a 1 mm grid, axes Right, Anterior, Superior, over a box around the brain (soft tissue
 * 15..60 HU in 2 mm block means, eroded, its largest piece, 10 mm around it; sides multiples of 32); clip to 0..80 HU,
 * scale to 0..1; the network; posteriors kept in the largest pieces (brainpost.ts); labels back on the series by
 * nearest neighbour.
 */
import type { V3 } from "../geometry";
import type { Volume } from "../dicom/volume";
import { boxDilate } from "../vr/mr";
import { gridOf, toIndex, toWorld } from "../vr/venography";
import { keepLargest, labelsFromPosteriors, pyRound } from "./brainpost";
import { runUnetGpu } from "./brainct.gpu";
import { readOnnx } from "./brainmr.gpu";
import { readAll } from "./download";
import type { Grown } from "./segment";

const BRAIN_HU = [15, 60];
const MARGIN_MM = 10;
const MIN_STEM_ML = 5;
const MIN_CEREBELLUM_ML = 50;
export const MIN_BRAIN_ML = 400;
/** The largest grid the browser's 4 GB of WebAssembly memory takes (~0.65 kB a voxel; adult heads: 4.1-4.9 M;
 *  160 × 192 × 160 = 4.9 M ran, 160 × 192 × 192 = 5.9 M stopped with std::bad_alloc). */
export const MAX_VOXELS = 5_800_000;
/** Grid axes in patient LPS: Right, Anterior, Superior. */
const AXES: V3[] = [[-1, 0, 0], [0, -1, 0], [0, 0, 1]];

/** Brain classes (dcv/brain.py CLASSES). */
export const CLASSES = ["Unknown", "Cerebral white matter", "Cerebral cortex", "Lateral ventricle", "Inferior lateral ventricle",
  "Cerebellum white matter", "Cerebellum cortex", "Thalamus", "Caudate", "Putamen", "Pallidum", "3rd ventricle",
  "4th ventricle", "Brain stem", "Hippocampus", "Amygdala", "Accumbens area", "Ventral DC"];

/** The structures shown as segments (dcv/brain.py STRUCTURES): name, classes, colour, opacity in the desktop's 3D. */
export const STRUCTURES: [string, number[], [number, number, number], number][] = [
  ["Cortex (grey matter)", [2], [0.80, 0.45, 0.45], 0.2],
  ["White matter", [1], [0.93, 0.93, 0.90], 0.2],
  ["Ventricles", [3, 4, 11, 12], [0.25, 0.55, 1.00], 1.0],
  ["Thalamus", [7], [0.10, 0.65, 0.25], 1.0],
  ["Caudate", [8], [0.48, 0.73, 0.86], 1.0],
  ["Putamen + pallidum", [9, 10], [0.90, 0.30, 0.70], 1.0],
  ["Hippocampus + amygdala", [14, 15], [0.90, 0.85, 0.15], 1.0],
  ["Accumbens + ventral DC", [16, 17], [0.80, 0.55, 0.20], 1.0],
  ["Cerebellum", [5, 6], [0.95, 0.65, 0.25], 0.6],
  ["Brain stem", [13], [0.55, 0.65, 0.72], 0.8],
];

/** Worth offering: a CT covering at least 100 mm on two axes and 60 mm on the third (a head or most of one), with
 *  patient coordinates. */
export function suitable(vol: Volume): boolean {
  if (vol.modality !== "CT" || vol.rgb || vol.run || !vol.positions || Math.min(vol.n, vol.rows, vol.cols) < 16) return false;
  const ext = [vol.n * vol.spacing[0], vol.rows * vol.spacing[1], vol.cols * vol.spacing[2]].sort((a, b) => a - b);
  return ext[0] >= 60 && ext[1] >= 100;
}

/** A computer (not a phone or tablet): only there does a page get the memory the network needs. */
export function isComputer(): boolean {
  const ua = navigator.userAgent;
  if (/iPhone|iPad|iPod|Android|Mobile/i.test(ua)) return false;
  if (/Macintosh/.test(ua) && navigator.maxTouchPoints > 1) return false;          // an iPad asking for desktop sites
  const d = (navigator as Navigator & { userAgentData?: { mobile?: boolean } }).userAgentData;
  return !d?.mobile;
}

export interface BrainGrid {
  origin: V3;
  shape: [number, number, number];
}

/** (z, y, x) block means of st voxels (the noise averaged away). */
function blockMean(vol: Volume, st: [number, number, number]): { m: Float32Array; dims: [number, number, number] } {
  const [a, b, c] = st;
  const nz = Math.floor(vol.n / a), ny = Math.floor(vol.rows / b), nx = Math.floor(vol.cols / c);
  const out = new Float32Array(nz * ny * nx);
  const d = vol.data, R = vol.rows, C = vol.cols, k = 1 / (a * b * c);
  for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
    let s = 0;
    for (let dz = 0; dz < a; dz++) for (let dy = 0; dy < b; dy++) {
      const row = ((z * a + dz) * R + y * b + dy) * C + x * c;
      for (let dx = 0; dx < c; dx++) s += d[row + dx];
    }
    out[(z * ny + y) * nx + x] = s * k;
  }
  return { m: out, dims: [nz, ny, nx] };
}

/** The 1 mm R / A / S grid around the brain (dcv/brain_ct.py brain_box); null when no brain-sized soft tissue. */
export function brainGrid(vol: Volume): BrainGrid | null {
  const g = gridOf(vol);
  if (!g) return null;
  const st = vol.spacing.map((s) => Math.max(1, pyRound(2 / s))) as [number, number, number];
  const { m: sub, dims } = blockMean(vol, st);
  const [nz, ny, nx] = dims, N = sub.length;
  const sp = vol.spacing.map((s, i) => s * st[i]);
  const m = new Uint8Array(N);
  for (let i = 0; i < N; i++) m[i] = sub[i] >= BRAIN_HU[0] && sub[i] <= BRAIN_HU[1] ? 1 : 0;
  const r = sp.map((s) => Math.max(1, pyRound(4 / s))) as [number, number, number];
  const rx: [number, number, number] = [r[2], r[1], r[0]], xyz: [number, number, number] = [nx, ny, nz];
  // erosion: outside the grid counts as inside the mask (dcv: ~dilate(~m))
  const inv = new Uint8Array(N);
  for (let i = 0; i < N; i++) inv[i] = m[i] ? 0 : 1;
  const di = boxDilate(inv, xyz, rx);
  const core = new Uint8Array(N);
  let any = false;
  for (let i = 0; i < N; i++) if (!di[i]) core[i] = 1, any = true;
  if (!any) return null;
  keepLargest(core, dims, new Int32Array(N), new Int32Array(N));
  const big = boxDilate(core, xyz, rx);
  const lo: V3 = [Infinity, Infinity, Infinity], hi: V3 = [-Infinity, -Infinity, -Infinity];
  let count = 0;
  for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
    const i = (z * ny + y) * nx + x;
    if (!big[i] || !m[i]) continue;
    if (count++ % 7) continue;                       // every 7th voxel (dcv: argwhere(big)[::7])
    const w = toWorld(g, x * st[2] + (st[2] - 1) / 2, y * st[1] + (st[1] - 1) / 2, z * st[0] + (st[0] - 1) / 2);
    for (let k = 0; k < 3; k++) {
      lo[k] = Math.min(lo[k], w[k]);
      hi[k] = Math.max(hi[k], w[k]);
    }
  }
  if (!count) return null;
  const ext = [0, 1, 2].map((k) => hi[k] - lo[k] + 2 * MARGIN_MM);
  if (ext.some((e) => e < 100 || e > 240)) return null;
  const shape = ext.map((e) => Math.max(128, Math.ceil(e / 32) * 32)) as [number, number, number];
  const extra = shape.map((s, k) => s - ext[k]);
  return { origin: [hi[0] + MARGIN_MM + extra[0] / 2, hi[1] + MARGIN_MM + extra[1] / 2, lo[2] - MARGIN_MM - extra[2] / 2], shape };
}

/**
 * A box over MAX_VOXELS: two overlapping pieces along its longest side (the first of equal ones, like numpy argmax),
 * each 32 mm shorter than the box (more when needed, never under 160 mm or half the side + 32). Null when the box fits
 * at once, or when no such pair fits. Two 160 mm pieces of a 192 mm side gave the whole box's labels in 99.0-99.8 % of
 * the brain on 7 head CTs (smallest Dice of a structure 0.88-0.99, the quality check unchanged; the network's own
 * change for a 1 mm shift of the box is 10-15 %); 96-128 mm pieces lose whole structures.
 */
export function tilesFor(shape: [number, number, number]): { axis: number; size: number } | null {
  const V = shape[0] * shape[1] * shape[2];
  if (V <= MAX_VOXELS) return null;
  let axis = 0;
  for (let a = 1; a < 3; a++) if (shape[a] > shape[axis]) axis = a;
  const n = shape[axis];
  for (let size = n - 32; size >= Math.max(160, n / 2 + 32); size -= 32) {
    if ((V / n) * size <= MAX_VOXELS) return { axis, size };
  }
  return null;
}

/** The network's input: HU trilinear on the grid (index (i·Y + j)·Z + k, i = R, j = A, k = S), -1000 outside the
 *  series, clipped to 0..80 and scaled to 0..1 (dcv/brain_ct.py resample, mr.py _trilinear in float32). */
export function networkInput(vol: Volume, { origin, shape }: BrainGrid): Float32Array {
  const g = gridOf(vol)!;
  const [X, Y, Z] = shape;
  const out = new Float32Array(X * Y * Z);
  const d = vol.data, nz = vol.n, ny = vol.rows, nx = vol.cols, f = Math.fround, s80 = f(1 / 80);
  const clamp = (v: number, a: number, b: number) => (v < a ? a : v > b ? b : v);
  for (let i = 0; i < X; i++) for (let j = 0; j < Y; j++) {
    const row = (i * Y + j) * Z;
    for (let k = 0; k < Z; k++) {
      const q = toIndex(g, [origin[0] - i, origin[1] - j, origin[2] + k]);
      const qx = q[0], qy = q[1], qz = q[2];
      let v = -1000;
      if (qz > -0.5 && qz < nz - 0.5 && qy > -0.5 && qy < ny - 0.5 && qx > -0.5 && qx < nx - 0.5) {
        const z0 = clamp(Math.floor(qz), 0, nz - 1), y0 = clamp(Math.floor(qy), 0, ny - 1), x0 = clamp(Math.floor(qx), 0, nx - 1);
        const z1 = Math.min(z0 + 1, nz - 1), y1 = Math.min(y0 + 1, ny - 1), x1 = Math.min(x0 + 1, nx - 1);
        const fz = f(clamp(qz - z0, 0, 1)), fy = f(clamp(qy - y0, 0, 1)), fx = f(clamp(qx - x0, 0, 1));
        const wz = [f(1 - fz), fz], wy = [f(1 - fy), fy], wx = [f(1 - fx), fx], zs = [z0, z1], ys = [y0, y1], xs = [x0, x1];
        let acc = 0;
        for (let a1 = 0; a1 < 2; a1++) for (let b1 = 0; b1 < 2; b1++) for (let c1 = 0; c1 < 2; c1++) {
          const w = f(f(wz[a1] * wy[b1]) * wx[c1]);
          acc = f(acc + f(d[(zs[a1] * ny + ys[b1]) * nx + xs[c1]] * w));
        }
        v = acc;
      }
      out[row + k] = f(clamp(v, 0, 80) * s80);
    }
  }
  return out;
}

const rint = (v: number) => pyRound(v);              // numpy rint: halves to even, like Python's round

/** Labels of the grid back on the series' voxels (nearest), only over the grid's box (dcv/brain_ct.py to_series). */
export function toSeries(lab: Uint8Array, { origin, shape }: BrainGrid, vol: Volume): Uint8Array {
  const g = gridOf(vol)!;
  const [X, Y, Z] = shape;
  // grid ijk of a world point: AXES are ±unit axes, so ijk = (-(w0 - o0), -(w1 - o1), w2 - o2)
  const gridOfWorld = (w: V3): V3 => [AXES[0][0] * (w[0] - origin[0]), AXES[1][1] * (w[1] - origin[1]), AXES[2][2] * (w[2] - origin[2])];
  const w0 = toWorld(g, 0, 0, 0);
  const g0 = gridOfWorld(w0);
  // per series index step (z, y, x): its displacement on the grid
  const steps = [toWorld(g, 0, 0, 1), toWorld(g, 0, 1, 0), toWorld(g, 1, 0, 0)].map((w) => {
    const a = gridOfWorld(w);
    return [a[0] - g0[0], a[1] - g0[1], a[2] - g0[2]] as V3;
  });
  // the series' (z, y, x) of the grid's corners: solve g0 + M · zyx = corner, M = [steps] as columns
  const M = [steps[0][0], steps[1][0], steps[2][0], steps[0][1], steps[1][1], steps[2][1], steps[0][2], steps[1][2], steps[2][2]];
  const Mi = inverse3(M);
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const ci of [0, X]) for (const cj of [0, Y]) for (const ck of [0, Z]) {
    const d = [ci - g0[0], cj - g0[1], ck - g0[2]];
    for (let r = 0; r < 3; r++) {
      const v = Mi[r * 3] * d[0] + Mi[r * 3 + 1] * d[1] + Mi[r * 3 + 2] * d[2];
      lo[r] = Math.min(lo[r], v);
      hi[r] = Math.max(hi[r], v);
    }
  }
  const dimsS = [vol.n, vol.rows, vol.cols];
  const L = lo.map((v) => Math.max(0, Math.floor(v))), H = hi.map((v, r) => Math.min(Math.ceil(v) + 1, dimsS[r]));
  const out = new Uint8Array(vol.n * vol.rows * vol.cols);
  if (H.some((h, r) => h <= L[r])) return out;
  for (let z = L[0]; z < H[0]; z++) for (let y = L[1]; y < H[1]; y++) {
    const row = (z * vol.rows + y) * vol.cols;
    for (let x = L[2]; x < H[2]; x++) {
      const i = rint(g0[0] + y * steps[1][0] + x * steps[2][0] + z * steps[0][0]);
      const j = rint(g0[1] + y * steps[1][1] + x * steps[2][1] + z * steps[0][1]);
      const k = rint(g0[2] + y * steps[1][2] + x * steps[2][2] + z * steps[0][2]);
      if (i >= 0 && i < X && j >= 0 && j < Y && k >= 0 && k < Z) out[row + x] = lab[(i * Y + j) * Z + k];
    }
  }
  return out;
}

function inverse3(m: number[]): number[] {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C;
  return [A / det, -(b * i - c * h) / det, (b * f - c * e) / det, B / det, (a * i - c * g) / det, -(a * f - c * d) / det,
    C / det, -(a * h - b * g) / det, (a * e - b * d) / det];
}

/** Why the result does not look whole (the brain stem or the cerebellum lost: a noisy scan, a large lesion); null when
 *  it does (dcv/brain_ct.py quality). */
export function quality(labels: Uint8Array, spacing: [number, number, number]): string | null {
  const ml = (spacing[0] * spacing[1] * spacing[2]) / 1000;
  let stem = 0, cbl = 0;
  for (let i = 0; i < labels.length; i++) {
    if (labels[i] === 13) stem++;
    else if (labels[i] === 6) cbl++;
  }
  const s = stem * ml, c = cbl * ml;
  if (s >= MIN_STEM_ML && c >= MIN_CEREBELLUM_ML) return null;
  return `The result looks incomplete (brain stem ${Math.round(s)} ml, cerebellar cortex ${Math.round(c)} ml): the network ` +
    "lost its way on this scan, usually a noisy one (thick slices, a sharp kernel, artefacts in the posterior fossa) or " +
    "one with a large lesion. Read the structures with care.";
}

export interface Structure {
  name: string;
  color: [number, number, number];
  opacity: number;
  grown: Grown;
}

/** The structures (STRUCTURES) of the series' labels as boxed masks; empty ones left out. */
export function structures(labels: Uint8Array, vol: Volume): Structure[] {
  const lut = new Uint8Array(256);
  STRUCTURES.forEach(([, classes], k) => classes.forEach((c) => (lut[c] = k + 1)));
  const n = STRUCTURES.length, R = vol.rows, C = vol.cols;
  const lo = Array.from({ length: n + 1 }, () => [Infinity, Infinity, Infinity]);
  const hi = Array.from({ length: n + 1 }, () => [-1, -1, -1]);
  const cnt = new Float64Array(n + 1);
  for (let z = 0; z < vol.n; z++) for (let y = 0; y < R; y++) {
    const row = (z * R + y) * C;
    for (let x = 0; x < C; x++) {
      const k = lut[labels[row + x]];
      if (!k) continue;
      cnt[k]++;
      const l = lo[k], h = hi[k];
      if (z < l[0]) l[0] = z;
      if (y < l[1]) l[1] = y;
      if (x < l[2]) l[2] = x;
      if (z > h[0]) h[0] = z;
      if (y > h[1]) h[1] = y;
      if (x > h[2]) h[2] = x;
    }
  }
  const out: Structure[] = [];
  for (let k = 1; k <= n; k++) {
    if (!cnt[k]) continue;
    const off = lo[k] as [number, number, number];
    const dims = [0, 1, 2].map((a) => hi[k][a] - off[a] + 1) as [number, number, number];
    const sub = new Uint8Array(dims[0] * dims[1] * dims[2]);
    for (let z = 0; z < dims[0]; z++) for (let y = 0; y < dims[1]; y++) {
      const src = ((z + off[0]) * R + y + off[1]) * C + off[2], dst = (z * dims[1] + y) * dims[2];
      for (let x = 0; x < dims[2]; x++) if (lut[labels[src + x]] === k) sub[dst + x] = 1;
    }
    const [name, , c, opacity] = STRUCTURES[k - 1];
    out.push({ name, color: c.map((v) => Math.round(v * 255)) as [number, number, number], opacity, grown: { sub, off, dims, count: cnt[k] } });
  }
  return out;
}

/** White matter + cortex (ml): how much brain the network found. */
export function brainMl(list: Structure[], spacing: [number, number, number]): number {
  const ml = (spacing[0] * spacing[1] * spacing[2]) / 1000;
  return list.filter((s) => s.name === STRUCTURES[0][0] || s.name === STRUCTURES[1][0]).reduce((a, s) => a + s.grown.count * ml, 0);
}

// ------------------------------------------------------------------ running it
const RUNNING = "soeasy-ctbrain-running";
const CRASHED = "soeasy-ctbrain-crashed";
try {
  // a run that never finished: the browser ended the page (out of memory); remembered, so it is not offered blindly again
  if (localStorage.getItem(RUNNING)) {
    localStorage.setItem(CRASHED, localStorage.getItem(RUNNING)!);
    localStorage.removeItem(RUNNING);
  }
} catch { /* storage off */ }

/** Marks a run as under way (on) or over (off): a mark left at the next start means the page was closed. */
export function markRunning(on: boolean) {
  try {
    if (on) localStorage.setItem(RUNNING, new Date().toISOString());
    else localStorage.removeItem(RUNNING);
  } catch { /* storage off */ }
}

/** A run here closed the page before (the browser ran out of memory). */
export function crashedBefore(): boolean {
  try {
    return !!localStorage.getItem(CRASHED);
  } catch {
    return false;
  }
}

export interface BrainResult {
  labels: Uint8Array;
  list: Structure[];
  warn: string | null;
  netMs: number;
  totalMs: number;
}

/** The brain structures of a CT head. say(text, fraction?) shows the steps. Throws with a reason for the user. */
export async function segmentCt(vol: Volume, say: (text: string, f?: number) => void): Promise<BrainResult> {
  const t0 = performance.now();
  say("Finding the brain…");
  await new Promise((r) => setTimeout(r, 0));
  const grid = brainGrid(vol);
  if (!grid) throw new Error("No brain-sized soft tissue was found: it needs a CT of the head.");
  const voxels = grid.shape[0] * grid.shape[1] * grid.shape[2];
  const tiles = tilesFor(grid.shape);
  if (voxels > MAX_VOXELS && !isComputer()) {
    // shortcut: no pieces on the graphics chip, a box this big (rare) needs a computer; add tiles if phones hit it
    throw new Error(`The box around this head's soft tissue is ${grid.shape.join(" × ")} mm, more than a phone can take: use a computer.`);
  }
  if (voxels > MAX_VOXELS && !tiles) {
    throw new Error(`The box around this head's soft tissue is ${grid.shape.join(" × ")} mm (${(voxels / 1e6).toFixed(1)} million ` +
      `voxels), more than a browser's 4 GB can take even in two pieces: use the desktop app.`);
  }
  say("Putting it on the network's 1 mm grid…");
  await new Promise((r) => setTimeout(r, 0));
  const x = networkInput(vol, grid);
  const { labels: lab, netMs } = await network(x, grid.shape, tiles, say);
  say("Putting the labels back on the series…");
  await new Promise((r) => setTimeout(r, 0));
  const labels = toSeries(lab, grid, vol);
  const list = structures(labels, vol);
  return { labels, list, warn: quality(labels, vol.spacing), netMs, totalMs: performance.now() - t0 };
}

/** The graphics chip first (computers too: 14 s instead of ~1 min on a laptop, labels 99.77 % the same), the processor
 *  when a computer's chip cannot (no WebGPU, an error) or the box needs two pieces. */
async function network(x: Float32Array, shape: [number, number, number], tiles: { axis: number; size: number } | null,
  say: (text: string, f?: number) => void): Promise<{ labels: Uint8Array; netMs: number }> {
  if (!isComputer()) return onGpu(x, shape, say);
  if (!tiles && "gpu" in navigator) {
    try {
      return await onGpu(x, shape, say);
    } catch (e) {
      console.warn(e);
      say("The graphics chip could not run it: on the processor instead…");
    }
  }
  return runNetwork("ct", x, shape, tiles, say);
}

/** The CT networks on the graphics chip (brainct.gpu.ts): ~0.9 GB instead of ~3 GB. */
async function onGpu(x: Float32Array, shape: [number, number, number], say: (text: string, f?: number) => void): Promise<{ labels: Uint8Array; netMs: number }> {
  say("Downloading the network (58 MB, once)…", 0);
  const url = new URL("ctbrain/model.onnx", document.baseURI);
  // once more on "Load failed": Safari can reuse a connection the server has just closed
  const r = await fetch(url).catch(() => fetch(url));
  if (!r.ok) throw new Error(`The network is not on this site (${r.status}).`);
  const bytes = await readAll(r, (f) => say("Downloading the network (58 MB, once)…", f));
  const model = readOnnx(bytes);
  const t = performance.now();
  markRunning(true);
  try {
    const { post } = await runUnetGpu(model, x, shape, (f) => say("Running the networks on the graphics chip…", f));
    const netMs = performance.now() - t;
    say("Keeping the connected structures…", 0);
    await new Promise((res) => setTimeout(res, 0));
    const labels = labelsFromPosteriors(post, shape, (f) => say("Keeping the connected structures…", f));
    return { labels, netMs };
  } catch (e) {
    throw new Error(`The network could not run on this device's graphics chip: ${e instanceof Error ? e.message : e}`);
  } finally {
    markRunning(false);
  }
}

/** One run of a brain network in its own worker (brainct.worker.ts), ended afterwards (its ~3 GB go back). */
export async function runNetwork(net: "ct" | "mr", x: Float32Array, shape: [number, number, number],
  tiles: { axis: number; size: number } | null, say: (text: string, f?: number) => void): Promise<{ labels: Uint8Array; netMs: number }> {
  // half the logical processors (hyper-threads add nothing here: 8 on a 4-core PC took 63 s, 4 took 57 s), at most 8
  const threads = self.crossOriginIsolated ? Math.max(1, Math.min(8, Math.ceil((navigator.hardwareConcurrency || 1) / 2))) : 1;
  const base = new URL("ctbrain/", document.baseURI).href;
  const worker = new Worker(new URL("./brainct.worker.ts", import.meta.url), { type: "module" });
  // the runtime tells nothing while the network runs: a percentage from the time it took here before (per million
  // voxels, this many threads), else from a 4-core laptop's; it waits at 95 % for a slower run
  const key = `soeasy-brain-ms-${net}-${threads}`, mvox = (shape[0] * shape[1] * shape[2] * (tiles ? (2 * tiles.size) / shape[tiles.axis] : 1)) / 1e6;
  let rate = (net === "ct" ? 11600 : 300) * (4 / Math.min(4, threads));
  try {
    rate = Number(localStorage.getItem(key)) || rate;
  } catch { /* storage off */ }
  let started = 0, text = "", timer = 0;
  markRunning(true);
  try {
    return await new Promise<{ labels: Uint8Array; netMs: number }>((resolve, reject) => {
      worker.onmessage = (e: MessageEvent<import("./brainct.worker").BrainReply>) => {
        const m = e.data;
        if (m.type === "progress" && m.text.startsWith("Running the network")) {
          text = m.text;
          if (!started) {
            started = performance.now();
            const tick = () => say(text, Math.min(0.95, (performance.now() - started) / (rate * mvox)));
            tick();
            timer = window.setInterval(tick, 500);
          }
        } else if (m.type === "progress") {
          clearInterval(timer);
          say(m.text, m.f);
        } else if (m.type === "done") {
          clearInterval(timer);
          try {
            localStorage.setItem(key, String(m.netMs / mvox));
          } catch { /* storage off */ }
          resolve(m);
        } else reject(new Error(`The network could not run: ${m.message}`));
      };
      worker.onerror = (e) => reject(new Error(`The network could not run: ${e.message || "the worker stopped"}`));
      const req: import("./brainct.worker").BrainRequest = { net, x, shape, base, threads, tiles };
      worker.postMessage(req, [x.buffer]);
    });
  } finally {
    clearInterval(timer);
    worker.terminate();
    markRunning(false);
  }
}
