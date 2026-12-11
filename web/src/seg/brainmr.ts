/**
 * Brain structures of an MR head (white matter, cortex, ventricles, deep grey nuclei, cerebellum, brain stem): the
 * desktop app's MeshNet (dcv/brain.py; dcv/models/brain_mindmap16.onnx, made by tools/build_mindmap_onnx.py from the
 * same weights) run in the browser with onnxruntime-web (brainct.worker.ts). Computers only, as the CT one: its 16
 * channels over the 256³ grid take ~1 GB each, a few of them at once.
 *
 * Pipeline as the desktop (brainchop-core): the series' values on 0..255 (the top 2 % of the non-zero voxels
 * saturate), conformed to 256³ at 1 mm, axes Left, Inferior, Anterior, the series' centre on 128, trilinear, rounded;
 * normalised by the 5th / 95th percentile; the network's argmax; labels back on the series by nearest neighbour. The
 * network runs in 32-bit floats (the desktop keeps its activations in 16 bits): on an adult T1, 99.98 % of the brain's
 * voxels agreed with the desktop's (Dice 0.999-1.000 per class), in about 45 s.
 */
import type { V3 } from "../geometry";
import type { Volume } from "../dicom/volume";
import { sequenceKind } from "../vr/mr";
import { pyRound } from "./brainpost";
import { isComputer, markRunning, runNetwork, structures, type BrainResult } from "./brainct";
import { readOnnxWeights, runMeshNetGpu } from "./brainmr.gpu";

const N = 256;
/** MR kinds the network is not for (dcv/brain.py NOT_BRAIN_SERIES). */
const NOT_BRAIN = new Set(["tof", "pc", "fused", "mip", "dwi", "angio"]);

/** Worth offering: an MR volume (not an angiography, a diffusion or a projection) covering at least 100 mm on two axes
 *  and 30 mm on the third, with patient coordinates (dcv/brain.py suitable). */
export function suitable(vol: Volume): boolean {
  // an enhanced multiframe stack counts (its frames have positions); a picture run has none
  if (vol.modality !== "MR" || vol.rgb || !vol.positions || Math.min(vol.n, vol.rows, vol.cols) < 16) return false;
  if (NOT_BRAIN.has(sequenceKind(vol.description, vol.imageType ?? []))) return false;
  const ext = [vol.n * vol.spacing[0], vol.rows * vol.spacing[1], vol.cols * vol.spacing[2]].sort((a, b) => a - b);
  return ext[0] >= 30 && ext[1] >= 100;
}

const f32 = Math.fround;

/** The values on 0..255 (dcv/brain.py scale_255, numpy 2's float32 arithmetic and histogram edges). */
export function scale255(d: ArrayLike<number>): Float32Array {
  const n = d.length;
  let lo = Infinity, hi = -Infinity, neg = 0, nz = 0;
  for (let i = 0; i < n; i++) {
    const v = f32(d[i]);
    if (v < lo) lo = v;
    if (v > hi) hi = v;
    if (v < 0) neg++;
    if (v !== 0) nz++;
  }
  if (lo < 0 && neg / n < 0.02) lo = 0;
  if (hi > lo && nz) {
    // 1000 bins over [lo, hi]; edges as numpy.linspace in float64, stored as float32; values outside are left out
    const step = (hi - lo) / 1000, e = new Float64Array(1001);
    for (let i = 0; i < 1000; i++) e[i] = f32(i * step + lo);
    e[1000] = f32(hi);
    const hist = new Float64Array(1000), first = e[0], last = e[1000];
    for (let i = 0; i < n; i++) {
      const v = f32(d[i]);
      if (v < first || v > last) continue;
      let b = Math.min(999, Math.floor((v - first) / step));
      while (b > 0 && v < e[b]) b--;
      while (b < 999 && v >= e[b + 1]) b++;
      hist[b]++;
    }
    const nth = n - Math.trunc(0.02 * nz);
    let cum = 0, idx = 1000;
    for (let b = 0; b < 1000; b++) {
      cum += hist[b];
      if (cum >= nth) {
        idx = b;
        break;
      }
    }
    hi = e[Math.min(idx, 999)];
  }
  const scale = f32(hi > lo ? 255 / (hi - lo) : 1), l = f32(lo);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const v = f32(f32(f32(d[i]) - l) * scale);
    out[i] = v < 0 ? 0 : v > 255 ? 255 : v;
  }
  return out;
}

/** The series' geometry as the desktop has it (dcv/loader.py index_to_world / world_to_index: the first slice's
 *  position, the orientation's axes times the spacing; not the steps between the slices' positions): the conformed
 *  grid then falls on the desktop's to the last bit (a thousandth of a voxel moved the rounding of 0.3 % of it). */
interface DeskGeometry {
  o: V3;
  d: [V3, V3, V3];       // x, y, z axes (unit)
  s: V3;                 // x, y, z spacing
}

function deskGeometry(vol: Volume): DeskGeometry {
  const D = vol.direction, [sz, sy, sx] = vol.spacing;
  const c = (j: number): V3 => [D[j], D[3 + j], D[6 + j]];
  return { o: vol.positions![0], d: [c(0), c(1), c(2)], s: [sx, sy, sz] };
}

function deskWorld({ o, d, s }: DeskGeometry, x: number, y: number, z: number): V3 {
  const a = x * s[0], b = y * s[1], e = z * s[2];
  return [o[0] + a * d[0][0] + b * d[1][0] + e * d[2][0], o[1] + a * d[0][1] + b * d[1][1] + e * d[2][1],
    o[2] + a * d[0][2] + b * d[1][2] + e * d[2][2]];
}

/** (x, y, z) float index of a patient point. */
function deskIndex({ o, d, s }: DeskGeometry, w: V3): V3 {
  const p = [w[0] - o[0], w[1] - o[1], w[2] - o[2]];
  const dot = (u: V3) => p[0] * u[0] + p[1] * u[1] + p[2] * u[2];
  return [dot(d[0]) / s[0], dot(d[1]) / s[1], dot(d[2]) / s[2]];
}

/** The conformed grid's corner: voxel (i, j, k) lies at o + (i, -k, -j) in patient LPS (Left, Inferior, Anterior). */
function conformOrigin(vol: Volume): V3 {
  const c = deskWorld(deskGeometry(vol), vol.cols / 2, vol.rows / 2, vol.n / 2);
  return [c[0] - 128, c[1] + 128, c[2] + 128];
}

/** The series on the 256³ grid (index (i·256 + j)·256 + k), trilinear, rounded; 0 outside (dcv/brain.py conform). */
export function conform(vol: Volume, d: Float32Array): Float32Array {
  const g = deskGeometry(vol);
  const o = conformOrigin(vol);
  const out = new Float32Array(N * N * N);
  const nz = vol.n, ny = vol.rows, nx = vol.cols;
  const clamp = (v: number, a: number, b: number) => (v < a ? a : v > b ? b : v);
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
    const row = (i * N + j) * N;
    for (let k = 0; k < N; k++) {
      const q = deskIndex(g, [o[0] + i, o[1] - k, o[2] - j]);
      const qx = q[0], qy = q[1], qz = q[2];
      if (!(qz > -0.5 && qz < nz - 0.5 && qy > -0.5 && qy < ny - 0.5 && qx > -0.5 && qx < nx - 0.5)) continue;
      const z0 = clamp(Math.floor(qz), 0, nz - 1), y0 = clamp(Math.floor(qy), 0, ny - 1), x0 = clamp(Math.floor(qx), 0, nx - 1);
      const z1 = Math.min(z0 + 1, nz - 1), y1 = Math.min(y0 + 1, ny - 1), x1 = Math.min(x0 + 1, nx - 1);
      const fz = f32(clamp(qz - z0, 0, 1)), fy = f32(clamp(qy - y0, 0, 1)), fx = f32(clamp(qx - x0, 0, 1));
      const wz = [f32(1 - fz), fz], wy = [f32(1 - fy), fy], wx = [f32(1 - fx), fx], zs = [z0, z1], ys = [y0, y1], xs = [x0, x1];
      let acc = 0;
      for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) for (let c = 0; c < 2; c++) {
        acc = f32(acc + f32(d[(zs[a] * ny + ys[b]) * nx + xs[c]] * f32(f32(wz[a] * wy[b]) * wx[c])));
      }
      out[row + k] = pyRound(acc);
    }
  }
  return out;
}

/** (c - q5) / (q95 - q5) over all voxels by rank, no clamp (dcv/brain.py normalise), in place. */
export function normalise(c: Float32Array): Float32Array {
  const n = c.length, cnt = new Float64Array(256);
  for (let i = 0; i < n; i++) {
    const v = pyRound(c[i]);
    c[i] = v < 0 ? 0 : v > 255 ? 255 : v;
    cnt[c[i]]++;
  }
  const cum = new Float64Array(256);
  for (let v = 0, s = 0; v < 256; v++) cum[v] = s += cnt[v];
  const search = (x: number) => {                       // numpy searchsorted (left)
    let v = 0;
    while (v < 256 && cum[v] < x) v++;
    return v;
  };
  const q = (p: number, upper: boolean) => search(Math.max(upper ? Math.ceil(n * p) - 1 : Math.floor(n * p), 0) + 1);
  let low = q(0.05, false), high = q(0.95, true);
  if (high <= low) {
    // the non-zero voxels' 5th / 95th (sorted values: from the counts)
    const m = n - cnt[0];
    if (m > 0) {
      const at = (r: number) => {
        let s = 0;
        for (let v = 1; v < 256; v++) if ((s += cnt[v]) > r) return v;
        return 255;
      };
      low = at(Math.floor(m * 0.05));
      high = at(Math.max(Math.ceil(m * 0.95) - 1, 0));
    }
  }
  const den = f32(high > low ? high - low : 1);
  for (let i = 0; i < n; i++) c[i] = f32((c[i] - low) / den);
  return c;
}

/** The 256³ labels on the series' voxels, nearest (dcv/brain.py labels_to_series). */
export function toSeries(lab: Uint8Array, vol: Volume): Uint8Array {
  const g = deskGeometry(vol);
  const o = conformOrigin(vol);
  const out = new Uint8Array(vol.n * vol.rows * vol.cols);
  for (let z = 0; z < vol.n; z++) for (let y = 0; y < vol.rows; y++) {
    const row = (z * vol.rows + y) * vol.cols;
    for (let x = 0; x < vol.cols; x++) {
      const w = deskWorld(g, x, y, z);
      const i = pyRound(w[0] - o[0]), j = pyRound(-(w[2] - o[2])), k = pyRound(-(w[1] - o[1]));
      if (i >= 0 && i < N && j >= 0 && j < N && k >= 0 && k < N) out[row + x] = lab[(i * N + j) * N + k];
    }
  }
  return out;
}

/** The brain structures of an MR head. say(text, fraction?) shows the steps. Throws with a reason for the user. */
export async function segmentMr(vol: Volume, say: (text: string, f?: number) => void): Promise<BrainResult> {
  const t0 = performance.now();
  say("Putting the series on the network's 1 mm grid…");
  await new Promise((r) => setTimeout(r, 0));
  const x = normalise(conform(vol, scale255(vol.data)));
  const { labels: lab, netMs } = isComputer() ? await runNetwork("mr", x, [N, N, N], null, say) : await onGpu(x, say);
  say("Putting the labels back on the series…");
  await new Promise((r) => setTimeout(r, 0));
  const labels = toSeries(lab, vol);
  return { labels, list: structures(labels, vol), warn: null, netMs, totalMs: performance.now() - t0 };
}

/** The network on the graphics chip (brainmr.gpu.ts): phones and tablets, whose browsers cannot hold the processor
 *  build's memory. */
async function onGpu(x: Float32Array, say: (text: string, f?: number) => void): Promise<{ labels: Uint8Array; netMs: number }> {
  say("Loading the network…");
  const url = new URL("ctbrain/mrbrain.onnx", document.baseURI);
  // once more on "Load failed": Safari can reuse a connection the server has just closed
  const r = await fetch(url).catch(() => fetch(url));
  if (!r.ok) throw new Error(`The network is not on this site (${r.status}).`);
  const weights = readOnnxWeights(new Uint8Array(await r.arrayBuffer()));
  const t = performance.now();
  markRunning(true);
  try {
    const labels = await runMeshNetGpu(x, [N, N, N], weights, say);
    return { labels, netMs: performance.now() - t };
  } catch (e) {
    throw new Error(`The network could not run on this device's graphics chip: ${e instanceof Error ? e.message : e}`);
  } finally {
    markRunning(false);
  }
}
