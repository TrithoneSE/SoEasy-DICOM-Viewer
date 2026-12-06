/**
 * MR in 3D (a port of dcv/mr.py): what kind of sequence a series is, the levels of its own intensities, and its vessels.
 *
 * MR has no fixed scale like HU, so the MR presets (tf.ts mrPresets) are written in MR units, five anchors measured on each
 * series: 0 background, 1 tissue (the head's median), 2 vessel floor, 3 vessel level, 4 brightest vessels. fitMR puts every
 * point of a preset on the series' own values between them.
 *
 * Vessels (vesselBits) by hysteresis: what is above the floor and connected to something clearly brighter, in pieces that
 * are no speck. On a time-of-flight angiography that drops the scalp's fat and the noise; on a phase-contrast venography
 * the noise of the background. A preset with mr_clean shows only those above the floor (renderer.ts fill).
 */

import { madeVolume, type Volume } from "../dicom/volume";
import { seriesCount, type Series } from "../dicom/scan";
import { add, col, dot, scale, sub, type V3 } from "../geometry";
import { pack } from "./bone";
import { pieces } from "./phases";
import type { TransferFunction } from "./tf";

export type MRKind = "tof" | "pc" | "angio" | "t1c" | "t1" | "t2" | "flair" | "swi" | "dwi" | "mip" | "other" | "fused";

/** The description of a fused volume (fuse) starts with this. */
export const FUSED_PREFIX = "MR arteries + veins";

/** [floor, high] in spreads above the tissue level, and the smallest piece kept (mm³), per kind (dcv/mr.py VESSEL_K). */
const VESSEL_K: Partial<Record<MRKind, [number, number, number]>> = {
  tof: [3, 8, 3], pc: [4, 10, 10], angio: [3, 8, 3], t1c: [4, 8, 5],
};
const VESSEL_DEFAULT: [number, number, number] = [3, 8, 5];

const W = "(?:^|[^a-z0-9])", E = "(?:[^a-z]|$)";

/** The kind of an MR series from its description and ImageType (Siemens: ANGIO on a TOF and on the summed phase-contrast
 *  image; T1 / P on its magnitude and phase images). */
export function sequenceKind(description: string, imageType: string[] = []): MRKind {
  if ((description || "").startsWith(FUSED_PREFIX)) return "fused";
  const d = (description || "").toLowerCase();
  const it = new Set(imageType.map((t) => t.toUpperCase()));
  const has = (...k: string[]) => k.some((x) => it.has(x));
  const re = (s: string) => new RegExp(s).test(d);
  if (d.split("_").includes("mip") || re("mip|radial|projection") || has("MIP", "PROJECTION", "MINIMUM")) return "mip";
  if (has("DIFFUSION", "ADC", "TRACEW", "FA") || re("dwi|diff|adc|trace|ep2d_diff|resolve|dti")) return "dwi";
  if (re(`pc3d|pc2d|phase.?contrast|flow_pc|${W}(pc|pca|mrv)${E}|venogra`)) {
    if (has("ANGIO") || re("msum|speed|sum")) return "pc";
    return has("T1", "P", "PHASE", "VELOCITY") ? "other" : "pc";
  }
  if (re("tof|time.?of.?flight|inhance")) return "tof";
  if (re(`swi|swan|venobold|${W}sw${E}`) || has("SWI")) return "swi";
  if (re(`flair|dark.?fluid|${W}df${E}`)) return "flair";
  if (re("t1|mprage|mp.rage|mp2rage|spgr|bravo|tfe|vibe|flash")) {
    return re(`\\+ ?c|${W}(cm|gd|gad|post|ce|kontras|contrast|c\\+)${E}|gado|post.?contrast`) ? "t1c" : "t1";
  }
  if (re("t2|ciss|fiesta|drive|space")) return "t2";
  if (has("ANGIO") || re(`angio|${W}mra${E}`)) return "angio";
  return "other";
}

export interface MRLevels {
  air: number;
  tissue: number;
  spread: number;
  /** vessels start here */
  floor: number;
  /** a vessel holds at least one voxel this bright */
  high: number;
  /** median of the vessels kept, and their bright end (vesselBits sets them; else from the sample) */
  peak: number;
  top: number;
}

function median(a: Float32Array): number {
  if (!a.length) return 0;
  const s = Float32Array.from(a).sort();
  const n = s.length;
  return n % 2 ? s[(n - 1) / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
}

function percentile(sorted: Float32Array, q: number): number {
  if (!sorted.length) return 0;
  const p = (q / 100) * (sorted.length - 1), i = Math.floor(p), f = p - i;
  return i + 1 < sorted.length ? sorted[i] * (1 - f) + sorted[i + 1] * f : sorted[i];
}

/** ~2 M voxels, every step-th along each axis. */
function sample(data: ArrayLike<number>, [nx, ny, nz]: [number, number, number], n = 2_000_000): Float32Array {
  const step = Math.max(1, Math.round(Math.cbrt((nx * ny * nz) / n)));
  const out = new Float32Array(Math.ceil(nx / step) * Math.ceil(ny / step) * Math.ceil(nz / step));
  let o = 0;
  for (let z = 0; z < nz; z += step) for (let y = 0; y < ny; y += step) {
    const row = (z * ny + y) * nx;
    for (let x = 0; x < nx; x += step) out[o++] = data[row + x];
  }
  return out.subarray(0, o);
}

/** Background, tissue and vessel thresholds of one series (dims: columns, rows, slices). */
export function mrLevels(data: ArrayLike<number>, dims: [number, number, number], kind: MRKind = "other"): MRLevels {
  const s = sample(data, dims).slice().sort();
  const med = percentile(s, 50);
  let start = s.findIndex((v) => v > med);
  if (start < 0 || s.length - start < 100) start = 0;
  const up = s.subarray(start);
  const tissue = percentile(up, 50);
  const dev = new Float32Array(up.length);
  for (let i = 0; i < up.length; i++) dev[i] = Math.abs(up[i] - tissue);
  let spread = 1.4826 * median(dev);
  if (!(spread > 0)) {
    let m = 0, m2 = 0;
    for (const v of up) { m += v; m2 += v * v; }
    m /= up.length || 1;
    spread = Math.max(1e-3, Math.sqrt(Math.max(0, m2 / (up.length || 1) - m * m)));
  }
  const lowEnd = s.findIndex((v) => v > med);
  const low = s.subarray(0, lowEnd < 0 ? s.length : lowEnd);
  const air = low.length ? percentile(low, 50) : s[0] ?? 0;
  const [kf, kh] = VESSEL_K[kind] ?? VESSEL_DEFAULT;
  // never above what the series holds: a fat-suppressed T1 spreads wide (dcv/mr.py)
  const floor = Math.min(tissue + kf * spread, percentile(s, 99.5));
  const high = Math.max(floor + 1e-3, Math.min(tissue + kh * spread, percentile(s, 99.95)));
  let b = s.findIndex((v) => v >= floor);
  if (b < 0) b = s.length;
  const bright = s.subarray(b);
  return { air: Math.min(air, tissue - 1e-3), tissue, spread, floor, high,
    peak: bright.length ? percentile(bright, 50) : 0, top: bright.length ? percentile(bright, 99) : 0 };
}

/** Values at MR units 0..4, rising. */
export function anchors(lv: MRLevels): number[] {
  const a = [lv.air, lv.tissue, lv.floor, lv.peak || lv.high, lv.top || lv.high * 1.5];
  for (let i = 1; i < 5; i++) a[i] = Math.max(a[i], a[i - 1] + 1e-3 * Math.max(1, Math.abs(a[i - 1])));
  return a;
}

/** This series' value → MR units (beyond the ends: on along the first / last step). */
export function mrUnits(lv: MRLevels, v: number, a: number[] = anchors(lv)): number {
  if (v >= a[4]) return 4 + (v - a[4]) / (a[4] - a[3]);
  if (v <= a[0]) return (v - a[0]) / (a[1] - a[0]);
  let i = 0;
  while (v > a[i + 1]) i++;
  return i + (v - a[i]) / (a[i + 1] - a[i]);
}

/** MR units → this series' value (beyond 4: on along the last step). */
export function mrValue(lv: MRLevels, u: number): number {
  const a = anchors(lv);
  if (u >= 4) return a[4] + (u - 4) * (a[4] - a[3]);
  if (u <= 0) return a[0] + u * (a[1] - a[0]);
  const i = Math.floor(u), f = u - i;
  return a[i] + f * (a[i + 1] - a[i]);
}

/**
 * Voxels >= floor connected (6-connected) to one >= high, in pieces of at least the kind's smallest size (mm³), as bits
 * over the volume's voxels; sets lv.peak / lv.top from what is kept. sp: (slice, row, column) mm.
 */
export function vesselBits(data: ArrayLike<number>, [nx, ny, nz]: [number, number, number], sp: [number, number, number],
  lv: MRLevels, kind: MRKind = "other"): Uint32Array {
  const [, , minMm3] = VESSEL_K[kind] ?? VESSEL_DEFAULT;
  const voxMm3 = sp[0] * sp[1] * sp[2];
  // the box of what is above the floor: the labelling then runs over a part of the volume
  let x0 = nx, x1 = -1, y0 = ny, y1 = -1, z0 = nz, z1 = -1;
  for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) {
    const row = (z * ny + y) * nx;
    for (let x = 0; x < nx; x++) {
      if (data[row + x] >= lv.floor) {
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
        if (z < z0) z0 = z;
        if (z > z1) z1 = z;
      }
    }
  }
  const out = new Uint8Array(nx * ny * nz);
  if (x1 < 0) return pack(out);
  const bx = x1 - x0 + 1, by = y1 - y0 + 1, bz = z1 - z0 + 1;
  const over = new Uint8Array(bx * by * bz);
  const at = (i: number) => {
    const x = i % bx, y = Math.floor(i / bx) % by, z = Math.floor(i / (bx * by));
    return ((z + z0) * ny + y + y0) * nx + x + x0;
  };
  for (let z = 0; z < bz; z++) for (let y = 0; y < by; y++) {
    const src = ((z + z0) * ny + y + y0) * nx + x0, dst = (z * by + y) * bx;
    for (let x = 0; x < bx; x++) if (data[src + x] >= lv.floor) over[dst + x] = 1;
  }
  const kept: number[] = [];
  pieces(over, [bx, by, bz], (list, n) => {
    if (n * voxMm3 < minMm3) return;
    let bright = false;
    for (let k = 0; k < n && !bright; k++) bright = data[at(list[k])] >= lv.high;
    if (!bright) return;
    for (let k = 0; k < n; k++) {
      const i = at(list[k]);
      out[i] = 1;
      kept.push(data[i]);
    }
  });
  if (kept.length) {
    const s = Float32Array.from(kept).sort();
    lv.peak = percentile(s, 50);
    lv.top = percentile(s, 99);
  }
  return pack(out);
}

/** A copy of an MR preset (mr_units) with its points on this series' values. */
export function fitMR(tf: TransferFunction, lv: MRLevels): TransferFunction {
  const out: TransferFunction = JSON.parse(JSON.stringify(tf));
  if (!tf.mr_units) return out;
  for (const c of out.curves) for (const p of c.points) p.x = mrValue(lv, p.x);
  delete out.mr_units;
  return out;
}

/** The MR preset 3D opens on for a kind of series (null: the generic one). */
export function defaultPresetName(kind: MRKind): string | null {
  return ({ fused: "MR Arteries (TOF) + Veins (phase contrast)",
    tof: "MR Angio (TOF) - Arteries", angio: "MR Angio (TOF) - Arteries", pc: "MR Venography (phase contrast) - Veins",
    t1c: "MR T1 + contrast - Vessels / enhancement", t1: "MR - Head surface", t2: "MR - Head surface",
    flair: "MR - Head surface" } as Partial<Record<MRKind, string>>)[kind] ?? null;
}

// --------------------------------------------------------------------------- arteries + veins of two series
const ARTERY_MARGIN_MM = 1.5;
const FUSE_MARGIN_MM = 3;
/** Voxels of the combined grid (Int16: 40 MB); a phone gets less (main.ts). */
export const FUSE_BUDGET = 20e6;

/** The kind of a series for combining (null: no MR, or too short for 3D). */
export function seriesKind(s: Series): MRKind | null {
  if (s.images || !s.instances.length) return null;
  const h = s.instances[0].h;
  if (h.modality !== "MR" || seriesCount(s) < 20) return null;
  return sequenceKind(h.seriesDesc, h.imageType);
}

/**
 * (TOF, phase contrast) of one study to combine, or null: with the active series when it is either, else the first TOF; its
 * partner the one of the same study nearest in series number (dcv/mr.py pair_series). A real time-of-flight first; another
 * angiography (a vessel scout) only when there is none.
 */
export function pairSeries(list: Series[], active: Series | null = null): [Series, Series] | null {
  const kind = new Map(list.map((s) => [s, seriesKind(s)] as const));
  const of = (k: MRKind) => list.filter((s) => kind.get(s) === k);
  const tofs = of("tof").length ? of("tof") : of("angio");
  const pcs = of("pc");
  if (!tofs.length || !pcs.length) return null;
  const h = (s: Series) => s.instances[0].h;
  const nearest = (cands: Series[], to: Series) => {
    const same = cands.filter((c) => h(c).studyUid === h(to).studyUid);
    return (same.length ? same : cands).reduce((b, c) =>
      Math.abs(h(c).seriesNumber - h(to).seriesNumber) < Math.abs(h(b).seriesNumber - h(to).seriesNumber) ? c : b);
  };
  if (active && pcs.includes(active)) return [nearest(tofs, active), active];
  const tof = active && tofs.includes(active) ? active : tofs.reduce((b, c) => (h(c).seriesNumber < h(b).seriesNumber ? c : b));
  return [tof, nearest(pcs, tof)];
}

/** Patient geometry of a grid: voxel (x, y, z) at o + x·ax + y·ay + z·az (mm). */
interface Grid { o: V3; ax: V3; ay: V3; az: V3; dims: [number, number, number] }

/** The grid of a volume (null: no slice positions). */
export function gridOf(v: Volume): Grid | null {
  const P = v.positions;
  if (!P || P.length !== v.n) return null;
  const D = v.direction, [sz, sy, sx] = v.spacing;
  const az = v.n > 1 ? scale(sub(P[v.n - 1], P[0]), 1 / (v.n - 1)) : scale(col(D, 2), sz);
  return { o: P[0], ax: scale(col(D, 0), sx), ay: scale(col(D, 1), sy), az, dims: [v.cols, v.rows, v.n] };
}

/** Patient position → (fractional) index of a grid. */
function toIndex(g: Grid): (w: V3) => V3 {
  const [a, b, c] = [g.ax, g.ay, g.az];
  // inverse of the matrix with columns a, b, c: rows b×c, c×a, a×b over the determinant
  const bc: V3 = [b[1] * c[2] - b[2] * c[1], b[2] * c[0] - b[0] * c[2], b[0] * c[1] - b[1] * c[0]];
  const ca: V3 = [c[1] * a[2] - c[2] * a[1], c[2] * a[0] - c[0] * a[2], c[0] * a[1] - c[1] * a[0]];
  const ab: V3 = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const det = dot(a, bc);
  return (w) => {
    const d = sub(w, g.o);
    return [dot(bc, d) / det, dot(ca, d) / det, dot(ab, d) / det];
  };
}

const bitAt = (bits: Uint32Array, i: number) => (bits[i >>> 5] & (1 << (i & 31))) !== 0;

/** [lo, hi] index box (x, y, z) of the set bits, or null. */
function bitBox(bits: Uint32Array, [nx, ny, nz]: [number, number, number]): [V3, V3] | null {
  const lo: V3 = [nx, ny, nz], hi: V3 = [-1, -1, -1];
  const total = nx * ny * nz;
  for (let w = 0; w < bits.length; w++) {
    if (!bits[w]) continue;
    for (let b = 0; b < 32; b++) {
      if (!(bits[w] & (1 << b))) continue;
      const i = w * 32 + b;
      if (i >= total) break;
      const x = i % nx, y = Math.floor(i / nx) % ny, z = Math.floor(i / (nx * ny));
      const p = [x, y, z];
      for (let k = 0; k < 3; k++) {
        if (p[k] < lo[k]) lo[k] = p[k];
        if (p[k] > hi[k]) hi[k] = p[k];
      }
    }
  }
  return hi[0] < 0 ? null : [lo, hi];
}

/** Box (max) filter of a 0 / 1 mask with radii (x, y, z), in place over a copy. */
export function boxDilate(m: Uint8Array, [nx, ny, nz]: [number, number, number], r: [number, number, number]): Uint8Array {
  let cur = m;
  const dims = [nx, ny, nz], strides = [1, nx, nx * ny];
  for (let ax = 0; ax < 3; ax++) {
    if (r[ax] <= 0) continue;
    const n = dims[ax], st = strides[ax], out = new Uint8Array(cur.length), cnt = new Int32Array(n + 1);
    const [o1, o2] = [0, 1, 2].filter((k) => k !== ax);
    for (let j = 0; j < dims[o2]; j++) for (let i = 0; i < dims[o1]; i++) {
      const base = i * strides[o1] + j * strides[o2];
      for (let k = 0; k < n; k++) cnt[k + 1] = cnt[k] + cur[base + k * st];
      if (!cnt[n]) continue;
      for (let k = 0; k < n; k++) {
        if (cnt[Math.min(n, k + r[ax] + 1)] - cnt[Math.max(0, k - r[ax])] > 0) out[base + k * st] = 1;
      }
    }
    cur = out;
  }
  return cur === m ? Uint8Array.from(m) : cur;
}

export interface FuseInput { vol: Volume; lv: MRLevels; bits: Uint32Array }

/**
 * Write sign × 100 × MR units of a series into `out` where its vessels (or the voxel around them) lie and `out` is still
 * empty; around them at most 1.99 units (no curve there), so the surface follows the values, not the voxel steps.
 * blocked: voxels of `out` left alone. Returns the voxels of `out` inside the vessels (dcv/mr.py _paint).
 */
function paint(out: Int16Array, og: Grid, src: FuseInput, sg: Grid, sign: number, blocked: Uint8Array | null): Uint8Array {
  const [nx, ny, nz] = og.dims, [sx, sy, sz] = sg.dims;
  const hit = new Uint8Array(out.length);
  const box = bitBox(src.bits, sg.dims);
  if (!box) return hit;
  // vessels dilated by one voxel, over their box (+1)
  const lo = box[0].map((v) => Math.max(0, v - 1)) as V3;
  const hi = box[1].map((v, k) => Math.min(sg.dims[k] - 1, v + 1)) as V3;
  const [bx, by, bz] = [hi[0] - lo[0] + 1, hi[1] - lo[1] + 1, hi[2] - lo[2] + 1];
  let near: Uint8Array = new Uint8Array(bx * by * bz);
  for (let z = 0; z < bz; z++) for (let y = 0; y < by; y++) for (let x = 0; x < bx; x++) {
    if (bitAt(src.bits, ((z + lo[2]) * sy + y + lo[1]) * sx + x + lo[0])) near[(z * by + y) * bx + x] = 1;
  }
  near = boxDilate(near, [bx, by, bz], [1, 1, 1]);
  const idx = toIndex(sg);
  const a = idx(og.o);
  const dx = sub(idx(add(og.o, og.ax)), a), dy = sub(idx(add(og.o, og.ay)), a), dz = sub(idx(add(og.o, og.az)), a);
  const d = src.vol.data, an = anchors(src.lv), sxy = sx * sy;
  for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) {
    const b0 = a[0] + z * dz[0] + y * dy[0], b1 = a[1] + z * dz[1] + y * dy[1], b2 = a[2] + z * dz[2] + y * dy[2];
    const row = (z * ny + y) * nx;
    for (let x = 0; x < nx; x++) {
      const qx = b0 + x * dx[0], qy = b1 + x * dx[1], qz = b2 + x * dx[2];
      const ix = Math.round(qx), iy = Math.round(qy), iz = Math.round(qz);
      if (ix < lo[0] || ix > hi[0] || iy < lo[1] || iy > hi[1] || iz < lo[2] || iz > hi[2]) continue;
      if (!near[((iz - lo[2]) * by + iy - lo[1]) * bx + ix - lo[0]]) continue;
      const i = row + x;
      if (out[i] !== 0 || (blocked && blocked[i])) continue;
      // trilinear (dcv/mr.py _trilinear)
      const x0 = Math.min(sx - 1, Math.max(0, Math.floor(qx))), y0 = Math.min(sy - 1, Math.max(0, Math.floor(qy)));
      const z0 = Math.min(sz - 1, Math.max(0, Math.floor(qz)));
      const x1 = Math.min(x0 + 1, sx - 1), y1 = Math.min(y0 + 1, sy - 1), z1 = Math.min(z0 + 1, sz - 1);
      const fx = Math.min(1, Math.max(0, qx - x0)), fy = Math.min(1, Math.max(0, qy - y0)), fz = Math.min(1, Math.max(0, qz - z0));
      const p00 = d[z0 * sxy + y0 * sx + x0] * (1 - fx) + d[z0 * sxy + y0 * sx + x1] * fx;
      const p01 = d[z0 * sxy + y1 * sx + x0] * (1 - fx) + d[z0 * sxy + y1 * sx + x1] * fx;
      const p10 = d[z1 * sxy + y0 * sx + x0] * (1 - fx) + d[z1 * sxy + y0 * sx + x1] * fx;
      const p11 = d[z1 * sxy + y1 * sx + x0] * (1 - fx) + d[z1 * sxy + y1 * sx + x1] * fx;
      const v = (p00 * (1 - fy) + p01 * fy) * (1 - fz) + (p10 * (1 - fy) + p11 * fy) * fz;
      let u = mrUnits(src.lv, v, an);
      const inside = bitAt(src.bits, (iz * sy + iy) * sx + ix);
      if (!inside) u = Math.min(u, 1.99);
      out[i] = Math.max(-650, Math.min(650, Math.round(sign * 100 * Math.min(6.5, Math.max(0, u)))));
      if (inside) hit[i] = 1;
    }
  }
  return hit;
}

/**
 * One volume with the TOF's arteries (+100 × MR units) and the phase contrast's veins (-100 × units) on a grid along the
 * TOF's axes over the box of both their vessels (dcv/mr.py fuse). Phase-contrast vessels within 1.5 mm of an artery are
 * left out (the arteries it shows too). Null when either has no vessels or they share no coordinates.
 */
export function fuse(tof: FuseInput, pc: FuseInput, budget = FUSE_BUDGET): Volume | null {
  if (tof.vol.space !== pc.vol.space) return null;
  const gt = gridOf(tof.vol), gp = gridOf(pc.vol);
  if (!gt || !gp) return null;
  const corners: V3[] = [];
  for (const [g, bits] of [[gt, tof.bits], [gp, pc.bits]] as const) {
    const b = bitBox(bits, g.dims);
    if (!b) return null;
    for (const x of [b[0][0], b[1][0]]) for (const y of [b[0][1], b[1][1]]) for (const z of [b[0][2], b[1][2]]) {
      corners.push(add(g.o, add(scale(g.ax, x), add(scale(g.ay, y), scale(g.az, z)))));
    }
  }
  const D = tof.vol.direction, axes = [col(D, 0), col(D, 1), col(D, 2)];
  const cmin = [0, 1, 2].map((k) => Math.min(...corners.map((p) => dot(sub(p, gt.o), axes[k]))) - FUSE_MARGIN_MM);
  const cmax = [0, 1, 2].map((k) => Math.max(...corners.map((p) => dot(sub(p, gt.o), axes[k]))) + FUSE_MARGIN_MM);
  const size = cmax.map((v, k) => v - cmin[k]);
  const s = Math.max(Math.min(...tof.vol.spacing), Math.cbrt((size[0] * size[1] * size[2]) / budget));
  const dims = size.map((v) => Math.ceil(v / s) + 1) as [number, number, number];
  const o = add(gt.o, add(scale(axes[0], cmin[0]), add(scale(axes[1], cmin[1]), scale(axes[2], cmin[2]))));
  const og: Grid = { o, ax: scale(axes[0], s), ay: scale(axes[1], s), az: scale(axes[2], s), dims };
  const data = new Int16Array(dims[0] * dims[1] * dims[2]);
  const arteries = paint(data, og, tof, gt, 1, null);
  const r = Math.max(1, Math.round(ARTERY_MARGIN_MM / s));
  paint(data, og, pc, gp, -1, boxDilate(arteries, dims, [r, r, r]));
  return madeVolume({
    data, cols: dims[0], rows: dims[1], n: dims[2], spacing: [s, s, s], direction: D,
    positions: Array.from({ length: dims[2] }, (_, k) => add(o, scale(og.az, k))),
    modality: "MR", description: `${FUSED_PREFIX} (${tof.vol.description} + ${pc.vol.description})`,
    patient: tof.vol.patient, ww: 1300, wl: 0, space: tof.vol.space,
    series: { ...tof.vol.series, id: `mrvessels:${tof.vol.series.id}:${pc.vol.series.id}`, thumb: null,
      description: `${FUSED_PREFIX} (${tof.vol.description} + ${pc.vol.description})` },
  });
}
