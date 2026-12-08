/**
 * Brain structures in 3D (seg/brainct.ts): all of them at once, like the desktop's surfaces. Each structure is one
 * channel of three RGBA textures (up to 12) on a ~1 mm grid over their common box (the labels come from the network's
 * 1 mm grid: finer would only show its steps), as the share of each cell inside it, smoothed. The ray caster
 * (renderer.ts) lays a surface where a ray enters a structure, with that structure's colour and opacity: the cortex
 * and white matter see-through, the deep ones solid, as dcv/brain.py STRUCTURES.
 */
import type { Grown } from "../seg/segment";

export const MAX_BRAIN_LAYERS = 12;

export interface BrainLayerInput {
  grown: Grown;
}

export interface BrainLayers {
  /** Three RGBA8 volumes nx × ny × nz (x fastest), channel k of texture k >> 2 = structure k. */
  data: Uint8Array[];
  dims: [number, number, number];
  /** The textures' box in mm (x, y, z), as the segments' (voxel i spans [i, i + 1) · spacing). */
  lo: [number, number, number];
  size: [number, number, number];
  n: number;
}

const PAD = 2;

/** The textures of the structures (their masks only; colour, opacity and visibility go as uniforms). */
export function brainLayers(list: BrainLayerInput[], spacing: [number, number, number]): BrainLayers | null {
  const items = list.slice(0, MAX_BRAIN_LAYERS);
  if (!items.length) return null;
  const [sz, sy, sx] = spacing;
  const f = [sz, sy, sx].map((s) => Math.max(1, Math.round(1 / s)));          // fine voxels per cell (z, y, x)
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const { grown: g } of items) {
    for (let a = 0; a < 3; a++) {
      lo[a] = Math.min(lo[a], g.off[a]);
      hi[a] = Math.max(hi[a], g.off[a] + g.dims[a]);
    }
  }
  // cell c of axis a covers fine voxels [o_a + c·f_a, o_a + (c + 1)·f_a), o = lo - PAD cells
  const o = lo.map((v, a) => v - PAD * f[a]);
  const n = [0, 1, 2].map((a) => Math.ceil((hi[a] - lo[a]) / f[a]) + 2 * PAD);      // (z, y, x)
  const [nz, ny, nx] = n, N = nx * ny * nz;
  const data = [0, 1, 2].map(() => new Uint8Array(N * 4));
  const cnt = new Uint16Array(N);
  const full = f[0] * f[1] * f[2];
  items.forEach(({ grown: g }, k) => {
    cnt.fill(0);
    const [d, h, w] = g.dims;
    for (let z = 0; z < d; z++) {
      const cz = Math.floor((g.off[0] + z - o[0]) / f[0]);
      for (let y = 0; y < h; y++) {
        const cy = Math.floor((g.off[1] + y - o[1]) / f[1]), row = (z * h + y) * w, base = (cz * ny + cy) * nx;
        for (let x = 0; x < w; x++) if (g.sub[row + x]) cnt[base + Math.floor((g.off[2] + x - o[2]) / f[2])]++;
      }
    }
    let a = new Uint8Array(N), b = new Uint8Array(N);
    for (let i = 0; i < N; i++) a[i] = Math.min(255, Math.round((255 * cnt[i]) / full));
    for (let pass = 0; pass < 2; pass++) {                       // [1 2 1] per axis, twice: no 1 mm steps
      for (const [stride, len] of [[1, nx], [nx, ny], [nx * ny, nz]] as const) {
        const outer = stride * len;
        for (let base = 0; base < N; base += outer) {
          for (let s = 0; s < stride; s++) {
            const i0 = base + s, last = i0 + (len - 1) * stride;
            for (let i = i0; i <= last; i += stride) {
              const v = a[i];
              b[i] = ((i > i0 ? a[i - stride] : v) + 2 * v + (i < last ? a[i + stride] : v) + 2) >> 2;
            }
          }
        }
        [a, b] = [b, a];
      }
    }
    const out = data[k >> 2], ch = k & 3;
    for (let i = 0; i < N; i++) out[i * 4 + ch] = a[i];
  });
  return {
    data, dims: [nx, ny, nz], n: items.length,
    lo: [o[2] * sx, o[1] * sy, o[0] * sz],
    size: [nx * f[2] * sx, ny * f[1] * sy, nz * f[0] * sz],
  };
}
