/**
 * Scalpel (dcv/volume_view.py project_inside + segment.py apply_cut): the voxels whose screen projection falls
 * inside (or outside) a lasso drawn on the 3D view are removed through the whole depth. Removed voxels are a
 * bitset over the GPU texture grid; the renderer writes them as air. Rows whose projected segment cannot touch the
 * lasso are skipped, so a cut of a 300 × 512² CT takes a fraction of a second.
 */

export interface LassoMask {
  mask: Uint8Array;
  w: number;
  h: number;
  /** bounding box of the filled pixels */
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

/** Fill a closed polygon (screen points scaled to a w × h grid) with the even-odd rule, scanline by scanline. */
export function fillLasso(pts: [number, number][], w: number, h: number): LassoMask {
  const mask = new Uint8Array(w * h);
  let x0 = w, y0 = h, x1 = -1, y1 = -1;
  const n = pts.length;
  const xs: number[] = [];
  for (let y = 0; y < h; y++) {
    const yc = y + 0.5;
    xs.length = 0;
    for (let i = 0; i < n; i++) {
      const [ax, ay] = pts[i], [bx, by] = pts[(i + 1) % n];
      if ((ay <= yc && by > yc) || (by <= yc && ay > yc)) xs.push(ax + ((yc - ay) / (by - ay)) * (bx - ax));
    }
    xs.sort((a, b) => a - b);
    for (let k = 0; k + 1 < xs.length; k += 2) {
      const a = Math.max(0, Math.ceil(xs[k] - 0.5)), b = Math.min(w - 1, Math.floor(xs[k + 1] - 0.5));
      if (b < a) continue;
      mask.fill(1, y * w + a, y * w + b + 1);
      if (a < x0) x0 = a;
      if (b > x1) x1 = b;
      if (y < y0) y0 = y;
      if (y > y1) y1 = y;
    }
  }
  return { mask, w, h, x0, y0, x1, y1 };
}

/**
 * Mark voxels (texture grid dims, spacing in mm, voxel i centred at (i + 0.5)·spacing) whose projection with the
 * column-major view-projection matrix `vp` falls inside the lasso (outside when `outside`). Returns the slice range
 * that changed and how many voxels were newly removed.
 */
export function cutVoxels(removed: Uint32Array, dims: [number, number, number], spacing: [number, number, number],
  vp: Float32Array, L: LassoMask, outside: boolean, origin: [number, number, number] = [0, 0, 0],
  depth: Float32Array | null = null): { z0: number; z1: number; count: number } {
  const [nx, ny, nz] = dims;
  const [sx, sy, sz] = spacing;
  const m = vp;
  const { mask, w, h } = L;
  let z0 = nz, z1 = -1, count = 0;
  const empty = L.x1 < 0;
  if (empty && !outside) return { z0: 0, z1: 0, count: 0 };
  const proj = (X: number, Y: number, Z: number): [number, number, number] => {
    const cw = m[3] * X + m[7] * Y + m[11] * Z + m[15];
    const cx = m[0] * X + m[4] * Y + m[8] * Z + m[12];
    const cy = m[1] * X + m[5] * Y + m[9] * Z + m[13];
    return [((cx / cw + 1) / 2) * w, ((1 - cy / cw) / 2) * h, cw];
  };
  const dX = sx;                                      // one voxel along x in mm
  for (let z = 0; z < nz; z++) {
    const Z = origin[2] + (z + 0.5) * sz;
    for (let y = 0; y < ny; y++) {
      const Y = origin[1] + (y + 0.5) * sy;
      const X0 = origin[0] + 0.5 * sx;
      if (!outside) {                                 // row culling: its screen segment must reach the lasso box
        const [ax, ay, aw] = proj(X0, Y, Z), [bx, by, bw] = proj(X0 + (nx - 1) * sx, Y, Z);
        if (aw > 0 && bw > 0 && (Math.max(ax, bx) < L.x0 - 1 || Math.min(ax, bx) > L.x1 + 2 || Math.max(ay, by) < L.y0 - 1 || Math.min(ay, by) > L.y1 + 2)) continue;
      }
      // clip coordinates are linear in X: step them instead of a full matrix product per voxel
      let cx = m[0] * X0 + m[4] * Y + m[8] * Z + m[12];
      let cy = m[1] * X0 + m[5] * Y + m[9] * Z + m[13];
      let cw = m[3] * X0 + m[7] * Y + m[11] * Z + m[15];
      const ex = m[0] * dX, ey = m[1] * dX, ew = m[3] * dX;
      const base = (z * ny + y) * nx;
      let rowHit = false;
      for (let x = 0; x < nx; x++, cx += ex, cy += ey, cw += ew) {
        let inside = false;
        if (cw > 0) {
          const px = Math.floor(((cx / cw + 1) / 2) * w), py = Math.floor(((1 - cy / cw) / 2) * h);
          inside = px >= 0 && py >= 0 && px < w && py < h && mask[py * w + px] === 1 && (!depth || cw < depth[py * w + px]);
        }
        if (inside === outside) continue;
        const i = base + x, word = i >>> 5, bit = 1 << (i & 31);
        if (removed[word] & bit) continue;
        removed[word] |= bit;
        count++;
        rowHit = true;
      }
      if (rowHit) {
        if (z < z0) z0 = z;
        if (z > z1) z1 = z;
      }
    }
  }
  return z1 < 0 ? { z0: 0, z1: 0, count: 0 } : { z0, z1: z1 + 1, count };
}

/** What the surgical knife looks through: the scan (full grid), the cuts so far (texture grid) and the brain. */
export interface KnifeScene {
  data: ArrayLike<number>;
  /** full grid (x, y, z) voxels and mm per voxel */
  size: [number, number, number];
  spacing: [number, number, number];
  removed: Uint32Array | null;
  /** texture grid: voxels, mm per voxel, where it starts (mm) */
  dims: [number, number, number];
  tspacing: [number, number, number];
  origin: [number, number, number];
  /** CT: bone from this value (HU) and air below `air`; MR: null (no bone to tell apart) */
  bone: number | null;
  air: number;
  /** brain structures: a mask over a box of the full grid, off and dims (z, y, x) */
  brain: { mask: Uint8Array; off: [number, number, number]; dims: [number, number, number] } | null;
}

const STEP_MM = 0.5;
/** A gap in the bone shorter than this (the diploe) is still the bone. */
const BONE_GAP_MM = 2;
/** Without the brain: soft tissue that reaches no bone within this depth is inside the skull (stop there). */
const SOFT_MM = 30;
/** The knife stops this short of the bone or the brain: their edge voxels keep the tissue around them, so the surface
 *  shows smooth (cut right to it, each slice's edge showed as a stripe). */
const MARGIN_MM = 1;

/** How deep the knife goes: the next layer only, the skin (down to the bone), skin and bone, or down to the brain. */
export type KnifeTo = "next" | "skin" | "skull" | "brain";

/**
 * Surgical knife: per lasso pixel, how deep (clip w, as cutVoxels compares) to cut so that only the next layer goes,
 * along the line of sight from what is visible there: scalp → down to the bone, bone → through it (CT), what lies
 * on the brain → down to the brain (or straight to the depth `to` asks for). The brain itself is never cut.
 * 0: nothing to cut at that pixel.
 */
export function knifeDepth(L: LassoMask, vp: Float32Array, inv: Float32Array, S: KnifeScene, to: KnifeTo = "next"): Float32Array {
  if (S.bone === null) to = "brain";                              // MR: no bone to stop at
  const { mask, w, h } = L;
  const depth = new Float32Array(w * h);
  const [nx, ny, nz] = S.size, [sx, sy, sz] = S.spacing;
  const [tx, ty, tz] = S.dims, [tsx, tsy, tsz] = S.tspacing, o = S.origin;
  const hi = [o[0] + tx * tsx, o[1] + ty * tsy, o[2] + tz * tsz];
  const un = (X: number, Y: number, Z: number): number[] => {
    const q = [0, 1, 2, 3].map((r) => inv[r] * X + inv[4 + r] * Y + inv[8 + r] * Z + inv[12 + r]);
    return [q[0] / q[3], q[1] / q[3], q[2] / q[3]];
  };
  const B = S.brain;
  // 0 air or cut, 1 soft tissue, 2 bone, 3 brain
  const kind = (X: number, Y: number, Z: number): number => {
    const i = Math.floor((X - o[0]) / tsx), j = Math.floor((Y - o[1]) / tsy), k = Math.floor((Z - o[2]) / tsz);
    const t = (k * ty + j) * tx + i;
    if (S.removed && S.removed[t >>> 5] & (1 << (t & 31))) return 0;
    const x = Math.min(nx - 1, Math.floor(X / sx)), y = Math.min(ny - 1, Math.floor(Y / sy)), z = Math.min(nz - 1, Math.floor(Z / sz));
    if (B) {
      const bz = z - B.off[0], by = y - B.off[1], bx = x - B.off[2];
      if (bz >= 0 && by >= 0 && bx >= 0 && bz < B.dims[0] && by < B.dims[1] && bx < B.dims[2] && B.mask[(bz * B.dims[1] + by) * B.dims[2] + bx]) return 3;
    }
    const v = S.data[(z * ny + y) * nx + x];
    return v < S.air ? 0 : S.bone !== null && v >= S.bone ? 2 : 1;
  };
  for (let py = L.y0; py <= L.y1; py++) {
    for (let px = L.x0; px <= L.x1; px++) {
      if (!mask[py * w + px]) continue;
      const nxd = ((px + 0.5) / w) * 2 - 1, nyd = 1 - ((py + 0.5) / h) * 2;
      const a = un(nxd, nyd, -1), b = un(nxd, nyd, 0);
      const len = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
      const d = [(b[0] - a[0]) / len, (b[1] - a[1]) / len, (b[2] - a[2]) / len];
      let t0 = 0, t1 = Infinity;                                   // the ray inside the texture box
      for (let c = 0; c < 3; c++) {
        if (Math.abs(d[c]) < 1e-9) {
          if (a[c] < o[c] || a[c] >= hi[c]) t1 = -1;
          continue;
        }
        const u = (o[c] - a[c]) / d[c], v = (hi[c] - 1e-6 - a[c]) / d[c];
        t0 = Math.max(t0, Math.min(u, v));
        t1 = Math.min(t1, Math.max(u, v));
      }
      // along the ray: where the tissue starts (and what it is), the first bone (its start and end) and the brain
      let start = -1, firstK = 0, b0 = -1, b1 = -1, gap = -1, br = -1;
      for (let t = t0 + STEP_MM / 2; t < t1; t += STEP_MM) {
        const k = kind(a[0] + d[0] * t, a[1] + d[1] * t, a[2] + d[2] * t);
        if (start < 0) {
          if (!k) continue;
          if (k === 3) { br = t; break; }                         // the brain shows here
          start = t;
          firstK = k;
          if (k === 2) b0 = t;
          continue;
        }
        if (k === 3) {
          br = t;
          if (b0 >= 0 && b1 < 0) b1 = gap < 0 ? t : gap;
          break;
        }
        if (b0 >= 0 && b1 < 0) {                                  // through the bone, its diploe included
          if (k === 2) gap = -1;
          else if (gap < 0) gap = t;
          else if (t - gap > BONE_GAP_MM) {
            b1 = gap;
            if (!B || to !== "brain") break;
          }
        } else if (k === 2 && b0 < 0) b0 = t;
        else if (b0 < 0 && !B && t - start > SOFT_MM) break;      // soft tissue that reaches no bone: inside the skull
      }
      if (b0 >= 0 && b1 < 0 && gap >= 0) b1 = gap;
      if (start < 0) continue;
      const deep = (x: number) => x - start > MARGIN_MM + STEP_MM;  // more than the film the knife leaves
      let cut = -1;
      if (to === "brain") cut = br >= 0 && deep(br) ? br - MARGIN_MM : -1;
      else if (to === "skull") cut = b1;
      else if (to === "skin") cut = firstK === 1 && b0 >= 0 && deep(b0) ? b0 - MARGIN_MM : -1;
      else if (firstK === 2) cut = b1;                            // next layer: the bone
      else if (b0 >= 0) cut = deep(b0) ? b0 - MARGIN_MM : b1;     // the scalp (a film left on the bone goes with it)
      else if (br >= 0 && deep(br)) cut = br - MARGIN_MM;         // what lies on the brain
      if (cut < 0) continue;
      const X = a[0] + d[0] * cut, Y = a[1] + d[1] * cut, Z = a[2] + d[2] * cut;
      depth[py * w + px] = vp[3] * X + vp[7] * Y + vp[11] * Z + vp[15];
    }
  }
  return depth;
}
