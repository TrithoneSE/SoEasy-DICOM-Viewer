import { describe, expect, it } from "vitest";
import { cutVoxels, fillLasso, knifeDepth, type KnifeScene, type KnifeTo } from "../src/vr/cut";

// half of a 40 mm ball (its far half is air, as a real head's far skull is beyond the knife's 30 mm), 1 mm voxels:
// scalp 18-20 mm from the centre, bone 14-18 (a 1 mm diploe at 16), dura 12-14, brain < 12
const N = 40, C = 20;
const r = (x: number, y: number, z: number) => Math.hypot(x + 0.5 - C, y + 0.5 - C, z + 0.5 - C);
const data = new Float32Array(N ** 3), brain = new Uint8Array(N ** 3);
for (let z = 0; z < N; z++) for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
  const d = r(x, y, z), i = (z * N + y) * N + x;
  data[i] = d >= 20 || z >= C ? -1000 : d >= 18 ? 40 : d >= 14 ? (d >= 16 && d < 17 ? 150 : 1200) : 40;
  brain[i] = d < 12 ? 1 : 0;
}
// looking along +z from z = -1000 (perspective, nearly straight on): clip x = X - 20, y = Y - 20, w = Z + 1000
const vp = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, -20, -20, 0, 1000]);

/** The inverse of vp, numerically (column-major), for any test matrix. */
function inverse(m: Float32Array): Float32Array {
  const a = Array.from({ length: 4 }, (_, r) => [0, 1, 2, 3].map((c) => m[c * 4 + r]));
  const e = a.map((row, r) => [...row, ...[0, 1, 2, 3].map((c) => (c === r ? 1 : 0))]);
  for (let c = 0; c < 4; c++) {
    const p = e.findIndex((row, r) => r >= c && Math.abs(row[c]) > 1e-12);
    [e[c], e[p]] = [e[p], e[c]];
    const k = e[c][c];
    e[c] = e[c].map((v) => v / k);
    for (let r = 0; r < 4; r++) if (r !== c) e[r] = e[r].map((v, j) => v - e[r][c] * e[c][j]);
  }
  const o = new Float32Array(16);
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) o[c * 4 + r] = e[r][4 + c];
  return o;
}

describe("surgical knife: one layer a cut, down to the brain", () => {
  const L = fillLasso([[45, 45], [55, 45], [55, 55], [45, 55]], 100, 100);   // ±0.2 mm around the centre line
  // screen (100 px) → clip x = (X - 20)/(Z + 1000)·… : put the lasso on the centre line with a wide-enough view
  const view = new Float32Array(vp);
  view[0] = view[5] = 50;  view[12] = view[13] = -1000;           // clip x = 50 (X - 20): ±1 px ≈ 0.4 mm at Z ≈ 0
  const inv = inverse(view);
  const at = (z: number) => (z * N + C) * N + C;                  // the voxel on the centre line at depth z
  const gone = (rm: Uint32Array, z: number) => (rm[at(z) >>> 5] & (1 << (at(z) & 31))) !== 0;

  function scene(rm: Uint32Array, withBrain: boolean): KnifeScene {
    return {
      data, size: [N, N, N], spacing: [1, 1, 1], removed: rm, dims: [N, N, N], tspacing: [1, 1, 1], origin: [0, 0, 0],
      bone: 300, air: -200, brain: withBrain ? { mask: brain, off: [0, 0, 0], dims: [N, N, N] } : null,
    };
  }
  const cut = (rm: Uint32Array, withBrain: boolean, to: KnifeTo = "next") =>
    cutVoxels(rm, [N, N, N], [1, 1, 1], view, L, false, [0, 0, 0], knifeDepth(L, view, inv, scene(rm, withBrain), to)).count;
  const fresh = () => new Uint32Array(Math.ceil(N ** 3 / 32));

  it("a chosen depth in one cut: skin, skin + bone, down to the brain", () => {
    let rm = fresh();
    expect(cut(rm, false, "skin")).toBeGreaterThan(0);
    expect(gone(rm, 0) && !gone(rm, 1)).toBe(true);
    expect(cut(rm, false, "skin")).toBe(0);                       // the bone shows already
    rm = fresh();
    expect(cut(rm, false, "skull")).toBeGreaterThan(0);
    expect(gone(rm, 0) && gone(rm, 5) && !gone(rm, 6)).toBe(true);
    rm = fresh();
    expect(cut(rm, false, "brain")).toBe(0);                      // needs the brain
    expect(cut(rm, true, "brain")).toBeGreaterThan(0);
    expect(gone(rm, 0) && gone(rm, 5) && gone(rm, 6) && !gone(rm, 7) && !gone(rm, 8)).toBe(true);
    expect(cut(rm, true, "next")).toBe(0);                        // only the film on the brain: it shows
  });

  it("scalp, then the bone (its diploe too), then stops without the brain", () => {
    const rm = new Uint32Array(Math.ceil(N ** 3 / 32));
    expect(cut(rm, false)).toBeGreaterThan(0);
    expect(gone(rm, 0)).toBe(true);                               // scalp (z 0-1 on the centre line)
    expect(gone(rm, 1)).toBe(false);                              // its last 1 mm stays on the bone (z 2-5)
    expect(gone(rm, 25)).toBe(false);                             // nothing deeper
    expect(cut(rm, false)).toBeGreaterThan(0);
    expect(gone(rm, 1) && gone(rm, 2) && gone(rm, 4) && gone(rm, 5)).toBe(true);   // that film, the bone and its diploe (z 3)
    expect(gone(rm, 6)).toBe(false);                              // dura
    expect(cut(rm, false)).toBe(0);                               // dura: needs the brain
  });

  it("with the brain: the dura goes and the brain stays", () => {
    const rm = new Uint32Array(Math.ceil(N ** 3 / 32));
    cut(rm, true);
    cut(rm, true);
    expect(cut(rm, true)).toBeGreaterThan(0);
    expect(gone(rm, 6)).toBe(true);                               // dura z 6-7, its last 1 mm stays
    expect(gone(rm, 7) || gone(rm, 8) || gone(rm, 20)).toBe(false);   // brain from z 8
    expect(cut(rm, true)).toBe(0);                                // the brain shows: nothing more
  });
});
