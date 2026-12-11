import { describe, expect, it } from "vitest";
import { boneArea, boneRegion, boxMax, joinedLumen, lumenBand, lumenPlain, maskAt, notVesselHu, NOT_VESSEL_HU, pack,
  isLumen, plainBone, plainBoneSlabs, plainGridLowOf, popcount, slabPlain, THIN_BONE_HU, unpack } from "../src/vr/bone";
import { BONE_CURVE_FROM_HU, boneCurveFrom, builtinPresets, fitBoneCurves, unchangedBuiltin, VESSEL_TOP_HU } from "../src/vr/tf";
import type { Volume } from "../src/dicom/volume";

/** As tests/test_bone_source.py: soft tissue 40, noisy dense bone (1200), a thin young plate (300) beside it, a vessel
 *  along the plate (200 with contrast, 40 without), a bright piece without a cortical core (600 on both), and tissue at
 *  140 HU on both. Seeded noise. */
function scan(contrast: boolean, seed: number): Int16Array {
  const nx = 80, ny = 80, nz = 60, d = new Int16Array(nx * ny * nz);
  let s = seed;
  const noise = (sd: number) => {
    s = (s * 1103515245 + 12345) % 2147483648;
    return ((s / 2147483648) * 2 - 1) * sd * 1.7;
  };
  for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
    const i = (z * ny + y) * nx + x;
    let v = 40 + noise(8);
    if (z >= 10 && z < 50 && y >= 10 && y < 30 && x >= 10 && x < 30) v = 1200 + noise(60);
    if (z >= 10 && z < 50 && y >= 10 && y < 30 && x >= 34 && x < 37) v = 300;
    if (z >= 10 && z < 50 && y >= 14 && y < 17 && x >= 38 && x < 41) v = contrast ? 200 : 40;
    if (z >= 20 && z < 40 && y >= 50 && y < 62 && x >= 50 && x < 62) v = 600;
    if (z >= 20 && z < 40 && y >= 50 && y < 60 && x >= 10 && x < 20) v = 140;
    d[i] = Math.round(v);
  }
  return d;
}

const vol = (data: Int16Array, description: string) =>
  ({ data, cols: 80, rows: 80, n: 60, spacing: [1, 1, 1], description, modality: "CT" }) as unknown as Volume;
const share = (r: ReturnType<typeof boneRegion>, z: [number, number], y: [number, number], x: [number, number]) => {
  let hit = 0, all = 0;
  for (let k = z[0]; k < z[1]; k++) for (let j = y[0]; j < y[1]; j++) for (let i = x[0]; i < x[1]; i++, all++) if (maskAt(r, i, j, k)) hit++;
  return hit / all;
};

describe("the bone lock's bone source (dcv/segment.py bone_source)", () => {
  const cm = scan(true, 1), before = scan(false, 2);
  it("from the plain scan: thin bone is bone, the vessel against it not, dense bone has no hole", () => {
    const r = boneRegion(vol(cm, "Head + CM"), 500, 3, 1.5, 1, "plain", before);
    expect(share(r, [10, 50], [10, 30], [34, 37])).toBeGreaterThan(0.99);
    expect(share(r, [10, 50], [14, 17], [38, 41])).toBeLessThan(0.05);
    expect(share(r, [12, 48], [12, 28], [12, 28])).toBe(1);
    expect(share(r, [20, 40], [50, 62], [50, 62])).toBeGreaterThan(0.99);
    // what did not get brighter (the 140 HU tissue) is not enhanced: stored under the vessel curves by renderer.fill
    const enh = { ...r, bits: r.enhanced! };
    expect(share(enh, [22, 38], [52, 58], [12, 18])).toBe(0);
    expect(share(enh, [12, 48], [15, 16], [39, 40])).toBeGreaterThan(0.9);
    expect(notVesselHu(null)).toBe(NOT_VESSEL_HU);
  });
  it("without it: a routine contrast CT keeps a bright piece without a cortical core as bone, a CTA does not", () => {
    expect(share(boneRegion(vol(cm, "Head + CM"), 500, 3, 1.5, 1, "ct"), [20, 40], [50, 62], [50, 62])).toBeGreaterThan(0.99);
    expect(share(boneRegion(vol(cm, "CTA ARTERI"), 500, 3, 1.5, 1, "cta"), [20, 40], [50, 62], [50, 62])).toBeLessThan(0.05);
  });
  it("a newborn's skull: its plates (given by shape) are bone from 150 HU, the CTA rule is off", () => {
    const plates = new Uint8Array(80 * 80 * 60);
    for (let z = 10; z < 50; z++) for (let y = 10; y < 30; y++) for (let x = 34; x < 37; x++) plates[(z * 80 + y) * 80 + x] = 1;
    const young = new Int16Array(cm);
    for (let i = 0; i < young.length; i++) if (plates[i]) young[i] = 200;          // a plate of 200 HU, under the threshold
    const r = boneRegion(vol(young, "AX THIN ARTERY"), 500, 3, 1.5, 1, "thin", null, plates);
    expect(share(r, [10, 50], [10, 30], [34, 37])).toBeGreaterThan(0.99);
    expect(share(r, [20, 40], [50, 62], [50, 62])).toBeGreaterThan(0.99);
    expect(share(boneRegion(vol(young, "x"), 500, 3, 1.5, 1, "ct"), [12, 48], [10, 30], [35, 36])).toBeLessThan(0.05);
    expect(boneCurveFrom("thin")).toBe(THIN_BONE_HU);
    expect(boneCurveFrom("cta")).toBeNull();
  });
  it("from the plain scan: a vessel lying on bone keeps its edge against it, the bone stays bone", () => {
    // as tests/test_bone_source.py: a cortical plate (x 10-12) and a vessel on it (x 13-16), 30 cells a side
    const m = 30, t = new Int16Array(m * m * m).fill(40);
    for (let z = 5; z < 25; z++) for (let y = 5; y < 25; y++) for (let x = 10; x < 13; x++) t[(z * m + y) * m + x] = 900;
    const tp = t.slice();
    for (let z = 5; z < 25; z++) for (let y = 10; y < 14; y++) for (let x = 13; x < 17; x++) t[(z * m + y) * m + x] = 220;
    const r = plainBone(t, tp, [m, m, m], [1, 1, 1]);
    const v = { bits: r.bits, nx: m, ny: m, nz: m, f: 1 };
    let edge = 0, plate = 0;
    for (let z = 6; z < 24; z++) {
      for (let y = 11; y < 13; y++) edge += maskAt(v, 13, y, z) ? 1 : 0;
      for (let y = 6; y < 24; y++) for (let x = 10; x < 12; x++) plate += maskAt(v, x, y, z) ? 0 : 1;
    }
    expect(edge).toBe(0);
    expect(plate).toBe(0);
  });
  it("is the same in the worker's form (plainBone on a grid)", () => {
    const a = boneRegion(vol(cm, "x"), 500, 3, 1.5, 1, "plain", before);
    const b = plainBone(cm, before, [80, 80, 60], [1, 1, 1]);
    expect(Array.from(b.bits)).toEqual(Array.from(a.bits));
  });
});

describe("the plain scan slab by slab (dcv/venography.py slab_plain)", () => {
  // thin plates of bone up a column (as cortex is), 1 mm cells; the lowest slab (40 planes) of the plain scan moved along x
  const nx = 40, ny = 40, nz = 100;
  const col = new Int16Array(nx * ny * nz).fill(40);
  for (let zc = 5; zc < nz; zc += 10) for (let z = zc; z < zc + 5; z++) for (let y = 10; y < 30; y++) for (let x = 18; x < 20; x++) {
    col[(z * ny + y) * nx + x] = 900;
  }
  const moved = (shift: number) => {
    const p = col.slice();
    for (let z = 0; z < 40; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
      p[(z * ny + y) * nx + x] = col[(z * ny + y) * nx + ((x - shift + nx) % nx)];
    }
    return p;
  };
  it("finds a slab moved 3 mm by its shift, its bone where the series has it", () => {
    const { plain, ok } = slabPlain(col, moved(3), [nx, ny, nz], [1, 1, 1], [1, 1, 1]);
    expect(Array.from(ok).every((v) => v === 1)).toBe(true);
    for (let z = 0; z < 40; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
      if (col[(z * ny + y) * nx + x] < 500) continue;
      const near = [-1, 0, 1].some((dx) => x + dx >= 0 && x + dx < nx && plain[(z * ny + y) * nx + x + dx] >= 500);
      expect(near).toBe(true);
    }
  });
  it("leaves a slab moved beyond its reach out, the others in", () => {
    const { ok } = slabPlain(col, moved(10), [nx, ny, nz], [1, 1, 1], [1, 1, 1]);
    expect(Array.from(ok.subarray(0, 40)).every((v) => v === 0)).toBe(true);
    expect(Array.from(ok.subarray(40)).every((v) => v === 1)).toBe(true);
  });
  it("with some planes lined up, each rule on its own planes gives what it gives on the whole volume", () => {
    const p = moved(10), N = nx * ny * nz, nxy = nx * ny;
    const r = plainBoneSlabs(col, p, [nx, ny, nz], [1, 1, 1], 500, "cta", false, null);
    const { plain, ok } = slabPlain(col, p, [nx, ny, nz], [1, 1, 1], [1, 1, 1]);
    expect(r.plainPlanes).toBe(60);
    const want = unpack(plainBone(col, plain, [nx, ny, nz], [1, 1, 1], ok).bits, N);
    const rule = boneArea(col, [nx, ny, nz], [1, 1, 1], 500, 3, 1.5, true, null);
    for (let z = 0; z < nz; z++) if (!ok[z]) want.set(rule.subarray(z * nxy, (z + 1) * nxy), z * nxy);
    expect(Array.from(unpack(r.bits, N))).toEqual(Array.from(want));
  });
  it("moves a slab one voxel off to the voxel, though it lines up within the tolerance as it is", () => {
    // left as it was, the ICA's lumen in its canal lay on the plain scan's bone (real CTA: 1.25 mm off, the ICA cut)
    const p = col.slice();
    for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
      p[(z * ny + y) * nx + x] = col[(z * ny + y) * nx + ((x - 1 + nx) % nx)];
    }
    const { plain, ok } = slabPlain(col, p, [nx, ny, nz], [1, 1, 1], [1, 1, 1]);
    expect(Array.from(ok).every((v) => v === 1)).toBe(true);
    let wrong = 0;
    for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 1; x < nx - 1; x++) {
      const i = (z * ny + y) * nx + x;
      if ((plain[i] >= 500) !== (col[i] >= 500)) wrong++;
    }
    expect(wrong).toBe(0);
  });
});

describe("canal lumen joined to the enhanced lumen (joinedLumen)", () => {
  it("takes a thick piece touching the lumen; not a thin rim, a piece apart, or planes without a plain scan", () => {
    const nx = 30, ny = 30, nz = 40, N = nx * ny * nz;
    const edge = new Uint8Array(N), enh = new Uint8Array(N);
    const box = (m: Uint8Array, z0: number, z1: number, y0: number, y1: number, x0: number, x1: number) => {
      for (let z = z0; z < z1; z++) for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) m[(z * ny + y) * nx + x] = 1;
    };
    box(enh, 5, 15, 10, 15, 10, 15);
    box(edge, 15, 25, 10, 15, 10, 15);
    box(edge, 5, 15, 9, 10, 9, 16);
    box(edge, 5, 15, 22, 27, 22, 27);
    box(edge, 30, 38, 10, 15, 10, 15);
    box(enh, 29, 30, 10, 15, 10, 15);
    const planes = new Uint8Array(nz).fill(1).fill(0, 28);
    const out = new Uint8Array(N);
    joinedLumen(edge, enh, planes, [nx, ny, nz], out);
    const at = (z: number, y: number, x: number) => out[(z * ny + y) * nx + x];
    expect(at(20, 12, 12)).toBe(1);
    expect(at(10, 9, 12)).toBe(0);
    expect(at(10, 24, 24)).toBe(0);
    expect(at(34, 12, 12)).toBe(0);
  });
});

describe("box maximum", () => {
  it("maximum over the box around a cell, along each axis", () => {
    const d = new Int16Array(5 * 5 * 5);
    d[62] = 5;                                   // the centre of 5 × 5 × 5
    const m = boxMax(d, [5, 5, 5], [1, 1, 1]);
    let set = 0;
    for (let i = 0; i < m.length; i++) if (m[i] === 5) set++;
    expect(set).toBe(27);
    expect(m[62 - 25 - 5 - 1]).toBe(5);
    expect(m[62 - 2]).toBe(0);
  });
});

describe("bone curves for a bone area from the plain scan", () => {
  it("start at BONE_CURVE_FROM_HU, in order; the venography keeps its own", () => {
    for (const p of builtinPresets()) {
      const f = fitBoneCurves(p);
      for (const c of f.curves) {
        const xs = c.points.map((q) => q.x);
        expect(xs).toEqual([...xs].sort((u, v) => u - v));
        if (c.layer === "bone" && !p.venography) expect(c.points[0].x).toBeLessThanOrEqual(BONE_CURVE_FROM_HU);
      }
      if (p.venography) expect(f).toEqual(p);
    }
    const vb = builtinPresets()[1];
    expect(unchangedBuiltin(vb)).toBe(true);
    expect(unchangedBuiltin(fitBoneCurves(vb))).toBe(false);
  });

  it("keep the vessel curves on to VESSEL_TOP_HU: a 450 HU lumen was see-through in Vessels only", () => {
    const at = (c: { points: { x: number; y: number }[] }, hu: number) => {
      const p = c.points;
      for (let k = 1; k < p.length; k++) {
        if (hu <= p[k].x) return hu < p[k - 1].x ? 0 : p[k - 1].y + (p[k].y - p[k - 1].y) * (hu - p[k - 1].x) / (p[k].x - p[k - 1].x);
      }
      return 0;
    };
    const only = builtinPresets().find((p) => p.name === "CT Angio - Vessels only")!;
    const v = fitBoneCurves(only).curves[0];
    expect(at(only.curves[0], 450)).toBe(0);
    expect(at(v, 450)).toBeGreaterThanOrEqual(0.5);
    expect(at(v, VESSEL_TOP_HU)).toBeGreaterThan(0);
    expect(v.points[v.points.length - 1].y).toBe(0);
  });
});

describe("a halved grid (phones)", () => {
  it("keeps the lumen beside a canal wall a lumen: the lumen test takes the darkest plain value of the cell", () => {
    // bone (900 before and after) at x 8-40, a lumen beside it at x 41-46 (40 before, 400 after), soft tissue around;
    // on the halved grid the cell of x 40-41 holds both
    const cols = 64, rows = 32, n = 12, N = cols * rows * n;
    const post = new Int16Array(N).fill(40), pre = new Int16Array(N).fill(40);
    for (let z = 0; z < n; z++) for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
      const i = (z * rows + y) * cols + x;
      if (x >= 8 && x <= 40) post[i] = pre[i] = 900;
      else if (x >= 41 && x <= 46 && y >= 12 && y < 20) post[i] = 400;
    }
    const vol = { data: post, cols, rows, n, spacing: [0.5, 0.5, 0.5] } as unknown as Volume;
    const low = plainGridLowOf(vol, 2, pre)!;
    expect(plainGridLowOf(vol, 1, pre)).toBeNull();
    expect(low[(6 * 16 + 8) * 32 + 20]).toBe(40);                   // the cell of x 40-41: its lumen part
    const r = boneRegion(vol, 500, 3, 1.5, 2, "plain", pre, null, "cta", true);
    expect(maskAt(r, 41, 16, 6)).toBe(false);                        // the lumen beside the wall stays out of the bone
    expect(maskAt(r, 30, 16, 6)).toBe(true);                         // the bone stays bone
  });
});

describe("the voxels around the lumen on a halved grid (BoneLumen)", () => {
  it("counts bits", () => {
    expect(popcount(0)).toBe(0);
    expect(popcount(0xffffffff)).toBe(32);
    expect(popcount(0x80000001)).toBe(2);
  });

  it("the band: cells around the enhanced ones, on lined-up planes only", () => {
    const d: [number, number, number] = [6, 6, 3], enh = new Uint8Array(108);
    enh[(1 * 6 + 2) * 6 + 2] = 1;
    const band = unpack(lumenBand(enh, Uint8Array.from([1, 1, 0]), d), 108);
    expect(band[(1 * 6 + 2) * 6 + 2]).toBe(0);              // the enhanced cell itself
    expect(band[(1 * 6 + 3) * 6 + 3]).toBe(1);              // beside it
    expect(band[(0 * 6 + 1) * 6 + 1]).toBe(1);              // the plane below
    expect(band[(2 * 6 + 2) * 6 + 2]).toBe(0);              // a plane the plain scan did not line up with
    expect(band[(1 * 6 + 2) * 6 + 5]).toBe(0);              // two cells away
  });

  it("keeps the plain scan's own voxels, moved by the slab shift, and tests each voxel", () => {
    // vol 8 × 8 × 2, grid of step 2 (4 × 4 × 2); the plain scan is the series moved by one cell (2 voxels) in x
    const cols = 8, rows = 8, n = 2, d: [number, number, number] = [4, 4, 2];
    const plain = new Int16Array(cols * rows * n).fill(40);
    // at plain x 6..7, y 2..3 of plane 1: bone at x 6, blood at x 7
    for (const y of [2, 3]) {
      plain[(1 * rows + y) * cols + 6] = 600;
      plain[(1 * rows + y) * cols + 7] = 45;
    }
    const bandM = new Uint8Array(32);
    bandM[(1 * 4 + 1) * 4 + 2] = 1;                         // cell x 2, y 1, plane 1: voxels x 4..5, y 2..3
    const shift = new Int16Array(6);
    shift.set([1, 0, 0], 3);                                // plane 1 lined up one cell to the right
    const lum = lumenPlain(pack(bandM), shift, plain, cols, rows, n, 2, d);
    expect(lum.plain.length).toBe(4);
    expect(Array.from(lum.plain)).toEqual([600, 45, 600, 45]);
    const bi = (1 * 4 + 1) * 4 + 2;
    expect(isLumen(lum, bi, 4, 2, 450)).toBe(false);       // x 4 lies on plain bone: not a lumen
    expect(isLumen(lum, bi, 5, 2, 450)).toBe(true);        // x 5 on blood: a lumen, whatever its cell says
    expect(isLumen(lum, bi, 5, 3, 160)).toBe(false);       // only 115 over blood: the faint edge
    expect(isLumen(lum, bi, 4, 3, 1500)).toBe(false);      // dense bone
  });

  it("plainBoneSlabs on a halved grid gives the band around the lumen and the shift; not on the full grid", () => {
    // the canal of the halved-grid test above: bone at x 8-40, a lumen at x 41-46
    const cols = 64, rows = 32, n = 12, N = cols * rows * n, f = 2, nx = cols / f, ny = rows / f;
    const post = new Int16Array(N).fill(40), pre = new Int16Array(N).fill(40);
    for (let z = 0; z < n; z++) for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
      const i = (z * rows + y) * cols + x;
      if (x >= 8 && x <= 40) post[i] = pre[i] = 900;
      else if (x >= 41 && x <= 46 && y >= 12 && y < 20) post[i] = 400;
    }
    const top = (src: Int16Array) => {
      const out = new Int16Array(nx * ny * n).fill(-32768);
      for (let z = 0; z < n; z++) for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
        const j = (z * ny + (y >> 1)) * nx + (x >> 1);
        out[j] = Math.max(out[j], src[(z * rows + y) * cols + x]);
      }
      return out;
    };
    const vol = { data: post, cols, rows, n, spacing: [0.5, 0.5, 0.5] } as unknown as Volume;
    const d: [number, number, number] = [nx, ny, n], sp: [number, number, number] = [1, 1, 0.5];
    const half = plainBoneSlabs(top(post), top(pre), d, sp, 500, "cta", true, null, plainGridLowOf(vol, 2, pre), true);
    expect(half.shift!.length).toBe(3 * n);
    const band = unpack(half.band!, nx * ny * n), enh = unpack(half.enhanced!, nx * ny * n);
    const cell = (x: number, y: number, z: number) => (z * ny + (y >> 1)) * nx + (x >> 1);
    expect(enh[cell(43, 16, 6)]).toBe(1);                            // the lumen
    expect(enh[cell(40, 16, 6)]).toBe(1);                            // and the cell it shares with the wall (plainGridLowOf)
    expect(band[cell(38, 16, 6)]).toBe(1);                           // the wall's cell beside them
    expect(band[cell(20, 16, 6)]).toBe(0);                           // the bone far from it
    const lum = lumenPlain(half.band!, half.shift!, pre, cols, rows, n, f, d);
    expect(isLumen(lum, cell(38, 16, 6), 39, 16, 900)).toBe(false);    // its bone stays bone
    expect(isLumen(lum, cell(38, 16, 6), 39, 16, 400)).toBe(false);    // no lumen where the plain scan had bone
    const full = plainBoneSlabs(top(post), top(pre), d, sp, 500, "cta", true, null, null, false);
    expect(full.band).toBeUndefined();
  });
});
