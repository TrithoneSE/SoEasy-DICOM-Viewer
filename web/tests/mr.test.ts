import { describe, expect, it } from "vitest";
import type { Header } from "../src/dicom/header";
import { scan, type Series } from "../src/dicom/scan";
import type { Source } from "../src/dicom/source";
import { madeVolume, openSeries, type Volume } from "../src/dicom/volume";
import type { V3 } from "../src/geometry";
import { pack, unpack } from "../src/vr/bone";
import {
  anchors, defaultPresetName, fitMR, FUSED_PREFIX, fuse, gridOf, mrLevels, mrUnits, mrValue, pairSeries, sequenceKind,
  vesselBits, type MRKind,
} from "../src/vr/mr";
import { fromDict, mrPresets } from "../src/vr/tf";
import { writeDicom, type Elem } from "./dicom-writer";

// the same table as tests/test_mr.py
const KINDS: [string, string[], MRKind][] = [
  ["tof_fl3d_tra", ["ORIGINAL", "PRIMARY", "ANGIO", "NONE"], "tof"],
  ["3D TOF MRA", [], "tof"],
  ["tof_fl3d_tra_MIP_Radials", ["DERIVED", "PRIMARY", "ANGIO"], "mip"],
  ["flow_pc3d_sag_fast_MSUM", ["DERIVED", "PRIMARY", "ANGIO", "ADDITION"], "pc"],
  ["flow_pc3d_sag_fast", ["ORIGINAL", "PRIMARY", "T1", "NONE"], "other"],
  ["PC MRV", [], "pc"],
  ["vessel_scout_head_MSUM", ["DERIVED", "PRIMARY", "ANGIO", "ADDITION"], "angio"],
  ["t1_mprage_sag_p2_iso", ["ORIGINAL", "PRIMARY", "M", "NONE"], "t1"],
  ["t1_se_tra CM", [], "t1c"],
  ["T1 SE +C", [], "t1c"],
  ["t2_tse_dark-fluid_tra", [], "flair"],
  ["t2_ciss3d_tra_iso", [], "t2"],
  ["SWI_Images", ["ORIGINAL", "PRIMARY", "SWI"], "swi"],
  ["resolve_4scan_trace_tra_p2_160_ADC", ["DERIVED", "PRIMARY", "DIFFUSION", "ADC"], "dwi"],
  ["asl_3d_tra_fast", [], "other"],
];

/** Deterministic normal noise (Box–Muller over a small LCG). */
function rng(seed: number) {
  let s = seed >>> 0;
  const u = () => ((s = (s * 1664525 + 1013904223) >>> 0) + 0.5) / 2 ** 32;
  return (sd: number) => sd * Math.sqrt(-2 * Math.log(u())) * Math.cos(2 * Math.PI * u());
}

/** The synthetic time-of-flight volume of tests/test_mr.py: tissue 35 ± 6 in a round head with a shell of scalp fat
 *  (62 ± 3), an artery along the slices (180, radius 4 voxels), a branch (120) and single bright specks (140). */
function tof() {
  const [nx, ny, nz] = [120, 120, 60];
  const n = rng(1), data = new Int16Array(nx * ny * nz);
  const vessel = new Uint8Array(data.length), fat = new Uint8Array(data.length);
  for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
    const i = (z * ny + y) * nx + x, r = Math.hypot((y - 60) / 52, (x - 60) / 52);
    let v = 4 + n(2);
    if (r < 1) v = r >= 0.9 ? 62 + n(3) : 35 + n(6);
    const artery = (y - 60) ** 2 + (x - 45) ** 2 <= 16, branch = (z - 30) ** 2 + (y - 60) ** 2 <= 4 && x >= 45 && x <= 80;
    if (artery) v = 180 + n(15);
    else if (branch) v = 120 + n(8);
    else if (r >= 0.9 && r < 1) fat[i] = 1;
    if (artery || branch) vessel[i] = 1;
    data[i] = Math.max(0, Math.round(v));
  }
  const specks = [[70, 30, 10], [60, 90, 50], [85, 80, 20], [75, 40, 40]].map(([x, y, z]) => (z * ny + y) * nx + x);
  for (const i of specks) data[i] = 140;
  return { data, dims: [nx, ny, nz] as [number, number, number], vessel, fat, specks };
}

describe("MR in 3D (dcv/mr.py)", () => {
  it("tells the kind of sequence from the description and ImageType", () => {
    for (const [d, it, want] of KINDS) expect([d, sequenceKind(d, it)]).toEqual([d, want]);
    expect(defaultPresetName("tof")).toBe("MR Angio (TOF) - Arteries");
    expect(defaultPresetName("pc")).toBe("MR Venography (phase contrast) - Veins");
    expect(defaultPresetName("t1")).toBe("MR - Head surface");
    expect(defaultPresetName("swi")).toBeNull();
  });

  it("measures the series' levels and keeps its vessels, not the scalp's fat or specks", () => {
    const { data, dims, vessel, fat, specks } = tof();
    const lv = mrLevels(data, dims, "tof");
    expect(lv.tissue).toBeGreaterThanOrEqual(30);
    expect(lv.tissue).toBeLessThanOrEqual(45);
    expect(lv.air).toBeLessThan(10);
    expect(lv.floor).toBeLessThan(62);
    expect(lv.high).toBeGreaterThan(62);
    const m = unpack(vesselBits(data, dims, [0.6, 0.4, 0.4], lv, "tof"), data.length);
    let vIn = 0, vAll = 0, fIn = 0, fAll = 0;
    for (let i = 0; i < data.length; i++) {
      if (data[i] < lv.floor) continue;
      if (vessel[i]) { vAll++; vIn += m[i]; }
      if (fat[i]) { fAll++; fIn += m[i]; }
    }
    expect(vIn / vAll).toBeGreaterThan(0.99);
    expect(fIn / fAll).toBeLessThan(0.01);
    for (const i of specks) expect(m[i]).toBe(0);
    expect(lv.peak).toBeGreaterThanOrEqual(150);
    expect(lv.peak).toBeLessThanOrEqual(200);
    const a = anchors(lv);
    for (let i = 1; i < 5; i++) expect(a[i]).toBeGreaterThan(a[i - 1]);
  });

  it("keeps the thresholds within the data of a wide-spread series", () => {
    const n = rng(3), data = new Float32Array(20 * 40 * 40);
    for (let i = 0; i < data.length; i++) data[i] = 100 + n(30);
    const lv = mrLevels(data, [40, 40, 20], "t1");
    expect(lv.high).toBeLessThanOrEqual(Math.max(...data) + 1e-3);
  });

  it("puts an MR preset on the series' values", () => {
    const { data, dims } = tof();
    const lv = mrLevels(data, dims, "tof");
    vesselBits(data, dims, [0.6, 0.4, 0.4], lv, "tof");
    const art = mrPresets().find((p) => p.name === "MR Angio (TOF) - Arteries")!;
    expect(art.mr_units && art.mr_clean).toBe(true);
    const fit = fitMR(art, lv);
    const xs = fit.curves[0].points.map((p) => p.x);
    expect(fit.mr_units).toBeUndefined();
    expect(fit.mr_clean).toBe(true);
    expect(xs[0]).toBeCloseTo(lv.floor, 6);
    expect(xs[2]).toBeCloseTo(lv.peak, 6);
    expect([...xs].sort((p, q) => p - q)).toEqual(xs);
    expect(mrValue(lv, 6)).toBeGreaterThan(mrValue(lv, 4));
    // saved and loaded as JSON (the desktop's from_dict reads the same fields)
    expect(fromDict(JSON.parse(JSON.stringify(fit))).mr_clean).toBe(true);
    expect(mrPresets().map((p) => p.name)).toEqual(["MR Angio (TOF) - Arteries", "MR Venography (phase contrast) - Veins",
      "MR T1 + contrast - Vessels / enhancement", "MR - Head surface"]);
  });
});

// ------------------------------------------------------------------ arteries + veins of two series

/** The phase contrast of tests/test_mr.py pc_series: (40, 70, 70) at 1.0 × 0.8 × 0.8 mm from (-4, -4, -2) mm, tissue
 *  9 ± 3, a vein along x (y 36, z 10 mm, radius 2 mm: 60) and the TOF's artery (x 18, y 24 mm, radius 1.6 mm: 50). */
function pcSeries() {
  const [nx, ny, nz] = [70, 70, 40];
  const n = rng(2), data = new Int16Array(nx * ny * nz);
  for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
    const wz = z - 2, wy = y * 0.8 - 4, wx = x * 0.8 - 4;
    let v = 2 + n(1);
    if (Math.hypot(wx - 24, wy - 24) < 20.8) v = 9 + n(3);
    if (Math.hypot(wy - 36, wz - 10) <= 2) v = 60 + n(4);
    if (Math.hypot(wx - 18, wy - 24) <= 1.6) v = 50 + n(4);
    data[(z * ny + y) * nx + x] = Math.max(0, Math.round(v));
  }
  return { data, dims: [nx, ny, nz] as [number, number, number] };
}

const fakeSeries = (id: string) => ({ id, multiframe: false, instances: [], description: id, thumb: null }) as Series;

function vol(data: Int16Array, dims: [number, number, number], sp: [number, number, number], o: V3, desc: string,
  space = "f"): Volume {
  return madeVolume({
    data, cols: dims[0], rows: dims[1], n: dims[2], spacing: sp, direction: [1, 0, 0, 0, 1, 0, 0, 0, 1],
    positions: Array.from({ length: dims[2] }, (_, k) => [o[0], o[1], o[2] + k * sp[0]] as V3), modality: "MR",
    description: desc, patient: "", ww: null, wl: null, space, series: fakeSeries(desc),
  });
}

/** An MR series of the list, as pairSeries reads it (its first header). */
function listed(desc: string, number: number, study = "s1", frames = 64, imageType: string[] = []): Series {
  const h = { modality: "MR", seriesDesc: desc, imageType, studyUid: study, seriesNumber: number, frames } as Header;
  return { id: desc + number, multiframe: true, instances: [{ src: null as unknown as Source, h, key: 0 }], description: desc,
    thumb: null };
}

describe("MR arteries + veins (dcv/mr.py fuse)", () => {
  it("pairs a study's TOF with its phase contrast", () => {
    const scout = listed("vessel_scout_head_MSUM", 7, "s1", 24, ["DERIVED", "PRIMARY", "ANGIO", "ADDITION"]);
    const t1 = listed("tof_fl3d_tra", 17), p1 = listed("flow_pc3d_sag_fast_MSUM", 20, "s1", 64, ["DERIVED", "ANGIO"]);
    const mag = listed("flow_pc3d_sag_fast", 19, "s1", 64, ["ORIGINAL", "PRIMARY", "T1"]);
    const t2 = listed("tof_fl3d_tra", 44), p2 = listed("flow_pc3d_sag_fast_MSUM", 47, "s1", 64, ["DERIVED", "ANGIO"]);
    const list = [scout, t1, mag, p1, t2, p2, listed("t1_mprage_sag_p2_iso", 15), listed("tof_fl3d_tra", 3, "s2", 10)];
    expect(pairSeries(list)).toEqual([t1, p1]);
    expect(pairSeries(list, p2)).toEqual([t2, p2]);
    expect(pairSeries(list, t2)).toEqual([t2, p2]);
    expect(pairSeries(list.filter((s) => s !== p1 && s !== p2))).toBeNull();
    expect(pairSeries(list.filter((s) => s !== t1 && s !== t2))).toEqual([scout, p1]);
  });

  it("puts the TOF's arteries (+) and the phase contrast's veins (-) on one grid", () => {
    const t = tof(), p = pcSeries();
    const tv = vol(t.data, t.dims, [0.6, 0.4, 0.4], [0, 0, 0], "tof_fl3d_tra");
    const pv = vol(p.data, p.dims, [1, 0.8, 0.8], [-4, -4, -2], "flow_pc3d_sag_fast_MSUM");
    const tl = mrLevels(t.data, t.dims, "tof"), pl = mrLevels(p.data, p.dims, "pc");
    const tb = vesselBits(t.data, t.dims, tv.spacing, tl, "tof"), pb = vesselBits(p.data, p.dims, pv.spacing, pl, "pc");
    expect(mrUnits(tl, mrValue(tl, 2.5))).toBeCloseTo(2.5, 6);
    const f = fuse({ vol: tv, lv: tl, bits: tb }, { vol: pv, lv: pl, bits: pb })!;
    expect(f.description.startsWith(FUSED_PREFIX)).toBe(true);
    expect(sequenceKind(f.description)).toBe("fused");
    expect(defaultPresetName("fused")).toBe("MR Arteries (TOF) + Veins (phase contrast)");
    expect(mrPresets("fused").map((x) => x.name)).toEqual(["MR Arteries (TOF) + Veins (phase contrast)"]);
    expect(f.spacing).toEqual([0.4, 0.4, 0.4]);
    expect(f.valueRange()[0]).toBeGreaterThanOrEqual(-650);
    const g = gridOf(f)!;
    const at = (x: number, y: number, z: number) => {
      const [i, j, k] = [x, y, z].map((w, a) => Math.round((w - g.o[a]) / 0.4));
      return f.data[(k * f.rows + j) * f.cols + i];
    };
    expect(at(18, 24, 20)).toBeGreaterThanOrEqual(250);               // artery: red
    expect(at(30, 36, 10)).toBeLessThanOrEqual(-250);                 // vein: blue
    expect(at(40, 10, 20)).toBe(0);
    // no blue within 3 mm of the TOF's artery inside its slab: the phase contrast's artery is left out there
    let blue = 0, near = 0;
    for (let k = 0; k < f.n; k++) for (let j = 0; j < f.rows; j++) for (let i = 0; i < f.cols; i++) {
      const x = g.o[0] + i * 0.4, y = g.o[1] + j * 0.4, z = g.o[2] + k * 0.4;
      if (Math.hypot(x - 18, y - 24) >= 3 || z <= 2 || z >= 33) continue;
      near++;
      if (f.data[(k * f.rows + j) * f.cols + i] < 0) blue++;
    }
    expect(near).toBeGreaterThan(0);
    expect(blue).toBe(0);
    // a smaller budget: a coarser grid; another frame of reference or no arteries: nothing
    const small = fuse({ vol: tv, lv: tl, bits: tb }, { vol: pv, lv: pl, bits: pb }, 2e5)!;
    expect(small.data.length).toBeLessThanOrEqual(2.4e5);
    const other = vol(p.data, p.dims, [1, 0.8, 0.8], [-4, -4, -2], "pc", "g");
    expect(fuse({ vol: tv, lv: tl, bits: tb }, { vol: other, lv: pl, bits: pb })).toBeNull();
    expect(fuse({ vol: tv, lv: tl, bits: pack(new Uint8Array(t.data.length)) }, { vol: pv, lv: pl, bits: pb })).toBeNull();
  });

  it("orders the frames of an enhanced MR stack along its normal", async () => {
    const zs = [6, 4, 2, 0];                                    // stored against the normal (+z), like a Siemens PC
    const frame = (z: number): Elem[] => [
      { tag: [0x0020, 0x9113], vr: "SQ", value: [[{ tag: [0x0020, 0x0032], vr: "DS", value: [-10, -20, z] }]] },
      { tag: [0x0020, 0x9116], vr: "SQ", value: [[{ tag: [0x0020, 0x0037], vr: "DS", value: [1, 0, 0, 0, 1, 0] }]] },
    ];
    const e: Elem[] = [
      { tag: [0x0008, 0x0008], vr: "CS", value: "DERIVED\\PRIMARY\\ANGIO\\ADDITION" },
      { tag: [0x0008, 0x0016], vr: "UI", value: "1.2.840.10008.5.1.4.1.1.4.1" },
      { tag: [0x0008, 0x0018], vr: "UI", value: "1.2.3.5.1" },
      { tag: [0x0008, 0x0060], vr: "CS", value: "MR" },
      { tag: [0x0008, 0x103e], vr: "LO", value: "flow_pc3d_sag_fast_MSUM" },
      { tag: [0x0020, 0x000d], vr: "UI", value: "1.2.3.5" },
      { tag: [0x0020, 0x000e], vr: "UI", value: "1.2.3.5.2" },
      { tag: [0x0020, 0x0052], vr: "UI", value: "1.2.3.5.9" },
      { tag: [0x0028, 0x0002], vr: "US", value: 1 },
      { tag: [0x0028, 0x0004], vr: "CS", value: "MONOCHROME2" },
      { tag: [0x0028, 0x0008], vr: "IS", value: "4" },
      { tag: [0x0028, 0x0010], vr: "US", value: 2 },
      { tag: [0x0028, 0x0011], vr: "US", value: 2 },
      { tag: [0x0028, 0x0100], vr: "US", value: 16 },
      { tag: [0x0028, 0x0101], vr: "US", value: 12 },
      { tag: [0x0028, 0x0102], vr: "US", value: 11 },
      { tag: [0x0028, 0x0103], vr: "US", value: 0 },
      { tag: [0x5200, 0x9229], vr: "SQ", value: [[
        { tag: [0x0028, 0x9110], vr: "SQ", value: [[{ tag: [0x0028, 0x0030], vr: "DS", value: [0.5, 0.5] },
          { tag: [0x0018, 0x0050], vr: "DS", value: "2" }]] },
      ]] },
      { tag: [0x5200, 0x9230], vr: "SQ", value: zs.map(frame) },
    ];
    const px = new Uint16Array(16);
    zs.forEach((z, k) => px.fill(100 + z, k * 4, k * 4 + 4));     // each frame's value tells its position
    const bytes = writeDicom(e, "1.2.840.10008.1.2.1", new Uint8Array(px.buffer));
    const src: Source = { name: "pc.dcm", size: bytes.length, random: true,
      read: async (s = 0, end = bytes.length) => bytes.slice(s, end).buffer as ArrayBuffer };
    const [s] = await scan([src]);
    const v = (await openSeries(s)).vol;
    await v.want([0, 1, 2, 3]);
    expect(v.order).toEqual([3, 2, 1, 0]);
    expect(v.positions!.map((p) => p[2])).toEqual([0, 2, 4, 6]);
    expect(Array.from(v.data.filter((_, i) => i % 4 === 0))).toEqual([100, 102, 104, 106]);
    expect(v.spacing).toEqual([2, 0.5, 0.5]);
    expect(gridOf(v)!.az).toEqual([0, 0, 2]);
  });
});
