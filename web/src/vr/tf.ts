/**
 * Colour-curve transfer functions — a port of dcv/tf_model.py, same presets and the same
 * JSON (presets saved by the desktop app load here and the other way round).
 *
 * A transfer function has several curves; each curve is a polyline of (HU, opacity 0..1) points with a colour per
 * point, 0 outside its first / last point. Curves merge: opacity = the maximum, colour = opacity-weighted mean.
 * `hide_edges` curves colour only homogeneous tissue, not the partial-volume rim of brighter structures (vessel /
 * bone walls pass through the HU range of an enhancing tumour): rendered with a 2D (HU × gradient) table.
 * `layer: "bone"` curves colour only the bone area when the bone lock is on, `layer: "vein"` curves only the vessels that
 * are not arteries (see bone.ts).
 */

import { THIN_BONE_HU, type BoneSource } from "./bone";

export type RGB = [number, number, number];

export interface TFPoint {
  x: number;
  y: number;
  color: RGB;
}
export interface TFCurve {
  name: string;
  points: TFPoint[];
  layer: "normal" | "bone" | "vein";
  hide_edges: boolean;
}
export interface TransferFunction {
  name: string;
  curves: TFCurve[];
  shading: boolean;
  ambient: number;            // lighting defaults of the desktop
  diffuse: number;
  specular: number;
  specular_power: number;
  background: RGB;
  edge_threshold: number;     // gradient (HU) above which hide_edges curves stop colouring
  /** The "vein" curves colour the inside of the skull (brain and its vessels) instead of separated veins
   *  (venography.ts). */
  venography?: boolean;
  /** MR presets (mrPresets): points in MR units (mr.ts), put on each series' own values by fitMR. */
  mr_units?: boolean;
  /** Above the series' vessel floor only its vessels show (mr.ts vesselBits): the fat and noise of an MR angiography. */
  mr_clean?: boolean;
}

/** Gradient axis of the 2D table: 0..RIM_GRAD_MAX HU (dcv/volume_view.py). */
export const RIM_GRAD_MAX = 320;

const guessLayer = (name: string): TFCurve["layer"] => (/^(tulang|bone)/i.test(name) ? "bone" : /^(vein|vena)/i.test(name) ? "vein" : "normal");

export function makeTF(name: string, curves: TFCurve[], extra: Partial<TransferFunction> = {}): TransferFunction {
  return {
    name, curves, shading: true, ambient: 0.15, diffuse: 0.9, specular: 0.3, specular_power: 15,
    background: [0, 0, 0], edge_threshold: 60, ...extra,
  };
}

export function copyTF(tf: TransferFunction): TransferFunction {
  return JSON.parse(JSON.stringify(tf));
}

/** Desktop JSON (TransferFunction.to_dict) → TransferFunction; missing fields get the desktop defaults. */
export function fromDict(d: Record<string, unknown>): TransferFunction {
  const num = (v: unknown, dflt: number) => (typeof v === "number" && Number.isFinite(v) ? v : dflt);
  const curves = ((d.curves as Record<string, unknown>[]) ?? []).map((c) => {
    const name = String(c.name ?? "Curve");
    const pts = ((c.points as Record<string, unknown>[]) ?? []).map((p) => ({
      x: num(p.x, 0), y: Math.min(1, Math.max(0, num(p.y, 0))),
      color: (Array.isArray(p.color) ? (p.color as number[]).slice(0, 3).map((v) => num(v, 1)) : [1, 1, 1]) as RGB,
    })).sort((a, b) => a.x - b.x);
    return { name, points: pts, layer: (c.layer === "bone" || c.layer === "normal" || c.layer === "vein" ? c.layer : guessLayer(name)) as TFCurve["layer"],
      hide_edges: !!c.hide_edges };
  });
  return makeTF(String(d.name ?? "Preset"), curves, {
    shading: d.shading === undefined ? true : !!d.shading,
    ambient: num(d.ambient, 0.15), diffuse: num(d.diffuse, 0.9), specular: num(d.specular, 0.3),
    specular_power: num(d.specular_power, 15), edge_threshold: num(d.edge_threshold, 60),
    background: (Array.isArray(d.background) ? (d.background as number[]).slice(0, 3) : [0, 0, 0]) as RGB,
    ...(d.venography ? { venography: true } : {}),
    ...(d.mr_units ? { mr_units: true } : {}),
    ...(d.mr_clean ? { mr_clean: true } : {}),
  });
}

function curve(name: string, pts: [number, number, RGB][], hideEdges = false, layer?: TFCurve["layer"]): TFCurve {
  return { name, points: pts.map(([x, y, c]) => ({ x, y, color: c.map((v) => v / 255) as RGB })), layer: layer ?? guessLayer(name),
    hide_edges: hideEdges };
}

const IVORY: RGB = [240, 225, 190], BONE_HI: RGB = [255, 250, 235], RED: RGB = [200, 20, 20], RED_HI: RGB = [255, 70, 60];
const VEIN: RGB = [40, 70, 200], VEIN_HI: RGB = [80, 130, 255], SKIN: RGB = [225, 160, 120], MUSCLE: RGB = [190, 70, 60];
const FAT: RGB = [240, 210, 120];
const BRAIN: RGB = [235, 235, 250], VENO: RGB = [30, 60, 220], VENO_HI: RGB = [70, 120, 255], SCALP: RGB = [230, 200, 70];
const BONE_FAINT: RGB = [220, 220, 215];

/** Built-in presets of the desktop app (starting points; change them and save as your own). */
export function builtinPresets(): TransferFunction[] {
  return [
    makeTF("CT - Bone", [curve("Bone", [[180, 0, IVORY], [300, 0.12, IVORY], [650, 0.55, BONE_HI], [3000, 0.85, BONE_HI]])]),
    makeTF("CT Angio - Vessels + Bone", [
      curve("Vessels", [[130, 0, RED], [190, 0.18, RED], [280, 0.45, RED_HI], [800, 0.45, RED_HI], [1000, 0.0, RED_HI]]),
      curve("Bone", [[380, 0, IVORY], [500, 0.35, IVORY], [900, 0.7, BONE_HI], [3000, 0.9, BONE_HI]]),
    ]),
    makeTF("CT Angio - Arteries / Veins + Bone", [
      curve("Veins", [[100, 0, VEIN], [140, 0.2, VEIN], [200, 0.45, VEIN_HI], [500, 0.45, VEIN_HI], [600, 0.0, VEIN_HI]]),
      curve("Arteries", [[110, 0, RED], [170, 0.2, RED], [280, 0.45, RED_HI], [450, 0.45, RED_HI], [500, 0.0, RED_HI]]),
      curve("Bone", [[450, 0, IVORY], [600, 0.4, IVORY], [900, 0.7, BONE_HI], [3000, 0.9, BONE_HI]]),
    ]),
    makeTF("CT Angio - Vessels only", [curve("Vessels", [[140, 0, RED], [200, 0.25, RED], [320, 0.6, RED_HI], [420, 0.0, RED_HI]])]),
    makeTF("CT - Skin + Bone", [
      curve("Skin", [[-500, 0, SKIN], [-250, 0.06, SKIN], [-80, 0.12, SKIN], [0, 0.0, SKIN]]),
      curve("Bone", [[200, 0, IVORY], [400, 0.3, IVORY], [900, 0.7, BONE_HI], [3000, 0.85, BONE_HI]]),
    ]),
    makeTF("CT - Muscle + Vessels + Bone", [
      curve("Fat", [[-150, 0, FAT], [-90, 0.015, FAT], [-40, 0.0, FAT]]),
      curve("Muscle/organ", [[10, 0, MUSCLE], [40, 0.04, MUSCLE], [80, 0.06, MUSCLE], [120, 0.0, MUSCLE]]),
      curve("Vessels", [[140, 0, RED], [200, 0.3, RED_HI], [330, 0.45, RED_HI], [400, 0.0, RED_HI]]),
      curve("Bone", [[400, 0, IVORY], [600, 0.5, BONE_HI], [3000, 0.9, BONE_HI]]),
    ]),
    makeTF("CT - Enhancing lesion/tumor (start here)", [
      curve("Soft tissue", [[-20, 0, [150, 150, 170]], [30, 0.02, [150, 150, 170]], [60, 0.0, [150, 150, 170]]], true),
      curve("Enhancing lesion", [[70, 0, [40, 220, 60]], [95, 0.2, [40, 220, 60]], [140, 0.25, [120, 255, 120]], [170, 0.0, [120, 255, 120]]], true),
      curve("Vessels", [[180, 0, RED], [230, 0.35, RED_HI], [380, 0.4, RED_HI], [430, 0.0, RED_HI]]),
      curve("Bone", [[430, 0, IVORY], [650, 0.5, BONE_HI], [3000, 0.9, BONE_HI]]),
    ]),
    makeTF("CT - Lung", [
      curve("Lung", [[-950, 0, [120, 180, 255]], [-850, 0.04, [150, 200, 255]], [-600, 0.08, [200, 220, 255]], [-450, 0.0, [230, 230, 255]]]),
      curve("Bone", [[250, 0, IVORY], [500, 0.4, IVORY], [3000, 0.85, BONE_HI]]),
    ]),
    // a contrast head CT's veins over a faint brain, skull and skin (venography.ts): the "vein" layer is the inside of the
    // skull here, so brain and vessels have curves of their own; the scalp and the face keep the normal layer
    makeTF("CT Venography (contrast CT)", [
      curve("Brain", [[10, 0, BRAIN], [25, 0.004, BRAIN], [40, 0.006, BRAIN], [55, 0.0, BRAIN]], false, "vein"),
      curve("Veins", [[60, 0, VENO], [80, 0.35, VENO], [110, 0.85, VENO_HI], [600, 0.9, VENO_HI], [700, 0.0, VENO_HI]]),
      // from 70 HU: what is no vessel there is stored at 69 (venography.ts)
      curve("Vessels outside the skull", [[70, 0, VENO], [90, 0.35, VENO], [120, 0.85, VENO_HI], [600, 0.9, VENO_HI], [700, 0.0, VENO_HI]], false,
        "normal"),
      curve("Skin", [[-600, 0, SCALP], [-400, 0.03, SCALP], [-200, 0.03, SCALP], [-120, 0.0, SCALP]]),
      curve("Bone", [[300, 0, BONE_FAINT], [600, 0.02, BONE_FAINT], [1200, 0.035, BONE_FAINT], [3000, 0.05, BONE_FAINT]]),
    ], { venography: true }),
  ];
}

const SKIN_MR: RGB = [215, 150, 115], SKIN_MR_HI: RGB = [245, 205, 170], ENHANCE: RGB = [230, 120, 40], ENHANCE_HI: RGB = [255, 215, 120];

/** Arteries of a TOF and veins of a phase contrast on one grid (mr.ts fuse): arteries stored as +100 × their MR units,
 *  veins as -100 ×, so the curves sit at fixed values (dcv/tf_model.py fused_preset). */
export function fusedPreset(): TransferFunction {
  return makeTF("MR Arteries (TOF) + Veins (phase contrast)", [
    curve("Veins", [[-650, 0.9, VENO_HI], [-400, 0.85, VENO_HI], [-300, 0.65, VENO_HI], [-250, 0.3, VENO], [-200, 0, VENO]], false,
      "normal"),
    curve("Arteries", [[200, 0, RED], [250, 0.3, RED], [300, 0.6, RED_HI], [400, 0.8, RED_HI], [650, 0.85, RED_HI]]),
  ]);
}

/** MR presets of the desktop app (dcv/tf_model.py mr_presets), in MR units (mr.ts: 0 background, 1 tissue, 2 vessel floor,
 *  3 vessel level, 4 brightest vessels); put on the series' own values when chosen (mr.ts fitMR). kind "fused" (arteries +
 *  veins of two series): its own preset. */
export function mrPresets(kind: string | null = null): TransferFunction[] {
  if (kind === "fused") return [fusedPreset()];
  return [
    makeTF("MR Angio (TOF) - Arteries", [
      curve("Arteries", [[2, 0, RED], [2.5, 0.3, RED], [3, 0.6, RED_HI], [4, 0.8, RED_HI], [6, 0.85, RED_HI]]),
    ], { mr_units: true, mr_clean: true }),
    makeTF("MR Venography (phase contrast) - Veins", [
      curve("Veins", [[2, 0, VENO], [2.5, 0.3, VENO], [3, 0.65, VENO_HI], [4, 0.85, VENO_HI], [6, 0.9, VENO_HI]], false, "normal"),
    ], { mr_units: true, mr_clean: true }),
    // no clean-up: what a T1 shows bright besides vessels (fat) is no speck
    makeTF("MR T1 + contrast - Vessels / enhancement", [
      curve("Enhancing", [[2, 0, ENHANCE], [2.5, 0.25, ENHANCE], [3, 0.55, ENHANCE_HI], [4, 0.75, ENHANCE_HI], [6, 0.8, ENHANCE_HI]]),
    ], { mr_units: true }),
    makeTF("MR - Head surface", [
      curve("Skin", [[0.3, 0, SKIN_MR], [0.6, 0.3, SKIN_MR], [1, 0.6, SKIN_MR_HI], [6, 0.75, SKIN_MR_HI]]),
    ], { mr_units: true }),
  ];
}

/** The brain structures alone (Brain): no curve, so the scan itself is not drawn. Listed once a series has them. */
export function brainOnlyPreset(): TransferFunction {
  return makeTF("Brain structures only", []);
}

/** MR / modalities without HU: one curve over the upper part of the data range. */
export function genericPreset(lo: number, hi: number): TransferFunction {
  const r = hi - lo;
  return makeTF("Generic (MR / other)", [curve("Curve 1", [[lo + 0.15 * r, 0, [200, 120, 90]], [lo + 0.35 * r, 0.25, [240, 190, 140]],
    [lo + 0.7 * r, 0.7, [255, 250, 230]], [hi, 0.9, [255, 255, 255]]])]);
}

/** Opacity and colour of a curve at xs (np.interp: colour clamped at the ends, opacity 0 outside). */
export function sampleCurve(c: TFCurve, xs: Float64Array): { a: Float64Array; rgb: Float64Array } {
  const n = xs.length;
  const a = new Float64Array(n), rgb = new Float64Array(n * 3);
  const p = c.points;
  let j = 0;
  for (let i = 0; i < n; i++) {
    const x = xs[i];
    if (x <= p[0].x) {
      a[i] = x === p[0].x ? p[0].y : 0;
      rgb.set(p[0].color, i * 3);
      continue;
    }
    if (x >= p[p.length - 1].x) {
      a[i] = x === p[p.length - 1].x ? p[p.length - 1].y : 0;
      rgb.set(p[p.length - 1].color, i * 3);
      continue;
    }
    while (j > 0 && p[j].x > x) j--;
    while (j < p.length - 2 && p[j + 1].x < x) j++;
    const p0 = p[j], p1 = p[j + 1];
    const t = p1.x > p0.x ? (x - p0.x) / (p1.x - p0.x) : 0;
    a[i] = p0.y + (p1.y - p0.y) * t;
    for (let k = 0; k < 3; k++) rgb[i * 3 + k] = p0.color[k] + (p1.color[k] - p0.color[k]) * t;
  }
  return { a, rgb };
}

interface Sample {
  a: Float64Array;
  rgb: Float64Array;
  hide: boolean;
}

export function curveSamples(tf: TransferFunction, xs: Float64Array, layer: TFCurve["layer"][] | null): Sample[] {
  return tf.curves.filter((c) => c.points.length >= 2 && (layer === null || layer.includes(c.layer)))
    .map((c) => ({ ...sampleCurve(c, xs), hide: c.hide_edges }));
}

/** Merge curve samples: opacity = max, colour = opacity-weighted mean. fillBlack false = interpolate the colour
 *  across gaps (3D). keep: factor on hide_edges curves (a row of the 2D table). */
export function combine(samples: Sample[], n: number, fillBlack: boolean, keep: number | null = null): { a: Float64Array; rgb: Float64Array } {
  const alpha = new Float64Array(n), wsum = new Float64Array(n), rgb = new Float64Array(n * 3);
  for (const s of samples) {
    const f = s.hide && keep !== null ? keep : 1;
    for (let i = 0; i < n; i++) {
      const a = s.a[i] * f;
      if (a > alpha[i]) alpha[i] = a;
      wsum[i] += a;
      rgb[i * 3] += s.rgb[i * 3] * a;
      rgb[i * 3 + 1] += s.rgb[i * 3 + 1] * a;
      rgb[i * 3 + 2] += s.rgb[i * 3 + 2] * a;
    }
  }
  const idx: number[] = [];
  for (let i = 0; i < n; i++) {
    if (wsum[i] > 1e-9) {
      for (let k = 0; k < 3; k++) rgb[i * 3 + k] /= wsum[i];
      idx.push(i);
    }
  }
  if (!fillBlack && idx.length) {                     // np.interp over the gaps: nearest-left / right ends clamped
    let q = 0;
    for (let i = 0; i < n; i++) {
      if (wsum[i] > 1e-9) continue;
      while (q < idx.length - 1 && idx[q + 1] < i) q++;
      const i0 = idx[q], i1 = idx[Math.min(q + 1, idx.length - 1)];
      const t = i <= i0 ? 0 : i >= i1 ? 1 : (i - i0) / (i1 - i0);
      for (let k = 0; k < 3; k++) rgb[i * 3 + k] = rgb[i0 * 3 + k] + (rgb[i1 * 3 + k] - rgb[i0 * 3 + k]) * t;
    }
  } else if (fillBlack) {
    for (let i = 0; i < n; i++) if (wsum[i] <= 1e-9) rgb[i * 3] = rgb[i * 3 + 1] = rgb[i * 3 + 2] = 0;
  }
  for (let i = 0; i < n * 3; i++) rgb[i] = Math.min(1, Math.max(0, rgb[i]));
  return { a: alpha, rgb };
}

export interface TableSpec {
  x0: number;               // value at column 0 (bone lock: -BONE_OFFSET - max)
  x1: number;               // value at the last column
  width: number;
  lo: number;               // lowest data value (domain start)
  bone: boolean;            // bone area stored mirrored as -offset - HU (bone curves only)
  boneOffset: number;
  /** Veins stored as veinOffset + HU (vein curves only). */
  vein?: boolean;
  veinOffset?: number;
  gain: number;
}

/** Whether these curves use the artery / vein separation. */
/** A copy of an arteries / veins preset with its two vessel curves on one scan's vessels: from floor (its vessel
 *  threshold), a fifth up halfway to peak (its sinuses' median HU), full from peak (dcv/tf_model.py fit_vessel_curves). */
export function fitVesselCurves(tf: TransferFunction, floor: number, peak: number): TransferFunction {
  const out = copyTF(tf), mid = 0.5 * (floor + peak);
  for (const c of out.curves) {
    if (c.name !== "Veins" && c.name !== "Arteries") continue;
    const lo = c.points[0].color, hi = c.points[c.points.length - 1].color, end = c.points[c.points.length - 2].x;
    const top = Math.max(end, peak + 20);
    c.points = [{ x: floor, y: 0, color: lo }, { x: mid, y: 0.2, color: lo }, { x: Math.max(peak, mid + 10), y: 0.45, color: hi },
      { x: top, y: 0.45, color: hi }, { x: top + 100, y: 0, color: hi }];
  }
  out.name = tf.name.replace("CT Angio", "Contrast CT") + " (fitted)";
  return out;
}

/** Bone curves start here on a bone area from the plain scan (dcv/segment.py BONE_CURVE_FROM_HU). */
export const BONE_CURVE_FROM_HU = 200;

/** A copy of tf with the rise of each bone curve moved down to `start` HU, when it starts higher, and each vessel curve
 *  kept up to VESSEL_TOP_HU; the venography keeps its own. For a bone area from the plain scan: all of it is bone, a
 *  child's thin bone too, which the presets' 380-450 HU left out (real infant CT: holes in the spine and face).
 *  dcv/tf_model.py fit_bone_curves. */
export function fitBoneCurves(tf: TransferFunction, start = BONE_CURVE_FROM_HU): TransferFunction {
  const out = copyTF(tf);
  if (tf.venography) return out;
  for (const c of out.curves) {
    const p = c.points, last = p[p.length - 1];
    if (vesselCurve(c) && last.y === 0 && last.x < VESSEL_TOP_HU) {
      // the bone has its own domain, so a vessel curve need not end where bone begins: a lumen brighter than the
      // preset's end was see-through (real CTA: an ICA of 410-450 HU on a curve that is 0 from 420 HU came out as a
      // speckled shell, cut where the lumen was brightest)
      const keep = p[p.length - 2];
      p.splice(p.length - 1, 1, { x: VESSEL_TOP_HU, y: keep.y, color: [...keep.color] as RGB },
        { x: VESSEL_TOP_HU + 200, y: 0, color: [...last.color] as RGB });
    }
    if (c.layer !== "bone" || c.points.length < 3 || c.points[0].x <= start) continue;
    const shift = start - c.points[0].x;
    c.points[0].x = start;
    c.points[1].x = Math.min(c.points[1].x + shift, c.points[2].x - 1);
  }
  return out;
}

/** Vessel curves stay up to here on a bone lock (fitBoneCurves), as in "Vessels + Bone". */
export const VESSEL_TOP_HU = 800;

/** An artery / vessel curve of a preset (not the veins, a layer of their own). */
function vesselCurve(c: TFCurve): boolean {
  const n = c.name.toLowerCase();
  return c.layer === "normal" && c.points.length >= 3 && (n.startsWith("vessel") || n.startsWith("arter"));
}

/** Where the bone curves start for a bone area from `source` (bone.ts BoneSource): all of it is bone (the plain scan's, a
 *  newborn's skull and its 150-450 HU plates), so they start low enough for thin bone; null: as the preset has them. */
export function boneCurveFrom(source: BoneSource): number | null {
  return source === "plain" ? BONE_CURVE_FROM_HU : source === "thin" ? THIN_BONE_HU : null;
}

/** tf is one of the built-in presets as it comes. */
export function unchangedBuiltin(tf: TransferFunction): boolean {
  const s = JSON.stringify(tf);
  return builtinPresets().some((p) => JSON.stringify(p) === s);
}

/** The venography preset (venography.ts). */
export function isVenography(tf: TransferFunction): boolean {
  return !!tf.venography && usesVeins(tf);
}

export function usesVeins(tf: TransferFunction): boolean {
  return tf.curves.some((c) => c.layer === "vein" && c.points.length >= 2);
}

/**
 * RGBA table for the renderer (Float32, row-major width × rows). 1 row when no curve hides edges, else `rows`
 * rows over the gradient axis 0..RIM_GRAD_MAX: hide_edges curves fade out from 0.6·T to 1.4·T (smoothstep), like
 * VolumeView._tf2d. Column value v → normal domain when v ≥ lo, bone domain (HU = -offset - v) when the bone lock is on.
 */
export function buildTable(tf: TransferFunction, s: TableSpec, rows = 64): { data: Float32Array; rows: number } {
  const twoD = tf.curves.some((c) => c.hide_edges && c.points.length >= 2);
  const H = twoD ? rows : 1;
  const W = s.width;
  const xs = new Float64Array(W);
  for (let i = 0; i < W; i++) xs[i] = s.x0 + ((s.x1 - s.x0) * i) / (W - 1);
  const out = new Float32Array(W * H * 4);
  // gradient rows: keep factor per row, merged once per distinct factor
  const keepOf = (r: number) => {
    if (!twoD) return 1;
    const g = ((r + 0.5) / H) * RIM_GRAD_MAX, T = tf.edge_threshold;
    const t = Math.min(1, Math.max(0, (g - 0.6 * T) / (0.8 * T)));
    return Math.round((1 - t * t * (3 - 2 * t)) * 1000) / 1000;
  };
  // a layer without its own domain falls back on the normal one (dcv/volume_view.py _domains)
  const domains: { cols: number[]; hu: Float64Array; layer: TFCurve["layer"][] | null }[] = [];
  const vein = !!s.vein, off = s.veinOffset ?? 0;
  const normalCols: number[] = [], boneCols: number[] = [], veinCols: number[] = [];
  for (let i = 0; i < W; i++) {
    if (vein && xs[i] >= off) veinCols.push(i);
    else if (xs[i] >= s.lo) {
      if (!vein || xs[i] <= off - 1000) normalCols.push(i);
    } else if (s.bone && xs[i] <= -s.boneOffset - s.lo) boneCols.push(i);
  }
  const normalLayers: TFCurve["layer"][] | null = vein && s.bone ? ["normal"] : vein ? ["normal", "bone"] : s.bone ? ["normal", "vein"] : null;
  domains.push({ cols: normalCols, hu: Float64Array.from(normalCols, (i) => xs[i]), layer: normalLayers });
  if (vein) domains.push({ cols: veinCols, hu: Float64Array.from(veinCols, (i) => xs[i] - off), layer: ["vein"] });
  if (s.bone) domains.push({ cols: boneCols, hu: Float64Array.from(boneCols, (i) => -s.boneOffset - xs[i]), layer: ["bone"] });
  for (const d of domains) {
    const m = d.cols.length;
    if (!m) continue;
    const samples = curveSamples(tf, d.hu, d.layer);
    if (!samples.length) continue;
    const base = combine(samples, m, false);         // colour where every curve has faded out
    const cache = new Map<number, { a: Float64Array; rgb: Float64Array }>();
    for (let r = 0; r < H; r++) {
      const k = keepOf(r);
      let c = cache.get(k);
      if (!c) {
        c = twoD ? combine(samples, m, true, k) : base;
        if (twoD) for (let i = 0; i < m; i++) if (c.a[i] <= 1e-9) for (let q = 0; q < 3; q++) c.rgb[i * 3 + q] = base.rgb[i * 3 + q];
        cache.set(k, c);
      }
      for (let i = 0; i < m; i++) {
        const o = (r * W + d.cols[i]) * 4;
        out[o] = c.rgb[i * 3];
        out[o + 1] = c.rgb[i * 3 + 1];
        out[o + 2] = c.rgb[i * 3 + 2];
        out[o + 3] = Math.min(1, Math.max(0, c.a[i] * s.gain));
      }
    }
  }
  return { data: out, rows: H };
}
