/**
 * The 3D view: camera, touch / mouse interaction and the state of the rendering (preset, gain, blend mode,
 * quality, bone lock), for one volume at a time. Rendering is lighter while the view is being turned (half
 * resolution, longer ray steps) and full once it settles, like the desktop's interactive / still update rates.
 */
import type { Volume } from "../dicom/volume";
import { add, cross, mulMtV, rot, mulMV, scale, sub, unit, type V3 } from "../geometry";
import { boneGrid, boneRegion, BONE_OFFSET, CT_FLOOR, CTA_TOP_HU, dilateMask, gridStep, lumenPlain, maskOnGrid, pack, plainGridLowOf, plainGridOf, unpack, VEIN_OFFSET, vesselMasks, type BoneRegion,
  type BoneSource, type VesselMasks } from "./bone";
import { classifyPhases, intracranialTop, phaseOfName, pool, sinusMasks } from "./phases";
import { cutVoxels, fillLasso, knifeDepth, type KnifeScene, type KnifeTo } from "./cut";
import { pickSurface } from "./pick";
import { fmtLen } from "../view/measure";
import { contentBox, VolumeRenderer, type Box, type SegmentMask } from "./renderer";
import { brainOnlyPreset, boneCurveFrom, buildTable, builtinPresets, copyTF, fitBoneCurves, fitVesselCurves, genericPreset, isVenography, mrPresets, RIM_GRAD_MAX,
  unchangedBuiltin, usesVeins, type TransferFunction } from "./tf";
import { defaultPresetName, fitMR, mrLevels, sequenceKind, vesselBits, type MRKind, type MRLevels } from "./mr";
import { cavity, cavityGrid, MATCH_MIN, plainFor, plainOnVol, thinPlates, thinSkull, venoMasks, type Motion, type VenoMasks } from "./venography";
import { brainLayers, type BrainLayerInput } from "./brain3d";
import type { Grown } from "../seg/segment";
import { movieView } from "./movie";

// ------------------------------------------------------------------ 4×4 matrices (column-major, as WebGL wants)
function mul4(a: Float32Array, b: Float32Array): Float32Array {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    let s = 0;
    for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
    o[c * 4 + r] = s;
  }
  return o;
}

function inv4(m: Float32Array): Float32Array {
  const a = Array.from(m), o = new Float32Array(16);
  const [a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33] = a;
  const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10, b03 = a01 * a12 - a02 * a11;
  const b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12, b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30;
  const b08 = a20 * a33 - a23 * a30, b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
  const det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06 || 1e-12;
  const d = 1 / det;
  o[0] = (a11 * b11 - a12 * b10 + a13 * b09) * d; o[1] = (a02 * b10 - a01 * b11 - a03 * b09) * d;
  o[2] = (a31 * b05 - a32 * b04 + a33 * b03) * d; o[3] = (a22 * b04 - a21 * b05 - a23 * b03) * d;
  o[4] = (a12 * b08 - a10 * b11 - a13 * b07) * d; o[5] = (a00 * b11 - a02 * b08 + a03 * b07) * d;
  o[6] = (a32 * b02 - a30 * b05 - a33 * b01) * d; o[7] = (a20 * b05 - a22 * b02 + a23 * b01) * d;
  o[8] = (a10 * b10 - a11 * b08 + a13 * b06) * d; o[9] = (a01 * b08 - a00 * b10 - a03 * b06) * d;
  o[10] = (a30 * b04 - a31 * b02 + a33 * b00) * d; o[11] = (a21 * b02 - a20 * b04 - a23 * b00) * d;
  o[12] = (a11 * b07 - a10 * b09 - a12 * b06) * d; o[13] = (a00 * b09 - a01 * b07 + a02 * b06) * d;
  o[14] = (a31 * b01 - a30 * b03 - a32 * b00) * d; o[15] = (a20 * b03 - a21 * b01 + a22 * b00) * d;
  return o;
}

/** Orbit camera around a centre (mm, texture frame). right / up / back are the camera axes in that frame. */
export class Camera {
  center: V3 = [0, 0, 0];
  dist = 500;
  right: V3 = [1, 0, 0];
  up: V3 = [0, 1, 0];
  back: V3 = [0, 0, 1];
  radius = 200;
  fov = (30 * Math.PI) / 180;

  fit(): void {
    this.dist = (this.radius / Math.sin(this.fov / 2)) * 1.02;
  }

  set(back: V3, up: V3): void {
    this.back = unit(back);
    this.right = unit(cross(up, this.back));
    this.up = cross(this.back, this.right);
  }

  orbit(ax: number, ay: number): void {
    const q1 = rot(this.up, -ax), q2 = rot(this.right, -ay);
    for (const q of [q1, q2]) {
      this.right = unit(mulMV(q, this.right));
      this.up = unit(mulMV(q, this.up));
      this.back = unit(mulMV(q, this.back));
    }
  }

  /** Turn the image in the screen plane (two-finger twist). */
  roll(a: number): void {
    const q = rot(this.back, a);
    this.right = unit(mulMV(q, this.right));
    this.up = unit(mulMV(q, this.up));
  }

  pan(dx: number, dy: number, heightPx: number): void {
    const mmPerPx = (2 * this.dist * Math.tan(this.fov / 2)) / heightPx;
    this.center = add(this.center, add(scale(this.right, -dx * mmPerPx), scale(this.up, dy * mmPerPx)));
  }

  invVP(aspect: number): Float32Array {
    return inv4(this.vp(aspect));
  }

  /** Forward view-projection (mm → clip), column-major. */
  vp(aspect: number): Float32Array {
    const eye = add(this.center, scale(this.back, this.dist));
    const v = new Float32Array([
      this.right[0], this.up[0], this.back[0], 0,
      this.right[1], this.up[1], this.back[1], 0,
      this.right[2], this.up[2], this.back[2], 0,
      -dotv(this.right, eye), -dotv(this.up, eye), -dotv(this.back, eye), 1,
    ]);
    const near = Math.max(1, this.dist - this.radius * 1.2), far = this.dist + this.radius * 1.2;
    const f = 1 / Math.tan(this.fov / 2);
    const p = new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) / (near - far), -1, 0, 0, (2 * far * near) / (near - far), 0]);
    return mul4(p, v);
  }

  state(): CameraState {
    return { center: [...this.center], dist: this.dist, right: [...this.right], up: [...this.up], back: [...this.back] };
  }

  restore(c: CameraState): void {
    this.center = [...c.center];
    this.dist = c.dist;
    this.right = [...c.right];
    this.up = [...c.up];
    this.back = [...c.back];
  }
}

export interface CameraState {
  center: V3;
  dist: number;
  right: V3;
  up: V3;
  back: V3;
}

/** What a 3D snapshot keeps (like dcv/snapshots.py): camera, crop box, colours, mode, scalpel cuts. */
export interface Snapshot {
  camera: CameraState;
  crop: { on: boolean; lo: V3; hi: V3 };
  tf: TransferFunction;
  gain: number;
  blend: Blend;
  /** The scalpel's cuts (a copy of `removed`, shared with the snapshot before when equal), null: none. Only a movie
   *  puts them back: going to a snapshot leaves the cuts as they are. */
  cuts: Uint32Array | null;
  thumb: string;                 // small PNG data URL (kept in memory only)
}

const sameBits = (a: Uint32Array, b: Uint32Array) => a.length === b.length && a.every((w, i) => w === b[i]);

const FACES: [number, 0 | 1][] = [[0, 0], [0, 1], [1, 0], [1, 1], [2, 0], [2, 1]];   // (axis, low / high side)

export interface Measure3D {
  a: V3;
  b: V3;
  /** The caption dragged away from its place, in screen pixels (none: beside the line). */
  capOffset?: [number, number];
  /** Where the caption was last drawn: left, top, width, height in screen pixels. */
  capBox?: [number, number, number, number];
}

const dotv = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** Camera directions of the desktop's views (patient LPS): from the centre to the camera, and up. */
export const VIEWS: Record<string, [string, V3, V3]> = {
  anterior: ["Anterior", [0, -1, 0], [0, 0, 1]], posterior: ["Posterior", [0, 1, 0], [0, 0, 1]],
  right: ["Right", [-1, 0, 0], [0, 0, 1]], left: ["Left", [1, 0, 0], [0, 0, 1]],
  superior: ["Superior", [0, 0, 1], [0, -1, 0]], inferior: ["Inferior", [0, 0, -1], [0, -1, 0]],
};

export type Blend = 0 | 1 | 2;
export type Resolution = "auto" | "full" | "half";

const MOBILE = /iPad|iPhone|iPod/.test(navigator.userAgent) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1)
  || matchMedia("(pointer: coarse)").matches;

// ------------------------------------------------------------------ the bone area in a worker (bone.worker.ts)
let worker: Worker | null | undefined;
let boneJobs = 0;
/** Jobs sent: what to do with their bits (null: the worker failed, make it here). */
const boneWaiting = new Map<number, (r: WorkerBone | null) => void>();

/** What the bone worker sends back: the bits, and from the plain scan the enhanced cells and the planes it lined up. */
type WorkerBone = { bits: Uint32Array; enhanced?: Uint32Array; plainPlanes?: number; band?: Uint32Array; shift?: Int16Array };

function boneWorker(): Worker | null {
  if (worker !== undefined) return worker;
  try {
    worker = new Worker(new URL("./bone.worker.ts", import.meta.url), { type: "module" });
  } catch {
    return (worker = null);
  }
  worker.onmessage = (e: MessageEvent<{ id: number; bits?: Uint32Array; enhanced?: Uint32Array; plainPlanes?: number; band?: Uint32Array;
    shift?: Int16Array; error?: string }>) => {
    const done = boneWaiting.get(e.data.id);
    boneWaiting.delete(e.data.id);
    done?.(e.data.bits ? { bits: e.data.bits, enhanced: e.data.enhanced, plainPlanes: e.data.plainPlanes, band: e.data.band,
      shift: e.data.shift } : null);
  };
  worker.onerror = () => {                       // no module worker here: every job (and the next ones) on this thread
    worker = null;
    const jobs = [...boneWaiting.values()];
    boneWaiting.clear();
    for (const done of jobs) done(null);
  };
  return worker;
}

/**
 * Bytes of volume texture this device is trusted with at full resolution. Browsers on iOS do not tell the memory;
 * a tab there gets more than 1 GB on any iPhone / iPad of the last years, and the decoded series is in it as well.
 */
export function gpuLimitBytes(): number {
  const ios = /iPad|iPhone|iPod/.test(navigator.userAgent) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
  // an iPhone: a thin-slice head CT (~100 MB) at full size took long to open and to turn, with nothing more to see on
  // its screen; Auto opens it at half resolution (Full stays one tap away)
  if (ios) return Math.min(screen.width, screen.height) < 600 ? 80e6 : 600e6;
  const gb = (navigator as Navigator & { deviceMemory?: number }).deviceMemory ?? 8;
  return gb <= 2 ? 200e6 : gb <= 4 ? 500e6 : 1500e6;
}

/** In-plane step for a choice: Auto is full unless the texture would pass the device's limit, or memory ran out before. */
export function resolutionFactor(choice: Resolution, textureBytes: number, limit: number, ranOut: boolean): 1 | 2 {
  if (choice !== "auto") return choice === "half" ? 2 : 1;
  return ranOut || textureBytes > limit ? 2 : 1;
}
export const QUALITY: Record<string, number> = { Fast: 1.0, Normal: 0.6, High: 0.35 };   // ray step × smallest spacing

/** The source a bone area was made from: the plain scan when it lined up with any plane, else the rule. */
function madeFrom(source: BoneSource, plainPlanes: number | undefined, rule: BoneSource): BoneSource {
  return source === "plain" && !plainPlanes ? rule : source;
}

/** A newborn's skull plates on the bone grid of step f, made on this thread (no worker). */
function platesFor(vol: Volume, f: number): Uint8Array {
  const c = cavityGrid(vol), p = pool(vol.data, vol.cols, vol.rows, vol.n, c.f, c.fz);
  return maskOnGrid(thinPlates(p.mean, p.top, p.d, c.sp), p.d, c.f, c.fz, [Math.ceil(vol.cols / f), Math.ceil(vol.rows / f), vol.n], f);
}

/** Where the bone area came from, for the page (dcv/segment.py bone_note). */
export function boneNote(source: BoneSource): string {
  if (source === "thin") {
    return "A newborn's skull: bone from the bone lock threshold and the skull plates by their shape, without the rule for"
      + " bright vessels (this bone has no dense core). Bone curves start at 150 HU, so the plates show; the fontanelles and"
      + " sutures stay open.";
  }
  if (source === "plain") {
    return "Bone from the plain scan of this study: what was bone before contrast is bone, and only what got brighter with"
      + " contrast takes a vessel colour. Bone curves start at 200 HU, so thin bone shows.";
  }
  if (source === "cta") return "CTA: bone from the bone lock threshold, without the bright vessels and aneurysms that pass it.";
  return "No plain scan of this study: bone from the bone lock threshold. Young or thin bone under it, and a vessel against"
    + " bone, may take the wrong colour; the study's plain scan, opened with it, tells them apart.";
}

export class VRView {
  readonly renderer: VolumeRenderer;
  readonly cam = new Camera();
  vol: Volume | null = null;
  tf!: TransferFunction;
  gain = 1;
  blend: Blend = 0;
  quality: keyof typeof QUALITY = "Normal";
  window: [number, number] = [-1024, 3071];
  boneLock = true;
  boneHu = 500;
  resolution: 1 | 2 = 1;
  ct = false;
  lo = 0;
  hi = 1;
  hist: Float32Array | null = null;
  private boneOn = false;
  private bone: BoneRegion | null = null;
  private boneKey = "";
  /** Arteries / veins, when the curves have a vein layer; `arteryHu` overrides the automatic arterial core. */
  private vessels: VesselMasks | null = null;
  private vesselKey = "";
  arteryHu: number | null = null;
  /** The study's plain (pre-contrast) scan, for the venography preset (set by the page before setPreset) and the bone
   *  lock (bone from it: boneSource 'plain'). */
  plain: Volume | null = null;
  /** What the bone area was made from (dcv/segment.py bone_source); null: none yet. */
  boneSource: BoneSource | null = null;
  private bonePlain: { of: Volume; data: ArrayLike<number> | null; whole: boolean } | null = null;
  /** The plain scan pooled on the bone grid (per step f) of `plainGridsOf`: kept when the scan itself is let go
   *  (releasePlain), so the bone area can be made again from it. */
  private plainGrids = new Map<number, Int16Array | Float32Array>();
  private plainGridsOf: Volume | null = null;
  /** A bone area made before open() (prepareBone): open() takes it, so 3D opens with the bone lock on in one step. */
  private prepared: { vol: Volume; key: string; bone: BoneRegion; source: BoneSource } | null = null;
  private ctaOf: { vol: Volume; cta: boolean; thin: boolean } | null = null;
  /** venography.linesUp of the plain scan (null: none in this patient's coordinates). */
  plainMatch: number | null = null;
  /** The patient's motion between the plain scan and this series, when it was undone (venography.ts register). */
  plainMoved: Motion | null = null;
  private plainData: ArrayLike<number> | null = null;
  private plainUsed: Volume | null = null;
  private venoMasks: VenoMasks | null = null;
  private venoKey = "";
  private venoCavity: { cav: BoneRegion; plates: BoneRegion } | null = null;
  /** Both phases of this CTA, when the study has them (set before open()). */
  phases: { arterial: Volume; venous: Volume; native: Volume | null } | null = null;
  private phaseBone: BoneRegion | null = null;
  /** The arteries / veins preset was chosen for one contrast series: fit its curves once its vessels are known. */
  private fitPending = false;
  /** The arteries / veins preset was chosen by open() (venous series), not by the user: the next series starts afresh. */
  private autoVeins = false;
  /** An MR's kind, levels and vessels (mr.ts), once per series; `bits` when a preset with mr_clean needed them. */
  private mrOf: { vol: Volume; kind: MRKind; lv: MRLevels; bits: Uint32Array | null } | null = null;
  /** The MR preset was chosen by open() (the series' kind), not by the user: the next series starts afresh. */
  private autoMr = false;
  /** The built-in MR preset the user chose (in MR units): another MR series gets it on its own values. */
  private mrChosen: TransferFunction | null = null;
  /** The arterial core in use, for the panel (null = no vein layer). */
  /** One series: ml of dural sinus the tracing found (null: two phases, or no vein layer). */
  get sinusMl(): number | null {
    return this.renderer.vessels?.sinusMl ?? null;
  }

  /** The head's vessels were labelled by the vessel atlas. */
  get byAtlas(): boolean {
    return !!this.renderer.vessels?.atlas;
  }

  get arteryCore(): number | null {
    return this.renderer.vessels?.coreHu ?? null;
  }
  /** Crop box in texture coordinates; `crop.on` applies it, `cropEdit` shows its handles. */
  crop = { on: false, lo: [0, 0, 0] as V3, hi: [1, 1, 1] as V3 };
  cropEdit = false;
  /** Scalpel: removed voxels (bitset over the texture grid) and earlier states for undo. */
  removed: Uint32Array | null = null;
  /** Undo: each entry = the bits a cut changed (XOR), deflated: a few kB instead of ~10 MB per level. */
  private undoStack: Promise<Uint8Array>[] = [];
  private box: Box | null = null;
  /** Share of the view's pixels rendered while turning; adapts to keep frames near 30 per second. */
  private iscale = 0.5;
  private lastDraw = 0;
  /** "rotate" = one finger turns; "pan" = one finger moves the model; "scalpel" = the next stroke draws a lasso and
   *  cuts; "knife" = each stroke takes the next layer only (scalp, bone, what lies on the brain) and the tool stays;
   *  "measure" = the next stroke draws a length between two points of the surface. */
  tool: "rotate" | "pan" | "scalpel" | "knife" | "measure" = "rotate";
  /** Lengths between surface points, in mm of the volume: real 3D, so they follow every turn. */
  measures: Measure3D[] = [];
  selectedMeasure: Measure3D | null = null;
  private measureDrag: { m: Measure3D; end: "a" | "b"; created: boolean; orig: [V3, V3] } | null = null;
  private capDrag: { m: Measure3D; x: number; y: number; off: [number, number] } | null = null;
  private pickTable: { alpha: Float32Array; w: number; h: number; x0: number; x1: number } | null = null;
  /** Milliseconds of the last surface pick (for the report in the about box / checks). */
  lastPickMs = 0;
  private segMasks: SegmentMask[] = [];
  private brainKey = "";
  /** Brain structures solid enough to measure on (shown, opacity at least 0.5). */
  private brainSolid: Grown[] = [];
  /** All brain structures (what the knife stops at). */
  private brainAll: Grown[] = [];
  /** Auto / Full / Half, and whether Auto must stay at half because memory ran out earlier. */
  resChoice: Resolution = "auto";
  ranOut = false;
  /** The browser took the graphics memory away: this view is finished. */
  onLost: () => void = () => undefined;
  cutOutside = false;
  /** How deep the knife goes. */
  knifeTo: KnifeTo = "next";
  snapshots: Snapshot[] = [];
  private movieShown: Snapshot | null = null;      // the snapshot whose colours and cuts a movie shows
  private lasso: [number, number][] | null = null;
  private cropDrag: { axis: number; side: 0 | 1; x: number; y: number } | null = null;
  private overlay: HTMLCanvasElement | null = null;
  onStatus: (t: string) => void = () => undefined;
  /** The scalpel finished a cut (the tool releases itself, like the desktop). */
  onToolDone: () => void = () => undefined;
  private tfCt: boolean | null = null;
  private interactive = false;
  private idleTimer = 0;
  private dirty = false;
  private pointers = new Map<number, { x: number; y: number }>();
  private pinch: { d: number; mx: number; my: number; a: number } | null = null;
  private dragBtn = 0;
  private lastTap = { t: 0, x: 0, y: 0 };
  onChange: () => void = () => undefined;
  /** Heavy work the view starts by itself (the bone area arrived): the page shows a wait panel around it. */
  onWork: (text: string, fn: () => void) => void = (_, fn) => fn();
  /** The curves were changed here (bone curves for a bone area from the plain scan): the editor shows them again. */
  onTF: () => void = () => undefined;
  lastFrameMs = 0;

  constructor(readonly canvas: HTMLCanvasElement) {
    this.renderer = new VolumeRenderer(canvas);
    this.renderer.onLost = () => this.onLost();
    this.overlay = document.createElement("canvas");
    this.overlay.className = "vr-overlay";
    canvas.parentElement!.append(this.overlay);
    new ResizeObserver(() => this.requestRender()).observe(canvas.parentElement!);
    canvas.addEventListener("pointerdown", (e) => this.down(e));
    canvas.addEventListener("pointermove", (e) => this.move(e));
    canvas.addEventListener("pointerup", (e) => this.up(e));
    canvas.addEventListener("pointercancel", (e) => this.up(e));
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.cam.dist *= Math.exp(e.deltaY * (e.deltaMode ? 0.05 : 0.0015));
      this.touched();
    }, { passive: false });
    canvas.addEventListener("dblclick", () => this.tool === "rotate" && this.view("anterior"));
    canvas.addEventListener("contextmenu", (e) => e.preventDefault());
    for (const t of ["gesturestart", "gesturechange", "gestureend"]) canvas.addEventListener(t, (e) => e.preventDefault());
  }

  /** Upload a (fully decoded) volume, at the resolution of `resChoice` (half = ¼ of the GPU memory). */
  open(vol: Volume): void {
    if (this.vol !== vol) {
      this.removed = null;
      this.box = null;
      this.measures = [];
      this.selectedMeasure = null;
    }
    this.vol = vol;
    this.ct = vol.modality === "CT";
    const [lo, hi] = vol.valueRange();
    this.lo = this.ct ? Math.max(lo, CT_FLOOR) : lo;
    this.hi = Math.max(hi, this.lo + 1);
    this.window = vol.ww && vol.wl !== null ? [vol.wl - vol.ww / 2, vol.wl + vol.ww / 2] : [this.lo, this.hi];
    // arteries + veins of two series (mr.ts fuse) always on their own preset
    const fused = vol.modality === "MR" && this.mr(vol).kind === "fused";
    if (!this.tf || this.tfCt !== this.ct || this.autoVeins || this.autoMr || fused) {
      // CT: the vessels + bone preset; MR: the preset of its kind (TOF arteries, phase-contrast veins, the head's surface), on
      // its own values; other: one curve
      const mr = vol.modality === "MR" ? this.mrDefault(vol) : null;
      this.tf = mr ?? copyTF(this.ct ? builtinPresets()[1] : genericPreset(this.lo, this.hi));
      this.autoMr = mr !== null;
      this.tfCt = this.ct;
    } else if (vol.modality === "MR" && this.mrChosen) {
      this.tf = this.fitMRPreset(this.mrChosen, vol);       // fitted to the series it was chosen on: again on this one
    }
    // The preset 3D opens on, only from the CT default (dcv/main_window.py _default_vein_preset): the venous series of a
    // CTA with its arterial series: arteries / veins; one venous or delayed series with contrast in the head, or a
    // newborn's head (thinSkull): the venography (on a newborn the default coloured the whole skull as vessels: its
    // plates are 150-450 HU); anything else (an arterial CTA, a routine '+ CM' head CT) stays on vessels + bone.
    this.fitPending = this.autoVeins = false;
    if (this.ct && this.tf.name === builtinPresets()[1].name) {
      const own = phaseOfName(vol.description);
      if (this.phases) {
        if (vol === this.phases.venous) {
          this.tf = copyTF(builtinPresets().find(usesVeins)!);
          this.autoVeins = true;
        }
      } else if (own !== "arterial" && ((own === "venous" && (intracranialTop(vol) ?? 70) >= 70) || thinSkull(vol))) {
        this.tf = copyTF(builtinPresets().find(isVenography)!);
        this.autoVeins = true;
      }
    }
    this.hist = histogram(vol, this.lo, this.hi);
    this.box ??= contentBox(vol, this.ct);
    const f = this.factor();
    if (this.resolution !== f) this.removed = null;
    this.resolution = f;
    const p = this.prepared?.vol === vol && this.prepared.key === this.boneKeyOf(vol) ? this.prepared : null;
    this.prepared = null;
    this.bone = p?.bone ?? null;
    this.boneKey = p?.key ?? "";
    this.boneSource = p?.source ?? null;
    // all of a bone area from the plain scan is bone: its curves lower, so a child's thin bone shows (boneCurveFrom)
    if (p && boneCurveFrom(p.source) !== null && unchangedBuiltin(this.tf)) this.tf = fitBoneCurves(this.tf, boneCurveFrom(p.source)!);
    if (p && p.source !== "cta") this.onStatus(boneNote(p.source));
    this.vessels = null;
    this.vesselKey = "";
    this.venoMasks = null;
    this.venoKey = "";
    this.venoCavity = null;
    this.undoStack = [];
    this.crop = { on: false, lo: [0, 0, 0], hi: [1, 1, 1] };
    this.cropEdit = false;
    this.snapshots = [];
    this.tool = "rotate";
    this.upload();
    const [sz, sy, sx] = vol.spacing;
    const size: V3 = [vol.cols * sx, vol.rows * sy, vol.n * sz];
    this.cam.center = scale(size, 0.5);
    this.cam.radius = Math.hypot(...size) / 2;
    this.view("anterior");
  }

  /** (Re)upload with the bone lock state; falls back to half resolution when the GPU refuses the full volume. */
  upload(): void {
    const vol = this.vol!;
    const wantBone = this.ct && this.boneLock;
    const key = this.boneKeyOf(vol);
    // with both phases the classification makes the bone area too, far quicker than the shape analysis of one series
    const pair = this.phases !== null && usesVeins(this.tf) && !isVenography(this.tf) && !this.plain;
    if (wantBone && !pair && (!this.bone || this.boneKey !== key)) {
      // made in the worker (3D shows at once, as with the bone lock off, and takes the bone area when it comes); with
      // the vein layer the vessels need it first, so it is made here
      if (usesVeins(this.tf) || !this.boneLater(vol, key)) {
        const plain = this.bonePlainData(vol), source = this.sourceOf(vol, plain), f = this.maskStep(vol);
        this.bone = this.boneHere(vol, f, source, plain, this.boneHu);
        this.boneSource = madeFrom(source, this.bone.plainPlanes, this.ruleOf(vol));
        this.boneKey = key;
      }
    }
    this.boneOn = wantBone && (pair || (this.bone !== null && this.boneKey === key));
    this.syncVessels();
    const bone = this.boneOn ? this.bone : null;
    const before = this.resolution;
    this.box ??= contentBox(vol, this.ct);
    let ok = this.renderer.upload(vol, this.resolution, bone, this.ct, this.removed, this.box);
    if (!ok && this.resolution === 1) {
      this.resolution = 2;
      this.removed = null;                       // the cut grid belongs to the other resolution
      ok = this.renderer.upload(vol, 2, bone, this.ct, null, this.box);
      if (ok) this.onStatus("Not enough graphics memory for full resolution: showing half resolution");
    }
    if (this.resolution !== before) this.undoStack = [];
    if (!ok) throw new Error("the graphics memory cannot hold this volume");
    this.applyTF(false);
  }

  /** The bone area is being made in the worker (the bone lock acts once it is there). */
  get bonePending(): boolean {
    return this.boneJob !== null;
  }

  private boneJob: { id: number; vol: Volume; key: string } | null = null;

  /**
   * What the bone area of `vol` is made from (dcv/segment.py bone_source; with both phases phases.ts makes it): the
   * plain scan when it lines up here (`plain`), a CTA's bone less its bright vessels (a series named arterial or venous,
   * or a CTA's contrast in the head), else all from the threshold (a routine '+ CM' head CT: there the CTA rule took a
   * child's facial bones and spine, which have no cortical core, for vessels).
   */
  private sourceOf(vol: Volume, plain: ArrayLike<number> | null): BoneSource {
    return plain || (this.plainGridsOf === vol && this.plainGrids.size) ? "plain" : this.ruleOf(vol);
  }

  /** Let go of the plain scan itself (a phone's memory: the page then frees it); its copies on the bone grid stay. */
  releasePlain(): void {
    this.plain = this.plainUsed = this.plainData = null;
    if (this.bonePlain) this.bonePlain.data = null;
  }

  /** sourceOf without the plain scan (also where it does not line up). */
  private ruleOf(vol: Volume): BoneSource {
    if (this.ctaOf?.vol !== vol) {
      const own = phaseOfName(vol.description), thin = thinSkull(vol);
      this.ctaOf = { vol, thin, cta: !thin && (own === "arterial" || own === "venous" || (intracranialTop(vol) ?? 0) >= CTA_TOP_HU) };
    }
    return this.ctaOf.thin ? "thin" : this.ctaOf.cta ? "cta" : "ct";
  }

  /** The plain scan on vol's grid, also when it does not line up as a whole: the bone worker then lines it up slab by
   *  slab (bone.ts slabPlain; no registration: that takes seconds on a phone); null when there is none. Once per plain scan. */
  private bonePlainData(vol: Volume): ArrayLike<number> | null {
    const p = this.plain;
    if (!p || vol.modality !== "CT") return null;
    if (this.bonePlain?.of !== p) {
      this.plainGrids.clear();
      this.plainGridsOf = vol;
      const r = plainOnVol(p, vol);
      if (this.plainUsed !== p) this.plainMatch = r.match;
      this.bonePlain = { of: p, data: r.data, whole: r.match !== null && r.match >= MATCH_MIN };
    }
    return this.bonePlain.data;
  }

  /** The bone area of vol on this thread (no worker, or it failed). */
  private boneHere(vol: Volume, f: 1 | 2, source: BoneSource, plain: ArrayLike<number> | null, hu: number): BoneRegion {
    const rule = this.ruleOf(vol), plates = source === "thin" || rule === "thin" ? platesFor(vol, f) : null;
    return boneRegion(vol, hu, 3, 1.5, f, source, plain, plates, rule, this.bonePlain?.whole ?? true);
  }

  /**
   * Make the bone area of `vol` before 3D opens, in the worker (the page's wait panel turns meanwhile), so 3D opens with
   * the bone lock on in one step, as in 1.0.4: drawn first and coloured again a moment later, the second pass held the
   * screen behind a wait panel once more. Not when the two phases make it (the venous series of a CTA with its arterial
   * one opens on arteries / veins).
   */
  async prepareBone(vol: Volume): Promise<void> {
    this.prepared = null;
    if (vol.modality !== "CT" || !this.boneLock || (this.phases && vol === this.phases.venous && !this.plain)) return;
    const key = this.boneKeyOf(vol), hu = this.boneHu, f = this.maskStep(vol);
    const plain = this.bonePlainData(vol), source = this.sourceOf(vol, plain);
    const r = await this.boneInWorker(vol, f, source, plain, hu);
    const bone: BoneRegion = r ? this.fromWorker(r, vol, f, plain) : this.boneHere(vol, f, source, plain, hu);
    this.prepared = { vol, key, bone, source: madeFrom(source, bone.plainPlanes, this.ruleOf(vol)) };
  }

  /** The worker's bone area as a BoneRegion of vol on the grid of step f; on a halved grid with the plain scan still
   *  here, with its voxels at the cells around the lumen (bone.ts BoneLumen; a phone lets the scan go after). */
  private fromWorker(r: WorkerBone, vol: Volume, f: 1 | 2, plain: ArrayLike<number> | null): BoneRegion {
    const d: [number, number, number] = [Math.ceil(vol.cols / f), Math.ceil(vol.rows / f), vol.n];
    const lumen = r.band && r.shift && plain ? lumenPlain(r.band, r.shift, plain, vol.cols, vol.rows, vol.n, f, d) : undefined;
    return { bits: r.bits, enhanced: r.enhanced, plainPlanes: r.plainPlanes, nx: d[0], ny: d[1], nz: d[2], f, lumen };
  }

  /** The bone area of vol made in the worker; null without a worker, or when it failed. */
  private boneInWorker(vol: Volume, f: 1 | 2, source: BoneSource, plain: ArrayLike<number> | null, hu: number): Promise<WorkerBone | null> {
    const w = boneWorker();
    if (!w) return Promise.resolve(null);
    const g = boneGrid(vol, f, null);
    let plainLow: Int16Array | Float32Array | null = null;
    if (source === "plain") {
      // the plain scan on this grid, once: the scan itself may be let go after (releasePlain)
      let pg = this.plainGridsOf === vol ? this.plainGrids.get(f) : undefined;
      if (!pg && plain) {
        pg = plainGridOf(vol, f, plain);
        this.plainGrids.set(f, pg);
        // a halved grid: also the darkest plain value per cell, for the lumen beside the canal wall (key -f)
        const low = plainGridLowOf(vol, f, plain);
        if (low) this.plainGrids.set(-f, low);
      }
      if (pg) g.plain = pg.slice();
      const low = this.plainGridsOf === vol ? this.plainGrids.get(-f) : undefined;
      if (pg && low) plainLow = low.slice();
    }
    const id = ++boneJobs;
    // a newborn's skull: the volume pooled here (a fraction of a second), its plates found in the worker
    let pooled = null;
    if (source === "thin") {
      const c = cavityGrid(vol), p = pool(vol.data, vol.cols, vol.rows, vol.n, c.f, c.fz);
      pooled = { mean: p.mean, top: p.top, d: p.d, f: c.f, fz: c.fz, sp: c.sp };
    }
    return new Promise((done) => {
      boneWaiting.set(id, done);
      const transfer: Transferable[] = [g.values.buffer];
      if (g.plain) transfer.push(g.plain.buffer);
      if (plainLow) transfer.push(plainLow.buffer);
      if (pooled) transfer.push(pooled.mean.buffer, pooled.top.buffer);
      w.postMessage({ id, values: g.values, plain: g.plain, plainLow, dims: g.dims, spacing: g.spacing, hu, source, f, pooled,
        rule: this.ruleOf(vol), whole: this.bonePlain?.whole ?? true }, transfer);
    });
  }

  /** Start the bone area of `vol` for the bone lock at `key` in the worker (the lock turned on, its threshold moved);
   *  false when there is no worker. */
  private boneLater(vol: Volume, key: string): boolean {
    if (this.boneJob?.vol === vol && this.boneJob.key === key) return true;      // already under way
    if (!boneWorker()) return false;
    const f = this.maskStep(vol);
    const id = ++boneJobs;
    this.boneJob = { id, vol, key };
    this.bone = null;
    this.boneKey = "";
    const hu = this.boneHu;
    const plain = this.bonePlainData(vol), source = this.sourceOf(vol, plain);
    void this.boneInWorker(vol, f, source, plain, hu).then((r) => this.boneDone(id, vol, key, hu, f, source, plain, r));
    return true;
  }

  /** The worker's bone area (r; null: it failed, made here once) is in: the volume is written again with it. */
  private boneDone(id: number, vol: Volume, key: string, hu: number, f: 1 | 2, source: BoneSource,
    plain: ArrayLike<number> | null, r: WorkerBone | null): void {
    {
      if (this.boneJob?.id !== id) return;                // another volume or threshold since
      this.boneJob = null;
      if (this.vol !== vol) return;                       // 3D closed
      this.bone = r ? this.fromWorker(r, vol, f, plain) : this.boneHere(vol, f, source, plain, hu);
      source = madeFrom(source, this.bone.plainPlanes, this.ruleOf(vol));
      this.boneSource = source;
      this.boneKey = key;
      // the volume is written again (a second or more on a phone): with the wait panel, not a silent freeze
      this.onWork("Bone lock: applying the bone area…", () => {
        if (this.vol !== vol) return;
        if (boneCurveFrom(source) !== null && unchangedBuiltin(this.tf)) {
          // all of the area is bone: its curves lower, so a child's thin bone shows
          this.tf = fitBoneCurves(this.tf, boneCurveFrom(source)!);
          this.onTF();
        }
        if (this.ct && this.boneLock && this.boneHu === hu && !usesVeins(this.tf)) {
          // the texture is there: only its values again, now with the bone area
          this.boneOn = true;
          this.syncVessels();
          this.renderer.fill(vol, this.bone, this.ct, this.removed, 0, this.renderer.dims[2]);
          this.applyTF(false);
        } else {
          this.upload();
        }
        this.onChange();
        this.onStatus(boneNote(source));
      });
    }
  }

  get gpuBytes(): number {
    return this.renderer.gpuBytes;
  }

  /** The arteries of both phases (phases.ts classifyPhases, shared with the arteries / veins preset), a cell wider. */
  private phaseArteriesWide(): BoneRegion {
    const key = `phases|${this.boneHu}`;
    if (!this.vessels || this.vesselKey !== key) {
      const r = classifyPhases(this.phases!.arterial, this.phases!.venous, this.phases!.native, this.boneHu, this.vol === this.phases!.venous);
      this.vessels = r;
      this.vesselKey = key;
      this.phaseBone = r.bone;
    }
    if (this.wideOf !== this.vessels) {
      const a = this.vessels.arteries, n = a.nx * a.ny * a.nz;
      this.wide = { ...a, bits: pack(dilateMask(unpack(a.bits, n), [a.nx, a.ny, a.nz], [1, 1, 1])) };
      this.wideOf = this.vessels;
    }
    return this.wide!;
  }

  private wide: BoneRegion | null = null;
  private wideOf: VesselMasks | null = null;

  /** Bring the artery / vein masks (or the venography's) in line with the curves. True when what the texture should hold
   *  changed. */
  private syncVessels(): boolean {
    const vol = this.vol!;
    // an MR preset with mr_clean: above its floor only the vessels (mr.ts); none found hides nothing
    const beforeMr = this.renderer.mr;
    if (!this.ct && vol.modality === "MR" && this.tf.mr_clean) {
      const m = this.mr(vol, true);
      const any = m.bits!.some((w) => w !== 0);
      const same = beforeMr && beforeMr.bits === m.bits;
      this.renderer.mr = !any ? null : same ? beforeMr : { bits: m.bits!, floor: m.lv.floor, hide: Math.ceil(m.lv.floor) - 1 };
    } else this.renderer.mr = null;
    const mrChanged = beforeMr !== this.renderer.mr;
    const want = this.ct && usesVeins(this.tf);
    const veno = want && isVenography(this.tf);
    const before = this.renderer.vessels, beforeVeno = this.renderer.veno;
    if (!veno) this.renderer.veno = null;
    if (!want) {
      this.renderer.vessels = null;
      // both phases and no vein layer: bone that moved between the phases (breathing, the jaw) is no artery, so it stays
      // bone (dcv/segment.py; a CTA's face and orbits came out red)
      const beforeHard = this.renderer.hard;
      this.renderer.hard = this.phases && this.boneOn && this.ct ? { arteries: this.phaseArteriesWide(), hu: this.boneHu } : null;
      return mrChanged || before !== null || beforeVeno !== null || beforeHard !== this.renderer.hard;
    }
    if (veno) {
      this.renderer.vessels = null;
      const key = `${this.boneOn ? this.boneKey : "off"}|${this.resolution}|${this.plain ? "plain" : "-"}`;
      if (!this.venoMasks || this.venoKey !== key) {
        this.venoCavity ??= cavity(vol);
        if (this.plain !== this.plainUsed) {
          // on this grid, lined up when the patient moved between the scans (venography.ts register), once per plain scan
          const r = this.plain ? plainFor(this.plain, vol) : { data: null, match: null, moved: null };
          [this.plainData, this.plainMatch, this.plainMoved, this.plainUsed] = [r.data, r.match, r.moved, this.plain];
        }
        // veins only: the arteries of this series (both phases on a CTA; one series: the atlas and phases.ts
        // vesselTrees). Without the atlas 'arteries' are every vessel but the traced sinuses, and hiding them took the
        // cortical veins too: then the venography shows all of them, as before (dcv/segment.py)
        const one = this.phases ? null : sinusMasks(vol, phaseOfName(vol.description) === "arterial"
          ? vesselMasks(vol, this.boneOn ? this.bone : null, this.arteryHu, this.maskStep(vol)) : null);
        const arteries = this.phases
          ? classifyPhases(this.phases.arterial, this.phases.venous, this.phases.native, this.boneHu, vol === this.phases.venous).arteries
          : one?.atlas ? one.arteries : null;
        this.venoMasks = venoMasks(vol, this.venoCavity.cav, this.boneOn ? this.bone : null, this.plainData, this.resolution,
          this.plainMoved ? 2 : 1, this.venoCavity.plates, arteries);
        this.venoKey = key;
      }
      this.renderer.veno = this.venoMasks;
      return before !== null || beforeVeno !== this.venoMasks;
    }
    if (this.phases) {
      const key = `phases|${this.boneHu}`;
      if (!this.vessels || this.vesselKey !== key) {
        const r = classifyPhases(this.phases.arterial, this.phases.venous, this.phases.native, this.boneHu, vol === this.phases.venous);
        const notes: string[] = [];
        if (r.shiftMm) notes.push(`The patient moved ${r.shiftMm.toFixed(1)} mm between the phases (corrected)`);
        if (r.late) notes.push(r.atlas ? "Both series came after the arterial peak: in the head, the vessel atlas decided arteries and veins"
          : "Both series came after the arterial peak: anatomy decided arteries and veins (cavernous sinus shows red)");
        if (notes.length) this.onStatus(notes.join(". "));
        this.vessels = r;
        this.vesselKey = key;
        this.phaseBone = r.bone;
      }
      if (this.boneOn && this.boneSource !== "plain") this.bone = this.phaseBone;      // the plain scan's bone comes first
      this.renderer.vessels = this.vessels;
      return before !== this.vessels;
    }
    const key = `${this.boneOn ? this.boneKey : "off"}|${this.arteryHu}`;
    if (!this.vessels || this.vesselKey !== key) {
      // one series: the dural sinuses by anatomy; a named arterial CTA keeps its brightness rule for the rest
      const arterial = phaseOfName(vol.description) === "arterial"
        ? vesselMasks(vol, this.boneOn ? this.bone : null, this.arteryHu, this.maskStep(vol)) : null;
      this.vessels = sinusMasks(vol, arterial) ?? arterial ?? vesselMasks(vol, this.boneOn ? this.bone : null, this.arteryHu, this.maskStep(vol));
      this.vesselKey = key;
    }
    if (this.fitPending && this.vessels.fit) {
      // the CTA curves left a routine contrast CT's sinuses (~100-140 HU) nearly clear
      this.tf = fitVesselCurves(this.tf, this.vessels.fit.floor, this.vessels.fit.peak);
      this.fitPending = false;
    }
    this.renderer.vessels = this.vessels;
    return before !== this.vessels;
  }

  /** The value axis of the stored volume, and its table: wider with the veins' domain far above the others. */
  private tableSpec(width: number) {
    const bone = this.boneOn, vein = this.renderer.vessels !== null || this.renderer.veno !== null;
    const x0 = bone ? -BONE_OFFSET - this.hi : this.lo, x1 = vein ? VEIN_OFFSET + 3000 : this.hi;
    return { x0, x1, width, lo: this.lo, bone, boneOffset: BONE_OFFSET, vein, veinOffset: VEIN_OFFSET, gain: this.gain };
  }

  /** Another arterial core (null = automatic). */
  setArteryHu(hu: number | null): void {
    this.arteryHu = hu;
    this.applyTF(false);
    this.onChange();
  }

  applyTF(fast: boolean): void {
    if (!this.vol) return;
    if (this.syncVessels()) this.renderer.fill(this.vol, this.boneOn ? this.bone : null, this.ct, this.removed, 0, this.renderer.dims[2]);
    const vein = this.renderer.vessels !== null || this.renderer.veno !== null;
    const limit = this.renderer.maxTexture2D;
    const width = Math.min(limit, vein ? (fast ? 2048 : 8192) : fast ? 1024 : 4096);
    const { x0, x1 } = this.tableSpec(width);
    const t = buildTable(this.tf, this.tableSpec(width), fast ? 32 : 64);
    this.pickTable = null;
    this.renderer.setTable(t.data, width, t.rows, x0, x1);
    this.requestRender();
  }

  private factor(): 1 | 2 {
    const b = this.box!;
    return resolutionFactor(this.resChoice, (b.x1 - b.x0) * (b.y1 - b.y0) * (b.z1 - b.z0) * 2, gpuLimitBytes(), this.ranOut);
  }

  /** Auto / Full / Half (cuts are kept only on the grid they were made on). Full also makes the bone and vessel masks
   *  on the full grid (maskStep). */
  setResChoice(choice: Resolution): void {
    const step = this.vol ? this.maskStep(this.vol) : 0;
    this.resChoice = choice;
    if (!this.vol) return;
    const f = this.factor();
    if (f === this.resolution) {
      if (this.maskStep(this.vol) !== step) this.upload();       // the masks on the other grid (the bone key has the step)
      return;
    }
    if (this.hasCuts) this.onStatus("The scalpel cuts were made at the other resolution and are cleared");
    this.resolution = f;
    this.removed = null;
    this.undoStack = [];
    this.upload();
  }

  /**
   * In-plane step of the bone and vessel masks. A large series uses the halved grid (gridStep: a phone's memory), each
   * cell 2 × 2 voxels; Full uses every voxel: smoother vessels, and the lumen beside thin bone (the ICA in its canal)
   * stays apart from it, for about twice the time and memory (real 593-slice CTA on a laptop: 21 s against 9 s). Not on
   * a phone: there the full grid's peak reloaded the page (iPhone, the same CTA), and on the halved grid the voxels
   * around the lumen are decided one by one (bone.ts BoneLumen), so Full there sharpens the picture only. On a phone
   * whose plain scan was let go after 3D opened (releasePlain), only the grid its kept copies are on.
   */
  private maskStep(vol: Volume): 1 | 2 {
    const auto = gridStep(vol.rows * vol.cols * vol.n, MOBILE);
    if (this.resChoice !== "full" || auto === 1 || MOBILE) return auto;
    if (!this.plain && this.plainGridsOf === vol && this.plainGrids.size && !this.plainGrids.has(1)) return auto;
    return 1;
  }

  /** The key of a bone area: its threshold and the step of its grid. */
  private boneKeyOf(vol: Volume): string {
    return `${this.boneHu}/${this.maskStep(vol)}`;
  }

  // ------------------------------------------------------------ crop box
  setCrop(on: boolean): void {
    this.crop.on = on;
    this.cropEdit = on;
    this.requestRender();
    this.onChange();
  }

  /** Show / hide the box and its handles; the crop itself stays. */
  setCropBox(show: boolean): void {
    if (show && !this.crop.on) this.crop.on = true;
    this.cropEdit = show && this.crop.on;
    this.requestRender();
    this.onChange();
  }

  resetCrop(): void {
    this.crop.lo = [0, 0, 0];
    this.crop.hi = [1, 1, 1];
    this.requestRender();
    this.onChange();
  }

  private screenOf(tc: V3, W: number, H: number): [number, number] | null {
    const s = this.renderer.full;
    return this.screenOfMm([tc[0] * s[0], tc[1] * s[1], tc[2] * s[2]], W, H);
  }

  private screenOfMm(p: V3, W: number, H: number): [number, number] | null {
    const m = this.cam.vp(W / H);
    const [X, Y, Z] = p;
    const cw = m[3] * X + m[7] * Y + m[11] * Z + m[15];
    if (cw <= 0) return null;
    const cx = (m[0] * X + m[4] * Y + m[8] * Z + m[12]) / cw, cy = (m[1] * X + m[5] * Y + m[9] * Z + m[13]) / cw;
    return [((cx + 1) / 2) * W, ((1 - cy) / 2) * H];
  }

  private faceCenter(axis: number, side: 0 | 1): V3 {
    const c: V3 = [(this.crop.lo[0] + this.crop.hi[0]) / 2, (this.crop.lo[1] + this.crop.hi[1]) / 2, (this.crop.lo[2] + this.crop.hi[2]) / 2];
    c[axis] = side ? this.crop.hi[axis] : this.crop.lo[axis];
    return c;
  }

  private hitFace(x: number, y: number, touch: boolean): { axis: number; side: 0 | 1 } | null {
    if (!this.cropEdit) return null;
    const r = this.canvas.getBoundingClientRect();
    let best: { axis: number; side: 0 | 1; d: number } | null = null;
    for (const [axis, side] of FACES) {
      const p = this.screenOf(this.faceCenter(axis, side), r.width, r.height);
      if (!p) continue;
      const d = Math.hypot(p[0] - x, p[1] - y);
      if (d < (touch ? 26 : 12) && (!best || d < best.d)) best = { axis, side, d };
    }
    return best;
  }

  /** Move a crop face with the pointer: along the screen direction of its axis. */
  private dragFace(x: number, y: number): void {
    const d = this.cropDrag!;
    const r = this.canvas.getBoundingClientRect();
    const c = this.faceCenter(d.axis, d.side);
    const c2: V3 = [...c];
    c2[d.axis] += 0.1;
    const a = this.screenOf(c, r.width, r.height), b = this.screenOf(c2, r.width, r.height);
    if (!a || !b) return;
    const vx = b[0] - a[0], vy = b[1] - a[1], l2 = vx * vx + vy * vy;
    if (l2 < 1) return;                                    // the axis points at the viewer: no useful direction
    const dt = (((x - d.x) * vx + (y - d.y) * vy) / l2) * 0.1;
    const lo = this.crop.lo, hi = this.crop.hi, k = d.axis;
    if (d.side) hi[k] = Math.min(1, Math.max(lo[k] + 0.02, hi[k] + dt));
    else lo[k] = Math.max(0, Math.min(hi[k] - 0.02, lo[k] + dt));
    d.x = x;
    d.y = y;
    this.touched();
  }

  // ------------------------------------------------------------ 3D measurement
  /** The surface under a point of the view, in mm of the volume; null = nothing visible there. */
  pick(x: number, y: number): V3 | null {
    const vol = this.vol;
    if (!vol) return null;
    const t0 = performance.now();
    const r = this.renderer;
    const b = this.canvas.getBoundingClientRect();
    if (!this.pickTable) {
      // the opacity only, at low resolution: ~130 kB, built when a measurement starts and after a curve changed
      const w = r.vessels ? 4096 : 1024;
      const spec = this.tableSpec(w);
      const { x0, x1 } = spec;
      const t = buildTable(this.tf, spec, 32);
      const alpha = new Float32Array(w * t.rows);
      for (let i = 0; i < alpha.length; i++) alpha[i] = t.data[i * 4 + 3];
      this.pickTable = { alpha, w, h: t.rows, x0, x1 };
    }
    const T = this.pickTable;
    const inv = this.cam.invVP(b.width / b.height);
    const nx = (x / b.width) * 2 - 1, ny = 1 - (y / b.height) * 2;
    const un = (z: number): V3 => {
      const w = inv[3] * nx + inv[7] * ny + inv[11] * z + inv[15];
      return [(inv[0] * nx + inv[4] * ny + inv[8] * z + inv[12]) / w, (inv[1] * nx + inv[5] * ny + inv[9] * z + inv[13]) / w,
        (inv[2] * nx + inv[6] * ny + inv[10] * z + inv[14]) / w];
    };
    const ro = un(-1), far = un(1);
    const rd = unit(sub(far, ro));
    const F = r.full;
    const lo: V3 = this.crop.on ? [this.crop.lo[0] * F[0], this.crop.lo[1] * F[1], this.crop.lo[2] * F[2]] : [0, 0, 0];
    const hi: V3 = this.crop.on ? [this.crop.hi[0] * F[0], this.crop.hi[1] * F[1], this.crop.hi[2] * F[2]] : [...F];
    const p = pickSurface({
      data: vol.data, cols: vol.cols, rows: vol.rows, dims: r.dims, start: r.start, f: r.f, spacing: r.spacing, origin: r.origin,
      clipLo: lo, clipHi: hi, bone: this.boneOn ? this.bone : null, vessels: r.vessels, veno: r.veno, hard: r.hard, ct: this.ct, removed: this.removed,
      air: this.ct ? CT_FLOOR : vol.valueRange()[0], blend: this.blend, alpha: T.alpha, alphaW: T.w, alphaH: T.h, x0: T.x0, x1: T.x1,
      gradMax: RIM_GRAD_MAX, solid: this.segMasks.length || this.brainSolid.length ? (px, py, pz) => this.onSegment(px, py, pz) : undefined,
    }, ro, rd);
    this.lastPickMs = performance.now() - t0;
    return p;
  }

  private onSegment(px: number, py: number, pz: number): boolean {
    const [sz, sy, sx] = this.vol!.spacing;
    const X = Math.floor(px / sx), Y = Math.floor(py / sy), Z = Math.floor(pz / sz);
    for (const m of [...this.segMasks, ...this.brainSolid]) {
      const z = Z - m.off[0], y = Y - m.off[1], x = X - m.off[2];
      if (z >= 0 && y >= 0 && x >= 0 && z < m.dims[0] && y < m.dims[1] && x < m.dims[2] && m.sub[(z * m.dims[1] + y) * m.dims[2] + x]) return true;
    }
    return false;
  }

  /** The segments to show; `fast` = while a range is being dragged (no surface smoothing). */
  setSegments(list: SegmentMask[], fast = false): void {
    this.segMasks = list;
    if (!this.vol) return;
    const [sz, sy, sx] = this.vol.spacing;
    this.renderer.setSegments(list, [sz, sy, sx], fast);
    this.requestRender();
  }

  /** The brain structures (brain3d.ts): their textures are made again only when `key` changes; colours and
   *  opacities (0 = hidden) in the same order. */
  setBrain(key: string, list: BrainLayerInput[], colors: { color: [number, number, number]; opacity: number }[]): void {
    if (!this.vol) return;
    if (key !== this.brainKey) {
      this.brainKey = key;
      this.brainAll = list.map((b) => b.grown);
      const [sz, sy, sx] = this.vol.spacing;
      this.renderer.setBrain(list.length ? brainLayers(list, [sz, sy, sx]) : null);
    }
    this.renderer.setBrainColors(colors);
    this.brainSolid = list.filter((_, k) => colors[k].opacity >= 0.5).map((b) => b.grown);
    this.requestRender();
  }

  private hitMeasure(x: number, y: number, touch: boolean): { m: Measure3D; end: "a" | "b" } | null {
    const b = this.canvas.getBoundingClientRect();
    const tol = touch ? 24 : 10;
    for (const m of [...this.measures].reverse()) {
      for (const end of ["a", "b"] as const) {
        const p = this.screenOfMm(m[end], b.width, b.height);
        if (p && Math.hypot(p[0] - x, p[1] - y) < tol) return { m, end };
      }
    }
    return null;
  }

  /** Delete the selected measurement, or the last one. */
  deleteMeasure(): void {
    const m = this.selectedMeasure ?? this.measures[this.measures.length - 1];
    if (!m) return;
    this.measures.splice(this.measures.indexOf(m), 1);
    this.selectedMeasure = null;
    this.drawOverlay();
    this.onChange();
  }

  // ------------------------------------------------------------ scalpel
  setTool(t: VRView["tool"]): void {
    this.tool = t;
    this.lasso = null;
    this.drawOverlay();
    this.onChange();
  }

  /** Cut with the lasso drawn in CSS pixels of the view (the whole depth, like the desktop scalpel). */
  cut(points: [number, number][]): number {
    if (!this.vol || points.length < 3) return 0;
    const r = this.canvas.getBoundingClientRect();
    const W = r.width, H = r.height;
    const k = Math.min(1, 640 / Math.max(W, H));             // the lasso grid: at most 640 px across
    const mw = Math.max(1, Math.round(W * k)), mh = Math.max(1, Math.round(H * k));
    const L = fillLasso(points.map(([x, y]) => [x * k, y * k] as [number, number]), mw, mh);
    const [nx, ny, nz] = this.renderer.dims;
    const words = Math.ceil((nx * ny * nz) / 32);
    if (!this.removed) this.removed = new Uint32Array(words);
    const keep = this.removed.slice();
    const t0 = performance.now();
    const vp = this.cam.vp(W / H), knife = this.tool === "knife";
    const S = knife ? this.knifeScene() : null;
    const res = cutVoxels(this.removed, this.renderer.dims, this.renderer.spacing, vp, L, knife ? false : this.cutOutside,
      this.renderer.origin, S ? knifeDepth(L, vp, inv4(vp), S, this.knifeTo) : null);
    if (!res.count) {
      const to = this.ct ? this.knifeTo : "brain";
      if (S) this.onStatus(to === "skin" ? "Nothing to cut here: the bone shows already"
        : to === "skull" ? "Nothing to cut here: no bone in front any more"
        : S.brain ? "Nothing more to cut here: the brain shows"
        : this.ct ? "Under the bone the knife needs the brain structures: tap Brain first" : "On MR the knife needs the brain structures: tap Brain first");
      return 0;
    }
    for (let i = 0; i < keep.length; i++) keep[i] ^= this.removed[i];          // the bits this cut set
    this.undoStack.push(deflate(keep));
    while (this.undoStack.length > 10) this.undoStack.shift();
    this.renderer.fill(this.vol, this.boneOn ? this.bone : null, this.ct, this.removed, res.z0, res.z1);
    this.onStatus(`Cut ${res.count.toLocaleString()} voxels (${Math.round(performance.now() - t0)} ms)`);
    this.requestRender();
    this.onChange();
    return res.count;
  }

  /** What the knife looks through: the scan, the cuts so far and all brain structures in one mask. */
  private knifeScene(): KnifeScene {
    const v = this.vol!, [sz, sy, sx] = v.spacing;
    let brain: KnifeScene["brain"] = null;
    if (this.brainAll.length) {
      const lo = [0, 1, 2].map((a) => Math.min(...this.brainAll.map((g) => g.off[a])));
      const hi = [0, 1, 2].map((a) => Math.max(...this.brainAll.map((g) => g.off[a] + g.dims[a])));
      const [D, H, W] = [0, 1, 2].map((a) => hi[a] - lo[a]), mask = new Uint8Array(D * H * W);
      for (const g of this.brainAll) {
        const [d, h, w] = g.dims;
        for (let z = 0; z < d; z++) for (let y = 0; y < h; y++) {
          const src = (z * h + y) * w, dst = ((g.off[0] + z - lo[0]) * H + g.off[1] + y - lo[1]) * W + g.off[2] - lo[2];
          for (let x = 0; x < w; x++) if (g.sub[src + x]) mask[dst + x] = 1;
        }
      }
      brain = { mask, off: lo as [number, number, number], dims: [D, H, W] };
    }
    // shortcut: CT bone is fixed HU (300, air below -200); a CTA's scalp arteries count as bone, a bone map if it matters
    return {
      data: v.data, size: [v.cols, v.rows, v.n], spacing: [sx, sy, sz], removed: this.removed, dims: this.renderer.dims,
      tspacing: this.renderer.spacing, origin: this.renderer.origin, bone: this.ct ? 300 : null, air: this.ct ? -200 : -Infinity, brain,
    };
  }

  get canUndo(): boolean {
    return this.undoStack.length > 0;
  }

  get hasCuts(): boolean {
    return !!this.removed && this.removed.some((w) => w !== 0);
  }

  /** Undo the last cut (or reset): XOR its bits back, upload only the slices they touch. */
  async undoCut(): Promise<void> {
    const entry = this.undoStack.pop();
    if (!entry || !this.vol) return;
    const delta = new Uint32Array((await inflate(entry)).buffer);
    if (!this.vol) return;
    const [nx, ny] = this.renderer.dims;
    this.removed ??= new Uint32Array(delta.length);
    let w0 = -1, w1 = -1;
    for (let i = 0; i < delta.length; i++) {
      if (!delta[i]) continue;
      this.removed[i] ^= delta[i];
      if (w0 < 0) w0 = i;
      w1 = i;
    }
    if (w0 >= 0) {
      const slice = nx * ny;
      this.renderer.fill(this.vol, this.boneOn ? this.bone : null, this.ct, this.removed, Math.floor((w0 * 32) / slice),
        Math.min(this.renderer.dims[2], Math.floor((w1 * 32 + 31) / slice) + 1));
    }
    this.requestRender();
    this.onChange();
  }

  resetCuts(): void {
    if (!this.removed || !this.vol) return;
    this.undoStack.push(deflate(this.removed));            // XOR with nothing = everything that was cut
    this.removed = null;
    this.renderer.fill(this.vol, this.boneOn ? this.bone : null, this.ct, null, 0, this.renderer.dims[2]);
    this.requestRender();
    this.onChange();
  }

  // ------------------------------------------------------------ snapshots
  /** Keep the current view (camera, crop box, colours, mode) with a thumbnail. */
  addSnapshot(): Snapshot {
    this.draw();                                            // the frame on the canvas is the still one
    const t = document.createElement("canvas");
    const s = 96 / Math.max(this.canvas.width, this.canvas.height);
    t.width = Math.max(1, Math.round(this.canvas.width * s));
    t.height = Math.max(1, Math.round(this.canvas.height * s));
    t.getContext("2d")!.drawImage(this.canvas, 0, 0, t.width, t.height);
    const prev = this.snapshots.at(-1)?.cuts;
    const cuts = !this.hasCuts ? null : prev && sameBits(prev, this.removed!) ? prev : this.removed!.slice();
    const snap: Snapshot = {
      camera: this.cam.state(), crop: { on: this.crop.on, lo: [...this.crop.lo], hi: [...this.crop.hi] },
      tf: copyTF(this.tf), gain: this.gain, blend: this.blend, cuts, thumb: t.toDataURL("image/png"),
    };
    this.snapshots.push(snap);
    this.onChange();
    return snap;
  }

  applySnapshot(s: Snapshot): void {
    this.cam.restore(s.camera);
    this.crop = { on: s.crop.on, lo: [...s.crop.lo], hi: [...s.crop.hi] };
    this.cropEdit = false;
    this.tf = copyTF(s.tf);
    this.gain = s.gain;
    this.blend = s.blend;
    this.applyTF(false);
    this.onChange();
  }

  /** Start a movie: draws the still view (its canvas size is the movie's) and returns what puts camera, crop,
   *  colours and cuts back afterwards. */
  movieStart(): () => void {
    const saved = { ...this.addSnapshotState(), removed: this.hasCuts ? this.removed : null };
    this.movieShown = null;
    this.interactive = false;
    this.draw();
    return () => {
      this.movieShown = null;
      this.applySnapshot(saved);
      this.setCuts(saved.removed);
      this.requestRender();
    };
  }

  /** Draw a movie frame now, at full quality: camera and crop box of time t along `order`, colours and cuts of snapshot
   *  ci (cuts made at another resolution are left out: the ones on screen stay). */
  movieFrame(order: number[], ci: number, t: number): void {
    const s = this.snapshots[ci];
    if (this.movieShown !== s) {
      this.movieShown = s;
      if (JSON.stringify(s.tf) !== JSON.stringify(this.tf) || s.gain !== this.gain || s.blend !== this.blend) {
        this.tf = copyTF(s.tf);                              // the same colours again: no new table (seconds on a CTA)
        this.gain = s.gain;
        this.blend = s.blend;
        this.applyTF(false);
      }
      const words = Math.ceil(this.renderer.dims.reduce((a, b) => a * b, 1) / 32);
      if (!s.cuts || s.cuts.length === words) this.setCuts(s.cuts);
    }
    const box = order.some((i) => this.snapshots[i].crop.on);
    const m = movieView(this.snapshots, order, t);
    this.cam.restore(m.camera);
    this.crop = { on: box, lo: m.lo, hi: m.hi };
    this.cropEdit = false;
    this.interactive = false;
    this.draw();
  }

  private addSnapshotState(): Snapshot {
    return { camera: this.cam.state(), crop: { on: this.crop.on, lo: [...this.crop.lo], hi: [...this.crop.hi] },
      tf: copyTF(this.tf), gain: this.gain, blend: this.blend, cuts: null, thumb: "" };
  }

  /** Replace the cuts with a copy of c; the texture is made again only when they differ. */
  private setCuts(c: Uint32Array | null): void {
    const cur = this.hasCuts ? this.removed : null;
    if (!this.vol || (!c && !cur) || (c && cur && sameBits(c, cur))) return;
    this.removed = c && c.slice();
    this.renderer.fill(this.vol, this.boneOn ? this.bone : null, this.ct, this.removed, 0, this.renderer.dims[2]);
  }

  /** The still 3D view as a PNG (full quality frame with the measurements, without the crop handles). */
  async png(): Promise<Blob | null> {
    this.interactive = false;
    this.draw();
    let out = this.canvas;
    if (this.measures.length) {
      const b = this.canvas.getBoundingClientRect();
      out = document.createElement("canvas");
      out.width = this.canvas.width;
      out.height = this.canvas.height;
      const ctx = out.getContext("2d")!;
      ctx.drawImage(this.canvas, 0, 0);
      ctx.scale(out.width / b.width, out.height / b.height);
      this.drawMeasures(ctx, b.width, b.height);
    }
    return new Promise((res) => out.toBlob(res, "image/png"));
  }

  /** The presets this series lists: an MR its MR presets and the generic curve (the CT ones are in HU), else the CT ones. */
  presets(): TransferFunction[] {
    const list = this.vol?.modality === "MR" ? [...mrPresets(this.mrKind), genericPreset(this.lo, this.hi)] : builtinPresets();
    return this.hasBrain ? [...list, brainOnlyPreset()] : list;
  }

  /** Brain structures are shown with this series. */
  get hasBrain(): boolean {
    return this.brainKey !== "";
  }

  /** mr.ts kind and levels of an MR series (once), and its vessels when `vessels`. */
  private mr(vol: Volume, vessels = false): { kind: MRKind; lv: MRLevels; bits: Uint32Array | null } {
    if (this.mrOf?.vol !== vol) {
      const kind = sequenceKind(vol.description, vol.imageType ?? []);
      this.mrOf = { vol, kind, lv: mrLevels(vol.data, [vol.cols, vol.rows, vol.n], kind), bits: null };
    }
    const m = this.mrOf;
    if (vessels && !m.bits) m.bits = vesselBits(vol.data, [vol.cols, vol.rows, vol.n], vol.spacing, m.lv, m.kind);
    return m;
  }

  /** An MR preset (mr_units) on this series' values: the vessels first when it shows only them (their level comes from
   *  them). Other presets as they are. */
  fitMRPreset(tf: TransferFunction, vol: Volume | null = this.vol): TransferFunction {
    if (!tf.mr_units || !vol || vol.modality !== "MR") return copyTF(tf);
    return fitMR(tf, this.mr(vol, !!tf.mr_clean).lv);
  }

  /** The fitted MR preset 3D opens on for this series' kind, or null (the generic curve). */
  private mrDefault(vol: Volume): TransferFunction | null {
    const name = defaultPresetName(this.mr(vol).kind);
    const tf = name ? mrPresets(this.mr(vol).kind).find((p) => p.name === name) : undefined;
    return tf ? this.fitMRPreset(tf, vol) : null;
  }

  /** The MR kind of the open series (null: no MR). */
  get mrKind(): MRKind | null {
    return this.vol?.modality === "MR" ? this.mr(this.vol).kind : null;
  }

  /** `builtin`: a built-in arteries / veins preset on one contrast series has its curves fitted to the scan. */
  setPreset(tf: TransferFunction, builtin = false): void {
    this.mrChosen = tf.mr_units ? copyTF(tf) : null;
    if (tf.mr_units) tf = this.fitMRPreset(tf);
    this.autoMr = false;
    const from = this.boneSource ? boneCurveFrom(this.boneSource) : null;
    this.tf = builtin && this.boneLock && from !== null ? fitBoneCurves(tf, from) : copyTF(tf);
    this.autoVeins = false;
    this.fitPending = builtin && this.ct && this.phases === null && usesVeins(tf) && !isVenography(tf)
      && phaseOfName(this.vol?.description ?? "") !== "arterial";
    this.applyTF(false);
    this.onChange();
  }

  view(name: string): void {
    const v = VIEWS[name];
    if (!v || !this.vol) return;
    const D = this.vol.direction;
    this.cam.set(mulMtV(D, v[1]), mulMtV(D, v[2]));       // patient directions into the image frame
    const [sz, sy, sx] = this.vol.spacing;
    this.cam.center = scale([this.vol.cols * sx, this.vol.rows * sy, this.vol.n * sz], 0.5);
    this.cam.fit();
    this.requestRender();
  }

  // ------------------------------------------------------------ interaction
  private pos(e: PointerEvent): [number, number] {
    const b = this.canvas.getBoundingClientRect();
    return [e.clientX - b.left, e.clientY - b.top];
  }

  private touched(): void {
    this.interactive = true;
    clearTimeout(this.idleTimer);
    this.idleTimer = window.setTimeout(() => {
      this.interactive = false;
      this.requestRender();
    }, 140);
    this.requestRender();
  }

  private down(e: PointerEvent): void {
    e.preventDefault();
    try {
      this.canvas.setPointerCapture(e.pointerId);
    } catch { /* synthetic pointer */ }
    const [x, y] = this.pos(e);
    this.pointers.set(e.pointerId, { x, y });
    this.dragBtn = e.pointerType === "mouse" ? (e.shiftKey ? 1 : e.button) : 0;
    if (this.pointers.size === 1 && this.dragBtn === 0) {
      const f = this.hitFace(x, y, e.pointerType !== "mouse");
      if (f) {
        this.cropDrag = { ...f, x, y };
        return;
      }
      // a caption can be dragged out of the way with any tool (as in 2D)
      const c = [...this.measures].reverse().find((m) => {
        const b = m.capBox;
        return b && x >= b[0] && x <= b[0] + b[2] && y >= b[1] && y <= b[1] + b[3];
      });
      if (c) {
        this.selectedMeasure = c;
        this.capDrag = { m: c, x, y, off: c.capOffset ?? [0, 0] };
        this.drawOverlay();
        this.onChange();
        return;
      }
      if (this.tool !== "scalpel" && this.tool !== "knife") {
        const h = this.hitMeasure(x, y, e.pointerType !== "mouse");
        if (h) {
          this.selectedMeasure = h.m;
          this.measureDrag = { ...h, created: false, orig: [[...h.m.a], [...h.m.b]] };
          this.drawOverlay();
          this.onChange();
          return;
        }
      }
      if (this.tool === "scalpel" || this.tool === "knife") {
        this.lasso = [[x, y]];
        return;
      }
      if (this.tool === "measure") {
        const p = this.pick(x, y);
        if (!p) {
          this.onStatus("Nothing visible here to measure on");
          this.dragBtn = -1;                               // no turning from this press
          return;
        }
        const m: Measure3D = { a: p, b: [...p] };
        this.measures.push(m);
        this.selectedMeasure = m;
        this.measureDrag = { m, end: "b", created: true, orig: [[...p], [...p]] };
        this.drawOverlay();
        return;
      }
    }
    if (this.pointers.size === 2) {
      this.cropDrag = null;
      this.capDrag = null;
      this.cancelMeasureDrag();
      this.lasso = null;                                   // a second finger: zoom / pan instead of cutting
      this.drawOverlay();
      const [p, q] = [...this.pointers.values()];
      this.pinch = { d: Math.max(10, Math.hypot(p.x - q.x, p.y - q.y)), mx: (p.x + q.x) / 2, my: (p.y + q.y) / 2, a: Math.atan2(q.y - p.y, q.x - p.x) };
    }
    if (e.pointerType !== "mouse" && this.pointers.size === 1 && this.tool === "rotate") {
      const now = performance.now();
      if (now - this.lastTap.t < 320 && Math.hypot(x - this.lastTap.x, y - this.lastTap.y) < 30) {
        this.lastTap.t = 0;
        this.view("anterior");
      } else this.lastTap = { t: now, x, y };
    }
  }

  private move(e: PointerEvent): void {
    const prev = this.pointers.get(e.pointerId);
    if (!prev) return;
    const [x, y] = this.pos(e);
    this.pointers.set(e.pointerId, { x, y });
    const h = this.canvas.getBoundingClientRect().height || 1;
    if (this.pinch && this.pointers.size >= 2) {
      const [p, q] = [...this.pointers.values()];
      const d = Math.max(10, Math.hypot(p.x - q.x, p.y - q.y));
      const mx = (p.x + q.x) / 2, my = (p.y + q.y) / 2, a = Math.atan2(q.y - p.y, q.x - p.x);
      this.cam.dist *= this.pinch.d / d;
      this.cam.pan(mx - this.pinch.mx, my - this.pinch.my, h);
      this.cam.roll(a - this.pinch.a);
      this.pinch = { d, mx, my, a };
      this.touched();
      return;
    }
    if (this.pointers.size !== 1 || this.pinch) return;
    if (this.cropDrag) {
      this.dragFace(x, y);
      return;
    }
    if (this.capDrag) {
      const c = this.capDrag;
      c.m.capOffset = [c.off[0] + x - c.x, c.off[1] + y - c.y];
      this.drawOverlay();
      return;
    }
    if (this.measureDrag) {
      const p = this.pick(x, y);
      if (p) this.measureDrag.m[this.measureDrag.end] = p;     // off the surface: the point waits where it was
      this.drawOverlay();
      return;
    }
    if (this.dragBtn === -1) return;
    if (this.lasso) {
      const last = this.lasso[this.lasso.length - 1];
      if (Math.hypot(x - last[0], y - last[1]) > 3) this.lasso.push([x, y]);
      this.drawOverlay();
      return;
    }
    const dx = x - prev.x, dy = y - prev.y;
    if (this.dragBtn === 2) this.cam.dist *= Math.exp(dy / 150);
    else if (this.dragBtn === 1 || this.tool === "pan") this.cam.pan(dx, dy, h);
    else this.cam.orbit(dx * 0.008, dy * 0.008);
    this.touched();
  }

  private up(e: PointerEvent): void {
    if (!this.pointers.has(e.pointerId)) return;
    this.pointers.delete(e.pointerId);
    if (this.pointers.size === 0) {
      this.cropDrag = null;
      this.capDrag = null;
      this.finishMeasureDrag();
      const lasso = this.lasso;
      this.lasso = null;
      if (lasso && lasso.length >= 3) {
        this.onStatus("Cutting…");
        setTimeout(() => {
          this.cut(lasso);
          if (this.tool === "scalpel") this.tool = "rotate";   // one cut, then back to turning (like the desktop); the knife stays, layer after layer
          this.drawOverlay();
          this.onToolDone();
          this.onChange();
        }, 20);
      }
      this.drawOverlay();
    }
    if (this.pointers.size < 2) this.pinch = null;
    if (this.pointers.size === 0) this.pinch = null;
  }

  private cancelMeasureDrag(): void {
    const d = this.measureDrag;
    if (!d) return;
    this.measureDrag = null;
    if (d.created) {
      this.measures.splice(this.measures.indexOf(d.m), 1);
      this.selectedMeasure = null;
    } else [d.m.a, d.m.b] = d.orig;
  }

  /** One length, then back to turning (like the desktop); a tap without a drag draws nothing. */
  private finishMeasureDrag(): void {
    const d = this.measureDrag;
    if (!d) {
      if (this.dragBtn === -1) this.dragBtn = 0;
      return;
    }
    this.measureDrag = null;
    if (d.created) {
      if (Math.hypot(...sub(d.m.a, d.m.b)) < 0.5) {
        this.measures.splice(this.measures.indexOf(d.m), 1);
        this.selectedMeasure = null;
      } else {
        this.tool = "rotate";
        this.onToolDone();
      }
    }
    this.drawOverlay();
    this.onChange();
  }

  // ------------------------------------------------------------ rendering
  requestRender(): void {
    if (this.dirty) return;
    this.dirty = true;
    requestAnimationFrame(() => this.draw());
  }

  private draw(): void {
    this.dirty = false;
    if (!this.vol) return;
    const p = this.canvas.parentElement!;
    const W = p.clientWidth, H = p.clientHeight;
    if (!W || !H) return;
    // pixels when still: at most ~3.2 M (2.2 M on phones and tablets: one frame at rest may take its time, and fewer
    // than that looked pixelated on retina screens). While turning, a share that adapts so frames come every
    // ~25–45 ms (rays through a whole CT are heavy on a tablet).
    const dpr = window.devicePixelRatio || 1;
    const now = performance.now();
    if (this.interactive && now - this.lastDraw < 250) {
      const dt = now - this.lastDraw;
      if (dt > 45) this.iscale = Math.max(0.22, this.iscale * 0.85);
      else if (dt < 25) this.iscale = Math.min(0.6, this.iscale * 1.05);
    }
    this.lastDraw = now;
    let s = Math.min(dpr, Math.sqrt((MOBILE ? 2.2e6 : 3.2e6) / (W * H)));
    if (this.interactive) s *= this.iscale;
    const cw = Math.max(1, Math.round(W * s)), ch = Math.max(1, Math.round(H * s));
    if (this.canvas.width !== cw || this.canvas.height !== ch) {
      this.canvas.width = cw;
      this.canvas.height = ch;
    }
    const minSp = Math.min(...this.renderer.spacing);
    const step = minSp * QUALITY[this.quality] * (this.interactive ? 2 : 1);
    const tf = this.tf;
    const t0 = performance.now();
    this.renderer.render({
      invVP: this.cam.invVP(W / H), step, blend: this.blend, shade: tf.shading,
      light: [tf.ambient, tf.diffuse, tf.specular, tf.specular_power], background: tf.background,
      window: this.window, clipLo: this.crop.on ? this.crop.lo : [0, 0, 0], clipHi: this.crop.on ? this.crop.hi : [1, 1, 1],
      fastGradient: this.interactive,
    }, RIM_GRAD_MAX);
    this.lastFrameMs = performance.now() - t0;
    this.drawOverlay();
  }

  /** Crop box wireframe with its face handles, and the lasso being drawn (a 2D canvas over the WebGL one). */
  private drawOverlay(): void {
    const o = this.overlay;
    if (!o) return;
    const r = this.canvas.getBoundingClientRect();
    const W = r.width, H = r.height, dpr = window.devicePixelRatio || 1;
    if (o.width !== Math.round(W * dpr) || o.height !== Math.round(H * dpr)) {
      o.width = Math.round(W * dpr);
      o.height = Math.round(H * dpr);
    }
    const ctx = o.getContext("2d")!;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, o.width, o.height);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (this.vol && this.cropEdit) {
      const { lo, hi } = this.crop;
      const corner = (i: number): V3 => [i & 1 ? hi[0] : lo[0], i & 2 ? hi[1] : lo[1], i & 4 ? hi[2] : lo[2]];
      ctx.strokeStyle = "rgba(255,220,0,0.85)";
      ctx.lineWidth = 1.2;
      for (let i = 0; i < 8; i++) {
        for (const bit of [1, 2, 4]) {
          if (i & bit) continue;
          const a = this.screenOf(corner(i), W, H), b = this.screenOf(corner(i | bit), W, H);
          if (!a || !b) continue;
          ctx.beginPath();
          ctx.moveTo(a[0], a[1]);
          ctx.lineTo(b[0], b[1]);
          ctx.stroke();
        }
      }
      const colors = ["rgb(40,170,255)", "rgb(255,60,150)", "rgb(255,215,0)"];      // x, y, z like the MPR planes
      for (const [axis, side] of FACES) {
        const p = this.screenOf(this.faceCenter(axis, side), W, H);
        if (!p) continue;
        ctx.fillStyle = colors[axis];
        ctx.strokeStyle = "#000";
        ctx.beginPath();
        ctx.arc(p[0], p[1], 7, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    }
    this.drawMeasures(ctx, W, H);
    if (this.lasso && this.lasso.length > 1) {
      ctx.strokeStyle = this.cutOutside ? "rgb(80,200,255)" : "rgb(255,80,80)";
      ctx.fillStyle = this.cutOutside ? "rgba(80,200,255,0.12)" : "rgba(255,80,80,0.15)";
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      this.lasso.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  private drawMeasures(ctx: CanvasRenderingContext2D, W: number, H: number): void {
    ctx.font = "600 13px system-ui, -apple-system, sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
    for (const m of this.measures) {
      const a = this.screenOfMm(m.a, W, H), b = this.screenOfMm(m.b, W, H);
      if (!a || !b) {
        m.capBox = undefined;
        continue;
      }
      const col = m === this.selectedMeasure ? "#7DB6F5" : "#FFD24A";
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(b[0], b[1]);
      ctx.stroke();
      for (const p of [a, b]) {
        ctx.beginPath();
        ctx.arc(p[0], p[1], m === this.selectedMeasure ? 5 : 3.5, 0, Math.PI * 2);
        ctx.stroke();
      }
      const t = fmtLen(Math.hypot(...sub(m.a, m.b)));
      const w = ctx.measureText(t).width + 8;
      let x = Math.max(2, Math.min(W - w - 2, (a[0] + b[0]) / 2 + 8)), y = Math.max(2, Math.min(H - 22, (a[1] + b[1]) / 2 - 10));
      if (m.capOffset) {
        // moved by hand: stays inside the view, with a thin line back to the middle of the length
        const mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2;
        x = Math.max(2, Math.min(W - w - 2, x + m.capOffset[0]));
        y = Math.max(2, Math.min(H - 22, y + m.capOffset[1]));
        ctx.setLineDash([3, 3]);
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(mx, my);
        ctx.lineTo(Math.max(x, Math.min(x + w, mx)), Math.max(y, Math.min(y + 20, my)));
        ctx.stroke();
        ctx.setLineDash([]);
      }
      m.capBox = [x, y, w, 20];
      ctx.fillStyle = "rgba(0,0,0,0.6)";
      ctx.fillRect(x, y, w, 20);
      ctx.fillStyle = col;
      ctx.fillText(t, x + 4, y + 15);
    }
  }

  /** Wait for the GPU to finish the frame on screen (for timing checks). */
  finish(): void {
    this.renderer.gl.finish();
  }

  /** Remove this view from the page (its graphics context is gone). */
  destroy(): void {
    this.dispose();
    this.overlay?.remove();
    this.overlay = null;
  }

  dispose(): void {
    this.renderer.release();
    this.renderer.releaseSegments();
    this.brainKey = "";
    this.brainSolid = [];
    this.brainAll = [];
    this.renderer.vessels = null;
    this.renderer.veno = null;
    this.vessels = null;
    this.vesselKey = "";
    this.venoMasks = null;
    this.venoCavity = null;
    this.plain = this.plainUsed = this.plainData = this.plainMoved = this.bonePlain = this.ctaOf = this.prepared = null;
    this.boneSource = null;
    this.segMasks = [];
    this.vol = null;
    this.box = null;
    this.hist = null;
    this.removed = null;
    this.undoStack = [];
    this.bone = null;
    this.boneJob = null;                                   // a bone area still being made is not wanted any more
    this.pickTable = null;
    this.measures = [];
    this.selectedMeasure = null;
    this.snapshots = [];                                   // thumbnails are patient images: not kept
    this.drawOverlay();
  }
}

async function deflate(a: Uint32Array): Promise<Uint8Array> {
  const s = new Blob([a as Uint32Array<ArrayBuffer>]).stream().pipeThrough(new CompressionStream("deflate-raw"));
  return new Uint8Array(await new Response(s).arrayBuffer());
}

async function inflate(p: Promise<Uint8Array>): Promise<Uint8Array> {
  const s = new Blob([(await p) as Uint8Array<ArrayBuffer>]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
  return new Uint8Array(await new Response(s).arrayBuffer());
}

/** log(1 + count) histogram of the data over [lo, hi], sampled (at most ~2 M voxels). */
export function histogram(vol: Volume, lo: number, hi: number, bins = 512): Float32Array {
  const h = new Float32Array(bins);
  const d = vol.data;
  const step = Math.max(1, Math.floor(d.length / 2e6));
  const k = bins / Math.max(1, hi - lo);
  for (let i = 0; i < d.length; i += step) {
    const b = Math.floor((d[i] - lo) * k);
    if (b >= 0 && b < bins) h[b]++;
  }
  for (let i = 0; i < bins; i++) h[i] = Math.log1p(h[i]);
  return h;
}


