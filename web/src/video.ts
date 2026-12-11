/**
 * Video export of the active viewport's frames (a DSA / XA run, a cine loop, the slices of a stack), like
 * dcv/video.py: each frame drawn as the viewport shows it (window, DSA subtraction), at the image's own resolution
 * corrected for its pixel spacing, without zoom, pan or overlay text.
 *
 * MP4 (H.264) through WebCodecs, written by the small muxer below (one video track, ISO BMFF with the index at the
 * end) — faster than real time and plays in PowerPoint, phones and browsers. Without an H.264 encoder (some
 * Firefox / Linux builds) the frames are recorded in real time with MediaRecorder instead (WebM).
 */
import { firstHeader, seriesCount, type Series } from "./dicom/scan";
import type { Volume } from "./dicom/volume";
import { Viewport } from "./view/viewport";
import { DEFAULT_MOVIE, movieFrames, type MovieSettings } from "./vr/movie";
import type { VRView } from "./vr/view3d";

// ------------------------------------------------------------------------------------------- MP4 muxer

export interface Sample {
  data: Uint8Array;
  key: boolean;
}

const enc = new TextEncoder();
const u16 = (v: number) => [(v >>> 8) & 255, v & 255];
const u32 = (v: number) => [(v >>> 24) & 255, (v >>> 16) & 255, (v >>> 8) & 255, v & 255];
const MATRIX = [0x00010000, 0, 0, 0, 0x00010000, 0, 0, 0, 0x40000000].flatMap(u32);

function cat(parts: (Uint8Array | number[])[]): Uint8Array {
  const n = parts.reduce((a, p) => a + p.length, 0);
  const out = new Uint8Array(n);
  let o = 0;
  for (const p of parts) {
    out.set(p, o);
    o += p.length;
  }
  return out;
}

function box(type: string, ...parts: (Uint8Array | number[])[]): Uint8Array {
  const body = cat(parts);
  return cat([u32(body.length + 8), [...enc.encode(type)], body]);
}

const full = (type: string, version: number, flags: number, ...parts: (Uint8Array | number[])[]) =>
  box(type, [version, (flags >>> 16) & 255, (flags >>> 8) & 255, flags & 255], ...parts);

/**
 * An .mp4 file (as a Blob: the sample data are not copied) of H.264 samples in decoding order = display order
 * (no B-frames), `avcC` = the decoder configuration (AVCDecoderConfigurationRecord), constant frame rate.
 */
export function muxMp4(samples: Sample[], avcC: Uint8Array, width: number, height: number, fps: number): Blob {
  const timescale = Math.max(1, Math.round(fps * 1000));
  const delta = 1000;
  const duration = samples.length * delta;
  const ftyp = box("ftyp", [...enc.encode("isom")], u32(512), [...enc.encode("isomiso2avc1mp41")]);
  const dataSize = samples.reduce((a, s) => a + s.data.length, 0);
  if (dataSize + 8 > 0xffffffff) throw new Error("video too large (over 4 GB)");
  const mdatHead = cat([u32(dataSize + 8), [...enc.encode("mdat")]]);
  const avc1 = box("avc1", new Array(6).fill(0), u16(1), new Array(16).fill(0), u16(width), u16(height),
    u32(0x00480000), u32(0x00480000), u32(0), u16(1), new Array(32).fill(0), u16(0x0018), u16(0xffff),
    box("avcC", avcC), box("pasp", u32(1), u32(1)));
  const keys = samples.flatMap((s, i) => (s.key ? [i + 1] : []));
  const stbl = box("stbl",
    full("stsd", 0, 0, u32(1), avc1),
    full("stts", 0, 0, u32(1), u32(samples.length), u32(delta)),
    full("stss", 0, 0, u32(keys.length), keys.flatMap(u32)),
    full("stsc", 0, 0, u32(1), u32(1), u32(samples.length), u32(1)),
    full("stsz", 0, 0, u32(0), u32(samples.length), samples.flatMap((s) => u32(s.data.length))),
    full("stco", 0, 0, u32(1), u32(ftyp.length + 8)));
  const minf = box("minf",
    full("vmhd", 0, 1, u16(0), u16(0), u16(0), u16(0)),
    box("dinf", full("dref", 0, 0, u32(1), full("url ", 0, 1))),
    stbl);
  const mdia = box("mdia",
    full("mdhd", 0, 0, u32(0), u32(0), u32(timescale), u32(duration), u16(0x55c4), u16(0)),
    full("hdlr", 0, 0, u32(0), [...enc.encode("vide")], u32(0), u32(0), u32(0), [...enc.encode("VideoHandler"), 0]),
    minf);
  const tkhd = full("tkhd", 0, 3, u32(0), u32(0), u32(1), u32(0), u32(duration), u32(0), u32(0), u16(0), u16(0),
    u16(0), u16(0), MATRIX, u32(width * 65536), u32(height * 65536));
  const mvhd = full("mvhd", 0, 0, u32(0), u32(0), u32(timescale), u32(duration), u32(0x00010000), u16(0x0100),
    new Array(10).fill(0), MATRIX, new Array(24).fill(0), u32(2));
  const moov = box("moov", mvhd, box("trak", tkhd, mdia));
  return new Blob([ftyp, mdatHead, ...samples.map((s) => s.data), moov] as BlobPart[], { type: "video/mp4" });
}

// ------------------------------------------------------------------------------------------- encoding

/** An H.264 encoder configuration the browser supports for this size, or null. */
async function h264Config(w: number, h: number, fps: number): Promise<VideoEncoderConfig | null> {
  if (typeof VideoEncoder === "undefined") return null;
  const bitrate = Math.round(Math.min(40e6, Math.max(4e6, w * h * fps * 0.25)));
  // High / Main / Baseline at level 5.1 (any size up to 4K), then lower levels for encoders that refuse 5.1
  for (const codec of ["avc1.640033", "avc1.4d0033", "avc1.420033", "avc1.64002a", "avc1.42002a", "avc1.640028", "avc1.42001f"]) {
    const config: VideoEncoderConfig = { codec, width: w, height: h, bitrate, framerate: fps, avc: { format: "avc" } };
    try {
      const s = await VideoEncoder.isConfigSupported(config);
      if (s.supported) return config;
    } catch {
      /* not this one */
    }
  }
  return null;
}

export async function mp4Supported(w = 1280, h = 720): Promise<boolean> {
  return !!(await h264Config(w, h, 10));
}

export type DrawFrame = (i: number, ctx: CanvasRenderingContext2D) => Promise<void>;

/** Encode `n` frames drawn by `draw` into an MP4. progress(i) false = cancel (resolves null). */
export async function encodeMp4(n: number, w: number, h: number, fps: number, draw: DrawFrame,
  progress?: (i: number) => boolean): Promise<Blob | null> {
  const config = await h264Config(w, h, fps);
  if (!config) throw new Error("this browser has no H.264 encoder");
  const samples: Sample[] = [];
  let avcC: Uint8Array | null = null;
  let failure: Error | null = null;
  const encoder = new VideoEncoder({
    output: (chunk, meta) => {
      const d = new Uint8Array(chunk.byteLength);
      chunk.copyTo(d);
      samples.push({ data: d, key: chunk.type === "key" });
      const desc = meta?.decoderConfig?.description;
      if (desc && !avcC) {
        avcC = ArrayBuffer.isView(desc) ? new Uint8Array(desc.buffer, desc.byteOffset, desc.byteLength).slice()
          : new Uint8Array(desc as ArrayBuffer).slice();
      }
    },
    error: (e) => (failure = e instanceof Error ? e : new Error(String(e))),
  });
  encoder.configure(config);
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d")!;
  const step = 1e6 / fps;
  const keyEvery = Math.max(1, Math.round(fps * 2));
  try {
    for (let i = 0; i < n; i++) {
      if (failure) throw failure;
      if (progress && !progress(i)) return null;
      await draw(i, ctx);
      const frame = new VideoFrame(canvas, { timestamp: Math.round(i * step), duration: Math.round(step) });
      encoder.encode(frame, { keyFrame: i % keyEvery === 0 });
      frame.close();
      while (encoder.encodeQueueSize > 4) await new Promise((r) => setTimeout(r, 2));
    }
    await encoder.flush();
    if (failure) throw failure;
  } finally {
    if (encoder.state !== "closed") encoder.close();
    canvas.width = canvas.height = 0;
  }
  if (!avcC) throw new Error("the encoder gave no H.264 configuration");
  return muxMp4(samples, avcC, w, h, fps);
}

/** Fallback without WebCodecs H.264: record the frames in real time (WebM). */
export async function recordWebm(n: number, w: number, h: number, fps: number, draw: DrawFrame,
  progress?: (i: number) => boolean): Promise<Blob | null> {
  if (typeof MediaRecorder === "undefined") throw new Error("this browser cannot record video");
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d")!;
  const stream = canvas.captureStream(0);
  const track = stream.getVideoTracks()[0] as MediaStreamTrack & { requestFrame?: () => void };
  const type = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"].find((t) => MediaRecorder.isTypeSupported(t));
  const rec = new MediaRecorder(stream, { mimeType: type, videoBitsPerSecond: Math.min(40e6, Math.max(4e6, w * h * fps * 0.25)) });
  const parts: Blob[] = [];
  rec.ondataavailable = (e) => e.data.size && parts.push(e.data);
  const stopped = new Promise<void>((r) => (rec.onstop = () => r()));
  await draw(0, ctx);
  rec.start();
  let cancelled = false;
  const t0 = performance.now();
  for (let i = 0; i < n; i++) {
    if (progress && !progress(i)) {
      cancelled = true;
      break;
    }
    await draw(i, ctx);
    track.requestFrame?.();
    const wait = t0 + ((i + 1) * 1000) / fps - performance.now();
    if (wait > 0) await new Promise((r) => setTimeout(r, wait));
  }
  rec.stop();
  await stopped;
  track.stop();
  canvas.width = canvas.height = 0;
  return cancelled ? null : new Blob(parts, { type: "video/webm" });
}

// ---------------------------------------------------------------------------------------------- dialog

const even = (v: number) => Math.max(2, Math.round(v / 2) * 2);

/** (w, h) of the viewport's image without zoom, proportions from the pixel spacing; longest side ≤ maxSide. */
export function outputSize(rows: number, cols: number, spacing: [number, number, number], known: boolean,
  maxSide = 0): [number, number] {
  const [, sy, sx] = known ? spacing : [1, 1, 1];
  const f = Math.min(sy, sx);
  let w = (cols * sx) / f, h = (rows * sy) / f;
  if (maxSide && Math.max(w, h) > maxSide) {
    const s = maxSide / Math.max(w, h);
    w *= s;
    h *= s;
  }
  return [even(w), even(h)];
}

export const safeName = (t: string) => t.replace(/[^\w\-. ]+/g, " ").replace(/\s+/g, " ").replace(/^[ ._]+|[ ._]+$/g, "") || "video";

/** Draws frames ks[i] of the view into a w × h canvas, as the view shows them (with its DSA), optionally numbered. */
function frameDrawer(view: Viewport, ks: number[], w: number, h: number, counter: boolean): DrawFrame {
  const vol = view.vol!;
  const n = view.count();
  return async (i, ctx) => {
    const k = ks[i];
    await vol.want(view.needs(k));
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, w, h);
    view.drawFrame(k, ctx, 0, 0, w, h);
    if (counter) {
      const t = `${k + 1}/${n}`;
      ctx.font = `${Math.max(12, Math.round(h / 40))}px system-ui, sans-serif`;
      ctx.textAlign = "right";
      ctx.textBaseline = "bottom";
      ctx.fillStyle = "#000";
      ctx.fillText(t, w - 7, h - 7);
      ctx.fillStyle = "#fff";
      ctx.fillText(t, w - 8, h - 8);
    }
  };
}

/** Offer a file: the share sheet on iOS (Save to Files / Photos), else a download. */
async function saveFile(file: File, useShareSheet: boolean): Promise<void> {
  if (useShareSheet && navigator.canShare?.({ files: [file] })) {
    try {
      await navigator.share({ files: [file] });
      return;
    } catch (e) {
      if ((e as Error).name === "AbortError") return;
    }
  }
  const link = document.createElement("a");
  link.href = URL.createObjectURL(file);
  link.download = file.name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 4000);
}

/** Settings, then the video is written and saved (iOS: the share sheet). */
export function openVideoExport(view: Viewport, toast: (t: string) => void, useShareSheet = false,
  allRuns: (() => void) | null = null): void {
  const vol = view.vol;
  if (!vol || view.count() < 2) return;
  const n = view.count();
  const dlg = document.getElementById("video") as HTMLDialogElement;
  const [nw, nh] = outputSize(vol.rows, vol.cols, vol.spacing, vol.spacingKnown);
  const sizes = [0, 1920, 1280, 720].filter((m) => m === 0 || Math.max(nw, nh) > m);
  dlg.innerHTML = `
    <h2>Export video</h2>
    <div class="col-form">
      <label>Frames <input id="vid-from" type="number" min="1" max="${n}" value="1" /> to
        <input id="vid-to" type="number" min="1" max="${n}" value="${n}" /> of ${n}</label>
      <label>Frame rate <input id="vid-fps" type="number" min="1" max="60" step="0.5" value="${view.fps}" /> fps</label>
      <label>Size <select id="vid-size">${sizes.map((m, i) => {
        const [w, h] = outputSize(vol.rows, vol.cols, vol.spacing, vol.spacingKnown, m);
        const pick = Math.max(nw, nh) > 1920 ? i === 1 : i === 0;      // beyond Full HD some players refuse H.264
        return `<option value="${m}"${pick ? " selected" : ""}>${m ? "" : "Original "}${w} × ${h}</option>`;
      }).join("")}</select></label>
      <label class="check"><input id="vid-counter" type="checkbox" /> Frame number in the corner</label>
    </div>
    <p id="vid-info">Frames as shown in this viewport (window${view.dsa ? ", DSA subtraction" : ""}), without zoom and text overlay. MP4 (H.264) plays in PowerPoint, phones and browsers.</p>
    <progress id="vid-progress" value="0" max="1" hidden></progress>
    <div class="col-actions">
      ${allRuns ? '<button id="vid-all" type="button" class="big secondary" title="One video per run of the study, in a .zip (Ctrl+Alt+E)">All runs…</button>' : ""}
      <button id="vid-save" type="button" class="big">Save video</button>
      <button id="vid-close" type="button" class="big secondary">Close</button>
    </div>`;
  const el = <T extends HTMLElement>(id: string) => dlg.querySelector<T>(`#${id}`)!;
  const from = el<HTMLInputElement>("vid-from"), to = el<HTMLInputElement>("vid-to"), fpsIn = el<HTMLInputElement>("vid-fps");
  const size = el<HTMLSelectElement>("vid-size"), counter = el<HTMLInputElement>("vid-counter");
  const bar = el<HTMLProgressElement>("vid-progress"), info = el("vid-info");
  const save = el<HTMLButtonElement>("vid-save"), close = el<HTMLButtonElement>("vid-close");
  let busy = false, cancel = false;
  mp4Supported(nw, nh).then((ok) => {
    if (!ok) info.textContent += " This browser has no H.264 encoder: the video is recorded in real time as WebM instead.";
  });

  save.addEventListener("click", async () => {
    if (busy) return;
    const clamp = (s: string, lo: number, hi: number, d: number) => (Number.isFinite(+s) && s !== "" ? Math.max(lo, Math.min(hi, Math.round(+s))) : d);
    const a = clamp(from.value, 1, n, 1) - 1, b = clamp(to.value, 1, n, n) - 1;
    const fps = Math.max(1, Math.min(60, Number.isFinite(+fpsIn.value) && +fpsIn.value > 0 ? +fpsIn.value : view.fps));
    const [w, h] = outputSize(vol.rows, vol.cols, vol.spacing, vol.spacingKnown, +size.value);
    const ks = a <= b ? Array.from({ length: b - a + 1 }, (_, i) => a + i) : Array.from({ length: a - b + 1 }, (_, i) => a - i);
    const withCounter = counter.checked;
    view.stopCine();
    busy = true;
    cancel = false;
    save.disabled = true;
    close.textContent = "Cancel";
    bar.hidden = false;
    bar.max = ks.length;
    const draw = frameDrawer(view, ks, w, h, withCounter);
    const progress = (i: number) => {
      bar.value = i;
      return !cancel;
    };
    try {
      const mp4 = await mp4Supported(w, h);
      const blob = mp4 ? await encodeMp4(ks.length, w, h, fps, draw, progress) : await recordWebm(ks.length, w, h, fps, draw, progress);
      if (blob) {
        const file = new File([blob], `${safeName(vol.description + (view.dsa ? " DSA" : ""))}.${mp4 ? "mp4" : "webm"}`, { type: blob.type });
        await saveFile(file, useShareSheet);
        toast(`Video saved: ${file.name} (${ks.length} frames, ${(blob.size / 1e6).toFixed(1)} MB)`);
        dlg.close();
      }
    } catch (e) {
      toast(`Could not write the video: ${(e as Error).message ?? e}`);
    } finally {
      busy = false;
      if (dlg.open) {
        save.disabled = false;
        close.textContent = "Close";
        bar.hidden = true;
      }
    }
  });
  close.addEventListener("click", () => {
    if (busy) cancel = true;
    else dlg.close();
  });
  dlg.querySelector("#vid-all")?.addEventListener("click", () => {
    if (busy) return;
    dlg.addEventListener("close", () => allRuns?.(), { once: true });   // after this dialog has emptied itself
    dlg.close();
  });
  dlg.addEventListener("cancel", (e) => {
    if (busy) {
      e.preventDefault();
      cancel = true;
    }
  });
  dlg.addEventListener("close", () => (dlg.innerHTML = ""), { once: true });
  dlg.showModal();
}

// ------------------------------------------------------------------------------ 3D snapshot movie (dcv/snapshots.py)

let movieSettings: MovieSettings = { ...DEFAULT_MOVIE };

/** A fly-through of the 3D snapshots (camera and crop moving, colours and scalpel cuts switching half way), written as
 *  an MP4 the size of the 3D view (at most 1920 px across) and saved. */
export function openMovieExport(v: VRView, toast: (t: string) => void, useShareSheet = false): void {
  if (v.snapshots.length < 2) {
    toast("A movie needs two snapshots or more: + Snapshot keeps the view");
    return;
  }
  const dlg = document.getElementById("video") as HTMLDialogElement;
  const m = movieSettings;
  dlg.innerHTML = `
    <h2>3D movie</h2>
    <div class="col-form">
      <label>Between two snapshots <input id="mov-frames" type="number" min="2" max="600" value="${m.frames}" /> frames</label>
      <label>Pause on each <input id="mov-hold" type="number" min="0" max="600" value="${m.hold}" /> frames</label>
      <label>Speed <input id="mov-fps" type="number" min="1" max="60" value="${m.fps}" /> frames/s</label>
      <label class="check"><input id="mov-loop" type="checkbox"${m.loop ? " checked" : ""} /> Back to the first snapshot at the end</label>
    </div>
    <p id="mov-info">Flies through the ${v.snapshots.length} snapshots in order: the camera and the crop box move, colours and scalpel cuts change half way to each snapshot. MP4 (H.264) plays in PowerPoint, phones and browsers.</p>
    <progress id="mov-progress" value="0" max="1" hidden></progress>
    <div class="col-actions">
      <button id="mov-save" type="button" class="big">Save movie</button>
      <button id="mov-close" type="button" class="big secondary">Close</button>
    </div>`;
  const el = <T extends HTMLElement>(id: string) => dlg.querySelector<T>(`#${id}`)!;
  const num = (id: string, lo: number, hi: number, d: number) => {
    const x = +el<HTMLInputElement>(id).value;
    return Number.isFinite(x) && el<HTMLInputElement>(id).value !== "" ? Math.max(lo, Math.min(hi, Math.round(x))) : d;
  };
  const bar = el<HTMLProgressElement>("mov-progress"), save = el<HTMLButtonElement>("mov-save"), close = el<HTMLButtonElement>("mov-close");
  let busy = false, cancel = false;
  save.addEventListener("click", async () => {
    if (busy) return;
    movieSettings = { frames: num("mov-frames", 2, 600, m.frames), hold: num("mov-hold", 0, 600, m.hold),
      fps: num("mov-fps", 1, 60, m.fps), loop: el<HTMLInputElement>("mov-loop").checked };
    const { frames, order } = movieFrames(v.snapshots.length, movieSettings);
    busy = true;
    cancel = false;
    save.disabled = true;
    close.textContent = "Cancel";
    bar.hidden = false;
    bar.max = frames.length;
    const restore = v.movieStart();
    const k = Math.min(1, 1920 / Math.max(v.canvas.width, v.canvas.height));
    const w = even(v.canvas.width * k), h = even(v.canvas.height * k);
    const draw: DrawFrame = async (i, ctx) => {
      v.movieFrame(order, frames[i][0], frames[i][1]);
      ctx.drawImage(v.canvas, 0, 0, w, h);
    };
    const progress = (i: number) => {
      bar.value = i;
      return !cancel;
    };
    try {
      const mp4 = await mp4Supported(w, h);
      const blob = mp4 ? await encodeMp4(frames.length, w, h, movieSettings.fps, draw, progress)
        : await recordWebm(frames.length, w, h, movieSettings.fps, draw, progress);
      if (blob) {
        const file = new File([blob], `${safeName((v.vol?.description ?? "3D") + " movie")}.${mp4 ? "mp4" : "webm"}`, { type: blob.type });
        await saveFile(file, useShareSheet);
        toast(`Movie saved: ${file.name} (${frames.length} frames, ${(blob.size / 1e6).toFixed(1)} MB)`);
        dlg.close();
      }
    } catch (e) {
      toast(`Could not write the movie: ${(e as Error).message ?? e}`);
    } finally {
      restore();
      busy = false;
      if (dlg.open) {
        save.disabled = false;
        close.textContent = "Close";
        bar.hidden = true;
      }
    }
  });
  close.addEventListener("click", () => {
    if (busy) cancel = true;
    else dlg.close();
  });
  dlg.addEventListener("cancel", (e) => {
    if (busy) {
      e.preventDefault();
      cancel = true;
    }
  });
  dlg.addEventListener("close", () => (dlg.innerHTML = ""), { once: true });
  dlg.showModal();
}

// ------------------------------------------------------------------------------ all runs of a study (dcv/video.py)

const DSA_MODALITIES = ["XA", "RF", "XRF"];

/** A series worth a video of its own: an angiography / fluoroscopy run, a multiframe loop or a picture run. */
export function isRun(s: Series): boolean {
  return seriesCount(s) > 1 && (s.multiframe || !!s.images || DSA_MODALITIES.includes(firstHeader(s).modality));
}

/** Subtraction makes sense for X-ray runs of 3 frames or more (exported angiography pictures are XA too). */
export function dsaCandidate(s: Series): boolean {
  return DSA_MODALITIES.includes(firstHeader(s).modality) && seriesCount(s) > 2;
}

/** File name stem of a run: its description without "(images)", with the series number when it lacks one. */
export function runName(s: Series): string {
  let desc = s.description.replace(/\s*\(images\)\s*$/, "").trim();
  const num = firstHeader(s).seriesNumber;
  if (num && !desc.match(/\d+/g)?.includes(String(num))) desc = `S${num} ${desc}`.trim();
  return safeName(desc || "run");
}

export type BatchMode = "dsa" | "original" | "both";
export interface BatchJob {
  s: Series;
  dsa: boolean;
  stem: string;
}

/** Videos to write: "dsa" (subtracted where it applies, else original), "original", or "both" (two where it applies). */
export function batchJobs(list: Series[], mode: BatchMode): BatchJob[] {
  const jobs: BatchJob[] = [];
  for (const s of list) {
    const stem = runName(s), sub = dsaCandidate(s);
    if (mode !== "dsa" || !sub) jobs.push({ s, dsa: false, stem });
    if (mode !== "original" && sub) jobs.push({ s, dsa: true, stem });
  }
  return jobs;
}

function unique(name: string, used: Set<string>): string {
  const dot = name.lastIndexOf(".");
  const base = name.slice(0, dot), ext = name.slice(dot);
  let p = name;
  for (let k = 2; used.has(p.toLowerCase()); k++) p = `${base} (${k})${ext}`;
  used.add(p.toLowerCase());
  return p;
}

// a .zip without compression (videos do not compress): local headers, central directory, end record; UTF-8 names
let crcTable: Uint32Array | null = null;
export function crc32(b: Uint8Array): number {
  if (!crcTable) {
    crcTable = new Uint32Array(256);
    for (let i = 0; i < 256; i++) {
      let c = i;
      for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
      crcTable[i] = c >>> 0;
    }
  }
  let c = 0xffffffff;
  for (let i = 0; i < b.length; i++) c = crcTable[(c ^ b[i]) & 255] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

const le16 = (v: number) => [v & 255, (v >>> 8) & 255];
const le32 = (v: number) => [v & 255, (v >>> 8) & 255, (v >>> 16) & 255, (v >>> 24) & 255];

export function zipStore(files: { name: string; data: Uint8Array }[], when = new Date()): Blob {
  const time = (when.getHours() << 11) | (when.getMinutes() << 5) | (when.getSeconds() >> 1);
  const date = ((Math.max(1980, when.getFullYear()) - 1980) << 9) | ((when.getMonth() + 1) << 5) | when.getDate();
  const parts: BlobPart[] = [];
  const central: number[][] = [];
  let offset = 0;
  for (const f of files) {
    const name = enc.encode(f.name);
    const crc = crc32(f.data);
    const common = [...le16(20), ...le16(0x0800), ...le16(0), ...le16(time), ...le16(date), ...le32(crc),
      ...le32(f.data.length), ...le32(f.data.length), ...le16(name.length), ...le16(0)];
    const local = new Uint8Array([...le32(0x04034b50), ...common, ...name]);
    parts.push(local, f.data as Uint8Array<ArrayBuffer>);
    central.push([...le32(0x02014b50), ...le16(20), ...common, ...le16(0), ...le16(0), ...le16(0), ...le32(0),
      ...le32(offset), ...name]);
    offset += local.length + f.data.length;
  }
  const cd = new Uint8Array(central.flat());
  parts.push(cd, new Uint8Array([...le32(0x06054b50), ...le16(0), ...le16(0), ...le16(files.length),
    ...le16(files.length), ...le32(cd.length), ...le32(offset), ...le16(0)]));
  return new Blob(parts, { type: "application/zip" });
}

export interface BatchOptions {
  fps: number | null;          // null: each run's own rate
  maxSide: number;             // 0: original size
  counter: boolean;
}

/** One video per job, rendered in a viewport that is never shown. getVolume opens a run (release frees what it
 *  opened). progress(done, total, text) false cancels: resolves with the videos finished so far and cancelled. */
export async function exportAll(jobs: BatchJob[], opt: BatchOptions,
  getVolume: (s: Series) => Promise<{ vol: Volume; release: () => void }>,
  progress: (done: number, total: number, text: string) => boolean): Promise<{ files: File[]; cancelled: boolean }> {
  const holder = document.createElement("div");
  const view = new Viewport(holder.appendChild(document.createElement("canvas")));
  const total = Math.max(1, jobs.reduce((a, j) => a + seriesCount(j.s), 0));
  const files: File[] = [];
  const used = new Set<string>();
  let done = 0;
  try {
    for (const [i, job] of jobs.entries()) {
      const text = `${job.stem}${job.dsa ? " DSA" : ""} (${i + 1} of ${jobs.length})`;
      if (!progress(done, total, text)) return { files, cancelled: true };
      const { vol, release } = await getVolume(job.s);
      try {
        view.setVolume(vol, 0);
        const n = view.count();
        let sub = false;
        if (job.dsa) {
          view.index = Math.floor(n / 2);                  // the DSA window is judged on a frame with contrast
          sub = await view.setDsa(true);                   // false: colour run
          if (sub && view.dsa!.maskIsFlat()) sub = await view.setDsa(false);   // subtracted by the console already
          view.index = 0;
          if (!sub && jobs.some((j) => j.s === job.s && !j.dsa)) {
            done += seriesCount(job.s);
            continue;                                      // its original is written anyway
          }
        }
        const [w, h] = outputSize(vol.rows, vol.cols, vol.spacing, vol.spacingKnown, opt.maxSide);
        const fps = opt.fps ?? view.fps;
        const ks = Array.from({ length: n }, (_, k) => k);
        const draw = frameDrawer(view, ks, w, h, opt.counter);
        const base = done;
        const step = (k: number) => progress(base + k, total, text);
        const mp4 = await mp4Supported(w, h);
        const blob = mp4 ? await encodeMp4(n, w, h, fps, draw, step) : await recordWebm(n, w, h, fps, draw, step);
        if (!blob) return { files, cancelled: true };
        files.push(new File([blob], unique(`${job.stem}${sub ? " DSA" : ""}.${mp4 ? "mp4" : "webm"}`, used), { type: blob.type }));
        done += seriesCount(job.s);
      } finally {
        view.setVolume(null);
        release();
      }
    }
  } finally {
    view.setVolume(null);
  }
  progress(total, total, "");
  return { files, cancelled: false };
}

/** Settings for every run of the loaded studies, then the videos in one .zip (iOS: the share sheet). */
export function openAllVideosExport(all: Series[], getVolume: (s: Series) => Promise<{ vol: Volume; release: () => void }>,
  toast: (t: string) => void, useShareSheet = false): void {
  const runs = all.filter(isRun);
  if (!runs.length) {
    toast("No runs here: open a DSA / XA study (multiframe runs or exported picture runs)");
    return;
  }
  const dlg = document.getElementById("video") as HTMLDialogElement;
  const esc = (t: string) => t.replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`);
  dlg.innerHTML = `
    <h2>Export videos of all runs</h2>
    <p>${runs.length} runs — one video each, saved together in a .zip:</p>
    <div class="vid-runs">${runs.map((s, i) => `<label class="check"><input type="checkbox" data-i="${i}" checked /> ${esc(runName(s))} <span>· ${seriesCount(s)} frames</span></label>`).join("")}</div>
    <div class="col-form">
      <label><button id="vid-all-on" type="button" class="secondary">All</button><button id="vid-all-off" type="button" class="secondary">None</button></label>
      <label>Frames <select id="vid-mode"><option value="dsa">Subtracted (DSA)</option><option value="original">Original</option><option value="both">Both — two videos per run</option></select></label>
      <label>Frame rate <input id="vid-fps" type="number" min="1" max="60" step="0.5" placeholder="own" /> fps</label>
      <label>Size <select id="vid-size"><option value="1920" selected>Up to 1920</option><option value="1280">Up to 1280</option><option value="720">Up to 720</option><option value="0">Original</option></select></label>
      <label class="check"><input id="vid-counter" type="checkbox" /> Frame number in the corner</label>
    </div>
    <p id="vid-info">Each run with its default DSA mask and window. Runs the console subtracted already, colour runs and runs of 2 images are written as they are. Frame rate empty: each run's own.</p>
    <progress id="vid-progress" value="0" max="1" hidden></progress>
    <div class="col-actions">
      <button id="vid-save" type="button" class="big">Save .zip</button>
      <button id="vid-close" type="button" class="big secondary">Close</button>
    </div>`;
  const el = <T extends HTMLElement>(id: string) => dlg.querySelector<T>(`#${id}`)!;
  const boxes = [...dlg.querySelectorAll<HTMLInputElement>(".vid-runs input")];
  const mode = el<HTMLSelectElement>("vid-mode"), fpsIn = el<HTMLInputElement>("vid-fps");
  const size = el<HTMLSelectElement>("vid-size"), counter = el<HTMLInputElement>("vid-counter");
  const bar = el<HTMLProgressElement>("vid-progress"), info = el("vid-info");
  const save = el<HTMLButtonElement>("vid-save"), close = el<HTMLButtonElement>("vid-close");
  const infoText = info.textContent ?? "";
  el("vid-all-on").addEventListener("click", () => boxes.forEach((b) => (b.checked = true)));
  el("vid-all-off").addEventListener("click", () => boxes.forEach((b) => (b.checked = false)));
  let busy = false, cancel = false;
  save.addEventListener("click", async () => {
    if (busy) return;
    const chosen = boxes.filter((b) => b.checked).map((b) => runs[+b.dataset.i!]);
    if (!chosen.length) return;
    const jobs = batchJobs(chosen, mode.value as BatchMode);
    const fps = Number.isFinite(+fpsIn.value) && +fpsIn.value > 0 ? Math.max(1, Math.min(60, +fpsIn.value)) : null;
    busy = true;
    cancel = false;
    save.disabled = true;
    close.textContent = "Cancel";
    bar.hidden = false;
    try {
      const { files, cancelled } = await exportAll(jobs, { fps, maxSide: +size.value, counter: counter.checked }, getVolume,
        (i, n, text) => {
          bar.max = n;
          bar.value = i;
          if (text) info.textContent = `Writing ${text}…`;
          return !cancel;
        });
      if (cancelled) {
        toast("Cancelled: nothing saved");
        return;
      }
      if (files.length === 1) {
        await saveFile(files[0], useShareSheet);
      } else {
        info.textContent = "Packing the .zip…";
        const data = await Promise.all(files.map(async (f) => ({ name: f.name, data: new Uint8Array(await f.arrayBuffer()) })));
        const stem = safeName(`${firstHeader(chosen[0]).studyDesc || "Study"} videos`);
        const blob = zipStore(data);
        await saveFile(new File([blob], `${stem}.zip`, { type: blob.type }), useShareSheet);
      }
      const mb = files.reduce((a, f) => a + f.size, 0) / 1e6;
      toast(`${files.length} videos saved (${mb.toFixed(1)} MB)`);
      dlg.close();
    } catch (e) {
      toast(`Could not write the videos: ${(e as Error).message ?? e}`);
    } finally {
      busy = false;
      if (dlg.open) {
        save.disabled = false;
        close.textContent = "Close";
        bar.hidden = true;
        info.textContent = infoText;
      }
    }
  });
  close.addEventListener("click", () => {
    if (busy) cancel = true;
    else dlg.close();
  });
  dlg.addEventListener("cancel", (e) => {
    if (busy) {
      e.preventDefault();
      cancel = true;
    }
  });
  dlg.addEventListener("close", () => (dlg.innerHTML = ""), { once: true });
  dlg.showModal();
}
