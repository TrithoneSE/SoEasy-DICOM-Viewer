/**
 * Picture files (JPG / PNG / BMP) as series, like dcv/images.py: angiography runs exported from a workstation as
 * one picture per frame, e.g. "SITI, NY - DSA.Seq10.Ser5.Img30.jpg" (Seq = one run of one plane; a biplane run is two
 * Seq with the same Ser: A and B; Img = frame number). No header: no pixel spacing or frame time, so a run plays at
 * ASSUMED_FRAME_MS and DSA subtracts it like an XA run (mask = frame 2, mask − live because a picture shows
 * attenuation bright). Pictures without that naming are used only when nothing opened is a DICOM image or such a
 * run (a DICOM CD often carries a viewer with its own pictures): then each folder is one series in natural name order.
 */
import type { Header } from "./header";
import type { Decoded } from "./pixels";
import type { Instance, Progress, Series } from "./scan";
import { readPrefix, type Source } from "./source";

export const ASSUMED_FRAME_MS = 100;           // 10 frames / s (the cine bar changes it)
const PICTURE = /\.(jpe?g|png|bmp)$/i;
const EXPORT_NAME = /^(.*?)\.Seq(\d+)\.Ser(\d+)\.Img(\d+)\.[a-z]+$/i;

export function isPictureName(name: string): boolean {
  return PICTURE.test(name);
}

const base = (name: string) => name.split("/").pop() ?? name;
const dir = (name: string) => name.split("/").slice(0, -1).join("/");

function natural(a: string, b: string): number {
  return a.localeCompare(b, undefined, { numeric: true, sensitivity: "base" });
}

/** (rows, columns) from the first bytes of a JPEG (SOFn), PNG (IHDR) or BMP; null when not found. */
export function pictureSize(b: Uint8Array): [number, number] | null {
  const v = new DataView(b.buffer, b.byteOffset, b.byteLength);
  if (b.length > 24 && b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47) {
    return [v.getUint32(20), v.getUint32(16)];
  }
  if (b.length > 26 && b[0] === 0x42 && b[1] === 0x4d) {
    return [Math.abs(v.getInt32(22, true)), Math.abs(v.getInt32(18, true))];
  }
  if (b.length < 4 || b[0] !== 0xff || b[1] !== 0xd8) return null;
  let i = 2;
  while (i + 9 < b.length) {
    if (b[i] !== 0xff) {
      i++;
      continue;
    }
    const m = b[i + 1];
    if (m === 0xff || m === 0x01 || (m >= 0xd0 && m <= 0xd9)) {      // fill byte / markers without a length
      i += m === 0xff ? 1 : 2;
      continue;
    }
    const len = v.getUint16(i + 2);
    if (m >= 0xc0 && m <= 0xcf && m !== 0xc4 && m !== 0xc8 && m !== 0xcc) return [v.getUint16(i + 5), v.getUint16(i + 7)];
    i += 2 + len;
  }
  return null;
}

function pictureHeader(o: { rows: number; cols: number; patient: string; study: string; studyUid: string;
  desc: string; seriesNumber: number; instance: number; frames: number }): Header {
  return {
    transferSyntax: "picture", sopClass: "", sopInstance: "", seriesUid: "", studyUid: o.studyUid, frameOfRef: "",
    modality: o.frames > 2 ? "XA" : "OT", patientName: o.patient, patientId: "", birthDate: "", studyDate: "",
    studyTime: "", studyDesc: o.study, seriesDesc: o.desc, seriesNumber: o.seriesNumber, instanceNumber: o.instance,
    imageType: [], rows: o.rows, cols: o.cols, frames: 1, samples: 1, photometric: "MONOCHROME2", bitsAllocated: 8,
    bitsStored: 8, pixelRep: 0, planarConfig: 0, slope: 1, intercept: 0, ww: 255, wl: 127.5, spacing: null,
    spacingSource: null, sliceThickness: null, spacingBetweenSlices: null, iop: null, ipp: null,
    framePositions: null, frameTimeMs: o.frames > 1 ? ASSUMED_FRAME_MS : null,
    dsa: { mask: null, shift: [0, 0], log: false, recommended: false, negate: true },
  };
}

async function sizeOf(src: Source): Promise<[number, number] | null> {
  const s = pictureSize(new Uint8Array(await readPrefix(src, 64 * 1024)));
  if (s || src.size <= 64 * 1024) return s;
  return pictureSize(new Uint8Array(await src.read()));        // a big EXIF block before the frame header
}

/** Group pictures into series (one per exported run; other pictures per folder when `useUnnamed`). */
export async function pictureSeries(sources: Source[], useUnnamed: boolean, progress?: Progress): Promise<Series[]> {
  const runs = new Map<string, { stem: string; d: string; seq: number; ser: number; frames: [number, Source][] }>();
  const folders = new Map<string, Source[]>();
  for (const src of sources) {
    const m = EXPORT_NAME.exec(base(src.name));
    if (m) {
      const key = `${dir(src.name)}|${m[1]}|${m[2]}`;
      let r = runs.get(key);
      if (!r) runs.set(key, (r = { stem: m[1], d: dir(src.name), seq: +m[2], ser: +m[3], frames: [] }));
      r.frames.push([+m[4], src]);
    } else {
      const d = dir(src.name);
      folders.set(d, [...(folders.get(d) ?? []), src]);
    }
  }
  if (runs.size || !useUnnamed) folders.clear();
  const perSer = new Map<string, number[]>();
  for (const r of runs.values()) {
    const k = `${r.d}|${r.stem}|${r.ser}`;
    perSer.set(k, [...(perSer.get(k) ?? []), r.seq].sort((a, b) => a - b));
  }
  const out: Series[] = [];
  let done = 0;
  const total = runs.size + folders.size;
  const make = async (id: string, srcs: Source[], o: Omit<Parameters<typeof pictureHeader>[0], "rows" | "cols" | "frames">) => {
    progress?.(++done, total, "Reading pictures…");
    const size = await sizeOf(srcs[0]).catch(() => null);
    if (!size) return;
    const h = pictureHeader({ ...o, rows: size[0], cols: size[1], frames: srcs.length });
    const instances: Instance[] = srcs.map((src, i) => ({ src, h, key: i }));
    out.push({ id, multiframe: false, images: true, instances, description: o.desc, thumb: null });
  };
  for (const [key, r] of runs) {
    const seqs = perSer.get(`${r.d}|${r.stem}|${r.ser}`)!;
    const plane = seqs.length === 2 ? ` ${"AB"[seqs.indexOf(r.seq)]}` : "";
    const [patient, study] = r.stem.includes(" - ") ? [r.stem.slice(0, r.stem.lastIndexOf(" - ")), r.stem.slice(r.stem.lastIndexOf(" - ") + 3)] : [r.stem, ""];
    r.frames.sort((a, b) => a[0] - b[0]);
    await make(`img:${key}`, r.frames.map((f) => f[1]), { patient: patient.trim(), study: study.trim() || "Images",
      studyUid: `img:${r.d}|${r.stem}`, desc: `Series ${r.ser}${plane} (images)`, seriesNumber: r.ser, instance: r.seq });
  }
  for (const [d, srcs] of folders) {
    srcs.sort((a, b) => natural(base(a.name), base(b.name)));
    const name = base(d) || "Pictures";
    await make(`img:${d}`, srcs, { patient: name, study: "Images", studyUid: `img:${d}`, desc: `${name} (images)`,
      seriesNumber: 0, instance: 0 });
  }
  return out;
}

/** Decode a picture to its RGBA pixels with the browser's own decoder. */
async function rgba(src: Source): Promise<{ data: Uint8ClampedArray; w: number; h: number }> {
  const bmp = await createImageBitmap(new Blob([await src.read()]), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const w = bmp.width, h = bmp.height;
  const c: OffscreenCanvas | HTMLCanvasElement = typeof OffscreenCanvas !== "undefined" ? new OffscreenCanvas(w, h)
    : Object.assign(document.createElement("canvas"), { width: w, height: h });
  const ctx = c.getContext("2d", { willReadFrequently: true }) as OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D;
  ctx.drawImage(bmp, 0, 0);
  bmp.close();
  return { data: ctx.getImageData(0, 0, w, h).data, w, h };
}

/** Real colour (a 3D rendering), not grey with JPEG chroma noise and a few coloured overlay letters
 *  (~0.2 % of an exported DSA frame, a 3D rendering ~4 %): dcv/images.py is_color. */
function isColor(d: Uint8ClampedArray, w: number, h: number): boolean {
  let n = 0, colored = 0;
  for (let y = 0; y < h; y += 4) {
    for (let x = 0; x < w; x += 4) {
      const i = (y * w + x) * 4;
      const dd = Math.max(Math.abs(d[i] - d[i + 1]), Math.abs(d[i + 1] - d[i + 2]));
      n++;
      if (dd > 24) colored++;
    }
  }
  return colored / Math.max(1, n) > 0.01;
}

const checked = new WeakSet<Header>();

/** Before a picture series is opened: decide grey or colour from its middle picture (sets samples on the header,
 *  which every picture of the series shares). */
export async function preparePictures(s: Series): Promise<void> {
  const h = s.instances[0].h;
  if (checked.has(h)) return;
  const p = await rgba(s.instances[Math.floor(s.instances.length / 2)].src);
  if (isColor(p.data, p.w, p.h)) {
    h.samples = 3;
    h.photometric = "RGB";
  }
  checked.add(h);
}

/** One picture as a decoded frame: 8-bit grey (luma) or interleaved RGB, as the series' header says. */
export async function decodePicture(src: Source, h: Header): Promise<Decoded> {
  const p = await rgba(src);
  if (p.w !== h.cols || p.h !== h.rows) throw new Error("image size differs from the series");
  const N = p.w * p.h, d = p.data;
  if (h.samples === 3) {
    const rgb = new Uint8Array(N * 3);
    for (let i = 0, j = 0; i < N; i++, j += 4) {
      rgb[i * 3] = d[j];
      rgb[i * 3 + 1] = d[j + 1];
      rgb[i * 3 + 2] = d[j + 2];
    }
    return { rgb };
  }
  const gray = new Uint8Array(N);
  for (let i = 0, j = 0; i < N; i++, j += 4) gray[i] = (d[j] * 0.299 + d[j + 1] * 0.587 + d[j + 2] * 0.114) | 0;
  return { gray };
}

/** Thumbnail of the middle picture (grey or colour as stored), longest side `size`. */
export async function pictureThumbnail(s: Series, size: number): Promise<HTMLCanvasElement> {
  const bmp = await createImageBitmap(new Blob([await s.instances[Math.floor(s.instances.length / 2)].src.read()]));
  const sc = size / Math.max(bmp.width, bmp.height);
  const out = document.createElement("canvas");
  out.width = Math.max(1, Math.round(bmp.width * sc));
  out.height = Math.max(1, Math.round(bmp.height * sc));
  const ctx = out.getContext("2d")!;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bmp, 0, 0, out.width, out.height);
  bmp.close();
  return out;
}
