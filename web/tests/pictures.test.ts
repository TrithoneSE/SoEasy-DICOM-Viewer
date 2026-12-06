import { deflateSync } from "node:zlib";
import { describe, expect, it } from "vitest";
import { pictureSeries, pictureSize } from "../src/dicom/images";
import { scan } from "../src/dicom/scan";
import type { Source } from "../src/dicom/source";
import { DSA, type Frames } from "../src/dsa";
import { openZip } from "../src/dicom/zip";
import { batchJobs, crc32, isRun, muxMp4, outputSize, runName, zipStore } from "../src/video";

const mem = (name: string, bytes: Uint8Array): Source => ({
  name,
  size: bytes.length,
  random: true,
  read: async (s = 0, e = bytes.length) => bytes.slice(s, e).buffer as ArrayBuffer,
});

/** A minimal baseline JPEG header: SOI, an APP0 segment, SOF0 with the size (enough for pictureSize). */
function jpegHeader(rows: number, cols: number): Uint8Array {
  const app0 = [0xff, 0xe0, 0x00, 0x10, ...Array.from("JFIF\0", (c) => c.charCodeAt(0)), 1, 1, 0, 0, 1, 0, 1, 0, 0];
  const sof = [0xff, 0xc0, 0x00, 0x11, 8, rows >> 8, rows & 255, cols >> 8, cols & 255, 3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1];
  return new Uint8Array([0xff, 0xd8, ...app0, ...sof, 0xff, 0xd9]);
}

function png(rows: number, cols: number): Uint8Array {
  const ihdr = new Uint8Array(13);
  const v = new DataView(ihdr.buffer);
  v.setUint32(0, cols);
  v.setUint32(4, rows);
  ihdr.set([8, 0, 0, 0, 0], 8);
  const chunk = (type: string, data: Uint8Array) => {
    const out = new Uint8Array(12 + data.length);
    new DataView(out.buffer).setUint32(0, data.length);
    out.set(Array.from(type, (c) => c.charCodeAt(0)), 4);
    out.set(data, 8);
    return out;
  };
  const idat = deflateSync(new Uint8Array(rows * (cols + 1)));
  const parts = [new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), chunk("IHDR", ihdr), chunk("IDAT", idat), chunk("IEND", new Uint8Array())];
  const out = new Uint8Array(parts.reduce((a, p) => a + p.length, 0));
  let o = 0;
  for (const p of parts) {
    out.set(p, o);
    o += p.length;
  }
  return out;
}

describe("pictures (exported DSA runs)", () => {
  it("reads the size of a JPEG and a PNG", () => {
    expect(pictureSize(jpegHeader(866, 1898))).toEqual([866, 1898]);
    expect(pictureSize(png(120, 200))).toEqual([120, 200]);
    expect(pictureSize(new Uint8Array([1, 2, 3, 4]))).toBeNull();
  });

  it("groups Seq / Ser / Img files into runs with planes A / B, frames in Img order", async () => {
    const j = jpegHeader(866, 1898);
    const srcs: Source[] = [];
    for (const [seq, ser, n] of [[9, 5, 12], [10, 5, 12], [17, 970, 3]]) {
      for (let k = n; k >= 1; k--) srcs.push(mem(`SITI, NY - DSA/SITI, NY - DSA.Seq${seq}.Ser${ser}.Img${k}.jpg`, j));
    }
    srcs.push(mem("SITI, NY - DSA/logo.png", png(10, 10)));
    const list = await scan(srcs);
    expect(list.map((s) => s.description)).toEqual(["Series 5 A (images)", "Series 5 B (images)", "Series 970 (images)"]);
    const a = list[0];
    expect(a.images).toBe(true);
    expect(a.instances.length).toBe(12);
    expect(a.instances.map((i) => i.src.name.match(/Img(\d+)/)![1])).toEqual(Array.from({ length: 12 }, (_, i) => String(i + 1)));
    const h = a.instances[0].h;
    expect([h.patientName, h.studyDesc, h.modality, h.rows, h.cols, h.frameTimeMs, h.dsa.negate]).toEqual(["SITI, NY", "DSA", "XA", 866, 1898, 100, true]);
  });

  it("uses other pictures only when nothing is DICOM or a named run", async () => {
    const list = await pictureSeries([mem("scans/b10.png", png(8, 8)), mem("scans/b2.png", png(8, 8))], true);
    expect(list.length).toBe(1);
    expect(list[0].instances.map((i) => i.src.name)).toEqual(["scans/b2.png", "scans/b10.png"]);   // natural order
    expect(await pictureSeries([mem("scans/b2.png", png(8, 8))], false)).toEqual([]);
  });

  it("DSA of pictures is mask − live (attenuation is bright in a picture)", () => {
    const rows = 4, cols = 4;
    const f0 = new Float32Array(rows * cols).fill(90), f1 = new Float32Array(rows * cols).fill(90);
    f1[5] = 170;                                       // contrast: brighter in the picture
    const vol: Frames = { n: 2, rows, cols, frame: (k) => (k ? f1 : f0) };
    const d = new DSA(vol, { mask: [0], shift: [0, 0], log: false, recommended: false, negate: true });
    const s = d.subtract(1);
    expect(s[5]).toBe(-80);
    expect(Math.abs(s[0])).toBe(0);
  });
});

describe("video export", () => {
  it("keeps the proportions of the pixel spacing, even sizes, longest side limited", () => {
    expect(outputSize(866, 1898, [1, 1, 1], false)).toEqual([1898, 866]);
    expect(outputSize(100, 100, [1, 0.5, 0.25], true)).toEqual([100, 200]);       // rows 0.5 mm, columns 0.25 mm
    expect(outputSize(866, 1898, [1, 1, 1], false, 1280)).toEqual([1280, 584]);
    expect(outputSize(101, 99, [1, 1, 1], false)).toEqual([100, 102]);
  });

  it("writes an MP4: ftyp, mdat with the samples, moov with the index", async () => {
    const avcC = new Uint8Array([1, 0x64, 0, 0x33, 0xff, 0xe1, 0, 4, 0x67, 0x64, 0, 0x33, 1, 0, 4, 0x68, 0xee, 0x3c, 0x80]);
    const samples = [
      { data: new Uint8Array([0, 0, 0, 2, 0x65, 1]), key: true },
      { data: new Uint8Array([0, 0, 0, 3, 0x41, 2, 3]), key: false },
      { data: new Uint8Array([0, 0, 0, 2, 0x41, 4]), key: false },
    ];
    const bytes = new Uint8Array(await muxMp4(samples, avcC, 200, 120, 7.5).arrayBuffer());
    const v = new DataView(bytes.buffer);
    const type = (o: number) => String.fromCharCode(...bytes.slice(o + 4, o + 8));
    const top: string[] = [];
    let o = 0;
    const at: Record<string, number> = {};
    while (o < bytes.length) {
      top.push(type(o));
      at[type(o)] = o;
      o += v.getUint32(o);
    }
    expect(top).toEqual(["ftyp", "mdat", "moov"]);
    expect(o).toBe(bytes.length);
    expect(v.getUint32(at.mdat)).toBe(8 + 6 + 7 + 6);
    const find = (name: string) => {
      const n = Array.from(name, (c) => c.charCodeAt(0));
      for (let i = at.moov; i < bytes.length - 4; i++) if (n.every((c, j) => bytes[i + j] === c)) return i - 4;
      throw new Error(`no ${name}`);
    };
    const mdhd = find("mdhd");
    expect(v.getUint32(mdhd + 20)).toBe(7500);                 // timescale = fps × 1000
    expect(v.getUint32(mdhd + 24)).toBe(3000);                 // 3 frames × 1000
    const stco = find("stco");
    expect(v.getUint32(stco + 16)).toBe(at.mdat + 8);          // chunk offset = first sample
    const stss = find("stss");
    expect([v.getUint32(stss + 12), v.getUint32(stss + 16)]).toEqual([1, 1]);   // one key frame: sample 1
    const tkhd = find("tkhd");
    expect([v.getUint32(tkhd + 84) / 65536, v.getUint32(tkhd + 88) / 65536]).toEqual([200, 120]);
    expect(Array.from(bytes.slice(at.mdat + 8, at.mdat + 14))).toEqual([0, 0, 0, 2, 0x65, 1]);
  });
});

describe("videos of all runs", () => {
  const j = jpegHeader(866, 1898);
  const run = (seq: number, ser: number, n: number) =>
    Array.from({ length: n }, (_, k) => mem(`SITI, NY - DSA/SITI, NY - DSA.Seq${seq}.Ser${ser}.Img${k + 1}.jpg`, j));

  it("finds the runs, names them, and plans DSA only where subtraction applies", async () => {
    const list = await scan([...run(1, 1, 2), ...run(2, 1, 2), ...run(9, 5, 12), ...run(17, 970, 1)]);
    const runs = list.filter(isRun);
    expect(runs.map(runName)).toEqual(["Series 1 A", "Series 1 B", "Series 5"]);     // a single picture is no run
    const plan = (m: "dsa" | "original" | "both") => batchJobs(runs, m).map((x) => `${x.stem}${x.dsa ? " DSA" : ""}`);
    expect(plan("dsa")).toEqual(["Series 1 A", "Series 1 B", "Series 5 DSA"]);          // 2 images: as they are
    expect(plan("original")).toEqual(["Series 1 A", "Series 1 B", "Series 5"]);
    expect(plan("both")).toEqual(["Series 1 A", "Series 1 B", "Series 5", "Series 5 DSA"]);
  });

  it("finds a mask without anatomy (a run the console subtracted already, or a blank one)", () => {
    const rows = 60, cols = 120;
    const flat = new Float32Array(rows * cols).fill(188), skull = new Float32Array(rows * cols);
    for (let i = 0; i < flat.length; i++) {
      const c = i % cols;
      if (c < 20) flat[i] = 0;                                      // black side with white overlay text
      if (c === 5) flat[i] = 255;
      flat[i] += c >= 40 && c < 80 ? (i % 7) - 3 : 0;              // noise in the middle
      skull[i] = c < 20 ? 0 : 60 + ((i * 37) % 120);               // anatomy: a wide spread
    }
    const dsa = (f: Float32Array) => new DSA({ n: 3, rows, cols, frame: () => f }, null);
    expect(dsa(flat).maskIsFlat()).toBe(true);
    expect(dsa(skull).maskIsFlat()).toBe(false);
    expect(dsa(new Float32Array(rows * cols)).maskIsFlat()).toBe(true);
  });

  it("packs the videos in a .zip the viewer itself can read (stored, CRC-32, UTF-8 names)", async () => {
    expect(crc32(new TextEncoder().encode("123456789"))).toBe(0xcbf43926);
    const a = new Uint8Array([1, 2, 3, 4, 5]), b = new Uint8Array(3000).map((_, i) => i * 7);
    const blob = zipStore([{ name: "Series 5 A DSA.mp4", data: a }, { name: "Série 6 B.mp4", data: b }], new Date(2026, 11, 6, 12, 30));
    const entries = await openZip(blob, "videos.zip");
    expect(entries.map((e) => e.name)).toEqual(["videos.zip/Series 5 A DSA.mp4", "videos.zip/Série 6 B.mp4"]);
    expect(new Uint8Array(await entries[0].read())).toEqual(a);
    expect(new Uint8Array(await entries[1].read())).toEqual(b);
  });
});
