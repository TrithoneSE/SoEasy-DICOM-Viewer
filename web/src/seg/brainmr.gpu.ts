/**
 * The MR brain network (MeshNet "MindMap", brainmr.ts) on the graphics chip with WebGPU, for phones and tablets: the
 * processor build (brainct.worker.ts) needs several GB in 32-bit floats, more than Safari gives a page on an iPhone
 * (~2 GB in all, measured on an iPhone with a test page). This runs it as the desktop does (dcv/brain.py run): one
 * layer at a time, two 16-bit copies of the 16 channels over the 256³ grid (2 × 537 MB), the convolution summed in
 * 32 bits, the GroupNorm's mean and variance from 32-bit row sums added up in 64 bits, then GroupNorm + GELU in place.
 *
 * The weights come from the same mrbrain.onnx the processor build runs (readOnnxWeights).
 */
const DILATIONS = [1, 3, 5, 7, 13, 19, 31, 19, 13, 7, 5, 3, 1];      // dcv/brain.py DILATIONS
const CH = 16;
const CLASSES = 18;
const SLAB = 8;                                                     // slices per convolution command (short GPU jobs)

// No WebGPU types in TypeScript's DOM library (5.9) and not worth a dependency: the few objects used are untyped.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type Gpu = any;
export const gpuOf = () => (navigator as Navigator & { gpu?: Gpu }).gpu;
export const U = { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64, STORAGE: 128 };     // GPUBufferUsage

// ------------------------------------------------------------------ the ONNX file: weights and layers
export interface Tensor {
  dims: number[];
  /** Float values (32-bit floats in the file); empty for other types. */
  data: Float32Array;
  /** 8-bit integer values (the CT model's quantised weights). */
  i8?: Int8Array;
  /** 64-bit integer values, as numbers. */
  ints?: number[];
}
export interface OnnxNode {
  op: string;
  inputs: string[];
  outputs: string[];
  /** Attributes: ints and floats (a list or one value). */
  attrs: Record<string, number | number[] | string>;
}

/** The initializers and the nodes of an ONNX model (ModelProto.graph = 7; GraphProto: node = 1, initializer = 5;
 *  TensorProto: dims = 1, data_type = 2, float_data = 4, name = 8, raw_data = 9; NodeProto: input = 1, output = 2,
 *  op_type = 4, attribute = 5; AttributeProto: name = 1, f = 2, i = 3, s = 4, floats = 7, ints = 8): the few
 *  protobuf fields needed, not a protobuf library. */
export function readOnnx(b: Uint8Array): { tensors: Map<string, Tensor>; nodes: OnnxNode[] } {
  const varint = (p: number): [number, number] => {
    let v = 0, s = 1;
    for (;;) {
      const c = b[p++];
      v += (c & 127) * s;
      if (c < 128) return [v, p];
      s *= 128;
    }
  };
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  const text = (a: number, z: number) => new TextDecoder().decode(b.subarray(a, z));
  // calls on(field, wire type, start, end) for each field of the message in [p, end); varints give their value as start
  const each = (p: number, end: number, on: (f: number, wt: number, a: number, z: number) => void) => {
    while (p < end) {
      const [key, q] = varint(p);
      const f = Math.floor(key / 8), wt = key & 7;
      p = q;
      if (wt === 0) {
        const [v, r] = varint(p);
        on(f, wt, v, r);
        p = r;
      } else if (wt === 1) {
        on(f, wt, p, p + 8);
        p += 8;
      } else if (wt === 5) {
        on(f, wt, p, p + 4);
        p += 4;
      } else if (wt === 2) {
        const [len, r] = varint(p);
        on(f, wt, r, r + len);
        p = r + len;
      } else throw new Error("not an ONNX model");
    }
  };
  const tensors = new Map<string, Tensor>();
  const nodes: OnnxNode[] = [];
  each(0, b.length, (f, wt, a, z) => {
    if (f !== 7 || wt !== 2) return;
    each(a, z, (f2, wt2, a2, z2) => {
      if (wt2 !== 2) return;
      if (f2 === 5) {
        const dims: number[] = [];
        let name = "", type = 1;
        const raw: number[] = [];
        each(a2, z2, (f3, wt3, a3, z3) => {
          if (f3 === 1 && wt3 === 0) dims.push(a3);
          else if (f3 === 1 && wt3 === 2) for (let p = a3; p < z3;) { const [v, r] = varint(p); dims.push(v); p = r; }
          else if (f3 === 2 && wt3 === 0) type = a3;
          else if (f3 === 8) name = text(a3, z3);
          else if ((f3 === 9 || f3 === 4) && wt3 === 2) raw.push(a3, z3);
        });
        if (!name || !raw.length) return;
        const [r0, r1] = raw;
        const t: Tensor = { dims, data: new Float32Array(0) };
        if (type === 1) t.data = new Float32Array(b.slice(r0, r1).buffer);          // copy: aligned
        else if (type === 3) t.i8 = new Int8Array(b.buffer, b.byteOffset + r0, r1 - r0);
        else if (type === 7) t.ints = Array.from({ length: (r1 - r0) / 8 }, (_, k) => Number(dv.getBigInt64(r0 + 8 * k, true)));
        tensors.set(name, t);
      } else if (f2 === 1) {
        const n: OnnxNode = { op: "", inputs: [], outputs: [], attrs: {} };
        each(a2, z2, (f3, wt3, a3, z3) => {
          if (f3 === 1) n.inputs.push(text(a3, z3));
          else if (f3 === 2) n.outputs.push(text(a3, z3));
          else if (f3 === 4) n.op = text(a3, z3);
          else if (f3 === 5) {
            let name = "", val: number | number[] | string = 0;
            each(a3, z3, (f4, wt4, a4, z4) => {
              if (f4 === 1) name = text(a4, z4);
              else if (f4 === 2 && wt4 === 5) val = dv.getFloat32(a4, true);
              else if (f4 === 3 && wt4 === 0) val = a4;
              else if (f4 === 4) val = text(a4, z4);
              else if (f4 === 8) {
                const list = Array.isArray(val) ? val : (val = []);
                if (wt4 === 0) list.push(a4);
                else for (let p = a4; p < z4;) { const [v, r] = varint(p); list.push(v); p = r; }
              }
            });
            n.attrs[name] = val;
          }
        });
        nodes.push(n);
      }
    });
  });
  return { tensors, nodes };
}

/** The initializers of an ONNX model by name (readOnnx). */
export const readOnnxWeights = (b: Uint8Array): Map<string, Tensor> => readOnnx(b).tensors;

// ------------------------------------------------------------------ shaders
const CONV = /* wgsl */ `
enable f16;
struct P { n0: u32, n1: u32, n2: u32, c: u32, d: i32, z0: u32, nxg: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> src: array<f16>;
@group(0) @binding(2) var<storage, read_write> dst: array<f16>;
@group(0) @binding(3) var<storage, read> w: array<vec4<f32>>;          // [tap][in channel][out channel / 4]
@group(0) @binding(4) var<storage, read_write> part: array<vec4<f32>>; // per row: 4 sums, 4 sums of squares
var<workgroup> red: array<vec4<f32>, 256>;

fn reduce(l: u32, v: vec4<f32>) -> vec4<f32> {
  red[l] = v;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) {
    if (l < s) { red[l] = red[l] + red[l + s]; }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) li: vec3u, @builtin(workgroup_id) g: vec3u) {
  let l = li.x;
  let x = i32(g.x * 256u + l);
  let y = i32(g.y);
  let z = i32(g.z + p.z0);
  var a = array<vec4<f32>, 4>(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
  let plane = p.n1 * p.n2;
  let vol = plane * p.n0;
  if (x < i32(p.n2)) {
    for (var t = 0; t < 27; t++) {
      let zz = z + (t / 9 - 1) * p.d;
      let yy = y + ((t / 3) % 3 - 1) * p.d;
      let xx = x + (t % 3 - 1) * p.d;
      if (zz < 0 || zz >= i32(p.n0) || yy < 0 || yy >= i32(p.n1) || xx < 0 || xx >= i32(p.n2)) { continue; }
      let at = u32(zz) * plane + u32(yy) * p.n2 + u32(xx);
      var wi = u32(t) * p.c * 4u;
      for (var c = 0u; c < p.c; c++) {
        let v = f32(src[c * vol + at]);
        a[0] += w[wi] * v;
        a[1] += w[wi + 1u] * v;
        a[2] += w[wi + 2u] * v;
        a[3] += w[wi + 3u] * v;
        wi += 4u;
      }
    }
    let o = u32(z) * plane + u32(y) * p.n2 + u32(x);
    for (var q = 0u; q < 4u; q++) {
      for (var k = 0u; k < 4u; k++) { dst[(q * 4u + k) * vol + o] = f16(a[q][k]); }
    }
  }
  let row = ((g.z + p.z0) * p.n1 + g.y) * p.nxg + g.x;
  for (var q = 0u; q < 4u; q++) {
    let s1 = reduce(l, a[q]);
    let s2 = reduce(l, a[q] * a[q]);
    if (l == 0u) { part[row * 8u + q] = s1; part[row * 8u + 4u + q] = s2; }
  }
}`;

const ACT = /* wgsl */ `
enable f16;
struct P { n: u32, c: u32, gx: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> buf: array<f16>;
@group(0) @binding(2) var<storage, read> ss: array<vec2<f32>>;          // scale, shift per channel
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.y * p.gx * 256u + g.x;
  if (i >= p.n) { return; }
  let s = ss[p.c];
  let v = f32(buf[p.c * p.n + i]) * s.x + s.y;
  let u = clamp(0.7978845608028654 * (v + 0.044715 * v * v * v), -15.0, 15.0);   // tanh of a large value: NaN on some GPUs
  buf[p.c * p.n + i] = f16(0.5 * v * (1.0 + tanh(u)));
}`;

const TO_F16 = /* wgsl */ `
enable f16;
struct P { n: u32, c: u32, gx: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> buf: array<f16>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.y * p.gx * 256u + g.x;
  if (i < p.n) { buf[i] = f16(x[i]); }
}`;

const CLASSIFY = /* wgsl */ `
enable f16;
struct P { n: u32, c: u32, gx: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> src: array<f16>;
@group(0) @binding(2) var<storage, read> wc: array<f32>;               // [class][channel], then the 18 biases
@group(0) @binding(3) var<storage, read_write> lab: array<u32>;         // 4 labels a word
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let w = g.y * p.gx * 256u + g.x;
  if (w * 4u >= p.n) { return; }
  var word = 0u;
  for (var k = 0u; k < 4u; k++) {
    let i = w * 4u + k;
    if (i >= p.n) { break; }
    var best = 0u;
    var top = -3.4e38;
    for (var c = 0u; c < ${CLASSES}u; c++) {
      var s = wc[${CLASSES * CH}u + c];
      for (var j = 0u; j < ${CH}u; j++) { s += wc[c * ${CH}u + j] * f32(src[j * p.n + i]); }
      if (s > top) { top = s; best = c; }                                // the first of equal ones (numpy argmax)
    }
    word = word | (best << (8u * k));
  }
  lab[w] = word;
}`;

// ------------------------------------------------------------------ running it
/** Bytes of one 16-channel 16-bit copy of a grid of `voxels`. */
const copyBytes = (voxels: number) => voxels * CH * 2;

/** Labels (one byte per voxel, x's layout) of a normalised conformed volume x of `shape` (z, y, x order of the array;
 *  each side at most 256). say(text, fraction) reports the layers. */
export async function runMeshNetGpu(x: Float32Array, shape: [number, number, number], weights: Map<string, Tensor>,
  say: (text: string, f?: number) => void): Promise<Uint8Array> {
  const [n0, n1, n2] = shape, vol = n0 * n1 * n2, bytes = copyBytes(vol);
  const adapter = await gpuOf()?.requestAdapter();
  if (!adapter || !adapter.features.has("shader-f16")) throw new Error("this browser has no WebGPU with 16-bit floats");
  const device: Gpu = await adapter.requestDevice({ requiredFeatures: ["shader-f16"],
    requiredLimits: { maxBufferSize: Math.max(bytes, 2 ** 28), maxStorageBufferBindingSize: Math.max(bytes, 2 ** 27) } });   // not under the defaults
  let lost = "";
  device.lost.then((i: { message: string }) => (lost = i.message || "the graphics chip stopped"));
  const made: Gpu[] = [];
  const buffer = (size: number, usage: number) => {
    const b = device.createBuffer({ size: Math.ceil(size / 16) * 16, usage });
    made.push(b);
    return b;
  };
  const pipe = (code: string) => device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code }), entryPoint: "main" } });
  const group = (p: Gpu, bufs: Gpu[]) => device.createBindGroup({ layout: p.getBindGroupLayout(0),
    entries: bufs.map((buffer, binding) => ({ binding, resource: { buffer } })) });
  const run = (p: Gpu, bg: Gpu, gx: number, gy: number, gz = 1) => {
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(p);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(gx, gy, gz);
    pass.end();
    device.queue.submit([enc.finish()]);
  };
  // a flat job of n items in 256-item groups, laid out 2D (at most 65535 groups a side)
  const flat = (n: number) => {
    const groups = Math.ceil(n / 256), gx = Math.min(groups, 65535);
    return [gx, Math.ceil(groups / gx)];
  };
  const readBack = async (src: Gpu, size: number) => {
    const st = buffer(size, U.MAP_READ | U.COPY_DST);
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(src, 0, st, 0, st.size);
    device.queue.submit([enc.finish()]);
    await st.mapAsync(1);                                           // GPUMapMode.READ
    const out = st.getMappedRange().slice(0, size);
    st.unmap();
    st.destroy();
    return out as ArrayBuffer;
  };
  const check = async () => {
    const e = await device.popErrorScope();
    if (lost) throw new Error(`the graphics chip stopped (${lost})`);
    if (e) throw new Error(/memory/i.test(e.message ?? "") ? `not enough memory (${e.message})` : e.message);
  };
  try {
    device.pushErrorScope("out-of-memory");
    const bufs = [buffer(bytes, U.STORAGE | U.COPY_SRC), buffer(bytes, U.STORAGE | U.COPY_SRC)];
    const nxg = Math.ceil(n2 / 256), rows = n0 * n1 * nxg;
    const part = buffer(rows * 8 * 16, U.STORAGE | U.COPY_SRC);
    const uni = buffer(32, U.UNIFORM | U.COPY_DST);
    const ss = buffer(CH * 8, U.STORAGE | U.COPY_DST);
    await check();
    const conv = pipe(CONV), act = pipe(ACT), toF16 = pipe(TO_F16), classify = pipe(CLASSIFY);

    device.pushErrorScope("validation");
    {
      const xb = buffer(vol * 4, U.STORAGE | U.COPY_DST);
      device.queue.writeBuffer(xb, 0, x);
      const [gx, gy] = flat(vol);
      device.queue.writeBuffer(uni, 0, new Uint32Array([vol, 0, gx, 0]));
      run(toF16, group(toF16, [uni, xb, bufs[0]]), gx, gy);
      await device.queue.onSubmittedWorkDone();
      xb.destroy();
    }
    for (let li = 0; li < DILATIONS.length; li++) {
      say("Running the network on the graphics chip…", li / (DILATIONS.length + 1));
      const W = weights.get(`w${li}`)!, gam = weights.get(`g${li}`)!.data, bet = weights.get(`b${li}`)!.data;
      const c = W.dims[1];
      // [o][c][27] -> [tap][c][o]
      const wt = new Float32Array(27 * c * CH);
      for (let o = 0; o < CH; o++) for (let k = 0; k < c; k++) for (let t = 0; t < 27; t++) wt[(t * c + k) * CH + o] = W.data[(o * c + k) * 27 + t];
      const wb = buffer(wt.byteLength, U.STORAGE | U.COPY_DST);
      device.queue.writeBuffer(wb, 0, wt);
      const src = bufs[li % 2], dst = bufs[(li + 1) % 2];
      const bg = group(conv, [uni, src, dst, wb, part]);
      for (let z0 = 0; z0 < n0; z0 += SLAB) {
        const u = new Uint32Array([n0, n1, n2, c, DILATIONS[li], z0, nxg, 0]);
        device.queue.writeBuffer(uni, 0, u);
        run(conv, bg, nxg, n1, Math.min(SLAB, n0 - z0));
      }
      const sums = new Float32Array(await readBack(part, rows * 8 * 16));
      wb.destroy();
      // mean and variance per channel from the row sums, in 64 bits (dcv/brain.py run: s1, s2 in float64)
      const s1 = new Float64Array(CH), s2 = new Float64Array(CH);
      for (let r = 0; r < rows; r++) for (let o = 0; o < CH; o++) {
        s1[o] += sums[r * 32 + o];
        s2[o] += sums[r * 32 + 16 + o];
      }
      const sc = new Float32Array(CH * 2);
      for (let o = 0; o < CH; o++) {
        const mean = s1[o] / vol, inv = 1 / Math.sqrt(Math.max(s2[o] / vol - mean * mean, 0) + 1e-5);
        sc[o * 2] = gam[o] * inv;
        sc[o * 2 + 1] = bet[o] - gam[o] * inv * mean;
      }
      device.queue.writeBuffer(ss, 0, sc);
      const [gx, gy] = flat(vol);
      const bga = group(act, [uni, dst, ss]);
      for (let o = 0; o < CH; o++) {
        device.queue.writeBuffer(uni, 0, new Uint32Array([vol, o, gx, 0]));
        run(act, bga, gx, gy);
      }
      await device.queue.onSubmittedWorkDone();
      if (lost) throw new Error(`the graphics chip stopped (${lost})`);
    }
    say("Running the network on the graphics chip…", DILATIONS.length / (DILATIONS.length + 1));
    const wc = weights.get("wc")!.data, bc = weights.get("bc")!.data;
    const cw = new Float32Array(CLASSES * CH + CLASSES);
    cw.set(wc.subarray(0, CLASSES * CH));
    cw.set(bc, CLASSES * CH);
    const cb = buffer(cw.byteLength, U.STORAGE | U.COPY_DST);
    device.queue.writeBuffer(cb, 0, cw);
    const words = Math.ceil(vol / 4);
    const lab = buffer(words * 4, U.STORAGE | U.COPY_SRC);
    const [gx, gy] = flat(words);
    device.queue.writeBuffer(uni, 0, new Uint32Array([vol, 0, gx, 0]));
    run(classify, group(classify, [uni, bufs[DILATIONS.length % 2], cb, lab]), gx, gy);
    const labels = new Uint8Array(await readBack(lab, words * 4), 0, vol).slice();
    await check();
    return labels;
  } finally {
    for (const b of made) b.destroy();
    device.destroy();
  }
}
