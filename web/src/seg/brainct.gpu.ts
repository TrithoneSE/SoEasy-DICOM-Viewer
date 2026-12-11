/**
 * The CT brain networks (SynthSeg-robust 2.0, brainct.ts: three U-Nets in a row) on the graphics chip with WebGPU,
 * for phones and tablets: onnxruntime-web needs ~3 GB for them in 32-bit floats (more than Safari gives a page on an
 * iPhone, ~2 GB in all), and its own WebGPU mode was slow (42 s for a 96³ piece) and 12 % off in 16 bits.
 *
 * This runs the model's own layers (model.onnx, read by readOnnx) one at a time: every result kept in 16 bits, every
 * convolution summed in 32 bits (simulated on a test CT: 99.78 % of the brain's labels as in 32 bits throughout).
 * What would need memory without doing any work is not made: a BatchNormalization is applied by whatever reads it, an
 * upsampling (Resize, nearest) and the joining of channels (Concat) by the convolution that reads them, an ELU by the
 * convolution before it, an ArgMax by the OneHot after it. Results are freed after their last use.
 *
 * Layers handled: Conv (3D, odd kernel, its padding, a bias), Elu (alpha 1), BatchNormalization, MaxPool (2, stride 2),
 * Resize (× 2, nearest, floor), Concat (channels), ArgMax + OneHot (channels), Softmax (channels); the weights'
 * Cast (8-bit integers to floats) and Mul (their scales) are worked out on the processor.
 */
import { gpuOf, U, type Gpu, type OnnxNode, type Tensor } from "./brainmr.gpu";
import type { Posteriors } from "./brainpost";

const CHUNK = 1 << 18;                                              // voxels a command (short GPU jobs)
// multiply-adds a command at most: iOS stopped the graphics chip on a 5³ layer at ~17 G a command (the MR network's ~3.6 G ran)
const WORK = 1 << 30;

/** A part of a convolution's input: a result's channels, read at half resolution (an upsampling) and / or through a
 *  per-channel scale and shift (a BatchNormalization). */
interface Src {
  id: number;
  c: number;
  half: boolean;
  aff: Float32Array | null;                                         // scale, shift per channel
}
type Value = { real: number } | { srcs: Src[] };

type Step =
  | { op: "input"; out: number }
  | { op: "conv"; srcs: Src[]; w: string; b: string; k: number; cout: number; elu: boolean; out: number }
  | { op: "pool"; src: Src; out: number }
  | { op: "onehot"; src: number; c: number; on: number; off: number; out: number }
  | { op: "softmax"; src: number; c: number };

// a thread: one voxel, 16 output channels in four vec4 sums held as plain variables (an array indexed in a loop left
// them in slow memory: twice the time); the output channels are padded to 16 with zero weights (2-6 sums a thread to
// avoid the padding of the 24-channel layers was no faster)
const CONV = /* wgsl */ `
enable f16;
struct P { d0: u32, d1: u32, d2: u32, base: u32, k: u32, cin: u32, cout4: u32, cout: u32, elu: u32, c0: u32, h0: u32, c1: u32, h1: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> s0: array<f16>;
@group(0) @binding(2) var<storage, read> s1: array<f16>;
@group(0) @binding(3) var<storage, read> w: array<vec4<f32>>;         // [tap][in channel][out channel / 4]
@group(0) @binding(4) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> aff: array<vec2<f32>>;       // per in channel: scale, shift
@group(0) @binding(6) var<storage, read_write> dst: array<f16>;

fn put(o: vec4<f32>, q: u32, V: u32, v: u32) {
  var e = o;
  if (p.elu == 1u) { e = select(exp(o) - vec4<f32>(1.0), o, o > vec4<f32>(0.0)); }
  for (var l = 0u; l < 4u; l++) {
    let oc = q * 4u + l;
    if (oc < p.cout) { dst[oc * V + v] = f16(e[l]); }
  }
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let V = p.d0 * p.d1 * p.d2;
  let v = p.base + g.x;
  if (v >= V) { return; }
  let q0 = g.y * 4u;
  let x = i32(v % p.d2);
  let y = i32((v / p.d2) % p.d1);
  let z = i32(v / (p.d1 * p.d2));
  var a0 = bias[q0];
  var a1 = bias[q0 + 1u];
  var a2 = bias[q0 + 2u];
  var a3 = bias[q0 + 3u];
  let r = i32(p.k / 2u);
  let kk = p.k * p.k * p.k;
  for (var t = 0u; t < kk; t++) {
    let zz = z + i32(t / (p.k * p.k)) - r;
    let yy = y + i32((t / p.k) % p.k) - r;
    let xx = x + i32(t % p.k) - r;
    if (zz < 0 || yy < 0 || xx < 0 || zz >= i32(p.d0) || yy >= i32(p.d1) || xx >= i32(p.d2)) { continue; }
    let wt = t * p.cin;
    ${[0, 1].map((s) => `{
      let e1 = p.d1 >> p.h${s};
      let e2 = p.d2 >> p.h${s};
      let vs = (p.d0 >> p.h${s}) * e1 * e2;
      let at = ((u32(zz) >> p.h${s}) * e1 + (u32(yy) >> p.h${s})) * e2 + (u32(xx) >> p.h${s});
      for (var c = 0u; c < p.c${s}; c++) {
        let ci = ${s === 0 ? "c" : "p.c0 + c"};
        let af = aff[ci];
        let val = f32(s${s}[c * vs + at]) * af.x + af.y;
        let wi = (wt + ci) * p.cout4 + q0;
        a0 += w[wi] * val;
        a1 += w[wi + 1u] * val;
        a2 += w[wi + 2u] * val;
        a3 += w[wi + 3u] * val;
      }
    }`).join("\n    ")}
  }
  put(a0, q0, V, u32(v));
  put(a1, q0 + 1u, V, u32(v));
  put(a2, q0 + 2u, V, u32(v));
  put(a3, q0 + 3u, V, u32(v));
}`;

// output dims d0..d2; the input has twice each
const POOL = /* wgsl */ `
enable f16;
struct P { d0: u32, d1: u32, d2: u32, base: u32, c: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> s: array<f16>;
@group(0) @binding(2) var<storage, read> aff: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> dst: array<f16>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let V = p.d0 * p.d1 * p.d2;
  let v = p.base + g.x;
  if (v >= V) { return; }
  let x = v % p.d2;
  let y = (v / p.d2) % p.d1;
  let z = v / (p.d1 * p.d2);
  let e1 = p.d1 * 2u;
  let e2 = p.d2 * 2u;
  let vs = V * 8u;
  for (var c = 0u; c < p.c; c++) {
    let af = aff[c];
    var m = -3.0e38;
    for (var t = 0u; t < 8u; t++) {
      let at = ((z * 2u + (t >> 2u)) * e1 + y * 2u + ((t >> 1u) & 1u)) * e2 + x * 2u + (t & 1u);
      m = max(m, f32(s[c * vs + at]) * af.x + af.y);
    }
    dst[c * V + v] = f16(m);
  }
}`;

const ONEHOT = /* wgsl */ `
enable f16;
struct P { d0: u32, d1: u32, d2: u32, base: u32, c: u32, on: f32, off: f32, p2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> s: array<f16>;
@group(0) @binding(2) var<storage, read_write> dst: array<f16>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let V = p.d0 * p.d1 * p.d2;
  let v = p.base + g.x;
  if (v >= V) { return; }
  var best = 0u;
  var top = f32(s[v]);
  for (var c = 1u; c < p.c; c++) {
    let q = f32(s[c * V + v]);
    if (q > top) { top = q; best = c; }                              // the first of equal ones
  }
  for (var c = 0u; c < p.c; c++) { dst[c * V + v] = f16(select(p.off, p.on, c == best)); }
}`;

const SOFTMAX = /* wgsl */ `
enable f16;
struct P { d0: u32, d1: u32, d2: u32, base: u32, c: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> s: array<f16>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let V = p.d0 * p.d1 * p.d2;
  let v = p.base + g.x;
  if (v >= V) { return; }
  var m = -3.0e38;
  for (var c = 0u; c < p.c; c++) { m = max(m, f32(s[c * V + v])); }
  var sum = 0.0;
  for (var c = 0u; c < p.c; c++) { sum += exp(f32(s[c * V + v]) - m); }
  for (var c = 0u; c < p.c; c++) { s[c * V + v] = f16(exp(f32(s[c * V + v]) - m) / sum); }
}`;

const TO_F16 = /* wgsl */ `
enable f16;
struct P { d0: u32, d1: u32, d2: u32, base: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f16>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let v = p.base + g.x;
  if (v < p.d0 * p.d1 * p.d2) { dst[v] = f16(x[v]); }
}`;

/** The steps of a model's layers, the fusions above done: steps, each result's channels and scale (0 = the input's
 *  grid, 1 = half of it, ...), the ids freed after each step, the input and output names. */
export function plan(nodes: OnnxNode[], tensors: Map<string, Tensor>, input: string, output: string) {
  const consts = new Set(tensors.keys());
  const work: OnnxNode[] = [];
  for (const n of nodes) {
    if (n.inputs.every((x) => !x || consts.has(x))) n.outputs.forEach((o) => consts.add(o));    // weights' Cast / Mul
    else work.push(n);
  }
  const users = new Map<string, number>();
  for (const n of work) for (const x of n.inputs) users.set(x, (users.get(x) ?? 0) + 1);
  const only = (name: string, op: string, from: number) => {
    if (users.get(name) !== 1) return null;
    const k = work.findIndex((n, i) => i > from && n.inputs.includes(name));
    return work[k]?.op === op ? k : null;
  };
  const steps: Step[] = [];
  const reals: { c: number; level: number }[] = [];
  const vals = new Map<string, Value>();
  const real = (c: number, level: number) => reals.push({ c, level }) - 1;
  const srcsOf = (name: string): Src[] => {
    const v = vals.get(name);
    if (!v) throw new Error(`the network uses ${name} before it is made`);
    return "real" in v ? [{ id: v.real, c: reals[v.real].c, half: false, aff: null }] : v.srcs;
  };
  const levelOf = (s: Src) => reals[s.id].level - (s.half ? 1 : 0);
  const out0 = real(1, 0);
  steps.push({ op: "input", out: out0 });
  vals.set(input, { real: out0 });
  const skip = new Set<number>();
  work.forEach((n, i) => {
    if (skip.has(i)) return;
    const a = n.attrs;
    switch (n.op) {
      case "Conv": {
        const dims = constValue(nodes, tensors, n.inputs[1]).dims;
        const k = (a.kernel_shape as number[])[0], pad = ((a.pads as number[]) ?? [0])[0];
        if (pad !== k >> 1 || (a.dilations && (a.dilations as number[]).some((d) => d !== 1)) || (a.strides && (a.strides as number[]).some((d) => d !== 1)))
          throw new Error("a convolution this runner does not do");
        const srcs = srcsOf(n.inputs[0]);
        if (srcs.length > 2) throw new Error("more than two joined inputs");
        let elu = false, name = n.outputs[0];
        const e = only(name, "Elu", i);
        if (e !== null && ((work[e].attrs.alpha as number) ?? 1) === 1) {
          elu = true;
          skip.add(e);
          name = work[e].outputs[0];
        }
        const out = real(dims[0], levelOf(srcs[0]));
        steps.push({ op: "conv", srcs, w: n.inputs[1], b: n.inputs[2], k, cout: dims[0], elu, out });
        vals.set(name, { real: out });
        break;
      }
      case "BatchNormalization": {
        const [s] = srcsOf(n.inputs[0]);
        if (s.aff || s.half) throw new Error("a normalisation of a normalised input");
        const eps = (a.epsilon as number) ?? 1e-5;
        const [g, b, m, v] = n.inputs.slice(1, 5).map((x) => tensors.get(x)!.data);
        const aff = new Float32Array(s.c * 2);
        for (let c = 0; c < s.c; c++) {
          const sc = g[c] / Math.sqrt(v[c] + eps);
          aff[2 * c] = sc;
          aff[2 * c + 1] = b[c] - sc * m[c];
        }
        vals.set(n.outputs[0], { srcs: [{ ...s, aff }] });
        break;
      }
      case "MaxPool": {
        const [s] = srcsOf(n.inputs[0]);
        if (s.half || (a.kernel_shape as number[]).some((d) => d !== 2)) throw new Error("a pooling this runner does not do");
        const out = real(s.c, levelOf(s) + 1);
        steps.push({ op: "pool", src: s, out });
        vals.set(n.outputs[0], { real: out });
        break;
      }
      case "Resize": {
        const srcs = srcsOf(n.inputs[0]);
        if (srcs.length !== 1 || srcs[0].half || a.mode !== "nearest") throw new Error("an upsampling this runner does not do");
        vals.set(n.outputs[0], { srcs: [{ ...srcs[0], half: true }] });
        break;
      }
      case "Concat":
        vals.set(n.outputs[0], { srcs: n.inputs.flatMap(srcsOf) });
        break;
      case "ArgMax": {
        const o = only(n.outputs[0], "OneHot", i);
        if (o === null) throw new Error("an ArgMax without its OneHot");
        const [s] = srcsOf(n.inputs[0]);
        const oh = work[o], vals2 = tensors.get(oh.inputs[2])!.data;
        const out = real(s.c, reals[s.id].level);
        steps.push({ op: "onehot", src: s.id, c: s.c, off: vals2[0], on: vals2[1], out });
        skip.add(o);
        vals.set(oh.outputs[0], { real: out });
        break;
      }
      case "Softmax": {
        const [s] = srcsOf(n.inputs[0]);
        steps.push({ op: "softmax", src: s.id, c: s.c });
        vals.set(n.outputs[0], { real: s.id });
        break;
      }
      default:
        throw new Error(`a layer this runner does not do (${n.op})`);
    }
  });
  const fin = vals.get(output);
  if (!fin || !("real" in fin)) throw new Error("no network output");
  // the last step that reads each result: freed after it
  const last = new Map<number, number>();
  steps.forEach((s, k) => {
    const ids = s.op === "conv" ? s.srcs.map((x) => x.id) : s.op === "pool" ? [s.src.id] : s.op === "onehot" || s.op === "softmax" ? [s.src] : [];
    for (const id of ids) last.set(id, k);
  });
  const free: number[][] = steps.map(() => []);
  for (const [id, k] of last) if (id !== fin.real) free[k].push(id);
  return { steps, reals, free, out: fin.real };
}

/** A weight worked out on the processor: an initializer, or Cast (to float) / Mul (broadcast) of them. */
export function constValue(nodes: OnnxNode[], tensors: Map<string, Tensor>, name: string): Tensor {
  const t = tensors.get(name);
  if (t) return t.i8 ? { dims: t.dims, data: Float32Array.from(t.i8) } : t;
  const n = nodes.find((m) => m.outputs.includes(name));
  if (!n) throw new Error(`no weight ${name}`);
  if (n.op === "Cast") return constValue(nodes, tensors, n.inputs[0]);
  if (n.op === "Mul") {
    const [x, y] = n.inputs.map((i) => constValue(nodes, tensors, i));
    const [big, small] = x.data.length >= y.data.length ? [x, y] : [y, x];
    // small broadcasts over big's trailing dims (here [O, I, 1, 1, 1] over [O, I, k, k, k])
    const rep = big.data.length / small.data.length, out = new Float32Array(big.data.length);
    for (let i = 0; i < out.length; i++) out[i] = big.data[i] * small.data[Math.floor(i / rep)];
    return { dims: big.dims, data: out };
  }
  throw new Error(`a weight made by ${n.op}`);
}

/** Posteriors of the model's output ([channels][X·Y·Z], 16-bit floats as a Float16Array) for the image x of `shape`
 *  (sides multiples of 2 to the U-Nets' depth). say(fraction) after each layer. */
export async function runUnetGpu(model: { tensors: Map<string, Tensor>; nodes: OnnxNode[] }, x: Float32Array,
  shape: [number, number, number], say: (f: number) => void): Promise<{ post: Posteriors; channels: number }> {
  const F16 = (globalThis as unknown as { Float16Array?: new (b: ArrayBuffer) => Posteriors }).Float16Array;
  if (!F16) throw new Error("this browser has no 16-bit float arrays (Float16Array)");
  const { steps, reals, free, out } = plan(model.nodes, model.tensors, "image", "post");
  const V0 = shape[0] * shape[1] * shape[2];
  const dimsOf = (level: number) => shape.map((d) => d >> level) as [number, number, number];
  const bytesOf = (id: number) => Math.ceil((reals[id].c * (V0 >> (3 * reals[id].level)) * 2) / 16) * 16;
  const need = Math.max(...reals.map((_, id) => bytesOf(id)), V0 * 4);
  const adapter = await gpuOf()?.requestAdapter();
  if (!adapter || !adapter.features.has("shader-f16")) throw new Error("this browser has no WebGPU with 16-bit floats");
  if (adapter.limits.maxStorageBufferBindingSize < need || adapter.limits.maxBufferSize < need)
    throw new Error(`the graphics chip takes buffers of ${Math.round(adapter.limits.maxStorageBufferBindingSize / 2 ** 20)} MB, this head needs ${Math.round(need / 2 ** 20)} MB`);
  const device: Gpu = await adapter.requestDevice({ requiredFeatures: ["shader-f16"],
    requiredLimits: { maxBufferSize: Math.max(need, 2 ** 28), maxStorageBufferBindingSize: Math.max(need, 2 ** 27) } });
  let lost = "";
  device.lost.then((i: { message: string }) => (lost = i.message || "the graphics chip stopped"));
  const bufs = new Map<number, Gpu>();
  const made: Gpu[] = [];
  const buffer = (size: number, usage: number) => {
    const b = device.createBuffer({ size: Math.max(16, Math.ceil(size / 16) * 16), usage });
    made.push(b);
    return b;
  };
  const upload = (a: Float32Array) => {
    const b = buffer(a.byteLength, U.STORAGE | U.COPY_DST);
    device.queue.writeBuffer(b, 0, a);
    return b;
  };
  // results freed go back here and are used again by the next one of their size: making and freeing a 236 MB buffer
  // a layer is what the graphics chip stopped on in an iPhone (the MR network keeps its two for the whole run)
  const spare = new Map<number, Gpu[]>();
  const result = (id: number) => {
    const n = bytesOf(id), b = spare.get(n)?.pop();
    if (b) return bufs.set(id, b);
    for (const list of spare.values()) for (const x of list) x.destroy();     // a size not kept: the others go
    spare.clear();
    bufs.set(id, buffer(n, U.STORAGE | U.COPY_SRC));
  };
  const pipes = new Map<string, Gpu>();
  const pipe = (code: string) => {
    if (!pipes.has(code)) pipes.set(code, device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code }), entryPoint: "main" } }));
    return pipes.get(code);
  };
  const uni = buffer(64, U.UNIFORM | U.COPY_DST);
  // one command per CHUNK voxels of the output grid, fewer when each costs `work` multiply-adds; head = the uniform's fields after base
  // count: the threads to run (default one per voxel)
  const run = async (code: string, bufsOf: Gpu[], d: [number, number, number], head: number[], tail: ArrayLike<number>, gy = 1, work = 1, count = d[0] * d[1] * d[2]) => {
    const chunk = Math.max(64, Math.min(CHUNK, Math.floor(WORK / work / 64) * 64));
    const p = pipe(code);
    const bg = device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: [uni, ...bufsOf].map((buffer, binding) => ({ binding, resource: { buffer } })) });
    const V = count;
    for (let base = 0, n = 0; base < V; base += chunk, n++) {
      // at most 16 commands waiting: an iPhone hung with ~200 of a layer queued (the MR network queues 32)
      if (n && n % 16 === 0) await device.queue.onSubmittedWorkDone();
      const u = new Uint32Array(16);
      u.set([d[0], d[1], d[2], base, ...head]);
      new Float32Array(u.buffer).set(tail, 4 + head.length);
      device.queue.writeBuffer(uni, 0, u);
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(p);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(Math.min(chunk, V - base) / 64), gy);
      pass.end();
      device.queue.submit([enc.finish()]);
    }
  };
  const ident = (c: number) => {
    const a = new Float32Array(c * 2);
    for (let i = 0; i < c; i++) a[2 * i] = 1;
    return a;
  };
  try {
    device.pushErrorScope("out-of-memory");
    device.pushErrorScope("validation");
    for (let k = 0; k < steps.length; k++) {
      const s = steps[k];
      if (s.op === "input") {
        const xb = upload(x);
        result(s.out);
        await run(TO_F16, [xb, bufs.get(s.out)], shape, [], []);
        await device.queue.onSubmittedWorkDone();
        xb.destroy();
      } else if (s.op === "conv") {
        const W = constValue(model.nodes, model.tensors, s.w).data, B = constValue(model.nodes, model.tensors, s.b).data;
        const cin = s.srcs.reduce((t, x) => t + x.c, 0), cout4 = Math.ceil(s.cout / 16) * 4, kk = s.k ** 3;
        const wt = new Float32Array(kk * cin * cout4 * 4);
        for (let o = 0; o < s.cout; o++) for (let c = 0; c < cin; c++) for (let t = 0; t < kk; t++) wt[(t * cin + c) * cout4 * 4 + o] = W[(o * cin + c) * kk + t];
        const bias = new Float32Array(cout4 * 4);
        bias.set(B);
        const aff = new Float32Array(cin * 2);
        let at = 0;
        for (const x of s.srcs) {
          aff.set(x.aff ?? ident(x.c), at * 2);
          at += x.c;
        }
        const wb = upload(wt), bb = upload(bias), ab = upload(aff);
        result(s.out);
        const [a0, a1 = a0] = s.srcs;
        await run(CONV, [bufs.get(a0.id), bufs.get(a1.id), wb, bb, ab, bufs.get(s.out)], dimsOf(reals[s.out].level),
          [s.k, cin, cout4, s.cout, s.elu ? 1 : 0, a0.c, a0.half ? 1 : 0, s.srcs.length > 1 ? a1.c : 0, a1.half ? 1 : 0], [], cout4 / 4, kk * cin * cout4 * 4);
        await device.queue.onSubmittedWorkDone();
        for (const b of [wb, bb, ab]) b.destroy();
      } else if (s.op === "pool") {
        const ab = upload(s.src.aff ?? ident(s.src.c));
        result(s.out);
        await run(POOL, [bufs.get(s.src.id), ab, bufs.get(s.out)], dimsOf(reals[s.out].level), [s.src.c], []);
        await device.queue.onSubmittedWorkDone();
        ab.destroy();
      } else if (s.op === "onehot") {
        result(s.out);
        await run(ONEHOT, [bufs.get(s.src), bufs.get(s.out)], dimsOf(reals[s.out].level), [s.c], [s.on, s.off]);
      } else {
        await run(SOFTMAX, [bufs.get(s.src)], dimsOf(reals[s.src].level), [s.c], []);
      }
      for (const id of free[k]) {
        const b = bufs.get(id);
        bufs.delete(id);
        if (!spare.has(bytesOf(id))) spare.set(bytesOf(id), []);
        spare.get(bytesOf(id))!.push(b);
      }
      if (lost) throw new Error(`the graphics chip stopped at layer ${k + 1} of ${steps.length} (${lost})`);
      say((k + 1) / steps.length);
    }
    // the posteriors back, one channel at a time (no second copy of them on the graphics chip)
    const c = reals[out].c, chan = V0 * 2, host = new ArrayBuffer(c * chan);
    const st = buffer(chan, U.MAP_READ | U.COPY_DST);
    for (let ch = 0; ch < c; ch++) {
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(bufs.get(out), ch * chan, st, 0, chan);
      device.queue.submit([enc.finish()]);
      await st.mapAsync(1);
      new Uint8Array(host, ch * chan, chan).set(new Uint8Array(st.getMappedRange(0, chan)));
      st.unmap();
    }
    for (const kind of ["validation", "out-of-memory"]) {
      const e = await device.popErrorScope();
      if (e) throw new Error(kind === "out-of-memory" ? `not enough memory (${e.message})` : e.message);
    }
    if (lost) throw new Error(`the graphics chip stopped (${lost})`);
    return { post: new F16(host), channels: c };
  } finally {
    for (const b of made) b.destroy();
    device.destroy();
  }
}
