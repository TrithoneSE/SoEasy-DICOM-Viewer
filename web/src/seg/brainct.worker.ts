/**
 * Brain worker: SynthSeg-robust 2.0 for a CT (then the posteriors → labels, brainpost.ts) or MeshNet for an MR (its
 * labels straight from the graph, brainmr.ts) with onnxruntime-web (processor, WebAssembly threads when the page is
 * cross-origin isolated), off the page's thread. One run per worker: the
 * page ends it afterwards, which gives back the ~3 GB of WebAssembly memory the network took.
 *
 * onnxruntime-web and the model are not part of the app's bundle: they are loaded from `base` (ctbrain/ of the site,
 * vite.config.ts), so a phone never downloads them.
 */
import { labelsFromPosteriors } from "./brainpost";

export interface BrainRequest {
  /** "ct": SynthSeg's posteriors on a box around the brain; "mr": MeshNet's labels on the 256³ conformed grid. */
  net: "ct" | "mr";
  x: Float32Array;
  shape: [number, number, number];
  base: string;
  threads: number;
  /** A box over the browser's memory: two overlapping pieces of `size` along `axis` (0 = R, 1 = A, 2 = S), their
   *  posteriors blended by the distance to the inner face (brainct.ts tilesFor). Null: the box at once. */
  tiles: { axis: number; size: number } | null;
}
export type BrainReply =
  | { type: "progress"; text: string; f?: number }
  | { type: "done"; labels: Uint8Array; netMs: number }
  | { type: "error"; message: string };

const ctx = self as unknown as {
  onmessage: (e: MessageEvent<BrainRequest>) => void;
  postMessage: (m: BrainReply, transfer?: Transferable[]) => void;
};
const say = (text: string, f?: number) => ctx.postMessage({ type: "progress", text, f });

interface Ort {
  env: { wasm: { wasmPaths: string; numThreads: number; proxy: boolean }; logLevel: string };
  Tensor: new (type: string, data: Float32Array, dims: number[]) => unknown;
  InferenceSession: { create(model: Uint8Array, options: object): Promise<Session> };
}
interface Session {
  run(feeds: Record<string, unknown>, fetches: string[]): Promise<Record<string, { data: Float32Array; dispose?: () => void }>>;
  release(): Promise<void>;
}

async function model(url: string, mb: boolean): Promise<Uint8Array> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`the model is not on this site (${r.status})`);
  const total = Number(r.headers.get("Content-Length")) || 0;
  if (!r.body || !total) return new Uint8Array(await r.arrayBuffer());
  const buf = new Uint8Array(total), reader = r.body.getReader();
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf.set(value, n);
    n += value.length;
    say(mb ? `Downloading the network (${Math.round(total / 2 ** 20)} MB, once)…` : "Downloading the network…", n / total);
  }
  return buf.subarray(0, n);
}

ctx.onmessage = async (e) => {
  const { net, x, shape, base, threads, tiles } = e.data;
  try {
    say("Loading the network…");
    const ort = (await import(/* @vite-ignore */ `${base}ort.wasm.min.mjs`)) as Ort;
    ort.env.wasm.wasmPaths = base;
    ort.env.wasm.numThreads = threads;
    ort.env.wasm.proxy = false;
    ort.env.logLevel = "error";
    const bytes = await model(`${base}${net === "mr" ? "mrbrain.onnx" : "model.onnx"}`, net === "ct");
    say("Preparing the network…");
    // no memory arena / pattern: a third less memory at the peak (4.8 -> 3.2 GB on an adult head, measured)
    const session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all",
      enableCpuMemArena: false, enableMemPattern: false, logSeverityLevel: 3 });
    const run = async (input: Float32Array, dims: [number, number, number]) =>
      (await session.run({ image: new ort.Tensor("float32", input, [1, 1, ...dims]) }, ["post"])).post.data;
    const what = `on the processor (${threads} thread${threads > 1 ? "s" : ""}`;
    const t = performance.now();
    if (net === "mr") {
      say(`Running the network ${what}, under a minute)…`);
      const out = await session.run({ image: new ort.Tensor("float32", x, [1, 1, ...shape]) }, ["labels"]);
      const labels = new Uint8Array(out.labels.data as unknown as Uint8Array);
      const netMs = performance.now() - t;
      await session.release();
      ctx.postMessage({ type: "done", labels, netMs }, [labels.buffer]);
      return;
    }
    let post: Float32Array;
    if (!tiles) {
      say(`Running the network ${what}, about a minute)…`);
      post = await run(x, shape);
    } else {
      const { axis, size } = tiles, n = shape[axis], V = shape[0] * shape[1] * shape[2];
      post = new Float32Array(33 * V);
      const wsum = new Float32Array(V);
      const starts = [0, n - size];
      for (let p = 0; p < 2; p++) {
        say(`Running the network ${what}, a large head: piece ${p + 1} of 2, about a minute each)…`);
        const s = starts[p], dims = [...shape] as [number, number, number];
        dims[axis] = size;
        const piece = new Float32Array(dims[0] * dims[1] * dims[2]);
        const at = (i: number, j: number, k: number) => (i * shape[1] + j) * shape[2] + k;
        const off = [0, 0, 0];
        off[axis] = s;
        let q = 0;
        for (let i = 0; i < dims[0]; i++) for (let j = 0; j < dims[1]; j++) for (let k = 0; k < dims[2]; k++) piece[q++] = x[at(i + off[0], j + off[1], k + off[2])];
        const pp = await run(piece, dims);
        // weight: distance to the piece's inner face (+0.5); a face on the box's edge does not count
        const w = new Float32Array(size);
        for (let d = 0; d < size; d++) w[d] = Math.min(s > 0 ? d + 0.5 : 1e3, s + size < n ? size - d - 0.5 : 1e3);
        const Vp = dims[0] * dims[1] * dims[2];
        q = 0;
        for (let i = 0; i < dims[0]; i++) for (let j = 0; j < dims[1]; j++) for (let k = 0; k < dims[2]; k++, q++) {
          const wv = w[axis === 0 ? i : axis === 1 ? j : k], v = at(i + off[0], j + off[1], k + off[2]);
          wsum[v] += wv;
          for (let c = 0; c < 33; c++) post[c * V + v] += pp[c * Vp + q] * wv;
        }
      }
      for (let c = 0; c < 33; c++) for (let v = 0; v < V; v++) post[c * V + v] /= wsum[v];
    }
    const netMs = performance.now() - t;
    await session.release();
    say("Keeping the connected structures…", 0);
    const labels = labelsFromPosteriors(post, shape, (f) => say("Keeping the connected structures…", f));
    ctx.postMessage({ type: "done", labels, netMs }, [labels.buffer]);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    ctx.postMessage({ type: "error", message: /memory|alloc|RangeError/i.test(msg) ? `not enough memory (${msg})` : msg });
  }
};
