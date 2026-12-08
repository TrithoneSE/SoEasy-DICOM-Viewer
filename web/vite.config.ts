import { execSync } from "node:child_process";
import { createHash } from "node:crypto";
import { createReadStream, existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { delimiter, join, relative, resolve, sep } from "node:path";
import { defineConfig, type Plugin } from "vite";

/** Content Security Policy of the built app: nothing may be fetched from, or sent to, another origin. */
const CSP = [
  "default-src 'self'",
  "script-src 'self' 'wasm-unsafe-eval'",
  "worker-src 'self'",
  "connect-src 'self'",
  "img-src 'self' data: blob:",
  "style-src 'self' 'unsafe-inline'",
  "object-src 'none'",
  "base-uri 'self'",
  "form-action 'self'",
].join("; ");

/** One version number for both apps: dcv/__init__.py. The build: commit (CI: GITHUB_SHA) and date. */
const VERSION = /__version__\s*=\s*"([^"]+)"/.exec(readFileSync(new URL("../dcv/__init__.py", import.meta.url), "utf-8"))?.[1] ?? "0";
function commit(): string {
  if (process.env.GITHUB_SHA) return process.env.GITHUB_SHA.slice(0, 7);
  try {
    return execSync("git rev-parse --short HEAD", { stdio: ["ignore", "pipe", "ignore"] }).toString().trim();
  } catch {
    return "local";
  }
}
const BUILD = `${commit()} · ${new Date().toISOString().slice(0, 10)}`;

function walk(dir: string): string[] {
  return readdirSync(dir).flatMap((n) => {
    const p = join(dir, n);
    return statSync(p).isDirectory() ? walk(p) : [p];
  });
}

/**
 * The brain networks at ctbrain/: the CT one (src/seg/brainct.ts; the desktop app's model, made by
 * tools/build_synthseg_model.py, without it the feature is left out), the MR one (src/seg/brainmr.ts; MeshNet, made by
 * tools/build_mindmap_onnx.py, in the repository) and onnxruntime-web's processor build. Not in the offline cache
 * (sw.js): only a computer that runs one downloads them (~75 MB with the CT model, ~15 MB without).
 */
const MODEL = new URL("../dcv/models/synthseg_robust_2.0.onnx", import.meta.url);
const HAS_CT_BRAIN = existsSync(MODEL);
const MR_MODEL = new URL("../dcv/models/brain_mindmap16.onnx", import.meta.url);
const HAS_MR_BRAIN = existsSync(MR_MODEL);
const ORT_DIST = new URL("./node_modules/onnxruntime-web/dist/", import.meta.url);
const ORT_VERSION = JSON.parse(readFileSync(new URL("./node_modules/onnxruntime-web/package.json", import.meta.url), "utf-8")).version;
const ORT_LICENSE = `onnxruntime-web ${ORT_VERSION} (github.com/microsoft/onnxruntime)

MIT License

Copyright (c) Microsoft Corporation

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
`;
const CT_BRAIN_FILES: Record<string, URL | string> = HAS_CT_BRAIN || HAS_MR_BRAIN ? {
  ...(HAS_CT_BRAIN ? {
    "model.onnx": MODEL,
    "SYNTHSEG_LICENSE.txt": new URL("../dcv/models/SYNTHSEG_LICENSE.txt", import.meta.url),
  } : {}),
  ...(HAS_MR_BRAIN ? {
    "mrbrain.onnx": MR_MODEL,
    "BRAIN_MODELS_LICENSE.txt": new URL("../dcv/models/BRAIN_MODELS_LICENSE.txt", import.meta.url),
  } : {}),
  "ONNXRUNTIME_LICENSE.txt": ORT_LICENSE,
  "ort.wasm.min.mjs": new URL("ort.wasm.min.mjs", ORT_DIST),
  "ort-wasm-simd-threaded.mjs": new URL("ort-wasm-simd-threaded.mjs", ORT_DIST),
  "ort-wasm-simd-threaded.wasm": new URL("ort-wasm-simd-threaded.wasm", ORT_DIST),
} : {};
const TYPES: Record<string, string> = { mjs: "text/javascript", wasm: "application/wasm", onnx: "application/octet-stream", txt: "text/plain; charset=utf-8" };

function ctBrain(): Plugin {
  return {
    name: "soeasy-ctbrain",
    configureServer(server) {
      server.middlewares.use("/ctbrain", (req, res, next) => {
        const name = new URL(req.url ?? "/", "http://x").pathname.slice(1);
        const src = CT_BRAIN_FILES[name];
        if (src === undefined) return next();
        res.setHeader("Content-Type", TYPES[name.split(".").pop()!] ?? "application/octet-stream");
        // onnxruntime's thread workers start from these files: they need the page's isolation too
        res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
        res.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
        if (typeof src === "string") res.end(src);
        else {
          res.setHeader("Content-Length", String(statSync(src).size));
          createReadStream(src).pipe(res);
        }
      });
    },
    generateBundle() {
      for (const [name, src] of Object.entries(CT_BRAIN_FILES)) {
        this.emitFile({ type: "asset", fileName: `ctbrain/${name}`, source: typeof src === "string" ? src : readFileSync(src) });
      }
    },
  };
}

/** Builds sw.js with the list of every file of the build, so the installed app works offline. */
function serviceWorker(): Plugin {
  let publicDir = "";
  return {
    name: "soeasy-sw",
    apply: "build",
    configResolved(c) {
      publicDir = c.publicDir;
    },
    transformIndexHtml() {
      return [{ tag: "meta", attrs: { "http-equiv": "Content-Security-Policy", content: CSP }, injectTo: "head-prepend" }];
    },
    generateBundle(_, bundle) {
      const pub = existsSync(publicDir) ? walk(publicDir).map((p) => relative(publicDir, p).split(sep).join("/")) : [];
      const files = [...new Set(["./", ...Object.keys(bundle), ...pub])]
        .filter((f) => f !== "sw.js" && f !== "version.json" && !f.startsWith("ctbrain/")).sort();
      const h = createHash("sha256");
      for (const f of files) {
        h.update(f);
        const out = bundle[f];
        if (out) h.update(out.type === "asset" ? out.source : out.code);
      }
      const version = h.digest("hex").slice(0, 12);
      // Online the page itself comes from the network (so the newest version opens at once), offline — or when the
      // network does not answer within a few seconds — from this cache. The app's other files have content hashes in
      // their names: cache first. A new sw.js installs the whole new version in the background for the next offline
      // start; the cached page is never replaced alone, so the offline copy is always one complete version.
      // Every answer gets the cross-origin isolation headers (GitHub Pages sends none): WebAssembly threads for the CT
      // brain network (src/seg/brainct.ts); everything the app loads is its own, so nothing else changes.
      const source = `// generated by vite.config.ts — offline cache of the app (never of patient data)
const CACHE = "soeasy-${version}";
const VERSION = ${JSON.stringify(`${VERSION} (${BUILD})`)};
const FILES = ${JSON.stringify(files)};
const NETWORK_WAIT_MS = 3500;
self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(FILES.map((f) => new Request(f, { cache: "reload" }))))
    .then(() => self.skipWaiting()));
});
function fromNetwork(url) {
  return new Promise((resolve, reject) => {
    const t = setTimeout(() => reject(new Error("slow network")), NETWORK_WAIT_MS);
    fetch(url, { cache: "no-cache", credentials: "same-origin" }).then((r) => {
      clearTimeout(t);
      r.ok ? resolve(r) : reject(new Error(String(r.status)));
    }, (err) => {
      clearTimeout(t);
      reject(err);
    });
  });
}
function isolated(r) {
  if (!r || r.type === "opaque" || r.type === "error" || r.status === 0) return r;
  const h = new Headers(r.headers);
  h.set("Cross-Origin-Opener-Policy", "same-origin");
  h.set("Cross-Origin-Embedder-Policy", "require-corp");
  return new Response(r.body, { status: r.status, statusText: r.statusText, headers: h });
}
self.addEventListener("activate", (e) => {
  e.waitUntil(caches.keys().then((keys) => Promise.all(keys.filter((k) => k.startsWith("soeasy-") && k !== CACHE)
    .map((k) => caches.delete(k)))).then(() => self.clients.claim()));
});
self.addEventListener("fetch", (e) => {
  const req = e.request;
  if (req.method !== "GET" || new URL(req.url).origin !== location.origin) return;
  if (req.mode === "navigate") {
    e.respondWith(fromNetwork(req.url).catch(() => caches.match("./", { ignoreSearch: true }).then((hit) => hit || fetch(req))).then(isolated));
    return;
  }
  if (new URL(req.url).pathname.endsWith("/version.json")) return;     // always the server's
  e.respondWith(caches.match(req, { ignoreSearch: true, ignoreVary: true }).then((hit) => hit || fetch(req).catch(() =>
    req.mode === "navigate" ? caches.match("./") : Response.error())).then(isolated));
});
`;
      this.emitFile({ type: "asset", fileName: "sw.js", source });
      this.emitFile({ type: "asset", fileName: "version.json", source: JSON.stringify({ version: VERSION, build: BUILD }) });
    },
  };
}

/**
 * Dev only: serve local test data at /__testdata so the app can be driven without the file picker. DCV_TESTDATA
 * lists folders or files separated by ";" (Windows) / ":"; `?testdata=<n>/<subpath>` opens entry n. Bound to
 * localhost by Vite; the data never leave the machine.
 */
function testData(): Plugin {
  const roots = (process.env.DCV_TESTDATA ?? "").split(delimiter).filter(Boolean).map((r) => resolve(r));
  return {
    name: "soeasy-testdata",
    apply: "serve",
    configureServer(server) {
      if (!roots.length) return;
      server.middlewares.use("/__testdata", (req, res) => {
        const url = new URL(req.url ?? "/", "http://x");
        const [i, ...rest] = (url.searchParams.get("path") ?? "").split("/");
        const root = roots[Number(i)];
        const p = root && resolve(root, rest.join("/"));
        if (!p || !p.startsWith(root)) {
          res.statusCode = 403;
          res.end();
          return;
        }
        if (url.pathname === "/list") {
          const files = statSync(p).isDirectory() ? walk(p) : [p];
          res.setHeader("Content-Type", "application/json");
          res.end(JSON.stringify(files.map((f) => [i, ...relative(root, f).split(sep)].filter(Boolean).join("/"))));
        } else {
          res.setHeader("Content-Type", "application/octet-stream");
          createReadStream(p).on("error", () => {                 // a missing file: 404, the server stays up
            res.statusCode = 404;
            res.end();
          }).pipe(res);
        }
      });
    },
  };
}

export default defineConfig({
  base: "./",
  define: { __APP_VERSION__: JSON.stringify(VERSION), __APP_BUILD__: JSON.stringify(BUILD), __CT_BRAIN__: JSON.stringify(HAS_CT_BRAIN),
    __MR_BRAIN__: JSON.stringify(HAS_MR_BRAIN) },
  plugins: [ctBrain(), serviceWorker(), testData()],
  worker: { format: "es" },
  optimizeDeps: {
    include: [
      "dicom-parser",
      "jpeg-lossless-decoder-js",
      "@cornerstonejs/codec-charls/decodewasmjs",
      "@cornerstonejs/codec-openjpeg/decodewasmjs",
      "@cornerstonejs/codec-libjpeg-turbo-8bit/decodewasmjs",
    ],
  },
  server: {
    // cross-origin isolation in dev, so performance.measureUserAgentSpecificMemory() can report memory use
    headers: { "Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Embedder-Policy": "require-corp" },
  },
  preview: { headers: { "Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Embedder-Policy": "require-corp" } },
  build: { target: "es2022", chunkSizeWarningLimit: 2000 },
  test: { environment: "node", include: ["tests/**/*.test.ts"] },
} as Parameters<typeof defineConfig>[0]);
