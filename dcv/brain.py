"""Brain structures of an MR head (white matter, cortex, ventricles, deep grey nuclei, cerebellum, brain stem) by a small
neural network, run here with onnxruntime on the processor (dcv/models/brain_mindmap16.onnx, made from the same
weights by tools/build_mindmap_onnx.py: ~25 s in all for a 192 x 256 x 256 MPRAGE on a 4-core PC; the labels the numpy
run's in 99.98 % of the brain), or with numpy where onnxruntime is missing or fails (~50 s there): no upload.

The network is MeshNet "MindMap" of brainchop (neuroneural/brainchop-models, model16chan18cls / model24chan18cls, MIT
licence, weights by Sergey Plis; see dcv/models/BRAIN_MODELS_LICENSE.txt): 13 dilated 3 × 3 × 3 convolutions (dilations
1 3 5 7 13 19 31 19 13 7 5 3 1, a receptive field of the whole 256 mm cube), each followed by a per-channel GroupNorm with
learned scale / shift and GELU, then a 1 × 1 classifier into 18 classes. Trained on SynthSeg-style synthetic images, so
it is not tied to one contrast; it knows healthy anatomy only: a tumour gets the label of what it looks like (the 3D
window lets a seed segment take its voxels back).

Pipeline as brainchop-core (src/conform.c, src/meshnet_cpu.c, model_meta.json):
  * intensities 0..255: from the minimum (0 when few are negative) to where the top 2 % of the non-zero voxels begin;
  * conform: 256³ at 1 mm, axes Left, Inferior, Anterior (FreeSurfer's LIA), the series' centre voxel (n / 2) on 128,
    trilinear, outside the series 0;
  * normalise by the 5th / 95th percentile of all 256³ voxels (rank), no clamp;
  * argmax of the logits; labels back on the series by nearest neighbour.
"""
import os
import numpy as np

N = 256
DILATIONS = (1, 3, 5, 7, 13, 19, 31, 19, 13, 7, 5, 3, 1)
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
DEFAULT_MODEL = "brain_mindmap16.npz"
ONNX_MODEL = "brain_mindmap16.onnx"

# class -> name (brainchop colormap.json order)
CLASSES = ["Unknown", "Cerebral white matter", "Cerebral cortex", "Lateral ventricle", "Inferior lateral ventricle",
           "Cerebellum white matter", "Cerebellum cortex", "Thalamus", "Caudate", "Putamen", "Pallidum", "3rd ventricle",
           "4th ventricle", "Brain stem", "Hippocampus", "Amygdala", "Accumbens area", "Ventral DC"]

# the structures shown as segments: name, classes, colour (0..1), opacity (the outer ones see-through, so the inner show)
STRUCTURES = [
    ("Cortex (grey matter)", (2,), (0.80, 0.45, 0.45), 0.2),
    ("White matter", (1,), (0.93, 0.93, 0.90), 0.2),
    ("Ventricles", (3, 4, 11, 12), (0.25, 0.55, 1.00), 1.0),
    ("Thalamus", (7,), (0.10, 0.65, 0.25), 1.0),
    ("Caudate", (8,), (0.48, 0.73, 0.86), 1.0),
    ("Putamen + pallidum", (9, 10), (0.90, 0.30, 0.70), 1.0),
    ("Hippocampus + amygdala", (14, 15), (0.90, 0.85, 0.15), 1.0),
    ("Accumbens + ventral DC", (16, 17), (0.80, 0.55, 0.20), 1.0),
    ("Cerebellum", (5, 6), (0.95, 0.65, 0.25), 0.6),
    ("Brain stem", (13,), (0.55, 0.65, 0.72), 0.8),
]
NOT_BRAIN_SERIES = {"tof", "pc", "fused", "mip", "dwi", "angio"}     # mr.sequence_kind values the network is not for
MIN_BRAIN_ML = 400.0           # less white matter + cortex than this: no head in the series (or a slab of one)


def suitable(vol, kind):
    """Worth offering: an MR volume (not an angiography, a diffusion or a projection) covering at least 100 mm on two
    axes and 30 mm on the third, i.e. a head or most of one."""
    if vol.modality != "MR" or kind in NOT_BRAIN_SERIES or min(vol.shape) < 16:
        return False
    ext = sorted(float(n * s) for n, s in zip(vol.shape, vol.spacing))
    return ext[0] >= 30 and ext[1] >= 100


def structure_index(labels):
    """Labels (CLASSES) -> structure number per voxel (1 .. len(STRUCTURES), 0 none)."""
    lut = np.zeros(256, np.uint8)
    for k, (_, classes, _, _) in enumerate(STRUCTURES, 1):
        lut[list(classes)] = k
    return lut[labels]


def brain_ml(idx, spacing):
    """White matter + cortex volume (ml): how much brain the network found."""
    k = [i for i, s in enumerate(STRUCTURES, 1) if s[1] in ((1,), (2,))]
    return float(np.isin(idx, k).sum()) * float(np.prod(spacing)) / 1000.0


def resample_index(src, idx, dst):
    """Structure numbers of series src (idx, src's grid) on series dst's grid by patient coordinates, nearest neighbour
    (0 outside src): the brain of a T1 in the 3D of the study's arteries + veins."""
    out = np.zeros(dst.shape, np.uint8)
    nz, ny, nx = idx.shape
    yy, xx = np.mgrid[0:dst.shape[1], 0:dst.shape[2]]
    for z in range(dst.shape[0]):
        q = np.rint(src.world_to_index(dst.index_to_world(np.stack([np.full(yy.shape, z), yy, xx], -1)))).astype(np.int32)
        i, j, k = q[..., 0], q[..., 1], q[..., 2]
        ok = (i >= 0) & (i < nz) & (j >= 0) & (j < ny) & (k >= 0) & (k < nx)
        out[z][ok] = idx[i[ok], j[ok], k[ok]]
    return out


def structure_masks(idx, taken=()):
    """Per structure (number k, full-size bool mask): idx == k without the voxels of `taken`, segments that are not
    brain structures (a tumour grown from a seed, ...) as (sub, offset) boxes: they keep their voxels."""
    other = None
    if taken:
        other = np.zeros(idx.shape, bool)
        for sub, (z0, y0, x0) in taken:
            dz, dy, dx = sub.shape
            other[z0:z0 + dz, y0:y0 + dy, x0:x0 + dx] |= sub.astype(bool)
    for k in range(1, len(STRUCTURES) + 1):
        m = idx == k
        if other is not None:
            m &= ~other
        yield k, m


# patient (LPS) directions of the conformed axes: i -> Left, j -> Inferior, k -> Anterior
CONFORM_AXES = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]])


def load_model(path=None):
    """Weights: list of (W [o, c, 3, 3, 3], gamma [o], beta [o]) per layer and the classifier (W [k, c], b [k])."""
    z = np.load(path or os.path.join(MODEL_DIR, DEFAULT_MODEL))
    layers = [(z[f"w{i}"].astype(np.float32), z[f"g{i}"].astype(np.float32), z[f"b{i}"].astype(np.float32))
              for i in range(len(DILATIONS))]
    return layers, (z["wc"].astype(np.float32).reshape(z["wc"].shape[0], -1), z["bc"].astype(np.float32))


# --------------------------------------------------------------------------- conform and back
def scale_255(data):
    """The series' values on 0..255 (brainchop-core scale_intensity): the top 2 % of the non-zero voxels saturate."""
    d = np.asarray(data, np.float32)
    lo, hi = float(d.min()), float(d.max())
    if lo < 0 and (d < 0).mean() < 0.02:
        lo = 0.0
    nz = int(np.count_nonzero(d))
    if hi > lo and nz:
        hist, edges = np.histogram(d, bins=1000, range=(lo, hi))
        cum = np.cumsum(hist)
        nth = d.size - int(0.02 * nz)
        idx = int(np.searchsorted(cum, nth))
        hi = float(edges[min(idx, 999)])
    scale = 255.0 / (hi - lo) if hi > lo else 1.0
    return np.clip((d - lo) * scale, 0, 255)


def conform_affine(vol):
    """(origin, axes): conformed voxel (i, j, k) at origin + i·axes[0] + j·axes[1] + k·axes[2] (LPS mm)."""
    centre = vol.index_to_world(np.array([s / 2.0 for s in vol.shape]))
    return centre - 128.0 * CONFORM_AXES.sum(0), CONFORM_AXES


def conform(vol, data255=None):
    """The series on the 256³ LIA grid (float32 0..255; outside the series 0)."""
    from .mr import _trilinear
    d = scale_255(vol.data) if data255 is None else data255
    o, ax = conform_affine(vol)
    out = np.zeros((N, N, N), np.float32)
    jj, kk = np.mgrid[0:N, 0:N].astype(np.float32)
    nz, ny, nx = d.shape
    for i in range(N):
        w = o + i * ax[0] + jj[..., None] * ax[1] + kk[..., None] * ax[2]
        q = vol.world_to_index(w)
        qz, qy, qx = q[..., 0], q[..., 1], q[..., 2]
        ok = (qz > -0.5) & (qz < nz - 0.5) & (qy > -0.5) & (qy < ny - 0.5) & (qx > -0.5) & (qx < nx - 0.5)
        if ok.any():
            out[i][ok] = _trilinear(d, qz[ok], qy[ok], qx[ok])
    return np.rint(out)                       # brainchop feeds uint8 voxels


def labels_to_series(vol, lab):
    """Conformed labels (256³ uint8) on the series' grid, nearest neighbour."""
    o, ax = conform_affine(vol)
    inv = np.linalg.inv(ax.T)                 # LPS offset -> (i, j, k)
    nz, ny, nx = vol.shape
    out = np.zeros(vol.shape, np.uint8)
    yy, xx = np.mgrid[0:ny, 0:nx]
    for z in range(nz):
        w = vol.index_to_world(np.stack([np.full(yy.shape, z), yy, xx], -1))
        ijk = np.rint((w - o) @ inv.T).astype(np.int32)
        i, j, k = ijk[..., 0], ijk[..., 1], ijk[..., 2]
        ok = (i >= 0) & (i < N) & (j >= 0) & (j < N) & (k >= 0) & (k < N)
        out[z][ok] = lab[i[ok], j[ok], k[ok]]
    return out


def normalise(c):
    """(c - q5) / (q95 - q5) over all voxels by rank (brainchop-core mn_normalize; no clamp)."""
    v = np.clip(np.rint(c), 0, 255).astype(np.uint8)
    cum = np.cumsum(np.bincount(v.ravel(), minlength=256))
    n = v.size

    def q(p, upper):
        r = int(np.ceil(n * p)) - 1 if upper else int(np.floor(n * p))
        return int(np.searchsorted(cum, max(r, 0) + 1))
    low, high = q(0.05, False), q(0.95, True)
    if high <= low:
        nzv = v[v > 0]
        if nzv.size:
            s = np.sort(nzv)
            low, high = int(s[int(np.floor(s.size * 0.05))]), int(s[max(int(np.ceil(s.size * 0.95)) - 1, 0)])
    den = float(high - low) if high > low else 1.0
    return (v.astype(np.float32) - low) / den


# --------------------------------------------------------------------------- the network
def _gelu(x):
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


TILE = 8          # lines of one matrix product: its 9 × c × 8 × 256 floats stay in the processor's cache


def _conv_rows(src, dst, w, d, r0, r1):
    """dst[:, r0:r1] = dilated 3 × 3 × 3 convolution of src [c, n0, n1, n2] (zero outside), one output row (axis 0) at a
    time: per kernel plane its 9 taps side by side (im2col) over 8 lines, one matrix product each. Returns the per-channel
    sum and sum of squares of what it wrote (for the GroupNorm)."""
    c, n0, n1, n2 = src.shape
    o = w.shape[0]
    wa = [np.ascontiguousarray(w[:, :, a].transpose(0, 2, 3, 1).reshape(o, 9 * c)) for a in range(3)]
    s1 = np.zeros(o)
    s2 = np.zeros(o)
    X = np.empty((9 * c, TILE, n2), np.float32)
    acc = np.empty((o, n1, n2), np.float32)
    for i in range(r0, r1):
        acc.fill(0)
        for a in range(3):
            si = i + (a - 1) * d
            if not 0 <= si < n0:
                continue
            blk = src[:, si].astype(np.float32)
            for ya in range(0, n1, TILE):
                yb = min(ya + TILE, n1)
                Xv = X[:, :yb - ya]
                Xv.fill(0)
                for b in range(3):
                    db = (b - 1) * d
                    y0, y1 = max(ya + db, 0), min(yb + db, n1)
                    if y0 >= y1:
                        continue
                    for e in range(3):
                        de = (e - 1) * d
                        x0, x1 = max(de, 0), min(n2 + de, n2)
                        if x0 >= x1:
                            continue
                        t = b * 3 + e
                        Xv[t * c:(t + 1) * c, y0 - db - ya:y1 - db - ya, x0 - de:x1 - de] = blk[:, y0:y1, x0:x1]
                acc[:, ya:yb] += (wa[a] @ Xv.reshape(9 * c, -1)).reshape(o, yb - ya, n2)
        dst[:, i] = acc
        f = acc.reshape(o, -1)
        s1 += f.sum(1, dtype=np.float64)
        s2 += np.einsum("ij,ij->i", f, f, dtype=np.float64)
    return s1, s2


def _act_rows(buf, scale, shift, r0, r1):
    """GroupNorm (as scale / shift) and GELU, in place, without temporaries beyond one row (2.6 × faster)."""
    sc, sh = scale[:, None, None], shift[:, None, None]
    for i in range(r0, r1):
        v = buf[:, i].astype(np.float32)
        v *= sc
        v += sh
        u = v * v
        u *= v
        u *= 0.044715
        u += v
        u *= 0.7978845608028654
        np.tanh(u, out=u)
        u += 1.0
        u *= v
        u *= 0.5
        buf[:, i] = u


def _classify_rows(buf, wc, bc, lab, r0, r1):
    for i in range(r0, r1):
        logits = np.tensordot(wc, buf[:, i].astype(np.float32), axes=(1, 0)) + bc[:, None, None]
        lab[i] = np.argmax(logits, axis=0)


# ---- worker processes: the buffers in shared memory, the rows split between them (numpy holds the GIL too often for
# ---- threads to help: 8 threads ran a layer only 1.3 × faster than one)
_SHM = {}


def _attach(name, shape, dtype):
    from multiprocessing import shared_memory
    if name not in _SHM:
        _SHM[name] = shared_memory.SharedMemory(name=name)
    return np.ndarray(shape, dtype, buffer=_SHM[name].buf)


def _job(job):
    kind = job[0]
    if kind == "conv":
        _, (sn, ss), (dn, ds), w, d, r0, r1 = job
        return _conv_rows(_attach(sn, ss, np.float16), _attach(dn, ds, np.float16), w, d, r0, r1)
    if kind == "act":
        _, (bn, bs), scale, shift, r0, r1 = job
        _act_rows(_attach(bn, bs, np.float16), scale, shift, r0, r1)
    elif kind == "classify":
        _, (bn, bs), wc, bc, (ln, ls), r0, r1 = job
        _classify_rows(_attach(bn, bs, np.float16), wc, bc, _attach(ln, ls, np.uint8), r0, r1)
    return None


class _Local:
    """The same jobs in this process (no worker processes): slower, but always there."""
    def map(self, fn, jobs):
        return [fn(j) for j in jobs]


def _pool(n):
    import multiprocessing as mp
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # the workers start with it: one thread each
    try:
        return mp.get_context("spawn").Pool(n)
    except Exception:  # noqa: BLE001
        return None


def run(x, model=None, progress=None, processes=None, rows=4):
    """Labels (uint8, x's shape) of a normalised conformed volume x [n0, n1, n2]. progress(done, total) per layer.
    Activations float16 in shared memory (2 × channels × 256³ × 2 bytes: 1 GB for 16 channels)."""
    from multiprocessing import shared_memory
    layers, (wc, bc) = model or load_model()
    processes = processes or max(1, min(8, (os.cpu_count() or 2)))
    ch = max(w.shape[0] for w, _, _ in layers)
    size = int(np.prod(x.shape))
    bufs = [shared_memory.SharedMemory(create=True, size=ch * size * 2) for _ in range(2)]
    labm = shared_memory.SharedMemory(create=True, size=size)
    pool = _pool(processes) if processes > 1 else None
    runner = pool or _Local()
    if pool is None:                                        # this process: attach to its own buffers
        for m in bufs + [labm]:
            _SHM[m.name] = m
    try:
        n0 = x.shape[0]
        spans = [(i, min(i + rows, n0)) for i in range(0, n0, rows)]
        src = (bufs[0].name, (1,) + x.shape)
        np.ndarray(src[1], np.float16, buffer=bufs[0].buf)[0] = x
        total = len(DILATIONS) + 1
        for li, ((w, g, b), d) in enumerate(zip(layers, DILATIONS)):
            dst = (bufs[(li + 1) % 2].name, (w.shape[0],) + x.shape)
            s1 = np.zeros(w.shape[0])
            s2 = np.zeros(w.shape[0])
            for m1, m2 in runner.map(_job, [("conv", src, dst, w, d, r0, r1) for r0, r1 in spans]):
                s1 += m1
                s2 += m2
            mean = s1 / size
            inv = 1.0 / np.sqrt(np.maximum(s2 / size - mean * mean, 0.0) + 1e-5)
            scale = (g * inv).astype(np.float32)
            shift = (b - g * inv * mean).astype(np.float32)
            runner.map(_job, [("act", dst, scale, shift, r0, r1) for r0, r1 in spans])
            src = dst
            if progress is not None:
                progress(li + 1, total)
        lab = (labm.name, x.shape)
        runner.map(_job, [("classify", src, wc, bc, lab, r0, r1) for r0, r1 in spans])
        out = np.ndarray(x.shape, np.uint8, buffer=labm.buf).copy()
        if progress is not None:
            progress(total, total)
        return out
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()
        for m in bufs + [labm]:
            _SHM.pop(m.name, None)
            m.close()
            m.unlink()


def onnx_path():
    return os.path.join(MODEL_DIR, ONNX_MODEL)


def onnx_available():
    """The network can run with onnxruntime here (it and the model are installed)."""
    import importlib.util
    return importlib.util.find_spec("onnxruntime") is not None and os.path.isfile(onnx_path())


def run_onnx(x, threads=None):
    """Labels (uint8, x's shape) of a normalised conformed volume x with onnxruntime on the processor. The graph has
    the argmax in it; its GroupNorm statistics are taken 256 values at a time (see tools/build_mindmap_onnx.py).
    No memory arena: the ~3 GB of activations go back when it returns."""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = False
    so.log_severity_level = 3
    # every logical processor: 19 s on a 4-core / 8-thread PC, 24 s with onnxruntime's default (the physical cores)
    so.intra_op_num_threads = threads or os.cpu_count() or 1
    session = ort.InferenceSession(onnx_path(), so, providers=["CPUExecutionProvider"])
    try:
        return session.run(["labels"], {"image": np.ascontiguousarray(x, np.float32)[None, None]})[0][0]
    finally:
        del session


def segment(vol, model=None, progress=None, processes=None):
    """Brain labels (CLASSES) on the series' grid. progress(text) between the steps and per layer. With onnxruntime
    (and no model of its own given) the ONNX network runs, else the numpy one."""
    say = progress or (lambda _t: None)
    say("Putting the series on the network's 1 mm grid...")
    x = normalise(conform(vol))
    lab = None
    if model is None and onnx_available():
        say("Running the network on the processor (about 20 s)...")
        try:
            lab = run_onnx(x)
        except Exception:  # noqa: BLE001 - onnxruntime's errors (out of memory...): the numpy network still runs
            lab = None
    if lab is None:
        lab = run(x, model, lambda d, t: say(f"Running the network: step {d} of {t}..."), processes)
    say("Putting the labels back on the series...")
    del x
    return labels_to_series(vol, lab)
