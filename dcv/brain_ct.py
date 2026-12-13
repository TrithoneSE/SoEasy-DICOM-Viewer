"""Brain structures of a CT head (white matter, cortex, ventricles, deep grey nuclei, cerebellum, brain stem) by
SynthSeg-robust 2.0, run with onnxruntime: on the graphics card where there is one (DirectML), else on the processor.
No upload. Experimental.

The networks are SynthSeg-robust 2.0 (B. Billot et al., "Robust machine learning segmentation for large-scale analysis
of heterogeneous clinical brain MRI datasets", PNAS 2023; github.com/BBillot/SynthSeg, Apache-2.0; see
dcv/models/SYNTHSEG_LICENSE.txt). Trained on synthetic images of any contrast, so they work on CT too (as its CT mode).
Three U-Nets in a row: a first segmentation into 5 groups, a denoiser of it, and the final 33 labels from the image and
the denoised groups. tools/build_synthseg_model.py makes dcv/models/synthseg_robust_2.0.onnx from the official
weights (not in the repository: too large; the release build makes it).

Pipeline (FreeSurfer mri_synthseg --robust --ct):
  * a 1 mm grid, axes Right, Anterior, Superior, over a box around the brain (soft tissue 15..60 HU, 2 mm block
    means, eroded, its largest piece, 10 mm around it; sides multiples of 32): half the head's voxels, a quarter of the
    time, and it fits a 4 GB graphics card;
  * clip to 0..80 HU, scale to 0..1;
  * the three networks; posteriors kept only in the largest connected piece of the brain and of each structure;
  * argmax, labels back on the series by nearest neighbour.

Tested on 23 adult head CTs (GE, Siemens, Hitachi, Toshiba): 16 right, 4 usable with errors (large lesions, a
craniotomy), 3 wrong (two noisy 2.5 mm Hitachi scans, a Toshiba FC68 one with a noisy posterior fossa). quality()
flags those: they lose the brain stem or the cerebellum. About 15-20 s on a GTX 1650, 30-40 s on 8 processor cores.
Trained on adult brains: a child's are less reliable.
"""
import os
import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
MODEL = "synthseg_robust_2.0.onnx"

# the network's output channels (sorted FreeSurfer labels) -> brain.CLASSES numbers (CSF, 24, -> 0)
FS_LABELS = [0, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 24, 26, 28, 41, 42, 43, 44, 46, 47, 49, 50, 51,
             52, 53, 54, 58, 60]
_FS_TO_CLASS = {0: 0, 2: 1, 41: 1, 3: 2, 42: 2, 4: 3, 43: 3, 5: 4, 44: 4, 7: 5, 46: 5, 8: 6, 47: 6, 10: 7, 49: 7, 11: 8,
                50: 8, 12: 9, 51: 9, 13: 10, 52: 10, 14: 11, 15: 12, 16: 13, 17: 14, 53: 14, 18: 15, 54: 15, 24: 0,
                26: 16, 58: 16, 28: 17, 60: 17}
CH_TO_CLASS = np.array([_FS_TO_CLASS[v] for v in FS_LABELS], np.uint8)
# topological classes of mri_synthseg (left and right apart): the largest piece of each is kept
TOPOLOGY = np.array([0, 4, 4, 4, 4, 5, 5, 6, 7, 8, 9, 1, 2, 3, 10, 11, 0, 12, 13, 14, 14, 14, 14, 15, 15, 16, 17, 18,
                     19, 20, 21, 22, 23])

AXES = np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])   # grid axes R, A, S in patient LPS
BRAIN_HU = (15.0, 60.0)
MARGIN_MM = 10.0
MIN_STEM_ML = 5.0           # less brain stem, or less cerebellar cortex, than this: a failed segmentation
MIN_CEREBELLUM_ML = 50.0

_session = {}


def model_path():
    return os.path.join(MODEL_DIR, MODEL)


def available():
    """(True, '') when the network can run here, else (False, why)."""
    import importlib.util
    if importlib.util.find_spec("onnxruntime") is None:
        return False, "onnxruntime is not installed (pip install onnxruntime-directml, or onnxruntime)."
    if not os.path.isfile(model_path()):
        return False, ("The CT brain model is not installed: run tools/build_synthseg_model.py (it downloads "
                       "SynthSeg's official weights and converts them), or use the installer.")
    return True, ""


def suitable(vol):
    """Worth offering: a CT covering at least 100 mm on two axes and 60 mm on the third (a head or most of one)."""
    if vol.modality != "CT" or min(vol.shape) < 16:
        return False
    ext = sorted(float(n * s) for n, s in zip(vol.shape, vol.spacing))
    return ext[0] >= 60 and ext[1] >= 100


def _block_mean(d, st):
    n = [d.shape[a] // st[a] * st[a] for a in range(3)]
    return d[:n[0], :n[1], :n[2]].reshape(n[0] // st[0], st[0], n[1] // st[1], st[1], n[2] // st[2], st[2]).mean(
        (1, 3, 5), dtype=np.float32)


def brain_box(vol):
    """(origin (patient LPS), shape) of the 1 mm R / A / S grid around the brain; None when no brain-sized piece of
    soft tissue is found."""
    from .segment import box_dilate, box_erode, label_regions
    st = [max(1, int(round(2.0 / s))) for s in vol.spacing]
    sub = _block_mean(vol.data, st)                    # the noise averaged away
    sp = np.array(vol.spacing) * st
    m = (sub >= BRAIN_HU[0]) & (sub <= BRAIN_HU[1])
    r = tuple(max(1, int(round(4.0 / s))) for s in sp)
    core = box_erode(m, r)
    if not core.any():
        return None
    big = box_dilate(label_regions(core, tuple(sp)) == 1, r) & m
    p = np.argwhere(big)[::7] * np.array(st) + (np.array(st) - 1) / 2
    w = vol.index_to_world(p.astype(float))
    lo, hi = w.min(0) - MARGIN_MM, w.max(0) + MARGIN_MM
    ext = hi - lo
    if (ext < 100).any() or (ext > 240).any():
        return None
    shape = np.array([max(128, int(np.ceil(e / 32) * 32)) for e in ext])
    extra = shape - ext
    origin = np.array([hi[0] + extra[0] / 2, hi[1] + extra[1] / 2, lo[2] - extra[2] / 2])
    return origin, shape


def resample(vol, origin, shape):
    """Trilinear HU on the grid (x = R, y = A, z = S), -1000 outside the series."""
    from .mr import _trilinear
    X, Y, Z = (int(s) for s in shape)
    out = np.empty((X, Y, Z), np.float32)
    jj, kk = np.mgrid[0:Y, 0:Z].astype(np.float32)
    d = vol.data if vol.data.dtype == np.float32 else vol.data.astype(np.float32)
    nz, ny, nx = d.shape
    for i in range(X):
        w = origin + i * AXES[0] + jj[..., None] * AXES[1] + kk[..., None] * AXES[2]
        q = vol.world_to_index(w)
        qz, qy, qx = q[..., 0], q[..., 1], q[..., 2]
        ok = (qz > -0.5) & (qz < nz - 0.5) & (qy > -0.5) & (qy < ny - 0.5) & (qx > -0.5) & (qx < nx - 0.5)
        o = np.full(jj.shape, -1000.0, np.float32)
        o[ok] = _trilinear(d, qz[ok], qy[ok], qx[ok])
        out[i] = o
    return out


def _new_session(gpu):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3
    if gpu:
        so.enable_mem_pattern = False                  # DirectML's requirements
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        return ort.InferenceSession(model_path(), so, providers=["DmlExecutionProvider", "CPUExecutionProvider"])
    return ort.InferenceSession(model_path(), so, providers=["CPUExecutionProvider"])


def _session_for(gpu):
    if gpu not in _session:
        _session[gpu] = _new_session(gpu)
    return _session[gpu]


def has_gpu():
    try:
        import onnxruntime as ort
        return "DmlExecutionProvider" in ort.get_available_providers()
    except ImportError:
        return False


def run(x, say=lambda _t: None):
    """Posteriors [33, X, Y, Z] (the network's order: each channel in one piece) of the image x [X, Y, Z] (0..1): on the graphics card, else (none, or it fails, e.g.
    out of memory) on the processor."""
    feed = {"image": x[None, None]}
    if has_gpu():
        try:
            say("Running the networks on the graphics card...")
            return _session_for(True).run(["post"], feed)[0][0]
        except Exception:  # noqa: BLE001 - DirectML errors are RuntimeExceptions of onnxruntime
            _session.pop(True, None)
    say("Running the networks on the processor (about half a minute)...")
    return _session_for(False).run(["post"], feed)[0][0]


def _largest(mask):
    """Its largest connected piece, labelled only over its bounding box (most structures are small)."""
    from .segment import label_regions
    if not mask.any():
        return mask
    box = tuple(slice(i[0], i[-1] + 1) for i in (np.flatnonzero(mask.any(tuple(b for b in range(3) if b != a)))
                                                  for a in range(3)))
    out = np.zeros_like(mask)
    out[box] = label_regions(np.ascontiguousarray(mask[box]), (1.0, 1.0, 1.0)) == 1
    return out


def postprocess(p):
    """mri_synthseg's: posteriors [33, X, Y, Z] only in the largest piece of the brain, then of each topological
    class (in place)."""
    p[1:] *= _largest(p[1:].sum(0) > 0.25)
    for tc in np.unique(TOPOLOGY)[1:]:
        idx = np.where(TOPOLOGY == tc)[0]
        p[idx] *= _largest((p[idx] > 0.25).any(0))
    return p


def to_series(lab, origin, shape, vol):
    """Labels of the grid back on the series' voxels (nearest), only over the grid's box."""
    inv = np.linalg.inv(AXES.T)
    w0 = vol.index_to_world(np.zeros((1, 3)))[0]
    steps = [(vol.index_to_world(np.eye(3)[a][None])[0] - w0) @ inv.T for a in range(3)]
    g0 = (w0 - origin) @ inv.T                              # grid ijk = g0 + z * steps[0] + y * steps[1] + x * steps[2]
    M = np.stack(steps, 1)
    corners = np.array([[i, j, k] for i in (0, shape[0]) for j in (0, shape[1]) for k in (0, shape[2])], float)
    idx = (corners - g0) @ np.linalg.inv(M).T
    lo = np.clip(np.floor(idx.min(0)).astype(int), 0, None)
    hi = np.minimum(np.ceil(idx.max(0)).astype(int) + 1, vol.shape)
    out = np.zeros(vol.shape, np.uint8)
    if (hi <= lo).any():
        return out
    yy, xx = np.mgrid[lo[1]:hi[1], lo[2]:hi[2]].astype(np.float32)
    base = g0[None, None] + yy[..., None] * steps[1] + xx[..., None] * steps[2]
    for z in range(lo[0], hi[0]):
        ijk = np.rint(base + z * steps[0]).astype(np.int32)
        i, j, k = ijk[..., 0], ijk[..., 1], ijk[..., 2]
        ok = (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1]) & (k >= 0) & (k < shape[2])
        sl = out[z, lo[1]:hi[1], lo[2]:hi[2]]
        sl[ok] = lab[i[ok], j[ok], k[ok]]
    return out


def segment(vol, progress=None):
    """Brain labels (brain.CLASSES) on the series' grid; all 0 when no brain is found."""
    say = progress or (lambda _t: None)
    say("Finding the brain...")
    box = brain_box(vol)
    if box is None:
        return np.zeros(vol.shape, np.uint8)
    origin, shape = box
    say("Putting it on the networks' 1 mm grid...")
    x = np.clip(resample(vol, origin, shape), 0.0, 80.0)
    x *= np.float32(1.0 / 80.0)
    p = run(x, say)
    del x
    say("Keeping the connected structures...")
    lab = CH_TO_CLASS[postprocess(p).argmax(0)]
    del p
    say("Putting the labels back on the series...")
    return to_series(lab, origin, shape, vol)


def quality(labels, spacing):
    """None when the result looks whole, else why not (the brain stem or the cerebellum lost: a noisy scan, a large
    lesion)."""
    ml = float(np.prod(spacing)) / 1000.0
    stem = float((labels == 13).sum()) * ml
    cbl = float((labels == 6).sum()) * ml
    if stem >= MIN_STEM_ML and cbl >= MIN_CEREBELLUM_ML:
        return None
    return (f"The result looks incomplete (brain stem {stem:.0f} ml, cerebellar cortex {cbl:.0f} ml): the network "
            "lost its way on this scan, usually a noisy one (thick slices, a sharp kernel, artefacts in the posterior "
            "fossa) or one with a large lesion. Read the structures with care.")
