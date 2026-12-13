"""Brain structures of a CT head (dcv/brain_ct.py, experimental): which series are offered, the box around the brain
(sides multiples of 32, the brain inside), the labels put back on the series, the largest-piece clean-up, the quality
check, the graphics card's failure falling back on the processor, the missing model explained, and in the windows: the
3D preset list's entry, the structures as segments, the quality warning shown once. With the model installed
(tools/build_synthseg_model.py), the networks also run once on the synthetic head. On synthetic volumes (no patient
data). Run via tests/run_all.py (args: app_dir data_dir out_dir)."""
import os
import sys
import time
import traceback

app_dir, data_dir, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, app_dir)
import builtins  # noqa: E402
_print = builtins.print
builtins.print = lambda *a, **k: _print(*a, **{**k, "flush": True})
import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from dcv import brain_ct  # noqa: E402
from dcv.loader import Volume  # noqa: E402
from dcv.segment import VolumeState  # noqa: E402

errors = []
sys.excepthook = lambda *a: (errors.append(a), traceback.print_exception(*a))
told = []
for _n in ("information", "warning"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: told.append((a[1], a[2])) or QMessageBox.Ok))


def check(ok, what):
    print(("OK   " if ok else "FAIL ") + what)
    if not ok:
        errors.append(what)


def head(nz=200, modality="CT", uid="ct"):
    """1 mm voxels, patient x / y / z = the voxel's x / y / z: a brain (35 HU, an ellipsoid of radii 65 / 80 / 60 mm)
    with two ventricles (5 HU), in a 6 mm skull (1000 HU) under 4 mm of scalp (40 HU), air (-1000) around."""
    ny, nx = 220, 180
    z, y, x = np.mgrid[0:nz, 0:ny, 0:nx].astype(np.float32)
    r = np.sqrt(((x - 90) / 65) ** 2 + ((y - 110) / 80) ** 2 + ((z - 100) / 60) ** 2)
    d = np.full((nz, ny, nx), -1000, np.int16)
    d[r < 1.0 + 10 / 65] = 40
    d[r < 1.0 + 6 / 65] = 1000
    brain = r < 1.0
    d[brain] = 35
    vent = (np.sqrt(((np.abs(x - 90) - 10) / 6) ** 2 + ((y - 110) / 25) ** 2 + ((z - 110) / 10) ** 2) < 1)
    d[vent] = 5
    vol = Volume(data=d, spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0), modality=modality, description="Head CT",
                 uid=uid, frame_uid="f")
    return vol, brain, vent


try:
    vol, brain_m, vent_m = head()
    check(brain_ct.suitable(vol), "a CT head is offered")
    check(not brain_ct.suitable(head(modality="MR", uid="m")[0]) and not brain_ct.suitable(
        Volume(data=vol.data[:20], spacing=(1.0, 1.0, 1.0), origin=(0, 0, 0), modality="CT")),
        "an MR (brain.py's) and a 20 mm slab are not")

    # ------------------------------------------------------------------ the box around the brain
    origin, shape = brain_ct.brain_box(vol)
    w = vol.index_to_world(np.argwhere(brain_m)[::50].astype(float))
    g = (w - origin) @ np.linalg.inv(brain_ct.AXES.T).T      # grid ijk of the brain's voxels
    check(all(s % 32 == 0 for s in shape) and (g >= 0).all() and (g < shape).all(),
          f"the box: sides multiples of 32 ({tuple(int(s) for s in shape)}), the whole brain inside")
    check(all(s <= e + 2 * brain_ct.MARGIN_MM + 32 for s, e in zip(shape, (130, 160, 120))),
          "... and not much more (the skull and scalp left out)")
    air = Volume(data=np.full((60, 60, 60), -1000, np.int16), spacing=(2.0, 2.0, 2.0), origin=(0, 0, 0), modality="CT")
    check(brain_ct.brain_box(air) is None and not brain_ct.segment(air).any(), "no brain: no box, no labels")

    # ------------------------------------------------------------------ labels back on the series
    ii, jj, kk = np.mgrid[0:shape[0], 0:shape[1], 0:shape[2]]
    wg = origin + ii[..., None] * brain_ct.AXES[0] + jj[..., None] * brain_ct.AXES[1] + kk[..., None] * brain_ct.AXES[2]
    lab = (np.sqrt(((wg[..., 0] - 90) / 65) ** 2 + ((wg[..., 1] - 110) / 80) ** 2 + ((wg[..., 2] - 100) / 60) ** 2)
           < 1.0).astype(np.uint8)
    t0 = time.perf_counter()
    back = brain_ct.to_series(lab, origin, shape, vol)
    dt = time.perf_counter() - t0
    check(float((back.astype(bool) == brain_m).mean()) > 0.99
          and abs(int(back.sum()) - int(lab.sum())) < 0.005 * lab.sum(),
          f"the grid's labels back on the series ({dt:.1f} s; half-voxel offsets round at the edge)")

    # ------------------------------------------------------------------ clean-up, quality
    p = np.zeros((33, 32, 32, 32), np.float32)
    p[0] = 1
    p[:, 4:14, 4:14, 4:14] = 0
    p[1, 4:14, 4:14, 4:14] = 1                                   # left white matter: a big piece...
    p[:, 22:25, 22:25, 22:25] = 0
    p[1, 22:25, 22:25, 22:25] = 1                                # ... and a small one apart
    q = brain_ct.postprocess(p.copy())
    lab2 = brain_ct.CH_TO_CLASS[q.argmax(0)]
    check((lab2[4:14, 4:14, 4:14] == 1).all() and not lab2[22:25, 22:25, 22:25].any(),
          "only the largest piece of the brain is kept")
    good = np.zeros((100, 100, 100), np.uint8)
    good[:30, :30, :30] = 13                                     # brain stem 27 ml
    good[50:, 50:, 50:] = 6                                      # cerebellar cortex 125 ml
    bad = np.where(good == 13, 0, good).astype(np.uint8)
    warn = brain_ct.quality(bad, (1.0, 1.0, 1.0))
    check(brain_ct.quality(good, (1.0, 1.0, 1.0)) is None and warn and "brain stem 0 ml" in warn,
          "the quality check: a lost brain stem flagged")

    # ------------------------------------------------------------------ the graphics card fails: the processor
    used = []

    class Fake:
        def __init__(self, gpu):
            self.gpu = gpu

        def run(self, names, feed):
            used.append(self.gpu)
            if self.gpu:
                raise RuntimeError("Not enough memory resources")
            x = feed["image"]
            return [np.zeros((1, 33) + x.shape[2:], np.float32)]
    real_session, real_gpu = brain_ct._session_for, brain_ct.has_gpu
    brain_ct._session_for, brain_ct.has_gpu = Fake, lambda: True
    out = brain_ct.run(np.zeros((32, 32, 32), np.float32))
    brain_ct._session_for, brain_ct.has_gpu = real_session, real_gpu
    check(used == [True, False] and out.shape == (33, 32, 32, 32), "the graphics card fails: the processor runs it")

    real_model = brain_ct.MODEL
    brain_ct.MODEL = "missing.onnx"
    ok, why = brain_ct.available()
    brain_ct.MODEL = real_model
    check(not ok and "tools/build_synthseg_model.py" in why, "the model missing: says how to make it")

    # ------------------------------------------------------------------ the networks themselves (model installed)
    if brain_ct.available()[0]:
        t0 = time.perf_counter()
        notes = []
        lab3 = brain_ct.segment(vol, notes.append)
        dt = time.perf_counter() - t0
        # a uniform ellipsoid is no brain: what it labels is not checked, only that it runs and labels no air
        check(lab3.shape == vol.shape and lab3.dtype == np.uint8 and not lab3[vol.data < -500].any(),
              f"the networks run on the synthetic head ({dt:.0f} s, "
              f"{'graphics card' if any('graphics' in n for n in notes) else 'processor'})")
    else:
        print("SKIP the networks themselves: no model (tools/build_synthseg_model.py)")

    # ------------------------------------------------------------------ the windows
    from dcv.main_window import MainWindow
    app = QApplication(sys.argv)
    mw = MainWindow()
    st = VolumeState(vol)
    entries = [e[0] for e in mw._combine_entries(st)]
    check(entries == ["◉ Brain structures (experimental): white matter, cortex, ventricles... (under a minute)"],
          f"the 3D preset list of a CT head offers the brain structures ({entries})")
    real_avail = brain_ct.available
    brain_ct.available = lambda: (False, "The CT brain model is not installed: run tools/build_synthseg_model.py")
    mw.open_brain(st)
    brain_ct.available = real_avail
    check(st.brain_index is None and told and "build_synthseg_model" in told[-1][1], "no model: it says why, no run")

    fake = np.where(brain_m, 1, 0).astype(np.uint8)              # white matter, ventricles; no brain stem
    fake[(np.mgrid[0:200, 0:220, 0:180][0] < 100) & brain_m] = 2
    fake[vent_m] = 3
    real_seg = brain_ct.segment
    brain_ct.available = lambda: (True, "")
    brain_ct.segment = lambda v, progress=None: fake
    told.clear()
    mw.open_brain(st)
    app.processEvents()
    brain_ct.segment, brain_ct.available = real_seg, real_avail
    vw = mw.vr_windows[id(st)]
    names = sorted(s.name for s in st.segments)
    check(names == ["Cortex (grey matter)", "Ventricles", "White matter"] and vw.hide_vol_chk.isChecked(),
          f"the structures become segments of the 3D window ({names})")
    check(len(told) == 1 and told[0][0] == "Brain structures" and "looks incomplete" in told[0][1],
          "the quality warning shown with them")
    told.clear()
    mw.open_brain(st)
    app.processEvents()
    check(not told and [e[0] for e in mw._combine_entries(st)] == [
        "◉ Brain structures (experimental): white matter, cortex, ventricles..."], "again: no warning, no wait")
    i = next(i for i in range(vw.preset_combo.count())
             if (vw.preset_combo.itemData(i) or ("",))[0] == "builtin")
    vw._on_preset_selected(i)
    check(not vw.hide_vol_chk.isChecked(), "a preset chosen after Brain shows the volume again")
    from dcv.tf_model import builtin_presets
    st2 = VolumeState(vol)
    st2.tf = next(p for p in builtin_presets() if p.name == "CT Angio - Vessels only").copy()
    brain_ct.available, brain_ct.segment = (lambda: (True, "")), (lambda v, progress=None: fake)
    mw.open_brain(st2)
    app.processEvents()
    brain_ct.segment, brain_ct.available = real_seg, real_avail
    check(len(st2.segments) == 3 and not mw.vr_windows[id(st2)].hide_vol_chk.isChecked(),
          "a vessels-only preset stays on with the structures")
    vw.vr.snapshot(os.path.join(out_dir, "brain_ct_synthetic.png"), scale=1)
    vw.close()
    mw.close()
except Exception:
    traceback.print_exc()
    errors.append("exception")
print(f"errors: {len(errors)}")
sys.exit(1 if errors else 0)
