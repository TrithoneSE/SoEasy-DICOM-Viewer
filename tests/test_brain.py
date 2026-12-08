"""Brain structures of an MR head (dcv/brain.py): the network's arithmetic (dilated convolutions, GroupNorm, GELU,
classifier) against a plain numpy reference, the bundled model's shape, the series put on the 1 mm LIA grid and the labels
put back, the percentile normalisation, which series are offered, the labels grouped into structures, and in the windows:
the preset list's entry, the structures as segments of the 3D window, a tumour segment taking its voxels from them and
giving them back, and the brain of the study's T1 put into the 3D of its arteries + veins (another grid). On synthetic volumes (no patient data); the network itself is not run on a head here; its ONNX model
(what the app runs with onnxruntime) against the numpy network on a small random image.
Run via tests/run_all.py (args: app_dir data_dir out_dir)."""
import sys
import traceback

app_dir, data_dir, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, app_dir)
import builtins  # noqa: E402
_print = builtins.print
builtins.print = lambda *a, **k: _print(*a, **{**k, "flush": True})
import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from dcv import brain  # noqa: E402
from dcv.loader import Volume  # noqa: E402
from dcv.segment import Segment, VolumeState  # noqa: E402

errors = []
sys.excepthook = lambda *a: (errors.append(a), traceback.print_exception(*a))
for _n in ("information", "warning", "question"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))


def check(ok, what):
    print(("OK   " if ok else "FAIL ") + what)
    if not ok:
        errors.append(what)


def reference(x, model):
    """The network written plainly: zero-padded dilated convolution, GroupNorm over all voxels, GELU, classifier."""
    layers, (wc, bc) = model
    a = x[None].astype(np.float64)
    for (w, g, b), d in zip(layers, brain.DILATIONS):
        c, n0, n1, n2 = a.shape
        p = np.pad(a, ((0, 0), (d, d), (d, d), (d, d)))
        out = np.zeros((w.shape[0], n0, n1, n2))
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    blk = p[:, i * d:i * d + n0, j * d:j * d + n1, k * d:k * d + n2]
                    out += np.tensordot(w[:, :, i, j, k], blk, axes=(1, 0))
        m = out.mean(axis=(1, 2, 3), keepdims=True)
        v = out.var(axis=(1, 2, 3), keepdims=True)
        out = (out - m) / np.sqrt(v + 1e-5) * g[:, None, None, None] + b[:, None, None, None]
        a = 0.5 * out * (1 + np.tanh(0.7978845608028654 * (out + 0.044715 * out ** 3)))
    return np.argmax(np.tensordot(wc, a, axes=(1, 0)) + bc[:, None, None, None], axis=0)


def head(shape=(80, 100, 90), spacing=(2.0, 2.4, 2.2), description="t1_mprage_sag", uid="h"):
    rng = np.random.default_rng(3)
    return Volume(data=rng.normal(100, 10, shape).astype(np.float32), spacing=spacing, origin=(-90.0, -120.0, -80.0),
                  modality="MR", description=description, uid=uid, frame_uid="f")


try:
    # ------------------------------------------------------------------ the arithmetic
    rng = np.random.default_rng(1)
    chans = [1, 4, 5, 3]
    layers = [(rng.normal(0, 0.4, (o, c, 3, 3, 3)).astype(np.float32), rng.normal(1, 0.2, o).astype(np.float32),
               rng.normal(0, 0.3, o).astype(np.float32)) for c, o in zip(chans[:-1], chans[1:])]
    model = (layers, (rng.normal(0, 1, (6, 3)).astype(np.float32), rng.normal(0, 0.2, 6).astype(np.float32)))
    x = rng.normal(0, 1, (19, 23, 17)).astype(np.float32)
    steps = []
    got = brain.run(x, model, lambda d, t: steps.append((d, t)), processes=1, rows=3)
    want = reference(x, model)
    agree = float((got == want).mean())
    check(got.shape == x.shape and got.dtype == np.uint8 and agree > 0.995,
          f"3 dilated layers + GroupNorm + GELU + classifier = the plain reference ({agree:.4f} of the voxels)")
    check(steps[-1] == (len(brain.DILATIONS) + 1,) * 2 and len(steps) == len(layers) + 1, "progress per layer and done")

    real = brain.load_model()
    check(len(real[0]) == 13 and real[0][0][0].shape == (16, 1, 3, 3, 3) and real[1][0].shape == (18, 16)
          and len(brain.CLASSES) == 18, "the bundled model: 13 layers of 16 channels, 18 classes")
    small = brain.run(rng.normal(0, 1, (24, 20, 22)).astype(np.float32), real, processes=1)
    check(small.shape == (24, 20, 22) and int(small.max()) < 18, "the bundled model runs (labels 0..17)")
    if brain.onnx_available():
        # the ONNX model (what the app runs) = the numpy network, on an image of another size than 256^3
        xr = rng.normal(0, 1, (40, 36, 44)).astype(np.float32)
        on = brain.run_onnx(xr, threads=2)
        ref = brain.run(xr, real, processes=1)
        agree = float((on == ref).mean())
        check(on.shape == xr.shape and on.dtype == np.uint8 and agree > 0.99,
              f"the ONNX model gives the numpy network's labels ({agree:.4f} of the voxels)")
    else:
        print("SKIP the ONNX model (onnxruntime not installed)")

    # ------------------------------------------------------------------ the 1 mm LIA grid and back
    v = head()
    world_x = v.index_to_world(np.stack(np.mgrid[0:80, 0:100, 0:90], -1))[..., 0]
    c = brain.conform(v, data255=(world_x + 200).astype(np.float32))
    o, ax = brain.conform_affine(v)
    centre = v.index_to_world(np.array([40.0, 50.0, 45.0]))
    check(np.allclose(o + 128 * ax.sum(0), centre), "the series' centre voxel sits on 128, 128, 128")
    i = np.arange(256)
    inside = c[:, 128, 128] > 0
    check(inside.sum() > 150 and np.abs(c[inside, 128, 128] - np.rint(o[0] + i[inside] + 200)).max() <= 1,
          "conformed i runs to the patient's left 1 mm a step (trilinear)")
    check(c[0, 0, 0] == 0 and c[255, 255, 255] == 0, "outside the series: 0")
    lab = ((np.arange(256) % 7) + 1).astype(np.uint8)[:, None, None] * np.ones((1, 256, 256), np.uint8)
    back = brain.labels_to_series(v, lab)
    exp = ((np.rint(world_x - o[0]).astype(int) % 7) + 1)
    check(back.shape == v.shape and float((back == exp).mean()) > 0.99, "labels back on the series by nearest neighbour")

    s = brain.scale_255(np.concatenate([np.zeros(500), np.linspace(1, 1000, 9500)]).reshape(10, 10, 100))
    check(s.max() == 255 and abs(np.percentile(s, 50) - 255 * 0.5 / 0.98) < 8,
          "intensities 0..255 with the top 2 % of the non-zero voxels saturated")
    n = brain.normalise(np.repeat(np.arange(100, dtype=np.float32), 100).reshape(100, 10, 10))
    check(abs(float(np.percentile(n, 5))) < 0.02 and abs(float(np.percentile(n, 95)) - 1) < 0.03,
          "normalised: 5th percentile 0, 95th 1")

    # ------------------------------------------------------------------ which series, structures
    check(brain.suitable(v, "t1") and brain.suitable(v, "flair") and not brain.suitable(v, "tof")
          and not brain.suitable(v, "dwi"), "offered for a head's T1 / FLAIR, not for a TOF or a diffusion series")
    ct = head()
    ct.modality = "CT"
    slab = head(shape=(10, 100, 90))
    check(not brain.suitable(ct, "t1") and not brain.suitable(slab, "t1"), "not for a CT, nor a slab of 20 mm")
    labels = np.zeros((40, 50, 60), np.uint8)
    labels[5:35, 5:45, 5:55] = 1
    labels[10:30, 10:40, 10:50] = 2
    labels[18:22, 20:30, 20:40] = 3
    labels[18:22, 32:35, 20:40] = 12
    labels[24:26, 20:24, 20:30] = 9
    labels[24:26, 25:28, 20:30] = 10
    idx = brain.structure_index(labels)
    names = [s[0] for s in brain.STRUCTURES]
    vent = names.index("Ventricles") + 1
    check(idx[20, 25, 30] == vent and idx[20, 33, 30] == vent and idx[25, 21, 25] == idx[25, 26, 25]
          == names.index("Putamen + pallidum") + 1, "ventricles 3 + 12 and putamen + pallidum each one structure")
    check(abs(brain.brain_ml(idx, (2.0, 1.0, 1.0)) - 2 * ((labels == 1) | (labels == 2)).sum() / 1000) < 1e-6,
          "brain volume = white matter + cortex")
    tumour = np.ones((6, 6, 6), np.uint8)
    full = dict(brain.structure_masks(idx))
    cut = dict(brain.structure_masks(idx, [(tumour, (17, 22, 25))]))
    check(cut[vent].sum() < full[vent].sum() and not cut[vent][17:23, 22:28, 25:31].any()
          and (cut[vent] | full[vent]).sum() == full[vent].sum(), "a tumour's voxels leave the structures")

    # ------------------------------------------------------------------ the windows
    from dcv.main_window import MainWindow
    app = QApplication(sys.argv)
    w = MainWindow()
    st = VolumeState(head(shape=labels.shape, spacing=(2.0, 3.0, 3.0)))
    entries = [e[0] for e in w._combine_entries(st)]
    check(entries == ["◉ Brain structures: white matter, cortex, ventricles... (about half a minute)"],
          f"the 3D preset list of a head's T1 offers the brain structures ({entries})")
    tof = VolumeState(head(description="tof_fl3d_tra", uid="t"))
    check(w._combine_entries(tof) == [], "a TOF does not")
    st.brain_index = idx                           # as the network would have left it
    w.open_brain(st)
    app.processEvents()
    vw = w.vr_windows[id(st)]
    got = {s.name: s for s in st.segments}
    check(set(got) == {"White matter", "Cortex (grey matter)", "Ventricles", "Putamen + pallidum"},
          f"the structures found become segments, the empty ones not ({sorted(got)})")
    check(vw.seg_list.count() == 4 and vw.hide_vol_chk.isChecked() and vw.tabs.currentIndex() == 1,
          "listed in the 3D window's Segment tab, the volume hidden")
    check(got["Cortex (grey matter)"].opacity < 0.5 and got["Ventricles"].opacity == 1.0,
          "the outer structures see-through, the inner opaque")
    v_ml = got["Ventricles"].volume_ml
    t = Segment("Tumour", tumour, (17, 22, 25), st.vol.shape, (1, 0, 0), st.vol.spacing)
    vw._add_segment(t)
    app.processEvents()
    check(got["Ventricles"].volume_ml < v_ml and not got["Ventricles"].plane("axial", 19, st.vol.shape[1:])[23, 26],
          "a tumour segment takes its voxels from the structures")
    vw.seg_list.setCurrentRow([s.name for s in st.segments].index("Tumour"))
    vw._seg_delete()
    app.processEvents()
    check(abs(got["Ventricles"].volume_ml - v_ml) < 1e-9, "deleted, it gives them back")
    entries = [e[0] for e in w._combine_entries(st)]
    check(entries == ["◉ Brain structures: white matter, cortex, ventricles..."], "once run, no minute to wait")
    k = [s.name for s in st.segments].index("Cortex (grey matter)")
    vw.seg_list.setCurrentRow(k)
    check(vw.seg_opacity.value() == 20 and vw.seg_opacity_lbl.text() == "20 %"
          and vw.seg_list.item(k).text().endswith("· 20 %"), "the cortex selected: its opacity on the slider and in the list")
    vw.seg_opacity.setValue(100)
    check(got["Cortex (grey matter)"].opacity == 1.0 and vw.seg_list.item(k).text().endswith("ml")
          and vw.seg_opacity_lbl.text() == "100 %", "the slider up: the cortex solid, the list says so")
    vw.seg_opacity.setValue(20)
    vw.vr.snapshot(out_dir + "/brain_synthetic.png", scale=1)
    vw.close()

    # the arteries + veins of the study (a finer grid, the same patient coordinates): the T1's brain goes in there
    from dcv.loader import SeriesInfo
    st.vol.uid = "h"
    w.states["h"] = st
    w.series = {u: SeriesInfo(uid=u, files=[""] * n, description=d, modality="MR", study_uid="s", series_number=k)
                for k, (u, n, d) in enumerate([("t", 60, "tof_fl3d_tra"), ("p", 80, "flow_pc3d_sag_fast_MSUM"),
                                               ("h", 40, "t1_mprage_sag"), ("x", 20, "t2_tse_tra")])}
    w._mr_kinds = {"t": "tof", "p": "pc", "h": "t1", "x": "t2"}
    fv = Volume(data=np.zeros((100, 188, 225), np.int16), spacing=(0.8, 0.8, 0.8), origin=st.vol.origin, modality="MR",
                description="MR arteries + veins (tof_fl3d_tra + flow_pc3d_sag_fast_MSUM)", uid="mrvessels:t:p",
                frame_uid="f")
    fv.data[0, 0, :2] = (1300, -1300)               # an artery's and a vein's value (the curve editor needs a range)
    ri = brain.resample_index(st.vol, idx, fv)
    ml = [float((m == vent).sum()) * np.prod(sp) / 1000 for m, sp in ((idx, st.vol.spacing), (ri, fv.spacing))]
    check(abs(ml[1] - ml[0]) < 0.15 * ml[0], f"the structures on another grid by patient coordinates ({ml[0]:.1f} / "
          f"{ml[1]:.1f} ml of ventricles)")
    fst = VolumeState(fv)
    check(w._brain_source(fst) == "h", "the brain comes from the study's 3D T1")
    entries = [e[0] for e in w._combine_entries(fst)]
    check(entries[-1] == "◉ Brain structures with these vessels (from t1_mprage_sag)...",
          f"the arteries + veins' preset list offers it, no minute to wait: done on the T1 ({entries[-1]})")
    w._brain_with_vessels(fst, "x")
    check(not fst.segments, "combined from a series without brain structures: none come along")
    w._brain_with_vessels(fst, "h")
    app.processEvents()
    fw = w.vr_windows[id(fst)]
    names = [s.name for s in fst.segments]
    check(set(names) == set(got) - {"Tumour"} and fst.brain_index is not None and not fw.hide_vol_chk.isChecked(),
          "combined from the T1 with brain structures: they come along, the vessels (the volume) stay shown")
    check(all(s.smooth == 1.25 for s in fst.segments) and all(s.smooth == 1.0 for s in st.segments),
          "1 mm labels on a finer grid: surfaces smoothed over 1 mm (1.25 voxels of 0.8 mm)")
    cut = np.zeros(fv.shape, bool)
    cut[:, :, :40] = True
    fst.apply_cut(cut)
    f = fst._render_f
    check(fst.empty_value() == 0 and (fst.render_data[cut[:, ::f, ::f]] == 0).all() and fst.version > 0,
          "the scalpel in the arteries + veins: the cut becomes their background (0), not a vein (their minimum)")
    fw.close()
    w.close()
except Exception:
    traceback.print_exc()
    errors.append("exception")
print(f"errors: {len(errors)}")
sys.exit(1 if errors else 0)
