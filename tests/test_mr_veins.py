"""Veins of one contrast T1 (dcv/mr_split.py): a gradient-echo series is used and a spin-echo one refused (flowing
blood is dark on it), the bright vessels near the brain, a tumour segment left out, the sinus seeds high up and the
artery seeds in the basal cisterns placed by the brain structures, the two trees meeting on the vessel that joins them,
and the main window's entry and segment. On a synthetic head (no patient data).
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

from dcv import mr_split  # noqa: E402
from dcv.loader import Volume  # noqa: E402
from dcv.segment import Segment, VolumeState  # noqa: E402

errors = []
sys.excepthook = lambda *a: (errors.append(a), traceback.print_exception(*a))
told = []
for _n in ("information", "warning"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: told.append(a[2] if len(a) > 2 else "")))


def check(ok, what):
    print(("OK   " if ok else "FAIL ") + what)
    if not ok:
        errors.append(what)


def head():
    """1 mm voxels, patient x / y / z = the voxel's x / y / z: a brain (white matter 100) with a thalamus, a ventral
    diencephalon, putamina and a brain stem; a superior sagittal sinus (radius 2.5 mm) above it, a circle-of-Willis
    artery (radius 1.5) in the basal cistern, a thin vessel (radius 1) joining them, all at 250."""
    nz, ny, nx = 100, 120, 100
    idx = np.zeros((nz, ny, nx), np.uint8)
    idx[30:80, 20:100, 20:80] = 2                         # white matter
    idx[50:56, 55:66, 45:56] = 4                          # thalamus
    idx[40:45, 50:59, 45:56] = 8                          # ventral DC
    idx[48:59, 45:61, 30:37] = 6                          # putamina
    idx[48:59, 45:61, 64:71] = 6
    idx[10:40, 60:76, 44:57] = 10                         # brain stem
    d = np.where(idx > 0, 100.0, 20.0).astype(np.float32)
    z, y, x = np.mgrid[0:nz, 0:ny, 0:nx]
    sinus = ((z - 83) ** 2 + (x - 50) ** 2 <= 2.5 ** 2) & (y >= 25) & (y <= 95)
    artery = ((z - 38) ** 2 + (y - 52) ** 2 <= 1.5 ** 2) & (x >= 30) & (x <= 70)
    joint = ((y - 52) ** 2 + (x - 52) ** 2 <= 1.0) & (z >= 38) & (z <= 83)
    d[sinus | artery | joint] = 250.0
    vol = Volume(data=d, spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0), modality="MR", description="T1 3D + C",
                 uid="c", frame_uid="f")
    return vol, idx, sinus, artery, joint


try:
    vol, idx, sinus, artery, joint = head()
    check(mr_split.usable(vol, "t1c", "gradient")[0] and mr_split.usable(vol, "t1c", None)[0],
          "a gradient-echo T1 after contrast (or one whose echo is unknown) is used")
    ok, why = mr_split.usable(vol, "t1c", "spin")
    check(not ok and "spin-echo" in why and "flow void" in why, "a spin-echo one (Cube, SPACE) is refused, saying why")
    check(not mr_split.usable(vol, "tof", "gradient")[0], "not a TOF")
    check(mr_split.has_contrast(vol, "t1") and not mr_split.has_contrast(
        Volume(data=vol.data[:2], spacing=(1, 1, 1), origin=(0, 0, 0), description="T1W_3D-FS"), "t1")
          and mr_split.has_contrast(Volume(data=vol.data[:2], spacing=(1, 1, 1), origin=(0, 0, 0),
                                           description="T1W_3D_C-FS"), "t1"), "contrast by the description: '+ C', '_C-'")

    vessel = mr_split.bright_vessels(vol, idx)
    check((vessel == (sinus | artery | joint)).all(), "the bright vessels: the sinus, the artery and the vessel joining them")
    sa, sv = mr_split.seeds(vol, vessel, idx)
    check(sv.any() and not (sv & ~sinus).any() and sa.any() and not (sa & ~(artery | joint)).any()
          and np.nonzero(sa)[0].max() < 46, "vein seeds on the sinus only, artery seeds in the basal cistern only")
    a, v = mr_split.split(vol, vessel, idx)
    check((v & sinus).sum() == sinus.sum() and not (v & artery).any() and (a & artery).sum() == artery.sum(),
          "the sinus all veins, the artery all arteries")
    j = joint & ~sinus & ~artery
    zs = np.nonzero(j)[0]
    check(not (a & v).any() and (a | v)[j].all() and zs[v[j]].min() > zs[a[j]].max() - 1,
          "the vessel joining them: arteries below, veins above, meeting once")

    blob = np.zeros(vol.shape, bool)
    blob[36:41, 45:52, 40:47] = True
    tum = Segment("Tumour", blob[36:41, 45:52, 40:47].astype(np.uint8), (36, 45, 40), vol.shape, (1, 0.8, 0.1),
                  vol.spacing)
    v2 = mr_split.bright_vessels(vol, idx, [(tum.sub, tum.off)])
    check(not v2[34:43, 43:54, 38:49].any() and v2[sinus].all(), "a tumour segment: no vessel there (2 mm around it)")
    check(mr_split.veins(vol, idx) is not None and mr_split.veins(
        Volume(data=np.where(idx > 0, 100.0, 20.0).astype(np.float32), spacing=(1.0, 1.0, 1.0), origin=(0, 0, 0),
               modality="MR", description="T1 3D + C"), idx) is None, "no bright sinus: no veins (None)")

    # ------------------------------------------------------------------ the windows
    from dcv.main_window import MainWindow
    app = QApplication(sys.argv)
    w = MainWindow()
    st = VolumeState(vol)
    st.brain_index = idx
    w._echo["c"] = "gradient"
    entries = [e[0] for e in w._combine_entries(st)]
    check(entries[-1] == "◉ Veins (sinuses) of this contrast T1, experimental...",
          f"a gradient-echo T1 after contrast offers its veins ({entries})")
    w._echo["c"] = "spin"
    check(not any("Veins" in e[0] for e in w._combine_entries(st)), "a spin-echo one does not")
    w.open_contrast_veins(st)
    check(not st.segments and told and "spin-echo" in told[-1], "asked anyway, it says why not")
    w._echo["c"] = "gradient"
    st.segments.append(tum)
    w.open_contrast_veins(st)
    app.processEvents()
    seg = next((s for s in st.segments if s.name == "Veins (sinuses)"), None)
    vw = w.vr_windows[id(st)]
    check(seg is not None and abs(seg.volume_ml - sinus.sum() / 1000) < 0.4 * sinus.sum() / 1000
          and vw.seg_list.count() == 2, "the veins become a segment beside the tumour's")
    w.open_contrast_veins(st)
    check(sum(s.name == "Veins (sinuses)" for s in st.segments) == 1, "picked again: the same segment, updated")
    vw.vr.snapshot(out_dir + "/mr_veins_synthetic.png", scale=1)
    vw.close()
    w.close()
except Exception:
    traceback.print_exc()
    errors.append("exception")
print(f"errors: {len(errors)}")
sys.exit(1 if errors else 0)
