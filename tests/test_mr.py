"""MR in 3D (dcv/mr.py): the kind of sequence from its description and ImageType, the series' own levels, its vessels by
hysteresis (a TOF's arteries kept, the scalp's fat and specks dropped), MR presets put on the series' values, the 3D window
opening on the preset of its kind and listing the MR presets, and the 3D copy hiding what is no vessel only while the
preset asks for it. The arteries of a TOF and the veins of a phase contrast on one grid (mr.fuse): the pair of a study,
the arteries positive, the veins negative, the phase contrast's arteries left out beside the TOF's. On synthetic volumes
(no patient data).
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

from dcv import mr, tf_model  # noqa: E402
from dcv.loader import Volume  # noqa: E402
from dcv.segment import VolumeState  # noqa: E402

errors = []
sys.excepthook = lambda *a: (errors.append(a), traceback.print_exception(*a))
for _n in ("information", "warning", "question"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))


def check(ok, what):
    print(("OK   " if ok else "FAIL ") + what)
    if not ok:
        errors.append(what)


# the same table as web/tests/mr.test.ts
KINDS = [
    ("tof_fl3d_tra", ["ORIGINAL", "PRIMARY", "ANGIO", "NONE"], "tof"),
    ("3D TOF MRA", [], "tof"),
    ("tof_fl3d_tra_MIP_Radials", ["DERIVED", "PRIMARY", "ANGIO"], "mip"),
    ("flow_pc3d_sag_fast_MSUM", ["DERIVED", "PRIMARY", "ANGIO", "ADDITION"], "pc"),
    ("flow_pc3d_sag_fast", ["ORIGINAL", "PRIMARY", "T1", "NONE"], "other"),
    ("PC MRV", [], "pc"),
    ("vessel_scout_head_MSUM", ["DERIVED", "PRIMARY", "ANGIO", "ADDITION"], "angio"),
    ("t1_mprage_sag_p2_iso", ["ORIGINAL", "PRIMARY", "M", "NONE"], "t1"),
    ("t1_se_tra CM", [], "t1c"),
    ("T1 SE +C", [], "t1c"),
    ("t2_tse_dark-fluid_tra", [], "flair"),
    ("t2_ciss3d_tra_iso", [], "t2"),
    ("SWI_Images", ["ORIGINAL", "PRIMARY", "SWI"], "swi"),
    ("resolve_4scan_trace_tra_p2_160_ADC", ["DERIVED", "PRIMARY", "DIFFUSION", "ADC"], "dwi"),
    ("asl_3d_tra_fast", [], "other"),
]


def tof(seed=1):
    """(60, 120, 120) at 0.6 × 0.4 × 0.4 mm: background 4, a head of tissue 35 ± 6 with a shell of scalp fat (62 ± 3:
    above the vessel floor, never as bright as blood), an artery along the slices (180 ± 15, radius 4 voxels) with a
    thinner branch (120), and single bright specks (140)."""
    rng = np.random.default_rng(seed)
    z, y, x = np.mgrid[0:60, 0:120, 0:120]
    r = np.sqrt(((y - 60) / 52.0) ** 2 + ((x - 60) / 52.0) ** 2)
    d = 4 + rng.normal(0, 2, z.shape)
    head = r < 1.0
    d[head] = 35 + rng.normal(0, 6, int(head.sum()))
    fat = (r >= 0.9) & (r < 1.0)
    d[fat] = 62 + rng.normal(0, 3, int(fat.sum()))
    artery = (y - 60) ** 2 + (x - 45) ** 2 <= 16
    d[artery] = 180 + rng.normal(0, 15, int(artery.sum()))
    branch = ((z - 30) ** 2 + (y - 60) ** 2 <= 4) & (x >= 45) & (x <= 80)
    d[branch] = 120 + rng.normal(0, 8, int(branch.sum()))
    specks = [(10, 30, 70), (50, 90, 60), (20, 80, 85), (40, 40, 75)]
    for p in specks:
        d[p] = 140
    return np.clip(d, 0, None).astype(np.int16), artery | branch, fat & ~artery & ~branch, specks


def pc_series(seed=2):
    """A phase contrast of the same head on another grid: (40, 70, 70) at 1.0 × 0.8 × 0.8 mm from (-4, -4, -2) mm.
    Background 2 ± 1, tissue 9 ± 3, a vein along x (y 36, z 10 mm, radius 2 mm: 60 ± 4) and the TOF's artery (x 18,
    y 24 mm, radius 1.6 mm, along z: 50 ± 4; a phase contrast shows arteries too), longer than the TOF's slab."""
    rng = np.random.default_rng(seed)
    z, y, x = np.mgrid[0:40, 0:70, 0:70]
    wz, wy, wx = z * 1.0 - 2, y * 0.8 - 4, x * 0.8 - 4
    d = 2 + rng.normal(0, 1, z.shape)
    head = np.hypot(wx - 24, wy - 24) < 20.8
    d[head] = 9 + rng.normal(0, 3, int(head.sum()))
    vein = np.hypot(wy - 36, wz - 10) <= 2.0
    d[vein] = 60 + rng.normal(0, 4, int(vein.sum()))
    art = np.hypot(wx - 18, wy - 24) <= 1.6
    d[art] = 50 + rng.normal(0, 4, int(art.sum()))
    return np.clip(d, 0, None).astype(np.int16)


class Info:
    """A series of the list, as pair_series (and the main window's brain source) reads it."""
    def __init__(self, uid, number, study="s1"):
        self.uid, self.series_number, self.study_uid = uid, number, study
        self.derived, self.modality, self.description, self.count = None, "MR", uid, 1


try:
    # ------------------------------------------------------------------ kinds
    wrong = [(dsc, got, want) for dsc, it, want in KINDS if (got := mr.sequence_kind(dsc, it)) != want]
    check(not wrong, f"sequence kinds from description and ImageType ({len(KINDS)} cases; wrong: {wrong})")
    check(mr.default_preset_name("tof") == "MR Angio (TOF) - Arteries"
          and mr.default_preset_name("pc") == "MR Venography (phase contrast) - Veins"
          and mr.default_preset_name("t1") == "MR - Head surface" and mr.default_preset_name("swi") is None,
          "3D opens a TOF on arteries, a phase contrast on veins, a T1 on the head's surface, an SWI on the generic curve")

    # ------------------------------------------------------------------ levels, vessels
    data, vessel, fat, specks = tof()
    sp = (0.6, 0.4, 0.4)
    lv = mr.levels(data, "tof")
    check(30 <= lv.tissue <= 45 and 3 <= lv.spread <= 12 and lv.air < 10,
          f"levels: tissue {lv.tissue:.0f}, spread {lv.spread:.1f}, background {lv.air:.0f}")
    check(lv.floor < 62 < lv.high < 120, f"the scalp's fat lies between the vessel floor ({lv.floor:.0f}) and the bright "
                                         f"threshold ({lv.high:.0f})")
    m = mr.vessel_mask(data, sp, lv, "tof")
    over = data >= lv.floor
    kept_vessel = m[vessel & over].mean()
    check(kept_vessel > 0.99, f"artery and branch kept ({kept_vessel:.1%} of their voxels above the floor)")
    check(m[fat & over].mean() < 0.01, f"the scalp's fat dropped ({m[fat & over].mean():.2%} kept)")
    check(not any(m[p] for p in specks), "single bright specks dropped")
    check(150 <= lv.peak <= 200 and lv.top >= lv.peak, f"vessel level from the vessels kept ({lv.peak:.0f}, {lv.top:.0f})")
    check(all(a < b for a, b in zip(lv.anchors(), lv.anchors()[1:])), "MR unit anchors rise")

    # a series with nothing that bright: the thresholds stay within its values
    flat = (np.random.default_rng(3).normal(100, 30, (20, 40, 40))).astype(np.float32)
    lf = mr.levels(flat, "t1")
    check(lf.floor <= np.percentile(flat, 99.6) and lf.high <= flat.max() + 1e-3,
          f"thresholds within the data on a wide-spread series (floor {lf.floor:.0f}, high {lf.high:.0f}, max {flat.max():.0f})")

    # ------------------------------------------------------------------ presets
    names = [p.name for p in tf_model.mr_presets()]
    check(all(p.mr_units for p in tf_model.mr_presets()) and "MR Angio (TOF) - Arteries" in names
          and "MR Venography (phase contrast) - Veins" in names and "MR - Head surface" in names,
          f"MR presets in MR units ({names})")
    art = next(p for p in tf_model.mr_presets() if p.name == "MR Angio (TOF) - Arteries")
    fit = mr.fit_preset(art, lv)
    xs = [p.x for p in fit.curves[0].points]
    check(not fit.mr_units and fit.mr_clean and abs(xs[0] - lv.floor) < 1e-6 and abs(xs[2] - lv.peak) < 1e-6
          and xs == sorted(xs), f"fitted: the arteries' curve from the floor to the vessel level ({[round(v) for v in xs]})")
    d = fit.to_dict()
    back = tf_model.TransferFunction.from_dict(d)
    check(back.mr_clean and not back.mr_units, "mr_clean kept in a saved preset")

    # ------------------------------------------------------------------ the 3D copy
    vol = Volume(data=data, spacing=sp, origin=(0, 0, 0), modality="MR", description="tof_fl3d_tra", frame_uid="f")
    st = VolumeState(vol)
    st.render_factor = 1
    check(st.mr_kind == "tof" and st.tf.name == "Generic (MR / other)", "a TOF state: kind tof, generic curve until 3D")
    st.tf = st.default_mr_preset()
    check(st.tf.name == "MR Angio (TOF) - Arteries" and st.tf.mr_clean, "its default MR preset: arteries, cleaned")
    st.update_render_data()
    rd = st.render_data
    fl = st.mr_levels().floor
    check(st.mr_clean_built and (rd[fat & over] < fl).all() and all(rd[p] < fl for p in specks),
          "3D copy: the fat and the specks below the floor (transparent)")
    check(np.array_equal(rd[vessel], data[vessel]), "3D copy: the vessels as they are")
    check(np.array_equal(vol.data, data), "the series itself (2D) untouched")
    st.tf = st.fit_mr_preset(next(p for p in tf_model.mr_presets() if p.name == "MR - Head surface"))
    st.update_render_data()
    check(not st.mr_clean_built and np.array_equal(st.render_data, data), "head surface: nothing hidden")

    pc = VolumeState(Volume(data=data, spacing=sp, origin=(0, 0, 0), modality="MR",
                            description="flow_pc3d_sag_fast_MSUM", frame_uid="f"))
    check(pc.mr_kind == "pc" and pc.default_mr_preset().name == "MR Venography (phase contrast) - Veins",
          "a phase-contrast series opens on the veins")
    t1 = VolumeState(Volume(data=data, spacing=sp, origin=(0, 0, 0), modality="MR", description="t1_mprage_sag_p2_iso",
                            frame_uid="f"))
    skin = t1.default_mr_preset().curves[0].points
    lt = t1.mr_levels()
    check(lt.air < skin[0].x < lt.tissue, f"T1 head surface starts between background and tissue ({skin[0].x:.0f})")

    # ------------------------------------------------------------------ arteries + veins of two series
    kinds = {"t": "tof", "p": "pc", "p2": "pc", "s": "angio", "m": "t1", "t9": "tof", "x": None}
    infos = [Info("s", 7), Info("t", 17), Info("p", 20), Info("t9", 44), Info("p2", 47), Info("m", 15),
             Info("x", 3, "s2")]
    uid = lambda pr: tuple(i.uid for i in pr) if pr else None  # noqa: E731
    check(uid(mr.pair_series(infos, None, kinds)) == ("t", "p"), "pair: the first TOF (not the vessel scout), the phase "
                                                                  "contrast nearest in series number")
    check(uid(mr.pair_series(infos, "p2", kinds)) == ("t9", "p2"), "pair: an active phase contrast with its nearest TOF")
    check(uid(mr.pair_series(infos, "t9", kinds)) == ("t9", "p2"), "pair: an active TOF with its nearest phase contrast")
    check(mr.pair_series([i for i in infos if i.uid != "p" and i.uid != "p2"], None, kinds) is None,
          "pair: none without a phase contrast")
    check(uid(mr.pair_series([i for i in infos if i.uid not in ("t", "t9")], None, kinds)) == ("s", "p"),
          "pair: the vessel scout when there is no TOF")

    tof_vol = Volume(data=data, spacing=sp, origin=(0, 0, 0), modality="MR", description="tof_fl3d_tra", frame_uid="f",
                     uid="tof")
    pc_data = pc_series()
    pc_vol = Volume(data=pc_data, spacing=(1.0, 0.8, 0.8), origin=(-4, -4, -2), modality="MR",
                    description="flow_pc3d_sag_fast_MSUM", frame_uid="f", uid="pc")
    tl = mr.levels(data, "tof")
    tm = mr.vessel_mask(data, sp, tl, "tof")
    pl = mr.levels(pc_data, "pc")
    pm = mr.vessel_mask(pc_data, pc_vol.spacing, pl, "pc")
    check(pm.sum() > 500 and not pm[:, :5, :5].any(), f"phase contrast: vein and artery kept ({int(pm.sum())} voxels)")
    fused = mr.fuse(tof_vol, tl, tm, pc_vol, pl, pm)
    check(fused is not None and fused.uid == "mrvessels:tof:pc" and fused.description.startswith(mr.FUSED_PREFIX)
          and mr.sequence_kind(fused.description) == "fused" and fused.frame_uid == "f",
          f"fused: one series of both ({fused.description if fused else None})")

    def at(x, y, z):
        i = np.rint(fused.world_to_index(np.array([x, y, z], float))).astype(int)
        return int(fused.data[tuple(i)])
    check(at(18, 24, 20) >= 250, f"the artery red: +{at(18, 24, 20)} (over 2.5 MR units)")
    check(at(30, 36, 10) <= -250, f"the vein blue: {at(30, 36, 10)}")
    check(at(40, 10, 20) == 0, "nothing elsewhere")
    zz, yy, xx = np.mgrid[0:fused.data.shape[0], 0:fused.data.shape[1], 0:fused.data.shape[2]]
    w = fused.index_to_world(np.stack([zz, yy, xx], -1))
    by_artery = (np.hypot(w[..., 0] - 18, w[..., 1] - 24) < 3.0) & (w[..., 2] > 2) & (w[..., 2] < 33)
    check(by_artery.any() and not (fused.data[by_artery] < 0).any(),
          "the phase contrast's artery left out beside the TOF's (no blue within 3 mm of it in the TOF's slab)")
    check(max(fused.spacing) == min(fused.spacing) == min(sp), f"isotropic at the TOF's finest spacing ({fused.spacing})")
    small = mr.fuse(tof_vol, tl, tm, pc_vol, pl, pm, budget=2e5)
    check(small.data.size <= 2.4e5 and small.spacing[0] > min(sp), f"a smaller budget: a coarser grid "
                                                                     f"({small.data.shape}, {small.spacing[0]:.2f} mm)")
    other = Volume(data=pc_data, spacing=(1.0, 0.8, 0.8), origin=(-4, -4, -2), modality="MR", description="pc",
                   frame_uid="g", uid="pc2")
    check(mr.fuse(tof_vol, tl, tm, other, pl, pm) is None, "no fusion across frames of reference")
    check(mr.fuse(tof_vol, tl, np.zeros_like(tm), pc_vol, pl, pm) is None, "no fusion without arteries")
    fst = VolumeState(fused)
    check(fst.mr_kind == "fused" and fst.default_mr_preset().name == "MR Arteries (TOF) + Veins (phase contrast)"
          and [p.name for p in tf_model.mr_presets("fused")] == ["MR Arteries (TOF) + Veins (phase contrast)"],
          "the fused series opens on its own preset, the only MR one it lists")

    # ------------------------------------------------------------------ the 3D window
    from dcv.main_window import MainWindow
    app = QApplication(sys.argv)
    w = MainWindow()
    st2 = VolumeState(Volume(data=data.copy(), spacing=sp, origin=(0, 0, 0), modality="MR", description="tof_fl3d_tra",
                             frame_uid="f"))
    vw = w.vr_window(st2)
    vw.resize(900, 700)
    vw.show()
    app.processEvents()
    check(st2.tf.name == "MR Angio (TOF) - Arteries", f"3D of a TOF opens on its arteries ({st2.tf.name})")
    items = [vw.preset_combo.itemText(i) for i in range(vw.preset_combo.count())]
    check("★ MR Angio (TOF) - Arteries" in items and "★ Generic (MR / other)" in items
          and not any("CT" in t for t in items if t.startswith("★")),
          f"an MR lists the MR presets, not the CT ones ({len(items)} items)")
    check(vw.preset_combo.currentText() == "★ MR Angio (TOF) - Arteries", "the preset shown is the one in use")
    i = items.index("★ MR - Head surface")
    vw.preset_combo.setCurrentIndex(i)
    vw._on_preset_selected(i)
    app.processEvents()
    check(st2.tf.name == "MR - Head surface" and not st2.tf.mr_units and not st2.mr_clean_built,
          "choosing the head surface: fitted, and the 3D copy rebuilt without hiding")
    i = items.index("★ MR Venography (phase contrast) - Veins")
    vw.preset_combo.setCurrentIndex(i)
    vw._on_preset_selected(i)
    app.processEvents()
    check(st2.mr_clean_built and (st2.render_data[fat & over] < st2.mr_levels().floor).all(),
          "choosing a cleaned preset hides the fat again")
    vw.vr.snapshot(out_dir + "/mr_tof_synthetic.png", scale=1)
    check(not any(t.startswith("⇄") for t in items), "no partner series: nothing to combine in the preset list")
    vw.close()

    # the preset list of a TOF whose study has a phase contrast: combine them from there
    for i in infos:
        i.description = {"t": "tof_fl3d_tra", "p": "flow_pc3d_sag_fast_MSUM"}.get(i.uid, i.uid)
    w.series = {i.uid: i for i in infos}
    w._mr_kinds = dict(kinds)
    asked = []
    w.open_mr_vessels = lambda uid=None: asked.append(uid)
    st3 = VolumeState(Volume(data=data.copy(), spacing=sp, origin=(0, 0, 0), modality="MR", description="tof_fl3d_tra",
                             frame_uid="f", uid="t"))
    vw3 = w.vr_window(st3)
    app.processEvents()
    items = [vw3.preset_combo.itemText(i) for i in range(vw3.preset_combo.count())]
    k = next((i for i, t in enumerate(items) if t.startswith("⇄ Combine")), None)
    check(k is not None and k == len(items) - 1, "a TOF with a phase contrast: 'Combine' at the end of its presets")
    vw3._on_preset_selected(k)
    app.processEvents()
    check(asked == ["t"] and vw3.preset_combo.currentText() == "★ MR Angio (TOF) - Arteries",
          "choosing it combines this TOF with its phase contrast; the preset in use stays shown")
    entries = w._combine_entries(VolumeState(Volume(data=data[:4], spacing=sp, origin=(0, 0, 0), modality="MR",
                                                    description="MR arteries + veins (a + b)", uid="mrvessels:t:p")))
    check([e[0] for e in entries] == ["⇄ tof_fl3d_tra alone (arteries)", "⇄ flow_pc3d_sag_fast_MSUM alone (veins)",
                                      "◉ Brain structures with these vessels (from m, under a minute)..."],
          "the combined view offers each series alone, and the brain of the study's T1 (m)")
    vw3.close()
    w.close()
except Exception:
    traceback.print_exc()
    errors.append("exception")
print(f"errors: {len(errors)}")
sys.exit(1 if errors else 0)
