"""Veins (dural sinuses, the larger veins) of ONE contrast-enhanced T1 MR, with no angiography or venography.

After contrast both arteries and veins are bright on a gradient-echo T1 (MPRAGE, BRAVO / FSPGR, VIBE, T1 FFE / TFE);
on a spin-echo one (SPACE, Cube, VISTA, 2D SE) flowing blood is dark (flow void), so nothing can be found there.
Arteries and veins are then told apart only by where they run and what they join: two trees grow along the bright
vessels and compete for them (phases.compete), veins from the thick vessels outside the brain high up (superior
sagittal sinus) and behind the brain stem (straight, transverse, sigmoid sinuses, the confluence), arteries from the
basal cisterns (circle of Willis, basilar, the middle cerebral arteries in the Sylvian fissures); the places come from
the brain structures (brain.py). The vein tree is what is shown: the artery tree only keeps it off the arteries.

Real studies: a head with a TOF and a phase contrast of the same session (their vessels on its T1, so the answer is
known): 77 % of the veins found, 83 % of what is called a vein is one; the sinuses almost all, the small cortical veins
touching arteries are where it errs. The arteries the same way: 70 %, not shown (an atlas of MR vessels is needed,
as the CT one, dcv/atlas.py). An enhancing tumour is bright too: grow it from a seed first (its segment is left out).
"""

from __future__ import annotations

import re

import numpy as np

from .phases import _thick, compete

VESSEL_FLOOR = 1.45      # bright vessels: above this × the white matter's median, connected to one above HIGH ×
VESSEL_HIGH = 1.8
NEAR_BRAIN_MM = 6.0      # ... within this of the brain (not the diploe's fat, the scalp, the face)
CORE_MM = 1.5            # the trees compete on the vessels' cores first: thin contacts between an artery and a vein drop
ARTERY_MM = 1.0          # artery seeds: at least this much lumen around them
SINUS_MM = 2.0           # vein seeds (the sinuses): at least this
TUMOUR_MARGIN_MM = 2.0   # around a segment that is not a brain structure (a tumour): no vessel
MIN_VEINS_ML = 1.0       # less: no enhancing sinuses (no contrast, or a spin-echo series)

# brain.STRUCTURES numbers
_WM, _THAL, _PUT, _VDC, _STEM = 2, 4, 6, 8, 10


def echo_kind(vol):
    """'gradient', 'spin' or None (unknown) from the first file's ScanningSequence / EchoPulseSequence."""
    try:
        import pydicom
        ds = pydicom.dcmread(vol.files[0], stop_before_pixels=True)
    except Exception:  # noqa: BLE001
        return None
    eps = str(ds.get("EchoPulseSequence", "") or "").upper()
    if eps:
        return "gradient" if eps == "GRADIENT" else "spin"
    seq = ds.get("ScanningSequence")
    seq = {str(s).upper() for s in (seq if isinstance(seq, (list, tuple)) or hasattr(seq, "__iter__")
                                    and not isinstance(seq, str) else [seq])} if seq else set()
    if "GR" in seq:
        return "gradient"
    if seq & {"SE", "EP"}:
        return "spin"
    return None


def has_contrast(vol, kind):
    """A T1 after contrast by its description: 'CM', '+C', 'Gd', 'post'... (mr.sequence_kind 't1c') or a lone 'C'
    ('T1W_3D_C-FS')."""
    return kind == "t1c" or bool(re.search(r"(?:^|[^a-z0-9])c(?:[^a-z0-9+]|$)", (vol.description or "").lower()))


def usable(vol, kind, echo=None):
    """(True, '') when the veins can be looked for on this series, else (False, why)."""
    from . import brain
    if vol.modality != "MR" or kind not in ("t1", "t1c") or not brain.suitable(vol, kind):
        return False, ("This needs a 3D T1 of the head after contrast (gradient echo: MPRAGE, BRAVO / FSPGR, VIBE, "
                       "T1 FFE / TFE).")
    if (echo or echo_kind(vol)) == "spin":
        return False, (f"{vol.description} is a spin-echo T1 (SPACE, Cube, VISTA, SE): flowing blood is dark on it "
                       "(flow void), so its vessels cannot be found. A gradient-echo T1 after contrast (MPRAGE, BRAVO / "
                       "FSPGR, VIBE, T1 FFE / TFE) or a venography (phase contrast, 2D TOF MRV) can.")
    return True, ""


def landmarks(vol, idx):
    """Patient (LPS) places from the brain structures: the midline's x, the thalamus, the ventral diencephalon (the
    hypothalamus' level) and the brain stem (its front and back around the pons, its lowest point)."""
    rng = np.random.default_rng(0)

    def pts(k, n=20000):
        p = np.argwhere(idx == k)
        if len(p) > n:
            p = p[rng.choice(len(p), n, replace=False)]
        return vol.index_to_world(p.astype(float))
    brainp = vol.index_to_world(np.argwhere(idx > 0)[::50].astype(float))
    stem = pts(_STEM)
    up = stem[stem[:, 2] > np.median(stem[:, 2])]
    return dict(mid=float(np.median(brainp[:, 0])), thal=pts(_THAL).mean(0), vdc=pts(_VDC).mean(0),
                stem_front=float(np.percentile(up[:, 1], 3)), stem_back=float(np.percentile(up[:, 1], 97)),
                stem_low=float(np.percentile(stem[:, 2], 2)), put=pts(_PUT, 5000))


def bright_vessels(vol, idx, taken=()):
    """The bright vessels near the brain: above VESSEL_FLOOR × the white matter, joined to one above VESSEL_HIGH ×, in
    pieces of 20 mm³ and more, away from the `taken` segments ((sub, offset) boxes: a tumour)."""
    from . import mr
    from .segment import box_dilate, mm_to_radii
    d = vol.data
    wm = float(np.median(d[idx == _WM]))
    near = box_dilate(idx > 0, tuple(mm_to_radii(NEAR_BRAIN_MM, vol.spacing)))
    for sub, (z0, y0, x0) in taken:
        dz, dy, dx = sub.shape
        m = np.zeros(vol.shape, bool)
        m[z0:z0 + dz, y0:y0 + dy, x0:x0 + dx] = sub.astype(bool)
        near &= ~box_dilate(m, tuple(max(1, r) for r in mm_to_radii(TUMOUR_MARGIN_MM, vol.spacing)))
    lv = mr.Levels(air=0.0, tissue=wm, spread=1.0, floor=VESSEL_FLOOR * wm, high=VESSEL_HIGH * wm, peak=0.0, top=0.0)
    return mr.vessel_mask(np.where(near, d, np.float32(-1e9)) if d.dtype.kind == "f" else np.where(near, d, d.min()),
                          vol.spacing, lv, "t1c") & near


def seeds(vol, vessel, idx, f=None):
    """(artery seeds, vein seeds) of the vessels by where they are (module docstring)."""
    f = f or landmarks(vol, idx)
    vi = np.argwhere(vessel)
    w = vol.index_to_world(vi.astype(float))
    x, y, z = w[:, 0], w[:, 1], w[:, 2]
    dx = np.abs(x - f["mid"])
    at = tuple(vi.T)
    outside = idx[at] == 0
    thick_a = _thick(vessel, vol.spacing, ARTERY_MM)[at]
    thick_v = _thick(vessel, vol.spacing, SINUS_MM)[at]
    vz = f["vdc"][2]
    # arteries: the basal cisterns under the hypothalamus, in front of the brain stem's back; the basilar before the pons
    willis = (z > vz - 14) & (z < vz + 4) & (y < f["stem_back"] - 8) & (y > f["vdc"][1] - 35) & (dx < 28)
    basilar = (dx < 7) & (y < f["stem_front"] + 2) & (y > f["stem_front"] - 12) & (z > f["stem_low"]) & (z < vz)
    sa = thick_a & (willis | basilar)
    # ... the middle cerebral arteries: beside the putamen, out to the Sylvian fissure, at its level
    for side in (-1, 1):
        p = f["put"][(f["put"][:, 0] - f["mid"]) * side > 0]
        if len(p) < 50:
            continue
        lat = np.percentile(np.abs(p[:, 0] - f["mid"]), 95)
        z0, z1 = np.percentile(p[:, 2], [10, 90])
        y0, y1 = np.percentile(p[:, 1], [5, 95])
        s = (x - f["mid"]) * side
        sa |= thick_a & (s > lat + 3) & (s < lat + 22) & (z > z0 - 4) & (z < z1) & (y > y0 - 5) & (y < y1)
    # veins: thick, outside the brain, high up or behind the brain stem down low
    high = z > f["thal"][2] + 25
    back = (y > f["stem_back"] + 10) & (z < f["thal"][2] + 10)
    sv = thick_v & outside & (high | back) & ~sa
    out = []
    for s in (sa, sv):
        m = np.zeros(vessel.shape, bool)
        m[tuple(vi[s].T)] = True
        out.append(m)
    return out[0], out[1]


def split(vol, vessel, idx):
    """(arteries, veins) of the vessels: the two trees on the cores (CORE_MM), the rims then to the core they touch.
    Vessels neither tree reaches are in neither."""
    sa, sv = seeds(vol, vessel, idx)
    core = _thick(vessel, vol.spacing, CORE_MM)
    a, v = compete(core, sa & core, sv & core)
    return compete(vessel, a, v)


def veins(vol, idx, taken=(), progress=None):
    """The veins of a contrast T1 (bool, its grid): bright_vessels, then split. None when it finds no sinuses."""
    say = progress or (lambda _t: None)
    say("Finding the bright vessels...")
    vessel = bright_vessels(vol, idx, taken)
    if not vessel.any():
        return None
    say("Telling the veins from the arteries...")
    _, v = split(vol, vessel, idx)
    if float(v.sum()) * float(np.prod(vol.spacing)) / 1000.0 < MIN_VEINS_ML:
        return None
    return v
