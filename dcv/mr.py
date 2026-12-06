"""MR in 3D: what kind of sequence a series is, the levels of its own intensities, and its vessels.

MR has no fixed scale like HU: the same artery is 120 on one scanner and 900 on another. The MR presets
(tf_model.mr_presets) are written in *MR units* instead, five anchors measured on each series:

    0 = background (air)   1 = tissue (the head's median)   2 = vessel floor   3 = vessel level   4 = brightest vessels

and fit_preset puts every point of a preset on the series' own values between them. The vessel floor is the tissue
level plus a number of its spreads (a robust standard deviation), the vessel level the median of what is kept as vessel.

Vessels (vessel_mask) are found by hysteresis: everything above the floor that is connected to something clearly
brighter (VESSEL_HIGH spreads) and is not a speck. On a time-of-flight angiography that drops the fat of the scalp and
the temporal muscles (bright, but never as bright as flowing blood) and the noise; on a phase-contrast venography the
noise of the background. A curve with mr_clean set shows only those (VolumeState.update_render_data).

Arteries and veins together (fuse): a time-of-flight angiography shows the arteries, a phase-contrast venography the
veins (and some arteries). Both of one study share the patient's coordinates, so their vessels go onto one grid: the
TOF's axes, over the box of both their vessels, as fine as a voxel budget allows. Arteries are stored as +100 × their MR
units (0..650), veins as -100 × theirs: one preset colours both, and interpolating from one to the other passes through
0, where neither curve is. A phase-contrast vessel within ARTERY_MARGIN_MM of a TOF artery is that artery.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

# (floor, high) in spreads above the tissue level, and the smallest piece kept (mm³), per kind of series
VESSEL_K = {"tof": (3.0, 8.0, 3.0), "pc": (4.0, 10.0, 10.0), "angio": (3.0, 8.0, 3.0), "t1c": (4.0, 8.0, 5.0)}
VESSEL_DEFAULT = (3.0, 8.0, 5.0)

KIND_NAMES = {"tof": "time-of-flight angiography", "pc": "phase-contrast venography", "angio": "MR angiography",
              "t1c": "T1 with contrast", "t1": "T1", "t2": "T2", "flair": "FLAIR", "swi": "SWI", "dwi": "diffusion",
              "mip": "projection (MIP)", "other": "MR"}

_WORD = r"(?:^|[^a-z0-9])"
_END = r"(?:[^a-z]|$)"


def sequence_kind(description, image_type=()):
    """'tof', 'pc', 'angio', 't1c', 't1', 't2', 'flair', 'swi', 'dwi', 'mip' or 'other', from the series description
    and its ImageType (Siemens: ANGIO on a TOF and on the summed phase-contrast image, T1 / P on its magnitude and
    phase images)."""
    if (description or "").startswith(FUSED_PREFIX):
        return "fused"
    d = (description or "").lower()
    it = {str(t).upper() for t in image_type or ()}
    if "mip" in d.split("_") or re.search(r"mip|radial|projection", d) or it & {"MIP", "PROJECTION", "MINIMUM"}:
        return "mip"
    if it & {"DIFFUSION", "ADC", "TRACEW", "FA"} or re.search(r"dwi|diff|adc|trace|ep2d_diff|resolve|dti", d):
        return "dwi"
    if re.search(r"pc3d|pc2d|phase.?contrast|flow_pc|" + _WORD + r"(pc|pca|mrv)" + _END + r"|venogra", d):
        # the summed speed image shows the vessels; the magnitude (anatomy) and the phase images of each direction do not
        if "ANGIO" in it or re.search(r"msum|speed|sum", d):
            return "pc"
        return "other" if it & {"T1", "P", "PHASE", "VELOCITY"} else "pc"
    if re.search(r"tof|time.?of.?flight|inhance", d):
        return "tof"
    if re.search(r"swi|swan|venobold|" + _WORD + r"sw" + _END, d) or it & {"SWI"}:
        return "swi"
    if re.search(r"flair|dark.?fluid|" + _WORD + r"df" + _END, d):
        return "flair"
    if re.search(r"t1|mprage|mp.rage|mp2rage|spgr|bravo|tfe|vibe|flash", d):
        if re.search(r"\+ ?c|" + _WORD + r"(cm|gd|gad|post|ce|kontras|contrast|c\+)" + _END + r"|gado|post.?contrast", d):
            return "t1c"
        return "t1"
    if re.search(r"t2|ciss|fiesta|drive|space", d):
        return "t2"
    if "ANGIO" in it or re.search(r"angio|" + _WORD + r"mra" + _END, d):
        return "angio"
    return "other"


FUSED_PREFIX = "MR arteries + veins"
ARTERY_MARGIN_MM = 1.5
FUSE_BUDGET = 40e6          # voxels of the combined grid (int16: 80 MB)
FUSE_MARGIN_MM = 3.0


def image_type_of(vol):
    """ImageType of the first file of a Volume (empty when it cannot be read)."""
    try:
        import pydicom
        f = vol.files[0] if vol.files else None
        if f is None:
            return ()
        return tuple(str(t) for t in pydicom.dcmread(f, stop_before_pixels=True).get("ImageType", []))
    except Exception:  # noqa: BLE001
        return ()


@dataclass
class Levels:
    air: float
    tissue: float
    spread: float
    floor: float        # vessels start here
    high: float         # a vessel holds at least one voxel this bright
    peak: float = 0.0   # median of the vessels kept (vessel_mask fills it in)
    top: float = 0.0    # their bright end

    def anchors(self):
        """Values at MR units 0..4, rising."""
        a = [self.air, self.tissue, self.floor, self.peak or self.high, self.top or self.high * 1.5]
        for i in range(1, 5):
            a[i] = max(a[i], a[i - 1] + 1e-3 * max(1.0, abs(a[i - 1])))
        return a

    def units(self, v):
        """This series' values -> MR units (array; beyond 4 on along the last step)."""
        a = self.anchors()
        v = np.asarray(v, np.float32)
        u = np.interp(v, a, [0.0, 1.0, 2.0, 3.0, 4.0]).astype(np.float32)
        hi = v > a[4]
        if np.any(hi):
            u[hi] = 4 + (v[hi] - a[4]) / (a[4] - a[3])
        lo = v < a[0]
        if np.any(lo):
            u[lo] = (v[lo] - a[0]) / (a[1] - a[0])
        return u

    def value(self, u):
        """MR units -> this series' value (beyond 4: on along the last step)."""
        a = self.anchors()
        if u <= 4:
            return float(np.interp(u, [0, 1, 2, 3, 4], a))
        return a[4] + (u - 4) * (a[4] - a[3])


def _sample(data, n=2_000_000):
    step = max(1, int(round((data.size / n) ** (1 / 3))))
    return np.asarray(data[::step, ::step, ::step], np.float32).ravel()


def levels(data, kind="other"):
    """Background, tissue and vessel thresholds of one series (a sample of ~2 M voxels: some 50 ms)."""
    s = _sample(data)
    med = float(np.median(s))
    up = s[s > med]
    if up.size < 100:
        up = s
    tissue = float(np.median(up))
    spread = float(1.4826 * np.median(np.abs(up - tissue)))
    if spread <= 0:
        spread = max(1e-3, float(np.std(up)))
    low = s[s <= med]
    air = float(np.median(low)) if low.size else float(s.min())
    k_floor, k_high, _ = VESSEL_K.get(kind, VESSEL_DEFAULT)
    # never above what the series holds: a fat-suppressed T1 spreads wide, and its 8 spreads passed its brightest voxel
    floor = min(tissue + k_floor * spread, float(np.percentile(s, 99.5)))
    high = max(floor + 1e-3, min(tissue + k_high * spread, float(np.percentile(s, 99.95))))
    lv = Levels(air=min(air, tissue - 1e-3), tissue=tissue, spread=spread, floor=floor, high=high)
    bright = s[s >= lv.floor]
    if bright.size:
        lv.peak = float(np.median(bright))
        lv.top = float(np.percentile(bright, 99))
    return lv


def vessel_mask(data, spacing, lv, kind="other"):
    """Voxels >= lv.floor connected to one >= lv.high, in pieces of at least the kind's smallest size (mm³). Also sets
    lv.peak / lv.top from what is kept. ~0.6 s on a 512 × 512 × 194 TOF."""
    from .segment import label_regions
    _, _, min_mm3 = VESSEL_K.get(kind, VESSEL_DEFAULT)
    over = data >= lv.floor
    if not over.any():
        return over
    # the box of what is above the floor: the labelling then runs over a fraction of the volume
    idx = [np.flatnonzero(over.any(axis=tuple(a for a in range(3) if a != ax))) for ax in range(3)]
    box = tuple(slice(int(i[0]), int(i[-1]) + 1) for i in idx)
    sub = over[box]
    lab = label_regions(sub, spacing)
    n = int(lab.max()) + 1
    size = np.bincount(lab.ravel(), minlength=n) * float(np.prod(spacing))
    bright = np.bincount(lab[data[box] >= lv.high], minlength=n) > 0
    keep = bright & (size >= min_mm3)
    keep[0] = False
    out = np.zeros(data.shape, bool)
    out[box] = keep[lab]
    kept = data[out]
    if kept.size:
        lv.peak = float(np.median(kept))
        lv.top = float(np.percentile(kept, 99))
    return out


def fit_preset(tf, lv):
    """A copy of an MR preset (tf.mr_units) with its points on this series' values (Levels.value)."""
    out = tf.copy()
    if not getattr(tf, "mr_units", False):
        return out
    for c in out.curves:
        for p in c.points:
            p.x = lv.value(p.x)
    out.mr_units = False
    return out


def default_preset_name(kind):
    """The MR preset 3D opens on for a kind of series (None: the generic one)."""
    return {"fused": "MR Arteries (TOF) + Veins (phase contrast)",
            "tof": "MR Angio (TOF) - Arteries", "angio": "MR Angio (TOF) - Arteries",
            "pc": "MR Venography (phase contrast) - Veins", "t1c": "MR T1 + contrast - Vessels / enhancement",
            "t1": "MR - Head surface", "t2": "MR - Head surface", "flair": "MR - Head surface"}.get(kind)


# --------------------------------------------------------------------------- arteries + veins of two series
def kind_of_info(info):
    """sequence_kind of a SeriesInfo (its first file's ImageType); None when it is no MR or too short for 3D."""
    if info.modality != "MR" or info.count < 20 or getattr(info, "derived", None) is not None:
        return None
    try:
        import pydicom
        it = pydicom.dcmread(info.files[0], stop_before_pixels=True).get("ImageType", []) if info.files else []
    except Exception:  # noqa: BLE001
        it = []
    return sequence_kind(info.description, [str(t) for t in it])


def pair_series(infos, active_uid=None, kinds=None):
    """(TOF, phase contrast) of one study to combine, or None: with the active one when it is either, else the first TOF;
    its partner the one of the same study nearest in series number (a study often has both before and after contrast).
    kinds: {uid: kind} when known (else kind_of_info)."""
    kinds = dict(kinds or {})
    for s in infos:
        if s.uid not in kinds:
            kinds[s.uid] = kind_of_info(s)
    # a real time-of-flight first; another angiography (a vessel scout) only when there is none
    tofs = [s for s in infos if kinds.get(s.uid) == "tof"] or [s for s in infos if kinds.get(s.uid) == "angio"]
    pcs = [s for s in infos if kinds.get(s.uid) == "pc"]
    if not tofs or not pcs:
        return None
    active = next((s for s in infos if s.uid == active_uid), None)
    if active in pcs:
        same = [t for t in tofs if t.study_uid == active.study_uid] or tofs
        return min(same, key=lambda t: abs(t.series_number - active.series_number)), active
    tof = active if active in tofs else min(tofs, key=lambda t: t.series_number)
    same = [p for p in pcs if p.study_uid == tof.study_uid] or pcs
    return tof, min(same, key=lambda p: abs(p.series_number - tof.series_number))


def _mask_box(vol, mask):
    """Patient coordinates of the 8 corners of the box of a mask's voxels (None when empty)."""
    if not mask.any():
        return None
    lo = [int(np.flatnonzero(mask.any(axis=tuple(a for a in range(3) if a != ax)))[0]) for ax in range(3)]
    hi = [int(np.flatnonzero(mask.any(axis=tuple(a for a in range(3) if a != ax)))[-1]) for ax in range(3)]
    corners = np.array([[z, y, x] for z in (lo[0], hi[0]) for y in (lo[1], hi[1]) for x in (lo[2], hi[2])], float)
    return vol.index_to_world(corners)


def _affine(src, dst):
    """(a, dz, dy, dx): index of src at index (z, y, x) of dst = a + z dz + y dy + x dx (both grids linear)."""
    to = lambda zyx: src.world_to_index(dst.index_to_world(zyx))    # noqa: E731
    a = to(np.zeros(3))
    return a, *(to(np.eye(3)[k]) - a for k in range(3))


def _trilinear(data, qz, qy, qx):
    """data at float indices (inside the grid)."""
    nz, ny, nx = data.shape
    z0 = np.clip(np.floor(qz).astype(np.int32), 0, nz - 1)
    y0 = np.clip(np.floor(qy).astype(np.int32), 0, ny - 1)
    x0 = np.clip(np.floor(qx).astype(np.int32), 0, nx - 1)
    z1, y1, x1 = np.minimum(z0 + 1, nz - 1), np.minimum(y0 + 1, ny - 1), np.minimum(x0 + 1, nx - 1)
    fz, fy, fx = (np.clip(q - f, 0, 1).astype(np.float32) for q, f in ((qz, z0), (qy, y0), (qx, x0)))
    out = np.zeros(qz.shape, np.float32)
    for zz, wz in ((z0, 1 - fz), (z1, fz)):
        for yy, wy in ((y0, 1 - fy), (y1, fy)):
            for xx, wx in ((x0, 1 - fx), (x1, fx)):
                out += data[zz, yy, xx].astype(np.float32) * (wz * wy * wx)
    return out


def _paint(out, src, lv, mask, near, sign, allowed=None, progress=None):
    """Write sign × 100 × MR units of src where its (nearest) mask or the voxel around it lies; around it at most 1.99
    units (no curve there), so the surface follows the values, not the voxel steps. allowed(z) -> bool slice or None.
    Returns the target voxels in the mask."""
    a, dz, dy, dx = _affine(src, out)
    nz, ny, nx = out.data.shape
    sz, sy, sx = src.data.shape
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float32)
    plane = [a[k] + yy * dy[k] + xx * dx[k] for k in range(3)]
    hit = np.zeros(out.data.shape, bool)
    for z in range(nz):
        q = [plane[k] + z * dz[k] for k in range(3)]
        iz, iy, ix = (np.rint(v).astype(np.int32) for v in q)
        ok = (iz >= 0) & (iz < sz) & (iy >= 0) & (iy < sy) & (ix >= 0) & (ix < sx)
        if not ok.any():
            continue
        sel = np.zeros((ny, nx), bool)
        sel[ok] = near[iz[ok], iy[ok], ix[ok]]
        if allowed is not None:
            sel &= allowed(z)
        sel &= out.data[z] == 0
        if not sel.any():
            continue
        u = _trilinear(src.data, q[0][sel], q[1][sel], q[2][sel])
        u = lv.units(u)
        inside = mask[iz[sel], iy[sel], ix[sel]]
        u = np.where(inside, u, np.minimum(u, 1.99))
        out.data[z][sel] = np.clip(np.rint(sign * 100 * np.clip(u, 0, 6.5)), -650, 650).astype(np.int16)
        h = np.zeros((ny, nx), bool)
        h[sel] = inside
        hit[z] = h
        if progress is not None and z % 16 == 0:
            progress(z, nz)
    return hit


def fuse(tof, tof_lv, tof_mask, pc, pc_lv, pc_mask, budget=FUSE_BUDGET, progress=None):
    """One Volume with the TOF's arteries (+100 × units) and the phase contrast's veins (-100 × units) on a grid along
    the TOF's axes over the box of both their vessels. None when either has no vessels or they share no coordinates."""
    from .loader import Volume
    from .segment import box_dilate, mm_to_radii
    if tof.frame_uid and pc.frame_uid and tof.frame_uid != pc.frame_uid:
        return None
    boxes = [b for b in (_mask_box(tof, tof_mask), _mask_box(pc, pc_mask)) if b is not None]
    if len(boxes) < 2:
        return None
    D = np.asarray(tof.direction, float)
    o = np.asarray(tof.origin, float)
    c = (np.vstack(boxes) - o) @ D                     # along the TOF's x, y, z
    cmin, cmax = c.min(0) - FUSE_MARGIN_MM, c.max(0) + FUSE_MARGIN_MM
    size = cmax - cmin
    s = max(min(tof.spacing), float(np.cbrt(np.prod(size) / budget)))
    nx, ny, nz = (int(np.ceil(v / s)) + 1 for v in size)
    origin = tuple(o + D @ cmin)
    out = Volume(data=np.zeros((nz, ny, nx), np.int16), spacing=(s, s, s), origin=origin, modality="MR",
                 description=f"{FUSED_PREFIX} ({tof.description} + {pc.description})", patient=tof.patient,
                 default_ww=1300.0, default_wl=0.0, uid=f"mrvessels:{tof.uid}:{pc.uid}", files=[], direction=D,
                 frame_uid=tof.frame_uid or pc.frame_uid)
    step = (lambda f: (lambda z, n: progress(f + 0.5 * z / n))) if progress else (lambda f: None)
    arteries = _paint(out, tof, tof_lv, tof_mask, box_dilate(tof_mask, (1, 1, 1)), 1, progress=step(0.0))
    keep_off = box_dilate(arteries, tuple(max(1, r) for r in mm_to_radii(ARTERY_MARGIN_MM, out.spacing)))
    _paint(out, pc, pc_lv, pc_mask, box_dilate(pc_mask, (1, 1, 1)), -1,
           allowed=lambda z: ~keep_off[z], progress=step(0.5))
    return out
