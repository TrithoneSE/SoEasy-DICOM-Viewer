"""Image files (JPG / PNG / BMP / TIFF) as series: angiography runs exported from a workstation as pictures,
one file per frame, e.g. "SITI, NY - DSA.Seq10.Ser5.Img30.jpg" (Seq = one run of one plane, Ser = the series
number on the console; biplane runs are two Seq with the same Ser: A and B; Img = frame number).

Such an export has no DICOM header: no pixel spacing, frame time or patient geometry. A run is shown as a movie
(frame time ASSUMED_FRAME_MS), DSA subtracts its frames like an XA run (mask = frame 2), and grey pictures are kept
as 8-bit grey (they were windowed by the console already). Files that do not follow that naming are used only when
what was opened holds no DICOM image and no such run (a DICOM CD often carries a viewer with its own pictures):
then each folder is one series in natural name order.
"""

from __future__ import annotations

import os
import re

import numpy as np

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
ASSUMED_FRAME_MS = 100.0            # 10 frames / s: the export carries no frame time (change it in the cine bar)
EXPORT_NAME = re.compile(r"^(?P<stem>.*?)\.Seq(?P<seq>\d+)\.Ser(?P<ser>\d+)\.Img(?P<img>\d+)\.[a-z]+$", re.I)


def is_image_file(path):
    return path.lower().endswith(IMAGE_EXT)


def _natural(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def _patient_and_study(stem):
    """'SITI, NY - DSA' -> ('SITI, NY', 'DSA'); without ' - ' the whole stem is the patient."""
    if " - " in stem:
        p, s = stem.rsplit(" - ", 1)
        return p.strip(), s.strip()
    return stem.strip(), ""


def group_images(files, use_unnamed):
    """Image files -> SeriesInfo list (one per run). `use_unnamed`: also files without the Seq / Ser / Img naming
    (one series per folder), when no file has that naming."""
    from .loader import SeriesInfo
    runs, folders = {}, {}
    for f in files:
        m = EXPORT_NAME.match(os.path.basename(f))
        if m:
            key = (os.path.dirname(f), m["stem"], int(m["seq"]))
            runs.setdefault(key, (int(m["ser"]), []))[1].append((int(m["img"]), f))
        else:
            folders.setdefault(os.path.dirname(f), []).append(f)
    if runs or not use_unnamed:
        folders = {}

    # planes: the runs of one console series in Seq order are A, B (only when there are exactly two)
    per_ser = {}
    for (d, stem, seq), (ser, _) in runs.items():
        per_ser.setdefault((d, stem, ser), []).append(seq)
    out = []
    for (d, stem, seq), (ser, frames) in runs.items():
        seqs = sorted(per_ser[(d, stem, ser)])
        plane = " " + "AB"[seqs.index(seq)] if len(seqs) == 2 else ""
        frames.sort()
        patient, study = _patient_and_study(stem)
        out.append(SeriesInfo(
            uid=f"img:{d}|{stem}|{seq}", files=[f for _, f in frames], description=f"Series {ser}{plane} (images)",
            modality="XA" if len(frames) > 2 else "OT", patient=patient, series_number=ser, instance=seq,
            study_uid=f"img:{d}|{stem}", study_desc=study or "Images", kind="images"))
    for d, fs in folders.items():
        fs.sort(key=lambda p: _natural(os.path.basename(p)))
        name = os.path.basename(d) or d
        out.append(SeriesInfo(
            uid=f"img:{d}", files=fs, description=f"{name} (images)", modality="OT", patient=name,
            study_uid=f"img:{d}", study_desc="Images", kind="images"))
    return out


def _read(path):
    from PIL import Image
    with Image.open(path) as im:
        im.load()
        if im.mode in ("I;16", "I;16B", "I;16L", "I"):
            a = np.asarray(im, np.float32)
            return (a / max(1.0, float(a.max())) * 255).astype(np.uint8)
        return np.asarray(im.convert("L" if im.mode in ("L", "LA", "P", "1") else "RGB"))


def is_color(rgb):
    """A picture with real colour (a 3D rendering), not grey stored as RGB with JPEG chroma noise and a few
    coloured overlay letters (~0.2 % of an exported DSA frame; a 3D rendering ~4 %)."""
    if rgb.ndim != 3:
        return False
    a = rgb[::4, ::4].astype(np.int16)
    d = np.maximum(np.abs(a[..., 0] - a[..., 1]), np.abs(a[..., 1] - a[..., 2]))
    return float((d > 24).mean()) > 0.01


def thumbnail(path, size=128):
    try:
        a = _read(path)
        g = a.mean(axis=-1) if a.ndim == 3 else a
        step = max(1, max(g.shape) // size)
        return np.ascontiguousarray(g[::step, ::step]).astype(np.uint8)
    except Exception:  # noqa: BLE001 - no thumbnail for a broken file
        return None


def load_images(info, progress=None, cancelled=lambda: False):
    """The pictures of one series as a Volume: 8-bit grey (uint8, n × h × w), plus an RGB volume when they are in
    colour. Pictures of another size than the most common one are left out."""
    from collections import Counter
    from .loader import Volume, _read_parallel

    def read(f):
        try:
            return _read(f)
        except Exception:  # noqa: BLE001 - a broken file is skipped
            return None

    imgs = []
    n = len(info.files)
    for i, (f, a) in enumerate(_read_parallel(info.files, read, cancelled)):
        if progress and i % 5 == 0:
            progress(i, n, "Loading images...")
        if a is not None:
            imgs.append((f, a))
    if cancelled():
        raise RuntimeError("Cancelled")
    if not imgs:
        raise RuntimeError("No readable images in this series.")
    size = Counter(a.shape[:2] for _, a in imgs).most_common(1)[0][0]
    imgs = [(f, a) for f, a in imgs if a.shape[:2] == size]
    color = any(a.ndim == 3 for _, a in imgs) and is_color(imgs[len(imgs) // 2][1])
    h, w = size
    data = np.empty((len(imgs), h, w), np.uint8)
    rgb = np.empty((len(imgs), h, w, 3), np.uint8) if color else None
    for i, (_, a) in enumerate(imgs):
        if a.ndim == 3:
            data[i] = (a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114).astype(np.uint8)
            if rgb is not None:
                rgb[i] = a
        else:
            data[i] = a
            if rgb is not None:
                rgb[i] = a[..., None]
    if progress:
        progress(n, n, "Done")
    return Volume(
        data=data, spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0), modality=info.modality,
        description=info.description, patient=info.patient, default_ww=255.0, default_wl=127.5, uid=info.uid,
        files=[f for f, _ in imgs], rgb=rgb, frame_time=ASSUMED_FRAME_MS if len(imgs) > 1 else None,
        dsa_hint={"mask": None, "shift": (0.0, 0.0), "log": False, "recommended": False, "negate": True})
