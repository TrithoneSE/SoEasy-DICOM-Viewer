"""Video export of a viewport's frames (a DSA / XA run, a cine loop, or the slices of a stack): MP4 (H.264) through
Windows Media Foundation, which every Windows 10 / 11 has (no extra package; an "N" edition without the Media
Feature Pack lacks it: then GIF), or an animated GIF through Pillow.

Each frame is drawn the way the viewport shows it (window, DSA subtraction, colour map, filter, rotation / flip),
at the image's own resolution corrected for its pixel spacing, without the viewport's zoom, pan or overlay text.
"""

from __future__ import annotations

import ctypes
import os
import re
from ctypes import POINTER, byref, c_int64, c_long, c_uint32, c_uint64, c_void_p, c_wchar_p
from fractions import Fraction

import numpy as np

# --------------------------------------------------------------- Media Foundation (H.264 in .mp4)


class _GUID(ctypes.Structure):
    _fields_ = [("d1", c_uint32), ("d2", ctypes.c_uint16), ("d3", ctypes.c_uint16), ("d4", ctypes.c_ubyte * 8)]


def _guid(s):
    """'xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx' -> GUID (no uuid module: the build leaves hashlib out)."""
    h = s.replace("-", "")
    return _GUID(int(h[:8], 16), int(h[8:12], 16), int(h[12:16], 16),
                 (ctypes.c_ubyte * 8)(*bytes.fromhex(h[16:])))


MF_MT_MAJOR_TYPE = _guid("48eba18e-f8c9-4687-bf11-0a74c9f96a8f")
MF_MT_SUBTYPE = _guid("f7e34c9a-42e8-4714-b74b-cb29d72c35e5")
MF_MT_AVG_BITRATE = _guid("20332624-fb0d-4d9e-bd0d-cbf6786c102e")
MF_MT_INTERLACE_MODE = _guid("e2724bb8-e676-4806-b4b2-a8d6efb44ccd")
MF_MT_FRAME_SIZE = _guid("1652c33d-d6b2-4012-b834-72030849a37d")
MF_MT_FRAME_RATE = _guid("c459a2e8-3d2c-4e44-b132-fee5156c7bb0")
MF_MT_PIXEL_ASPECT_RATIO = _guid("c6376a1e-8d0a-4027-be45-6d9a0ad39bb6")
MF_MT_DEFAULT_STRIDE = _guid("644b4e48-1e02-4516-b0eb-c01ca9d49ac6")
MF_MT_MPEG2_PROFILE = _guid("ad76a80b-2d5c-4e0b-b375-64e520137036")
MF_SINK_WRITER_DISABLE_THROTTLING = _guid("08b845d8-2b74-4afe-9d53-be16d2d5ae4f")
MFMediaType_Video = _guid("73646976-0000-0010-8000-00aa00389b71")
MFVideoFormat_H264 = _guid("34363248-0000-0010-8000-00aa00389b71")
MFVideoFormat_RGB32 = _guid("00000016-0000-0010-8000-00aa00389b71")
MF_VERSION = 0x00020070
MFVideoInterlace_Progressive = 2
H264_PROFILE_HIGH = 100

# vtable slots (IUnknown 0-2, IMFAttributes 3-32, then the interface's own methods)
_RELEASE = 2
_SET_UINT32, _SET_UINT64, _SET_GUID = 21, 22, 24
_SW_ADD_STREAM, _SW_SET_INPUT, _SW_BEGIN, _SW_WRITE, _SW_FINALIZE = 3, 4, 5, 6, 11
_BUF_LOCK, _BUF_UNLOCK, _BUF_SET_LENGTH = 3, 4, 6
_SAMPLE_SET_TIME, _SAMPLE_SET_DURATION, _SAMPLE_ADD_BUFFER = 36, 38, 42


class VideoError(RuntimeError):
    pass


def _com(obj, slot, argtypes, *args):
    vtbl = ctypes.cast(obj, POINTER(POINTER(c_void_p))).contents
    fn = ctypes.WINFUNCTYPE(c_long, c_void_p, *argtypes)(vtbl[slot])
    hr = fn(obj, *args)
    if hr < 0:
        raise VideoError(f"Media Foundation error 0x{hr & 0xFFFFFFFF:08X}")
    return hr


def _release(obj):
    if obj:
        vtbl = ctypes.cast(obj, POINTER(POINTER(c_void_p))).contents
        ctypes.WINFUNCTYPE(c_uint32, c_void_p)(vtbl[_RELEASE])(obj)


def _ok(hr, what):
    if hr < 0:
        raise VideoError(f"{what} failed (0x{hr & 0xFFFFFFFF:08X})")


def mp4_available():
    """Whether Windows Media Foundation (and so the H.264 encoder) can be loaded."""
    if os.name != "nt":
        return False
    try:
        ctypes.WinDLL("mfplat.dll")
        ctypes.WinDLL("mfreadwrite.dll")
        return True
    except OSError:
        return False


class Mp4Writer:
    """H.264 .mp4 writer: Media Foundation sink writer, RGB frames in (converted to NV12 by Windows).
    Width and height must be even."""

    def __init__(self, path, width, height, fps, bitrate=None):
        if width % 2 or height % 2:
            raise VideoError("width and height must be even")
        self.w, self.h = int(width), int(height)
        fr = Fraction(float(fps)).limit_denominator(1001)
        self.num, self.den = fr.numerator, fr.denominator
        self.k = 0
        self.writer = None
        self._mf = ctypes.WinDLL("mfplat.dll")
        self._rw = ctypes.WinDLL("mfreadwrite.dll")
        ole = ctypes.WinDLL("ole32.dll")
        hr = ole.CoInitializeEx(None, 0x2)                 # STA like Qt's thread; S_FALSE = already initialised
        self._co = hr >= 0
        self._ole = ole
        _ok(self._mf.MFStartup(c_uint32(MF_VERSION), c_uint32(0)), "MFStartup")
        self._started = True
        try:
            self._open(path, bitrate or self._bitrate())
        except Exception:
            self._cleanup()
            raise

    def _bitrate(self):
        bps = self.w * self.h * self.num / self.den * 0.25
        return int(min(40e6, max(4e6, bps)))

    def _media_type(self, subtype, bitrate=None, stride=None):
        mt = c_void_p()
        _ok(self._mf.MFCreateMediaType(byref(mt)), "MFCreateMediaType")
        g, u32, u64 = (POINTER(_GUID), POINTER(_GUID)), (POINTER(_GUID), c_uint32), (POINTER(_GUID), c_uint64)
        _com(mt, _SET_GUID, g, byref(MF_MT_MAJOR_TYPE), byref(MFMediaType_Video))
        _com(mt, _SET_GUID, g, byref(MF_MT_SUBTYPE), byref(subtype))
        _com(mt, _SET_UINT32, u32, byref(MF_MT_INTERLACE_MODE), MFVideoInterlace_Progressive)
        _com(mt, _SET_UINT64, u64, byref(MF_MT_FRAME_SIZE), (self.w << 32) | self.h)
        _com(mt, _SET_UINT64, u64, byref(MF_MT_FRAME_RATE), (self.num << 32) | self.den)
        _com(mt, _SET_UINT64, u64, byref(MF_MT_PIXEL_ASPECT_RATIO), (1 << 32) | 1)
        if bitrate:
            _com(mt, _SET_UINT32, u32, byref(MF_MT_AVG_BITRATE), int(bitrate))
            _com(mt, _SET_UINT32, u32, byref(MF_MT_MPEG2_PROFILE), H264_PROFILE_HIGH)
        if stride:
            _com(mt, _SET_UINT32, u32, byref(MF_MT_DEFAULT_STRIDE), int(stride))   # > 0: top row first
        return mt

    def _open(self, path, bitrate):
        attrs = c_void_p()
        _ok(self._mf.MFCreateAttributes(byref(attrs), c_uint32(1)), "MFCreateAttributes")
        try:
            _com(attrs, _SET_UINT32, (POINTER(_GUID), c_uint32), byref(MF_SINK_WRITER_DISABLE_THROTTLING), 1)
            writer = c_void_p()
            if os.path.exists(path):
                os.remove(path)
            _ok(self._rw.MFCreateSinkWriterFromURL(c_wchar_p(os.path.abspath(path)), None, attrs, byref(writer)),
                "Creating the video file")
            self.writer = writer
        finally:
            _release(attrs)
        out_t = self._media_type(MFVideoFormat_H264, bitrate=bitrate)
        try:
            stream = c_uint32()
            _com(self.writer, _SW_ADD_STREAM, (c_void_p, POINTER(c_uint32)), out_t, byref(stream))
            self.stream = stream.value
        finally:
            _release(out_t)
        in_t = self._media_type(MFVideoFormat_RGB32, stride=self.w * 4)
        try:
            _com(self.writer, _SW_SET_INPUT, (c_uint32, c_void_p, c_void_p), self.stream, in_t, None)
        finally:
            _release(in_t)
        _com(self.writer, _SW_BEGIN, ())

    def _time(self, k):
        return int(round(k * 10_000_000 * self.den / self.num))       # 100 ns units

    def write(self, rgb):
        """One frame: (h, w, 3) uint8 RGB."""
        rgb = np.asarray(rgb)
        if rgb.shape != (self.h, self.w, 3):
            raise VideoError(f"frame size {rgb.shape[1]}×{rgb.shape[0]} differs from {self.w}×{self.h}")
        bgrx = np.empty((self.h, self.w, 4), np.uint8)
        bgrx[..., 0], bgrx[..., 1], bgrx[..., 2], bgrx[..., 3] = rgb[..., 2], rgb[..., 1], rgb[..., 0], 255
        n = bgrx.nbytes
        buf, sample = c_void_p(), c_void_p()
        try:
            _ok(self._mf.MFCreateMemoryBuffer(c_uint32(n), byref(buf)), "MFCreateMemoryBuffer")
            ptr = POINTER(ctypes.c_ubyte)()
            _com(buf, _BUF_LOCK, (POINTER(POINTER(ctypes.c_ubyte)), c_void_p, c_void_p), byref(ptr), None, None)
            ctypes.memmove(ptr, bgrx.ctypes.data, n)
            _com(buf, _BUF_UNLOCK, ())
            _com(buf, _BUF_SET_LENGTH, (c_uint32,), n)
            _ok(self._mf.MFCreateSample(byref(sample)), "MFCreateSample")
            _com(sample, _SAMPLE_ADD_BUFFER, (c_void_p,), buf)
            t0, t1 = self._time(self.k), self._time(self.k + 1)
            _com(sample, _SAMPLE_SET_TIME, (c_int64,), t0)
            _com(sample, _SAMPLE_SET_DURATION, (c_int64,), t1 - t0)
            _com(self.writer, _SW_WRITE, (c_uint32, c_void_p), self.stream, sample)
            self.k += 1
        finally:
            _release(sample)
            _release(buf)

    def close(self):
        try:
            if self.writer and self.k:
                _com(self.writer, _SW_FINALIZE, ())
        finally:
            self._cleanup()

    def _cleanup(self):
        _release(self.writer)
        self.writer = None
        if getattr(self, "_started", False):
            self._mf.MFShutdown()
            self._started = False
        if getattr(self, "_co", False):
            self._ole.CoUninitialize()
            self._co = False


# ---------------------------------------------------------------------------------------------- GIF


class GifWriter:
    """Animated GIF (loops forever). Grey frames keep all 256 grey levels; colour frames get an adaptive palette."""

    def __init__(self, path, width, height, fps):
        self.path, self.w, self.h = path, width, height
        self.ms = max(20, int(round(1000.0 / fps / 10.0)) * 10)        # GIF delays are in 1/100 s
        self.frames = []

    def write(self, rgb):
        from PIL import Image
        rgb = np.asarray(rgb)
        if (rgb[..., 0] == rgb[..., 1]).all() and (rgb[..., 1] == rgb[..., 2]).all():
            self.frames.append(Image.fromarray(np.ascontiguousarray(rgb[..., 0]), "L"))
        else:
            self.frames.append(Image.fromarray(rgb, "RGB").quantize(256, method=Image.Quantize.MEDIANCUT))

    def close(self):
        if self.frames:
            self.frames[0].save(self.path, save_all=True, append_images=self.frames[1:], duration=self.ms, loop=0,
                                optimize=False, disposal=1)
        self.frames = []


# --------------------------------------------------------------------------------------- rendering


def even(v):
    return max(2, int(round(v / 2.0)) * 2)


def native_size(view):
    """(w, h) of the viewport's image without zoom: its pixels, stretched along the coarser pixel spacing so the
    proportions are right (the finer spacing stays one pixel)."""
    (h, w) = view._shapes()[-1]
    sr, sc = view._disp_spacing()
    f = min(sr, sc)
    return w * sc / f, h * sr / f


def output_size(view, max_side=None):
    w, h = native_size(view)
    if max_side and max(w, h) > max_side:
        s = max_side / max(w, h)
        w, h = w * s, h * s
    return even(w), even(h)


def render_frame(view, k, size, counter=False):
    """Frame k of the viewport as an (h, w, 3) uint8 RGB array of `size` (w, h)."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QColor, QFont, QImage, QPainter
    old = view.index
    view.index = int(k)
    try:
        img = view._compose()
    finally:
        view.index = old
    w, h = size
    img = img.scaled(w, h, Qt.IgnoreAspectRatio, Qt.SmoothTransformation).convertToFormat(QImage.Format_RGB888)
    if counter:
        p = QPainter(img)
        p.setRenderHint(QPainter.Antialiasing, True)
        f = QFont("Segoe UI")
        f.setPixelSize(max(12, h // 40))
        p.setFont(f)
        t = f"{int(k) + 1}/{view.count()}"
        fm = p.fontMetrics()
        pos = QPointF(w - fm.horizontalAdvance(t) - 8, h - 8)
        p.setPen(QColor(0, 0, 0))
        p.drawText(pos + QPointF(1, 1), t)
        p.setPen(QColor(255, 255, 255))
        p.drawText(pos, t)
        p.end()
    ptr = img.constBits()
    a = np.frombuffer(ptr, np.uint8, img.sizeInBytes()).reshape(h, img.bytesPerLine())[:, :w * 3]
    return a.reshape(h, w, 3).copy()


def safe_name(text):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\-. ]+", " ", text or "video")).strip(" ._") or "video"


def export(view, path, first, last, fps, size, counter=False, progress=None):
    """Write frames first..last (inclusive, 0-based) of the viewport to `path` (.mp4 or .gif).
    progress(done, total) -> False cancels. Returns the number of frames written."""
    w, h = size
    gif = path.lower().endswith(".gif")
    out = GifWriter(path, w, h, fps) if gif else Mp4Writer(path, w, h, fps)
    ks = list(range(int(first), int(last) + 1)) if last >= first else list(range(int(first), int(last) - 1, -1))
    done = 0
    try:
        for i, k in enumerate(ks):
            if progress is not None and progress(i, len(ks)) is False:
                break
            out.write(render_frame(view, k, size, counter))
            done += 1
    finally:
        out.close()
    if done < len(ks) and os.path.exists(path):
        os.remove(path)                       # cancelled: no half video left behind
    return done


# ------------------------------------------------------------------------------- all runs of a study

DSA_MODALITIES = ("XA", "RF", "XRF")


def is_run(info):
    """Series worth a video of its own: an angiography / fluoroscopy run, a multiframe loop or a picture run."""
    return info.count > 1 and (info.frames > 1 or info.kind == "images" or info.modality in DSA_MODALITIES)


def dsa_candidate(info):
    """Subtraction makes sense for X-ray runs of 3 frames or more (DICOM XA / RF; exported angiography pictures
    are XA too, images.py)."""
    return info.modality in DSA_MODALITIES and info.count > 2


def run_name(info):
    """File name stem of a run: its description without '(images)', with the series number when it lacks one."""
    desc = re.sub(r"\s*\(images\)\s*$", "", info.description or "").strip()
    num = str(info.series_number or "").strip()
    if num and num not in re.findall(r"\d+", desc):
        desc = f"S{num} {desc}".strip()
    return safe_name(desc or "run")


def batch_jobs(infos, mode):
    """(info, dsa, stem) to write: mode 'dsa' (subtracted where it applies, else original), 'original' or 'both'
    (both files where subtraction applies)."""
    jobs = []
    for info in infos:
        stem = run_name(info)
        sub = dsa_candidate(info)
        if mode in ("original", "both") or not sub:
            jobs.append((info, False, stem))
        if mode in ("dsa", "both") and sub:
            jobs.append((info, True, stem))
    return jobs


def _unique(path, used):
    base, ext = os.path.splitext(path)
    k, p = 2, path
    while p.lower() in used:
        p, k = f"{base} ({k}){ext}", k + 1
    used.add(p.lower())
    return p


def planned_paths(jobs, folder, ext):
    used = set()
    return [_unique(os.path.join(folder, stem + (" DSA" if dsa else "") + ext), used) for _info, dsa, stem in jobs]


def export_all(jobs, folder, ext=".mp4", fps=None, max_side=1920, counter=False, load=None, progress=None):
    """One video per job in `folder`. load(info) -> VolumeState (main window: its cache or a fresh load).
    fps None: each run's own frame rate. progress(done, total, text) -> False cancels (the video being written is
    removed, those finished stay). Returns [(path, frames)] written."""
    from PySide6.QtCore import Qt
    from .slice_view import SliceView
    view = SliceView()                                    # never shown: renders the frames only
    view.setAttribute(Qt.WA_DontShowOnScreen, True)
    paths = planned_paths(jobs, folder, ext)
    total = max(1, sum(info.count for info, _d, _s in jobs))
    done, out = 0, []
    used = {p.lower() for p in paths}
    try:
        for (info, dsa, stem), path in zip(jobs, paths):
            text = f"{os.path.basename(path)}  ({len(out) + 1} of {len(jobs)})"
            if progress is not None and progress(done, total, text) is False:
                break
            st = load(info)
            view.set_state(st)
            n = view.count()
            if dsa:
                view.index = n // 2                       # the DSA window is judged on a frame with contrast
                on = view.set_dsa(True)                   # False: colour run
                if on and view.dsa.mask_is_flat():        # subtracted by the console already: as it is
                    on = view.set_dsa(False)
                if not on:
                    if any(j[0] is info and not j[1] for j in jobs):
                        done += info.count
                        continue                          # its original is written anyway
                    used.discard(path.lower())
                    path = _unique(os.path.join(folder, stem + ext), used)
                view.index = 0
            size = output_size(view, max_side)

            def step(i, _n, base=done, text=text):
                return True if progress is None else progress(base + i, total, text)

            k = export(view, path, 0, n - 1, fps or view.cine_fps_value(), size, counter, step)
            if k < n:
                break                                     # cancelled
            out.append((path, k))
            done += info.count
            view.state = None
            view.dsa = None
    finally:
        view.deleteLater()
    return out


def export_all_dialog(parent, infos, load):
    """Choose runs / frames / format, then a folder: one video per run. Returns [(path, frames)] or None."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                                   QFileDialog, QFormLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                                   QMessageBox, QProgressDialog, QPushButton, QVBoxLayout)
    runs = [i for i in infos if is_run(i)]
    if not runs:
        QMessageBox.information(parent, "Export videos of all runs",
                                "No runs here: open a DSA / XA study (multiframe runs or exported picture runs).")
        return None
    dlg = QDialog(parent)
    dlg.setWindowTitle("Export videos of all runs")
    lay = QVBoxLayout(dlg)
    lay.addWidget(QLabel(f"{len(runs)} runs — one video each:"))
    lst = QListWidget()
    for info in runs:
        it = QListWidgetItem(f"{run_name(info)}   ·   {info.count} frames")
        it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
        it.setCheckState(Qt.Checked)
        it.setData(Qt.UserRole, info)
        lst.addItem(it)
    lst.setMinimumHeight(min(320, 24 * len(runs) + 8))
    lay.addWidget(lst)
    sel = QHBoxLayout()
    for label, state in (("All", Qt.Checked), ("None", Qt.Unchecked)):
        b = QPushButton(label)
        b.clicked.connect(lambda _=False, s=state: [lst.item(i).setCheckState(s) for i in range(lst.count())])
        sel.addWidget(b)
    sel.addStretch(1)
    lay.addLayout(sel)
    form = QFormLayout()
    lay.addLayout(form)
    mode = QComboBox()
    mode.addItem("Subtracted (DSA)", "dsa")
    mode.addItem("Original (no subtraction)", "original")
    mode.addItem("Both — two videos per run", "both")
    form.addRow("Frames", mode)
    fmt = QComboBox()
    has_mp4 = mp4_available()
    if has_mp4:
        fmt.addItem("MP4 video (H.264)", ".mp4")
    fmt.addItem("Animated GIF", ".gif")
    form.addRow("Format", fmt)
    fps = QDoubleSpinBox()
    fps.setRange(0, 60)
    fps.setDecimals(1)
    fps.setSuffix(" fps")
    fps.setSpecialValueText("Each run's own rate")
    fps.setValue(0)
    form.addRow("Frame rate", fps)
    size = QComboBox()
    for label, m in (("Up to 1920 (Full HD)", 1920), ("Up to 1280", 1280), ("Up to 720", 720), ("Original", 0)):
        size.addItem(label, m)
    form.addRow("Size", size)
    counter = QCheckBox("Frame number in the corner")
    form.addRow("", counter)
    note = QLabel("Each run with its default DSA mask and window. Runs the console subtracted already, colour "
                  "runs and runs of 2 images are written as they are (no second subtraction).")
    note.setWordWrap(True)
    note.setStyleSheet("color: #9a9aa2;")
    lay.addWidget(note)
    bb = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
    bb.button(QDialogButtonBox.Save).setText("Choose folder and save")
    bb.accepted.connect(dlg.accept)
    bb.rejected.connect(dlg.reject)
    lay.addWidget(bb)
    if dlg.exec() != QDialog.Accepted:
        return None
    chosen = [lst.item(i).data(Qt.UserRole) for i in range(lst.count()) if lst.item(i).checkState() == Qt.Checked]
    if not chosen:
        return None
    folder = QFileDialog.getExistingDirectory(parent, "Folder for the videos")
    if not folder:
        return None
    ext = fmt.currentData()
    jobs = batch_jobs(chosen, mode.currentData())
    there = [p for p in planned_paths(jobs, folder, ext) if os.path.exists(p)]
    if there and QMessageBox.question(
            parent, "Export videos of all runs",
            f"{len(there)} of these videos already exist in this folder (e.g. {os.path.basename(there[0])}).\n"
            "Replace them?") != QMessageBox.Yes:
        return None
    total = sum(info.count for info, _d, _s in jobs)
    pd = QProgressDialog("Writing videos...", "Cancel", 0, total, parent)
    pd.setWindowTitle("Export videos of all runs")
    pd.setWindowModality(Qt.WindowModal)
    pd.setMinimumDuration(0)

    def step(i, _n, text):
        pd.setLabelText(text)
        pd.setValue(min(i, total))
        QApplication.processEvents()
        return not pd.wasCanceled()

    try:
        out = export_all(jobs, folder, ext, fps.value() or None, size.currentData() or None, counter.isChecked(),
                         load, step)
    except Exception as ex:  # noqa: BLE001 - shown to the user
        pd.close()
        QMessageBox.warning(parent, "Export videos of all runs", f"The videos could not be written:\n{ex}")
        return None
    pd.setValue(total)
    pd.close()
    return out


# ------------------------------------------------------------------------------------------ dialog


def export_dialog(parent, view):
    """Ask for format / frames / rate / size, then write the video. Returns the path written or None."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                                   QFileDialog, QFormLayout, QHBoxLayout, QLabel, QMessageBox, QProgressDialog,
                                   QSpinBox, QVBoxLayout)
    n = view.count()
    dlg = QDialog(parent)
    dlg.setWindowTitle("Export video")
    lay = QVBoxLayout(dlg)
    form = QFormLayout()
    lay.addLayout(form)
    fmt = QComboBox()
    has_mp4 = mp4_available()
    if has_mp4:
        fmt.addItem("MP4 video (H.264) — PowerPoint, phones, browsers", ".mp4")
    fmt.addItem("Animated GIF — plays everywhere, larger file", ".gif")
    form.addRow("Format", fmt)
    rng = QHBoxLayout()
    a, b = QSpinBox(), QSpinBox()
    for sp in (a, b):
        sp.setRange(1, n)
    a.setValue(1)
    b.setValue(n)
    rng.addWidget(a)
    rng.addWidget(QLabel("to"))
    rng.addWidget(b)
    rng.addWidget(QLabel(f"of {n}"))
    rng.addStretch(1)
    form.addRow("Frames", rng)
    fps = QDoubleSpinBox()
    fps.setRange(0.5, 60)
    fps.setDecimals(1)
    fps.setSuffix(" fps")
    fps.setValue(round(view.cine_fps_value(), 1))
    form.addRow("Frame rate", fps)
    size = QComboBox()
    nw, nh = output_size(view)
    size.addItem(f"Original ({nw} × {nh})", 0)
    for m in (1920, 1280, 720):
        if max(nw, nh) > m:
            w, h = output_size(view, m)
            size.addItem(f"{w} × {h}", m)
    if max(nw, nh) > 1920:
        size.setCurrentIndex(1)              # beyond Full HD some players (and PowerPoint) refuse H.264
    form.addRow("Size", size)
    counter = QCheckBox("Frame number in the corner")
    form.addRow("", counter)
    note = QLabel("Frames as shown in this viewport (window, DSA, colour map, rotation), without zoom and text "
                  "overlay." + ("" if has_mp4 else "\nMP4 needs Windows Media Foundation (missing here): GIF only."))
    note.setWordWrap(True)
    note.setStyleSheet("color: #9a9aa2;")
    lay.addWidget(note)
    bb = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
    bb.accepted.connect(dlg.accept)
    bb.rejected.connect(dlg.reject)
    lay.addWidget(bb)
    if dlg.exec() != QDialog.Accepted:
        return None
    ext = fmt.currentData()
    name = safe_name(f"{view.vol.description}{' DSA' if view.dsa is not None else ''}") + ext
    filt = "MP4 video (*.mp4)" if ext == ".mp4" else "GIF animation (*.gif)"
    path, _ = QFileDialog.getSaveFileName(parent, "Export video", name, filt)
    if not path:
        return None
    if not path.lower().endswith(ext):
        path += ext
    view.set_cine(False)
    first, last = a.value() - 1, b.value() - 1
    total = abs(last - first) + 1
    pd = QProgressDialog("Writing video...", "Cancel", 0, total, parent)
    pd.setWindowTitle("Export video")
    pd.setWindowModality(Qt.WindowModal)
    pd.setMinimumDuration(300)

    def step(i, _n):
        pd.setValue(i)
        QApplication.processEvents()
        return not pd.wasCanceled()

    try:
        done = export(view, path, first, last, fps.value(), output_size(view, size.currentData() or None),
                      counter.isChecked(), step)
    except Exception as ex:  # noqa: BLE001 - shown to the user
        pd.close()
        QMessageBox.warning(parent, "Export video", f"The video could not be written:\n{ex}")
        return None
    pd.setValue(total)
    pd.close()
    return path if done == total else None
