"""GUI test: an enhanced MR file with its geometry only in the per-frame functional groups (Siemens) keeps its pixel
spacing and orientation (the 3D used to be squashed: 1 mm pixels instead of 0.37 mm); a DSA run exported as
pictures (name.SeqN.SerM.ImgK.jpg) opens as runs with A / B planes, plays, subtracts (mask − live: pictures show
attenuation bright); video export writes MP4 (H.264, Media Foundation) and GIF; "videos of all runs" writes one
per run, subtracting only where the mask shows anatomy (not a run the console subtracted already).
Run via tests/run_all.py (args: app_dir data_dir out_dir)."""
import os
import shutil
import sys
import tempfile
import traceback

app_dir, data_dir, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, app_dir)
import builtins  # noqa: E402
_print = builtins.print
builtins.print = lambda *a, **k: _print(*a, **{**k, "flush": True})
import time  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from pydicom.dataset import Dataset, FileMetaDataset  # noqa: E402
from pydicom.sequence import Sequence  # noqa: E402
from pydicom.uid import ExplicitVRLittleEndian, generate_uid  # noqa: E402
from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402
from dcv import video  # noqa: E402
from dcv.loader import load_series, scan_folder  # noqa: E402
from dcv.main_window import MainWindow  # noqa: E402
from dcv.segment import VolumeState  # noqa: E402

errors = []
sys.excepthook = lambda *a: (errors.append(a), traceback.print_exception(*a))
for _n in ("information", "warning", "question"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, _n=_n, **k: (print("MSGBOX", _n, str(a[1:2])), QMessageBox.Yes)[1]))


def check(ok, what):
    print(("OK   " if ok else "FAIL ") + what)
    if not ok:
        errors.append(what)


work = tempfile.mkdtemp(prefix="dcv_video_")


def enhanced_mr(path, n=12, rows=40, cols=48, ps=0.37, dz=0.55, sagittal=False, reverse=False):
    """Enhanced MR Image Storage, Pixel Measures / Plane Position / Orientation only per frame (like Siemens XA)."""
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4.1"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID, ds.SOPInstanceUID = meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID
    ds.Modality, ds.PatientName, ds.SeriesDescription = "MR", "TEST^ENHANCED", "tof_test"
    ds.SeriesInstanceUID, ds.StudyInstanceUID, ds.FrameOfReferenceUID = generate_uid(), generate_uid(), generate_uid()
    ds.SeriesNumber, ds.InstanceNumber = 17, 1
    ds.Rows, ds.Columns, ds.NumberOfFrames = rows, cols, n
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
    iop = [0, 1, 0, 0, 0, -1] if sagittal else [1, 0, 0, 0, 1, 0]
    normal = np.cross(iop[:3], iop[3:])
    shared = Dataset()
    shared.MRTimingAndRelatedParametersSequence = Sequence([Dataset()])
    ds.SharedFunctionalGroupsSequence = Sequence([shared])
    frames = []
    order = list(range(n))[::-1] if reverse else list(range(n))
    for z in order:
        f = Dataset()
        pm = Dataset()
        pm.PixelSpacing, pm.SliceThickness, pm.SpacingBetweenSlices = [ps, ps], dz, dz
        pp = Dataset()
        pp.ImagePositionPatient = [float(v) for v in (np.array([-10.0, -20.0, -5.0]) + normal * z * dz)]
        po = Dataset()
        po.ImageOrientationPatient = iop
        vt = Dataset()
        vt.RescaleSlope, vt.RescaleIntercept, vt.RescaleType = 1, 0, "US"
        voi = Dataset()
        voi.WindowCenter, voi.WindowWidth = 70, 179
        f.PixelMeasuresSequence = Sequence([pm])
        f.PlanePositionSequence = Sequence([pp])
        f.PlaneOrientationSequence = Sequence([po])
        f.PixelValueTransformationSequence = Sequence([vt])
        f.FrameVOILUTSequence = Sequence([voi])
        frames.append(f)
    ds.PerFrameFunctionalGroupsSequence = Sequence(frames)
    px = np.zeros((n, rows, cols), np.uint16)
    for i, z in enumerate(order):
        px[i] = 100 + z * 10                     # value = slice number along the normal
    ds.PixelData = px.tobytes()
    ds.save_as(path, enforce_file_format=True)


def picture_run(folder, stem, seq, ser, n, h=120, w=200):
    """Exported DSA frames: attenuation bright (skull grey, contrast vessel brighter from frame 3 on)."""
    for k in range(1, n + 1):
        a = np.full((h, w, 3), 90, np.uint8)
        a[:, 20:] = np.linspace(40, 140, w - 20, dtype=np.float32).astype(np.uint8)[None, :, None]   # anatomy
        a[:, :20] = 0                                   # black side panel
        if k >= 3:
            a[50:60, 40:160] = 170                      # the vessel fills with contrast
        Image.fromarray(a).save(os.path.join(folder, f"{stem}.Seq{seq}.Ser{ser}.Img{k}.jpg"), quality=95)


def subtracted_run(folder, stem, seq, ser, n, h=120, w=200):
    """Frames the console subtracted already: flat light grey, the vessel darker from frame 3 on."""
    for k in range(1, n + 1):
        a = np.full((h, w, 3), 188, np.uint8)
        a[:, :20] = 0
        a[5:12, 4:16] = 255                             # overlay text in the side panel
        if k >= 3:
            a[50:60, 40:160] = 110
        Image.fromarray(a).save(os.path.join(folder, f"{stem}.Seq{seq}.Ser{ser}.Img{k}.jpg"), quality=95)


# ------------------------------------------------------------------ enhanced MR geometry (loader only)
mr_dir = os.path.join(work, "mr")
os.makedirs(mr_dir)
enhanced_mr(os.path.join(mr_dir, "ax"), reverse=True)
enhanced_mr(os.path.join(mr_dir, "sag"), sagittal=True)
series = {s.description + ("_sag" if "sag" in s.files[0] else ""): s for s in scan_folder(mr_dir)}
ax = load_series(series["tof_test"])
check(np.allclose(ax.spacing, (0.55, 0.37, 0.37), atol=1e-3), f"enhanced MR: per-frame pixel spacing {ax.spacing}")
check(np.allclose(ax.direction[:, 2], [0, 0, 1]), "enhanced MR: slice normal from the per-frame orientation")
check(ax.data[0, 0, 0] == 100 and ax.data[-1, 0, 0] == 210, f"frames stored in reverse are put in position order "
      f"({ax.data[0, 0, 0]}..{ax.data[-1, 0, 0]})")
check(np.allclose(ax.origin, (-10, -20, -5)), f"origin = position of the lowest slice {ax.origin}")
check((ax.default_ww, ax.default_wl) == (179.0, 70.0), f"window from Frame VOI LUT ({ax.default_ww}, {ax.default_wl})")
check(bool(ax.frame_uid) and ax.frame_time is None, "enhanced MR stack has patient geometry, is no movie")
sag = load_series(series["tof_test_sag"])
check(np.allclose(np.abs(sag.direction[:, 2]), [1, 0, 0]), f"sagittal enhanced MR keeps its orientation "
      f"{sag.direction[:, 2]}")

# ------------------------------------------------------------------ picture runs (GUI)
pic_dir = os.path.join(work, "SITI, NY - DSA")
os.makedirs(pic_dir)
picture_run(pic_dir, "TEST, NY - DSA", 9, 5, 12)
picture_run(pic_dir, "TEST, NY - DSA", 10, 5, 12)
picture_run(pic_dir, "TEST, NY - DSA", 11, 6, 7)
subtracted_run(pic_dir, "TEST, NY - DSA", 12, 7, 6)
Image.new("RGB", (64, 64), (10, 200, 30)).save(os.path.join(pic_dir, "logo.png"))   # not part of a run

app = QApplication(sys.argv)
w = MainWindow()
w.resize(1300, 850)
w.show()
w.open_paths([pic_dir])
t0 = time.time()


def items():
    return [it.data(0x0100) for it in w.series_list.series_items()]


def run():
    if not items() or w.viewports[0].state is None:
        if time.time() - t0 > 60:
            check(False, "picture runs opened")
            finish()
            return
        QTimer.singleShot(300, run)
        return
    try:
        names = [s.description for s in items()]
        check(names == ["Series 5 A (images)", "Series 5 B (images)", "Series 6 (images)", "Series 7 (images)"],
              f"one entry per run, planes A / B, other pictures left out {names}")
        info = items()[0]
        check(info.patient == "TEST, NY" and info.study_desc == "DSA" and info.count == 12,
              f"patient / study from the file name ({info.patient!r}, {info.study_desc!r}, {info.count})")
        w._open_series_in(w.viewports[0], info)
        deadline = time.time() + 20
        while (w.viewports[0].state is None or w.viewports[0].state.vol.uid != info.uid) and time.time() < deadline:
            app.processEvents()
            time.sleep(0.05)
        s = w.viewports[0].slice
        v = s.vol
        check(v.shape == (12, 120, 200) and v.rgb is None, f"grey run loaded {v.shape}")
        check(s.is_movie() and abs(s.cine_fps_value() - 10) < 1e-6, "a picture run is a movie at 10 frames/s")
        s.set_cine(False)
        w._set_active(w.viewports[0])
        s.set_index(5)
        w.act_dsa.setChecked(True)
        w._toggle_dsa()
        check(s.dsa is not None, "DSA on for a picture run")
        sub = s.dsa.subtract(5)
        check(sub[55, 100] < -40 and abs(sub[20, 100]) < 4,
              f"contrast is negative after subtraction (vessel {sub[55, 100]:.0f}, background {sub[20, 100]:.0f})")

        # video export without the dialog: MP4 when Media Foundation is there, GIF always
        size = video.output_size(s)
        check(size == (200, 120), f"video size = image size, even ({size})")
        gif = os.path.join(work, "run.gif")
        n = video.export(s, gif, 0, 11, 10, size, counter=True)
        with Image.open(gif) as im:
            check(n == 12 and im.n_frames == 12 and im.info.get("duration") == 100,
                  f"GIF: 12 frames at 100 ms ({n}, {im.n_frames}, {im.info.get('duration')})")
            im.seek(5)
            fr = np.asarray(im.convert("L"))
            check(fr[55, 100] < fr[20, 100] - 30, "GIF frames are the DSA view (vessel darker than background)")
        if video.mp4_available():
            mp4 = os.path.join(work, "run.mp4")
            n = video.export(s, mp4, 0, 11, 7.5, video.output_size(s, 1920))
            with open(mp4, "rb") as f:
                head = f.read(12)
            check(n == 12 and head[4:8] == b"ftyp" and os.path.getsize(mp4) > 1000,
                  f"MP4 written ({n} frames, {os.path.getsize(mp4)} bytes)")
            cancelled = os.path.join(work, "cancel.mp4")
            n = video.export(s, cancelled, 0, 11, 10, size, progress=lambda i, t: i < 3)
            check(n == 3 and not os.path.exists(cancelled), "a cancelled export leaves no file")
        else:
            print("SKIP MP4: Media Foundation not available")
        check(s.index == 5, "the viewport keeps its frame after the export")
        check(w.act_video.shortcut().toString() == "Ctrl+Shift+E", "Export video action has Ctrl+Shift+E")

        # videos of all runs: one per run, in a folder; DSA where the mask shows anatomy
        runs = [i for i in items() if video.is_run(i)]
        check(len(runs) == 4, f"all four picture runs are runs ({len(runs)})")

        def load(i):
            return w.states.get(i.uid) or VolumeState(load_series(i))

        out = os.path.join(work, "videos")
        os.makedirs(out)
        res = video.export_all(video.batch_jobs(runs, "dsa"), out, ".gif", None, 0, False, load)
        names = sorted(os.path.basename(p) for p, _k in res)
        check(names == ["Series 5 A DSA.gif", "Series 5 B DSA.gif", "Series 6 DSA.gif", "Series 7.gif"],
              f"one video per run, the run subtracted by the console as it is {names}")
        check(sorted(os.listdir(out)) == names, "nothing else in the folder")
        def gif_ms(im):
            total = 0
            for k in range(im.n_frames):
                im.seek(k)
                total += im.info.get("duration", 0)
            return total

        with Image.open(os.path.join(out, "Series 6 DSA.gif")) as im:     # equal frames are merged, time kept
            check(gif_ms(im) == 700, f"each run with all its frames: 7 × 100 ms ({gif_ms(im)} ms)")
            im.seek(im.n_frames - 1)
            fr = np.asarray(im.convert("L"))
            check(fr[55, 100] < fr[30, 100] - 30, "subtracted run: vessel darker than background")
        with Image.open(os.path.join(out, "Series 7.gif")) as im:
            im.seek(im.n_frames - 1)
            fr = np.asarray(im.convert("L"))
            check(fr[55, 100] < fr[30, 100] - 30 and fr[30, 100] > 150,
                  f"run subtracted by the console: as it is, not flipped ({fr[55, 100]}, {fr[30, 100]})")
        both = video.batch_jobs(runs, "both")
        check(len(both) == 8, f"both: original and DSA of each run ({len(both)})")
        check(s.index == 5 and s.dsa is not None, "the viewports are left alone by the export of all runs")
        out2 = os.path.join(work, "videos2")
        os.makedirs(out2)
        res = video.export_all(video.batch_jobs(runs, "original"), out2, ".gif", None, 0, False, load,
                               lambda i, t, text: i < 15)
        check(len(res) == 1 and sorted(os.listdir(out2)) == ["Series 5 A.gif"],
              f"cancelled: the finished videos stay, the one being written is removed {sorted(os.listdir(out2))}")
        check(w.act_video_all.shortcut().toString() == "Ctrl+Alt+E", "Export videos of all runs has Ctrl+Alt+E")
    except Exception:
        traceback.print_exc()
        errors.append("exception")
    finish()


def finish():
    print(f"errors: {len(errors)}")
    shutil.rmtree(work, ignore_errors=True)
    app.exit(0)


QTimer.singleShot(300, run)
app.exec()
sys.exit(1 if errors else 0)
