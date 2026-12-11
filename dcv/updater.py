"""Updates from the GitHub releases page: is there a newer version, what is new, and (installed copies) download the
installer, check its SHA-256 against the release's SHA256SUMS.txt and run it silently; the viewer starts again after.

The build carries no network or TLS libraries (packaging/soeasy.spec), so HTTPS goes through curl.exe, which Windows
10 (1803+) and 11 have in System32. The only request ever made is to api.github.com / github.com for the release, and
only the program's version is in it (the User-Agent); nothing about the user or the images.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field

from . import __version__

REPO = "TrithoneSE/SoEasy-DICOM-Viewer"
PAGE = f"https://github.com/{REPO}"
API_LATEST = f"https://api.github.com/repos/{REPO}/releases/latest"
APPDIR = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "DicomColorViewer")
SETTINGS = os.path.join(APPDIR, "update.json")
NO_WINDOW = 0x08000000                       # CREATE_NO_WINDOW: curl / PowerShell without a console flashing up
# The installer asset this updater downloads. 1.0.6 and 1.0.7 look for '-Setup.exe' and cannot run it (see
# run_script), so from 1.0.8 on the installer is named '...-Setup-x64.exe': those versions find no installer and show
# the release page, whose notes say to download it by hand.
INSTALLER_SUFFIX = "-Setup-x64.exe"


class UpdateError(RuntimeError):
    pass


@dataclass
class Release:
    version: str
    tag: str
    notes: str = ""
    page: str = PAGE + "/releases"
    assets: dict = field(default_factory=dict)       # name -> (download url, size in bytes)

    def asset(self, suffix):
        """(name, url, size) of the first asset whose name ends with `suffix` (e.g. '-Setup-x64.exe'), or None."""
        for name, (url, size) in self.assets.items():
            if name.lower().endswith(suffix.lower()):
                return name, url, size
        return None


# ------------------------------------------------------------------------------------------ versions

def parse_version(v):
    """'v1.2.10' / '1.2' / '1.3.0-beta' -> (1, 2, 10) / (1, 2, 0) / (1, 3, 0): numbers only, three parts."""
    nums = [int(x) for x in re.findall(r"\d+", str(v).split("-")[0])][:3]
    return tuple(nums + [0] * (3 - len(nums)))


def is_newer(candidate, current=__version__):
    return parse_version(candidate) > parse_version(current)


def install_kind():
    """'installed' (Setup.exe: Uninstall.exe beside the program), 'portable' (the zip) or 'source' (python main.py)."""
    if not getattr(sys, "frozen", False):
        return "source"
    here = os.path.dirname(os.path.abspath(sys.executable))
    return "installed" if os.path.isfile(os.path.join(here, "Uninstall.exe")) else "portable"


def version_info():
    """One line for a problem report: kind of copy, Windows, Qt and Python versions."""
    try:
        from PySide6.QtCore import qVersion
        qt = qVersion()
    except Exception:  # noqa: BLE001
        qt = "?"
    kind = {"installed": "installed", "portable": "portable", "source": "from source"}[install_kind()]
    return (f"{kind} · Windows {platform.version()} · Qt {qt} · "
            f"Python {platform.python_version()}")


# ------------------------------------------------------------------------------------------ settings

def settings():
    try:
        with open(SETTINGS, encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        d = {}
    return {"auto_check": True, "skip": "", **(d if isinstance(d, dict) else {})}


def save_settings(**kw):
    d = settings()
    d.update(kw)
    os.makedirs(APPDIR, exist_ok=True)
    with open(SETTINGS, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)


def auto_check_wanted():
    """The check at start: built program only (not tests / source runs / the self-test), and not switched off."""
    return (install_kind() != "source" and settings().get("auto_check", True) and "--selftest" not in sys.argv
            and not os.environ.get("DCV_NO_UPDATE_CHECK"))


# ------------------------------------------------------------------------------------------ HTTPS (curl.exe)

def curl_exe():
    exe = shutil.which("curl.exe") or shutil.which("curl")
    if exe:
        return exe
    sysdir = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "curl.exe")
    return sysdir if os.path.isfile(sysdir) else None


def _curl(*args):
    exe = curl_exe()
    if exe is None:
        raise UpdateError("curl.exe was not found (Windows 10 version 1803 or newer has it)")
    return [exe, "-fsSL", "--proto", "=https", "--proto-redir", "=https", "--retry", "2",
            "-A", f"SoEasy-DICOM-Viewer/{__version__}", *args]


def _flags():
    return NO_WINDOW if os.name == "nt" else 0


def get_text(url, timeout=20, accept=None):
    cmd = _curl("--max-time", str(timeout), *(("-H", f"Accept: {accept}") if accept else ()), url)
    p = subprocess.run(cmd, capture_output=True, timeout=timeout + 10, creationflags=_flags())
    if p.returncode != 0:
        msg = p.stderr.decode("utf-8", "replace").strip() or f"curl exit code {p.returncode}"
        raise UpdateError(msg)
    return p.stdout.decode("utf-8", "replace")


def parse_release(d):
    """The GitHub API's release JSON -> Release (None for a draft / pre-release or one without a version tag)."""
    if not isinstance(d, dict) or d.get("draft") or d.get("prerelease") or not d.get("tag_name"):
        return None
    tag = str(d["tag_name"])
    if not re.search(r"\d", tag):
        return None
    assets = {a["name"]: (a["browser_download_url"], int(a.get("size") or 0))
              for a in d.get("assets") or [] if a.get("name") and a.get("browser_download_url")}
    return Release(version=".".join(map(str, parse_version(tag))), tag=tag, notes=str(d.get("body") or ""),
                   page=str(d.get("html_url") or PAGE + "/releases"), assets=assets)


def fetch_latest(timeout=20):
    return parse_release(json.loads(get_text(API_LATEST, timeout, "application/vnd.github+json")))


def check_async(callback, manual=False, fetch=None):
    """fetch_latest() in a thread; callback(Release / None / Exception, manual) from that thread (emit a Qt signal)."""
    def run():
        try:
            r = (fetch or fetch_latest)()
        except Exception as ex:  # noqa: BLE001 - reported to the user (manual) or ignored
            r = ex
        callback(r, manual)
    threading.Thread(target=run, daemon=True).start()


def _remove(path, tries=50):
    """Delete a file that a just-killed process may still hold open for a moment (Windows)."""
    for _ in range(tries):
        try:
            if os.path.exists(path):
                os.remove(path)
            return
        except PermissionError:
            time.sleep(0.05)
    os.remove(path)


def download(url, dest, size=0, progress=None):
    """url -> dest (through dest.part). progress(done_bytes, size) -> False cancels. Returns True when complete."""
    part = dest + ".part"
    _remove(part)
    proc = subprocess.Popen(_curl("--connect-timeout", "20", "-o", part, url), stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE, creationflags=_flags())
    try:
        while proc.poll() is None:
            done = os.path.getsize(part) if os.path.exists(part) else 0
            if progress is not None and progress(done, size) is False:
                proc.kill()
                proc.wait()
                return False
            time.sleep(0.1)
        if proc.returncode != 0:
            err = proc.stderr.read().decode("utf-8", "replace").strip()
            raise UpdateError(err or f"download failed (curl exit code {proc.returncode})")
        if size and os.path.getsize(part) != size:
            raise UpdateError(f"download incomplete ({os.path.getsize(part)} of {size} bytes)")
        os.replace(part, dest)
        return True
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        _remove(part)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_sha256(sums_text, name):
    """The hash of `name` in a SHA256SUMS.txt ('<hex>  <name>' per line), or None."""
    for line in sums_text.splitlines():
        m = re.match(r"^\s*([0-9a-fA-F]{64})\s+\*?(.+?)\s*$", line)
        if m and m.group(2) == name:
            return m.group(1).lower()
    return None


def _ps_quote(s):
    return "'" + str(s).replace("'", "''") + "'"


def installer_script(setup, exe, pid):
    """PowerShell run after the viewer has closed: wait for it, run the installer silently (Windows asks for
    permission), start the viewer again (also when the update was declined or failed), tidy up."""
    return "\r\n".join([
        "$ErrorActionPreference = 'SilentlyContinue'",
        f"Wait-Process -Id {int(pid)} -Timeout 120",
        "$code = -1",
        f"try {{ $p = Start-Process -FilePath {_ps_quote(setup)} -ArgumentList '/S','/UPDATE' -Verb RunAs "
        "-Wait -PassThru -ErrorAction Stop; $code = $p.ExitCode } catch { }",
        f"Start-Process -FilePath {_ps_quote(exe)}",
        f"if ($code -eq 0) {{ Remove-Item -LiteralPath {_ps_quote(setup)} -Force }}",
        "Remove-Item -LiteralPath $PSCommandPath -Force",
    ])


def run_script(path):
    """Start a PowerShell script hidden, in its own process group, so it outlives the viewer.

    Not DETACHED_PROCESS: Windows PowerShell started without any console exits at once with code 0 and runs
    nothing (1.0.6 / 1.0.7 did that, so "Install now" did nothing). CREATE_NO_WINDOW gives it a console that is
    never shown, and a process on Windows is not ended when the one that started it quits."""
    group = 0x00000200                             # CREATE_NEW_PROCESS_GROUP
    return subprocess.Popen(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-WindowStyle",
                             "Hidden", "-File", path], creationflags=group | NO_WINDOW, close_fds=True,
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def start_installer(setup, exe=None, pid=None):
    """Write and start the script above (hidden). The caller then quits the viewer."""
    exe = exe or os.path.abspath(sys.executable)
    pid = pid or os.getpid()
    path = os.path.join(tempfile.gettempdir(), f"soeasy-update-{os.getpid()}.ps1")
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write(installer_script(setup, exe, pid))
    run_script(path)
    return path


# ------------------------------------------------------------------------------------------ dialog

def update_dialog(parent, release):
    """What is new, then: installed copy -> download, verify and install; portable / source -> the download page."""
    from PySide6.QtCore import Qt, QUrl
    from PySide6.QtGui import QDesktopServices
    from PySide6.QtWidgets import (QApplication, QDialog, QHBoxLayout, QLabel, QMessageBox, QProgressDialog,
                                   QPushButton, QTextBrowser, QVBoxLayout)
    kind = install_kind()
    setup = release.asset(INSTALLER_SUFFIX)
    can_install = kind == "installed" and setup is not None and curl_exe() is not None
    dlg = QDialog(parent)
    dlg.setWindowTitle("Update available")
    lay = QVBoxLayout(dlg)
    head = QLabel(f"<b>SoEasy DICOM Viewer {release.version}</b> is available — you have {__version__}.")
    lay.addWidget(head)
    notes = QTextBrowser()
    notes.setOpenExternalLinks(True)
    notes.setMarkdown(release.notes or "_No release notes._")
    notes.setMinimumSize(520, 260)
    lay.addWidget(notes)
    if can_install:
        mb = setup[2] / 2 ** 20
        hint = (f"Download and install: the installer ({mb:.0f} MB) is checked against the release's SHA-256, the "
                "viewer closes, Windows asks for permission, and the new version starts by itself.")
    elif kind == "installed":
        hint = "This release has no installer to download here: get it from the release page."
    else:
        hint = ("This copy is " + ("portable" if kind == "portable" else "run from source")
                + ": download the new version from the release page.")
    lb = QLabel(hint)
    lb.setWordWrap(True)
    lb.setStyleSheet("color: #9a9aa2;")
    lay.addWidget(lb)
    row = QHBoxLayout()
    skip = QPushButton("Skip this version")
    later = QPushButton("Later")
    go = QPushButton("Download and install" if can_install else "Open the release page")
    go.setDefault(True)
    row.addWidget(skip)
    row.addStretch(1)
    row.addWidget(later)
    row.addWidget(go)
    lay.addLayout(row)
    choice = {}
    skip.clicked.connect(lambda: (choice.update(c="skip"), dlg.accept()))
    later.clicked.connect(dlg.reject)
    go.clicked.connect(lambda: (choice.update(c="go"), dlg.accept()))
    if dlg.exec() != QDialog.Accepted:
        return None
    if choice.get("c") == "skip":
        save_settings(skip=release.version)
        return "skipped"
    if not can_install:
        QDesktopServices.openUrl(QUrl(release.page))
        return "page"
    name, url, size = setup
    folder = os.path.join(tempfile.gettempdir(), "SoEasy-update")
    os.makedirs(folder, exist_ok=True)
    dest = os.path.join(folder, name)
    pd = QProgressDialog(f"Downloading {name}...", "Cancel", 0, max(1, size // 1024), parent)
    pd.setWindowTitle("Update")
    pd.setWindowModality(Qt.WindowModal)
    pd.setMinimumDuration(0)

    def step(done, total):
        pd.setValue(min(done // 1024, pd.maximum()))
        QApplication.processEvents()
        return not pd.wasCanceled()

    try:
        if not download(url, dest, size, step):
            pd.close()
            return "cancelled"
        pd.setLabelText("Checking the download...")
        QApplication.processEvents()
        sums = release.asset("SHA256SUMS.txt")
        want = expected_sha256(get_text(sums[1]), name) if sums else None
        if want is None:
            raise UpdateError("the release has no SHA-256 for the installer")
        if sha256_of(dest) != want:
            os.remove(dest)
            raise UpdateError("the downloaded installer does not match the release's SHA-256 (removed)")
    except Exception as ex:  # noqa: BLE001 - shown to the user
        pd.close()
        QMessageBox.warning(parent, "Update", f"The update could not be downloaded:\n{ex}\n\n"
                                              f"You can get it from {release.page}")
        return "failed"
    pd.close()
    if QMessageBox.question(parent, "Update",
                            f"SoEasy DICOM Viewer {release.version} is ready to install.\n\nThe viewer closes now "
                            "(open studies have to be opened again), Windows asks for permission, and the new "
                            "version starts by itself.\n\nInstall now?") != QMessageBox.Yes:
        return "postponed"
    start_installer(dest)
    QApplication.closeAllWindows()
    QApplication.quit()
    return "installing"
