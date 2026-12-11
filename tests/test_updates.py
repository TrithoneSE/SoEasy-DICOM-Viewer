"""GUI test: the version is visible (window title, status bar, welcome panel, About), and the update check from the
GitHub releases (dcv/updater.py) without the network: versions compared, a release parsed, SHA256SUMS read, the
installer script, a download through a stand-in for curl (complete, cancelled), and the main window's notice.
Run via tests/run_all.py (args: app_dir data_dir out_dir)."""
import os
import shutil
import sys
import tempfile
import time
import traceback

app_dir, data_dir, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, app_dir)
import builtins  # noqa: E402
_print = builtins.print
builtins.print = lambda *a, **k: _print(*a, **{**k, "flush": True})
from PySide6.QtWidgets import QApplication, QLabel, QMessageBox  # noqa: E402
from dcv import __version__, updater  # noqa: E402
from dcv.main_window import MainWindow  # noqa: E402

errors = []
sys.excepthook = lambda *a: (errors.append(a), traceback.print_exception(*a))
shown = []
for _n in ("information", "warning", "question"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, _n=_n, **k: (shown.append((_n, str(a[2:3]))),
                                                                   QMessageBox.No)[1]))


def check(ok, what):
    print(("OK   " if ok else "FAIL ") + what)
    if not ok:
        errors.append(what)


work = tempfile.mkdtemp(prefix="dcv_updates_")
_maj, _min, _pat = updater.parse_version(__version__)
NEXT = f"{_maj}.{_min}.{_pat + 1}"           # a release newer than this program
updater.SETTINGS = os.path.join(work, "update.json")
try:
    # ------------------------------------------------------------------ versions, release, checksums
    check(updater.parse_version("v1.2.10") == (1, 2, 10) and updater.parse_version("1.3") == (1, 3, 0)
          and updater.parse_version("v2.0.0-beta") == (2, 0, 0), "versions parsed")
    check(updater.is_newer("1.0.10", "1.0.9") and not updater.is_newer("1.0.5", "1.0.5")
          and not updater.is_newer("v1.0.4", "1.0.5"), "1.0.10 is newer than 1.0.9 (numbers, not text)")
    api = {"tag_name": f"v{NEXT}", "body": "## What's new\n- videos of all runs", "html_url": f"https://x/r/v{NEXT}",
           "draft": False, "prerelease": False,
           "assets": [{"name": f"SoEasy-DICOM-Viewer-{NEXT}{updater.INSTALLER_SUFFIX}", "size": 61000000,
                       "browser_download_url": "https://x/Setup.exe"},
                      {"name": "SHA256SUMS.txt", "size": 209, "browser_download_url": "https://x/SHA256SUMS.txt"}]}
    rel = updater.parse_release(api)
    check(rel.version == NEXT and rel.asset(updater.INSTALLER_SUFFIX)[2] == 61000000 and rel.asset("sha256sums.txt"),
          "release parsed: version, installer and checksums")
    check(updater.INSTALLER_SUFFIX != "-Setup.exe" and rel.asset("-Setup.exe") is None,
          "1.0.6 / 1.0.7 (which look for '-Setup.exe' and cannot run it) find no installer: they show the release page")
    check(updater.parse_release({**api, "draft": True}) is None
          and updater.parse_release({**api, "prerelease": True}) is None, "drafts and pre-releases are not offered")
    sums = ("accbea31ee0116f726140d7bca96f5cf5be3a7986fef98c6426680597fde0b44  SoEasy-DICOM-Viewer-1.0.6-Setup.exe\n"
            "0f" * 32 + "  SoEasy-DICOM-Viewer-1.0.6-portable.zip\n")
    check(updater.expected_sha256(sums, "SoEasy-DICOM-Viewer-1.0.6-Setup.exe").startswith("accbea31")
          and updater.expected_sha256(sums, "other.exe") is None, "SHA256SUMS.txt read per file")
    f = os.path.join(work, "x.bin")
    with open(f, "wb") as fh:
        fh.write(b"abc")
    check(updater.sha256_of(f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "SHA-256")

    # ------------------------------------------------------------------ settings, kind of copy
    check(updater.settings() == {"auto_check": True, "skip": ""}, "defaults: check at start, nothing skipped")
    updater.save_settings(skip=NEXT)
    check(updater.settings()["skip"] == NEXT and updater.settings()["auto_check"], "settings kept")
    check(updater.install_kind() == "source" and not updater.auto_check_wanted(),
          "run from source (tests): no automatic check")

    # ------------------------------------------------------------------ installer script
    script = updater.installer_script(r"C:\Temp\it's\Setup.exe", r"C:\Program Files\SoEasy\SoEasy.exe", 4242)
    check("Wait-Process -Id 4242" in script and "'/S','/UPDATE'" in script and "-Verb RunAs" in script
          and r"'C:\Temp\it''s\Setup.exe'" in script and r"Start-Process -FilePath 'C:\Program Files" in script,
          "installer script: waits for the viewer, silent update elevated, restarts the viewer, paths quoted")
    check(script.index("Start-Process -FilePath 'C:\\Temp") < script.index("Start-Process -FilePath 'C:\\Program"),
          "the viewer starts after the installer")
    if os.name == "nt":
        # the script really runs, and after the process that started it has quit (1.0.6 / 1.0.7 started PowerShell
        # with DETACHED_PROCESS: it exited at once and nothing was installed)
        marker = os.path.join(work, "ran.txt")
        ps1 = os.path.join(work, "it's.ps1")
        with open(ps1, "w", encoding="utf-8-sig") as fh:
            fh.write("$ErrorActionPreference = 'SilentlyContinue'\r\n"
                     "Wait-Process -Id ([int]$env:DCV_TEST_PARENT) -Timeout 30\r\n"
                     f"Set-Content -LiteralPath {updater._ps_quote(marker)} -Value ok\r\n"
                     "Remove-Item -LiteralPath $PSCommandPath -Force\r\n")
        starter = os.path.join(work, "starter.py")
        with open(starter, "w", encoding="utf-8") as fh:
            fh.write(f"import os, sys\nsys.path.insert(0, {app_dir!r})\nfrom dcv import updater\n"
                     f"os.environ['DCV_TEST_PARENT'] = str(os.getpid())\nupdater.run_script({ps1!r})\n")
        import subprocess
        subprocess.run([sys.executable, starter], timeout=60, check=True)     # starts the script, then quits
        t = time.time()
        while not os.path.exists(marker) and time.time() - t < 30:
            time.sleep(0.1)
        check(os.path.exists(marker) and not os.path.exists(ps1),
              "installer script runs hidden after the viewer has quit, and removes itself")

    # ------------------------------------------------------------------ download through a stand-in for curl
    fake = os.path.join(work, "fake_curl.py")
    with open(fake, "w", encoding="utf-8") as fh:
        fh.write("import sys, time\nout = sys.argv[sys.argv.index('-o') + 1]\n"
                 "with open(out, 'wb') as f:\n"
                 "    for i in range(20):\n        f.write(b'x' * 1000); f.flush(); time.sleep(0.02)\n")
    real_curl = updater._curl
    updater._curl = lambda *a: [sys.executable, fake, *a]
    try:
        dest = os.path.join(work, "Setup.exe")
        seen = []
        ok = updater.download("https://x/Setup.exe", dest, 20000, lambda d, n: seen.append(d) or True)
        check(ok and os.path.getsize(dest) == 20000 and not os.path.exists(dest + ".part") and seen,
              f"download complete ({os.path.getsize(dest)} bytes, {len(seen)} progress calls)")
        dest2 = os.path.join(work, "Setup2.exe")
        ok = updater.download("https://x/Setup.exe", dest2, 20000, lambda d, n: d < 3000)
        check(not ok and not os.path.exists(dest2) and not os.path.exists(dest2 + ".part"),
              "cancelled download leaves nothing")
        try:
            updater.download("https://x/Setup.exe", os.path.join(work, "S3.exe"), 99999)
            check(False, "a short download is an error")
        except updater.UpdateError as ex:
            check("incomplete" in str(ex) and not os.path.exists(os.path.join(work, "S3.exe")),
                  "a short download is an error and is removed")
    finally:
        updater._curl = real_curl

    got = []
    updater.check_async(lambda r, m: got.append((r, m)), True, fetch=lambda: rel)
    updater.check_async(lambda r, m: got.append((r, m)), False, fetch=lambda: (_ for _ in ()).throw(OSError("off")))
    t = time.time()
    while len(got) < 2 and time.time() - t < 5:
        time.sleep(0.02)
    check(any(r is rel and m for r, m in got) and any(isinstance(r, OSError) for r, m in got),
          "background check: release or error handed back")

    # ------------------------------------------------------------------ main window: version, notice
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    app.processEvents()
    check(__version__ in w.windowTitle(), f"version in the window title ({w.windowTitle()})")
    check(w.version_lbl.text() == f"v{__version__}" and w.version_lbl.isVisible(), "version in the status bar")
    welcome = [lb.text() for lb in w.welcome.findChildren(QLabel)]
    check(f"Version {__version__}" in welcome, "version on the welcome panel")
    dialogs = []
    updater.update_dialog = lambda parent, r: dialogs.append(r.version)
    w._on_update_result(rel, False)                 # NEXT was skipped above: notice only, no dialog
    app.processEvents()
    check(w.update_btn.isVisible() and NEXT in w.update_btn.text() and not dialogs,
          f"newer version: button in the status bar ({w.update_btn.text()!r}), skipped version not shown again")
    w.update_btn.click()
    check(dialogs == [NEXT], "the button opens the update dialog")
    updater.save_settings(skip="")
    w._on_update_result(rel, False)
    check(dialogs == [NEXT, NEXT], "a version not skipped opens the dialog by itself")
    shown.clear()
    w._on_update_result(updater.parse_release({**api, "tag_name": f"v{__version__}"}), True)
    check(shown and shown[-1][0] == "information" and "newest" in shown[-1][1], "manual check: up to date")
    w._on_update_result(OSError("no network"), False)
    check(len(shown) == 1, "automatic check without network: silent")
    w._on_update_result(OSError("no network"), True)
    check(shown[-1][0] == "warning", "manual check without network: message")
    names = [a.text() for a in w.menuBar().actions()[-1].menu().actions()]
    check("Check for updates..." in names and "About SoEasy DICOM Viewer" in names
          and "Check for updates at start" in names, f"Help menu: updates and About ({names})")
    w.act_auto_update.setChecked(False)
    check(updater.settings()["auto_check"] is False, "switching the check at start off is kept")
    w.close()
except Exception:
    traceback.print_exc()
    errors.append("exception")
print(f"errors: {len(errors)}")
shutil.rmtree(work, ignore_errors=True)
sys.exit(1 if errors else 0)
