"""Build dist/RecapStudio-Setup-<version>.exe: one file that installs the
portable app like a normal Windows program (Inno Setup).

    python build_portable.py --no-zip   # first: the portable folder
    python build_installer.py           # then: the installer

What the installer does:
- installs into %LOCALAPPDATA%\\Programs\\RecapStudio for the current user: no
  administrator rights, no "Access is denied" from protected folders, not in
  OneDrive's Desktop/Documents
- Start menu: "RecapStudio" and "RecapStudio (show errors)"; a desktop icon
  (can be unticked)
- listed in Settings > Apps with Uninstall; installing a newer version over
  it replaces the app's files (old ones are removed first) and closes a
  running RecapStudio
- settings, keys and projects in %LOCALAPPDATA%\\RecapStudio are never touched,
  not even by Uninstall

The files it installs carry no "downloaded from the internet" mark, so
nothing needs unblocking. The installer itself is not code-signed: Windows
SmartScreen shows "Windows protected your PC" (More info > Run anyway), and a
PC with Smart App Control on blocks it — give those people the portable zip.
Needs Inno Setup 6 (winget install JRSoftware.InnoSetup --scope user).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
SRC = DIST / "RecapStudio-portable"
MARKER = ".recapstudio-portable"
WORK = ROOT / "build" / "installer"
# never change: Windows knows the installed app (and its updates) by this
APP_ID = "{{6B1E2F4A-3C7D-4E8B-9A15-2D4F6C8E0B37}"

ISS = r"""; made by build_installer.py — edit that, not this
[Setup]
AppId={app_id}
AppName=RecapStudio
AppVersion={version}
AppVerName=RecapStudio {version}
AppPublisher=RecapStudio
VersionInfoVersion={version}.0
DefaultDirName={{localappdata}}\Programs\RecapStudio
DefaultGroupName=RecapStudio
DisableProgramGroupPage=yes
DisableDirPage=auto
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputDir={out_dir}
OutputBaseFilename=RecapStudio-Setup-{version}
Compression=lzma2/normal
SolidCompression=yes
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=6
WizardStyle=modern
SetupIconFile={src}\app\assets\icon.ico
UninstallDisplayIcon={{app}}\app\assets\icon.ico
UninstallDisplayName=RecapStudio {version}
CloseApplications=yes
RestartApplications=no
SetupLogging=yes

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{{cm:CreateDesktopIcon}}"; GroupDescription: "{{cm:AdditionalIcons}}"

[InstallDelete]
; a newer version: the old app and Python go first, so no stale file stays
Type: filesandordirs; Name: "{{app}}\app"
Type: filesandordirs; Name: "{{app}}\python"
Type: filesandordirs; Name: "{{app}}\bin"
Type: filesandordirs; Name: "{{app}}\__pycache__"

[Files]
Source: "{src}\*"; DestDir: "{{app}}"; Excludes: "\{marker},\How to start.txt"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{{autoprograms}}\RecapStudio"; Filename: "{{app}}\RecapStudio.exe"; WorkingDir: "{{app}}"; IconFilename: "{{app}}\app\assets\icon.ico"; AppUserModelID: "RecapStudio.App"
Name: "{{autoprograms}}\RecapStudio (show errors)"; Filename: "{{app}}\Start RecapStudio (show errors).bat"; WorkingDir: "{{app}}"; IconFilename: "{{app}}\app\assets\icon.ico"
Name: "{{autodesktop}}\RecapStudio"; Filename: "{{app}}\RecapStudio.exe"; WorkingDir: "{{app}}"; IconFilename: "{{app}}\app\assets\icon.ico"; AppUserModelID: "RecapStudio.App"; Tasks: desktopicon

[Run]
Filename: "{{app}}\RecapStudio.exe"; Description: "{{cm:LaunchProgram,RecapStudio}}"; WorkingDir: "{{app}}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; what the app writes next to itself (compiled Python files); never the
; settings and projects in %LOCALAPPDATA%\RecapStudio
Type: filesandordirs; Name: "{{app}}\app"
Type: filesandordirs; Name: "{{app}}\python"
Type: filesandordirs; Name: "{{app}}\__pycache__"
Type: dirifempty; Name: "{{app}}"
"""


def iscc() -> Path:
    for p in (Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Inno Setup 6" / "ISCC.exe",
              Path(os.environ.get("ProgramFiles", "")) / "Inno Setup 6" / "ISCC.exe",
              Path(os.environ.get("ProgramFiles(x86)", "")) / "Inno Setup 6" / "ISCC.exe"):
        if p.is_file():
            return p
    found = shutil.which("iscc")
    if found:
        return Path(found)
    sys.exit("Inno Setup 6 is not installed: winget install JRSoftware.InnoSetup --scope user")


def longest_inside(folder: Path) -> tuple[int, str]:
    """The longest path of a file inside `folder`, counted from it."""
    best = (0, "")
    for dp, _, fs in os.walk(folder):
        for f in fs:
            rel = os.path.relpath(os.path.join(dp, f), folder)
            best = max(best, (len(rel), rel))
    return best


def free_drive_letter() -> str:
    for letter in "RSTUVWXYQP":
        if not os.path.exists(f"{letter}:\\"):
            return letter
    sys.exit("no free drive letter to shorten the paths with")


def main() -> None:
    sys.path.insert(0, str(ROOT))
    from app.version import __version__ as version

    if not (SRC / MARKER).is_file() or not (SRC / "RecapStudio.exe").is_file():
        sys.exit(f"no portable folder at {SRC}: run  python build_portable.py --no-zip  first")
    # Windows' 260-character path limit: Inno Setup cannot open a file whose
    # full path is longer (8 Dec: a modelscope .pyc, 184 characters inside
    # the app, is 268 under dist\). Installed under
    # C:\Users\<name>\AppData\Local\Programs\RecapStudio\ (~46 + name) it fits
    # for any user name up to ~28 characters; here the folder is read through
    # a drive letter of its own (subst) for the time of the build.
    deepest, which = longest_inside(SRC)
    if deepest + 46 + 28 > 259:
        print(f"WARNING: {which} is {deepest} characters inside the app: people with a long "
              f"Windows user name may not be able to install it", flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    out = DIST / f"RecapStudio-Setup-{version}.exe"
    letter = free_drive_letter()
    subprocess.run(["subst", f"{letter}:", str(SRC)], check=True)
    try:
        script = WORK / "RecapStudio.iss"
        script.write_text(ISS.format(app_id=APP_ID, version=version, out_dir=DIST,
                                     src=f"{letter}:", marker=MARKER), encoding="utf-8-sig")
        if out.exists():
            out.unlink()
        print(f"compiling {out.name} from {SRC} (as {letter}:, several minutes)", flush=True)
        t0 = time.time()
        subprocess.run([str(iscc()), "/Qp", str(script)], check=True)
    finally:
        subprocess.run(["subst", f"{letter}:", "/d"], check=False)
    print(f"   installer: {out}  ({out.stat().st_size / 1e9:.2f} GB)")
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
