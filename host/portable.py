"""Build the portable folder (Stage D): runtime + app + launchers.

    python -m host.portable [--python-dir DIR] [--out DIR] [--zip] [--skip-install]

The portable folder is self-contained:

    mrt3-a2a-win/
      runtime/            relocatable CPython 3.10 + pinned cu130 packages
      host/  code/        app and model code
      start.cmd setup.cmd doctor.cmd findpy.cmd
      portable.flag       -> config/sessions go to data/ inside the folder
      NOTICE LICENSE README.md

Weights are NOT bundled: the first run downloads them into `weights/` inside
the folder (`setup.cmd` or the in-app "Download weights" button).

`--python-dir` points at a base CPython 3.10 x64 installation to copy as the
runtime: either a python.org install layout or an extracted
python-build-standalone `install_only` archive. Without it the builder uses the
running interpreter's base installation (if it is 3.10) or
`%LOCALAPPDATA%/Programs/Python/Python310`.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from .config import APP_VERSION, ROOT

SKIP_DIRS = {"__pycache__", ".cache", ".git", "doc", "tools", "include", "libs",
             "test", "tests", "idlelib", "turtledemo", "ensurepip", "turtledemo"}
SKIP_SITE = {"pip", "setuptools", "pkg_resources", "_distutils_hack",
             "distutils-precedence.pth", "__pycache__"}
LAUNCHERS = ("findpy.cmd", "setup.cmd", "doctor.cmd", "start.cmd")
DOCS = ("NOTICE", "LICENSE", "README.md", "requirements-cu130.txt",
        "requirements-prompt.txt")


def _log(msg: str) -> None:
    print(f"[portable] {msg}", flush=True)


def find_python_dir(arg: str | None) -> Path:
    candidates = []
    if arg:
        candidates.append(Path(arg))
    else:
        base = Path(sys.base_prefix)
        candidates.append(base)
        local = os.environ.get("LOCALAPPDATA")
        if local:
            candidates.append(Path(local) / "Programs" / "Python" / "Python310")
    for c in candidates:
        py = c / "python.exe"
        if not py.is_file():
            continue
        try:
            out = subprocess.check_output(
                [str(py), "-c", "import sys, tkinter; "
                               "print(sys.version_info[0], sys.version_info[1], sys.maxsize > 2**32)"],
                text=True, timeout=30).strip().split()
        except Exception:
            continue
        if out[:2] == ["3", "10"] and out[2] == "True" and (c / "tcl").is_dir():
            return c
    raise SystemExit("[portable] no CPython 3.10 x64 with tkinter found; pass --python-dir")


def copy_runtime(src: Path, dst: Path) -> None:
    _log(f"copying runtime from {src} -> {dst}")
    if dst.exists():
        shutil.rmtree(dst)

    def ignore(d, names):
        base = Path(d).name.lower()
        out = set()
        for n in names:
            nl = n.lower()
            if n in SKIP_DIRS or nl in SKIP_DIRS or n == "__pycache__" or n.endswith(".pyc"):
                out.add(n)
            elif base == "lib" and nl in ("test", "idlelib", "turtledemo", "ensurepip"):
                out.add(n)
        return out

    shutil.copytree(src, dst, ignore=ignore)

    # keep only pip/setuptools in site-packages; everything else is unrelated
    sp = dst / "Lib" / "site-packages"
    if sp.is_dir():
        for child in sp.iterdir():
            low = child.name.lower()
            keep = (child.name in SKIP_SITE or low.startswith("pip-")
                    or low.startswith("setuptools-"))
            if not keep:
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
    # drop apps/docs not needed at runtime
    for junk in ("Doc", "Tools", "include", "libs", "NEWS.txt"):
        p = dst / junk
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()
    _log(f"runtime size: {dir_size_mb(dst):.0f} MB")


def dir_size_mb(path: Path) -> float:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total / 1e6


def install_packages(py: Path, log) -> None:
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    base = [str(py), "-m", "pip", "install", "--disable-pip-version-check",
            "--no-warn-script-location"]
    _log("upgrading pip in the runtime")
    subprocess.run(base + ["--upgrade", "pip"], cwd=ROOT, env=env,
                   stdout=log, stderr=subprocess.STDOUT, check=True)
    _log("installing requirements-cu130.txt into the runtime (about 3 GB, several minutes)")
    subprocess.run(base + ["-r", str(ROOT / "requirements-cu130.txt")], cwd=ROOT,
                   env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    prompt_req = ROOT / "requirements-prompt.txt"
    if prompt_req.is_file():
        _log("installing requirements-prompt.txt (style prompt encoder packages)")
        subprocess.run(base + ["-r", str(prompt_req)], cwd=ROOT,
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def copy_app(out: Path) -> None:
    for sub in ("host", "code/mrt3_torch"):
        dst = out / sub
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True)
        for f in sorted((ROOT / sub).glob("*.py")):
            shutil.copy2(f, dst / f.name)
        if sub == "host" and (ROOT / "host" / "LOOPBACK.md").is_file():
            shutil.copy2(ROOT / "host" / "LOOPBACK.md", dst / "LOOPBACK.md")
    for name in LAUNCHERS + DOCS:
        src = ROOT / name
        if src.is_file():
            shutil.copy2(src, out / name)
    for name in ("APP_PLAN.md", "HANDOFF.md", "REPORT.md", "UPSTREAM.md"):
        src = ROOT / name
        if src.is_file():
            shutil.copy2(src, out / name)
    (out / "portable.flag").write_text(
        "Presence of this file makes the app keep config and sessions in "
        "data/ inside this folder instead of %APPDATA%\\mrt3-a2a.\n",
        encoding="utf-8")


def make_zip(folder: Path) -> Path:
    archive = folder.parent / f"{folder.name}-{APP_VERSION}-portable.zip"
    if archive.exists():
        archive.unlink()
    _log(f"zipping -> {archive} (this takes a few minutes)")
    count = 0
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6,
                         allowZip64=True) as zf:
        for root, dirs, files in os.walk(folder):
            dirs.sort()
            for f in sorted(files):
                full = Path(root) / f
                zf.write(full, Path(folder.name) / full.relative_to(folder))
                count += 1
                if count % 2000 == 0:
                    _log(f"  zipped {count} files, {archive.stat().st_size / 1e6:.0f} MB so far")
    _log(f"zip size: {archive.stat().st_size / 1e6:.0f} MB ({count} files)")
    return archive


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="host.portable", description=__doc__.split("\n")[0])
    ap.add_argument("--python-dir", default=None, help="base CPython 3.10 x64 install to copy")
    ap.add_argument("--out", default=str(ROOT / "dist" / "mrt3-a2a-win"))
    ap.add_argument("--zip", action="store_true", help="also create the portable zip archive")
    ap.add_argument("--skip-install", action="store_true",
                    help="reuse an already populated runtime (only refresh app files)")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runtime = out / "runtime"
    py = runtime / "python.exe"
    if not args.skip_install or not py.is_file():
        src = find_python_dir(args.python_dir)
        copy_runtime(src, runtime)
        install_packages(py, log=None if "-v" in sys.argv else subprocess.DEVNULL)
        _log(f"runtime with packages: {dir_size_mb(runtime):.0f} MB")
    copy_app(out)
    _log(f"app assembled in {out} (total {dir_size_mb(out):.0f} MB)")
    if args.zip:
        make_zip(out)
    _log("done. Test: run doctor.cmd, start.cmd from the folder")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
