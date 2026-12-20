"""Model weights: download from Hugging Face at the pinned revision and verify.

    python -m host.setup                  # download what is missing, verify
    python -m host.setup --verify         # check existing files only
    python -m host.setup --weights-dir D  # custom weights directory

The two weight files are CC-BY-4.0 (see NOTICE); the code is Apache-2.0.
Plain HTTPS via urllib - no huggingface_hub dependency, works in the portable
Python runtime. Partial downloads resume with a Range request and are only
renamed into place after size and sha256 match.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from .config import weights_dir

HF_REPO = "magenta-community/magenta-realtime-3"
HF_REVISION = "1261f15eb4b46d3caaa0a384491c6166d1d10126"

# Sizes and sha256 measured on the files downloaded at the pinned revision
# (see logs/weights_sha256.json in the development history).
WEIGHTS = {
    "mrt3_base.safetensors": {
        "size": 4_613_080_268,
        "sha256": "10082c3f23dc0a7951ab503e37c879771fb93499c3159f87a4cd91d98b87a922",
        "role": "MRT3 depthformer language model",
    },
    "spectrostream.safetensors": {
        "size": 246_867_968,
        "sha256": "d0f5f710108e6dfe94a6dc12965131ed5941ad688a871f9d70b5089840559522",
        "role": "SpectroStream codec (encoder + decoder)",
    },
}

ATTRIBUTION = """\
Model weights (CC-BY-4.0):
  magenta-community/magenta-realtime-3  https://huggingface.co/magenta-community/magenta-realtime-3
  PyTorch port of google/magenta-realtime-3, pinned revision {rev}
  mrt3_base.safetensors         4,613,080,268 B  sha256 10082c3f...87a922
  spectrostream.safetensors       246,867,968 B  sha256 d0f5f710...59522
Code: Apache-2.0. "Magenta" is a trademark of its respective owner and is used
only to describe the model's origin; this project is not affiliated with or
endorsed by Google or the Magenta project. See NOTICE and LICENSE.""".format(
    rev=HF_REVISION[:8])

CHUNK = 1 << 20          # 1 MiB
TIMEOUT = 60.0
RETRIES = 6


class SetupError(RuntimeError):
    """User-facing setup failure."""


def resolve_url(name: str) -> str:
    return f"https://huggingface.co/{HF_REPO}/resolve/{HF_REVISION}/{name}"


def sha256_file(path: Path, progress=None) -> str:
    """Hash a file; progress(done_bytes, total_bytes) is called periodically."""
    h = hashlib.sha256()
    total = path.stat().st_size
    done = 0
    last = 0.0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(8 * CHUNK)
            if not chunk:
                break
            h.update(chunk)
            done += len(chunk)
            if progress is not None:
                now = time.perf_counter()
                if now - last > 0.25 or done == total:
                    last = now
                    progress(done, total)
    return h.hexdigest()


def check_weights(wd, verify_hash: bool = True, progress=None) -> dict:
    """Inspect weights_dir.  Returns {name: {present, size_ok, sha256_ok|None}}."""
    wd = Path(wd)
    report = {}
    for name, info in WEIGHTS.items():
        p = wd / name
        entry = {"present": p.is_file(), "size_ok": False, "sha256_ok": None,
                 "size": p.stat().st_size if p.is_file() else 0,
                 "expected_size": info["size"]}
        if entry["present"]:
            entry["size_ok"] = entry["size"] == info["size"]
            if verify_hash and entry["size_ok"]:
                entry["sha256_ok"] = sha256_file(p, progress) == info["sha256"]
        report[name] = entry
    return report


def weights_ok(wd, verify_hash: bool = False) -> bool:
    rep = check_weights(wd, verify_hash=verify_hash)
    return all(e["present"] and e["size_ok"] and e["sha256_ok"] is not False
               for e in rep.values())


def missing_weights(wd) -> list[str]:
    rep = check_weights(wd, verify_hash=False)
    return [name for name, e in rep.items() if not (e["present"] and e["size_ok"])]


def _download_one(name: str, wd: Path, progress=None, cancel=None) -> Path:
    info = WEIGHTS[name]
    total = int(info["size"])
    final = wd / name
    if final.is_file() and final.stat().st_size == total:
        return final
    part = wd / (name + ".part")
    attempt = 0
    while True:
        have = part.stat().st_size if part.is_file() else 0
        if have > total:
            part.unlink()
            have = 0
        if have == total:
            break                                   # complete partial: verify
        if cancel is not None and cancel():
            raise SetupError("download cancelled")
        headers = {"User-Agent": f"mrt3-a2a-win/{HF_REVISION[:7]}",
                   "Accept-Encoding": "identity"}
        if have:
            headers["Range"] = f"bytes={have}-"
        req = urllib.request.Request(resolve_url(name), headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                status = getattr(resp, "status", 200)
                if have and status == 206:
                    mode = "ab"
                else:
                    have = 0
                    mode = "wb"
                done = have
                last = 0.0
                with open(part, mode) as f:
                    while True:
                        if cancel is not None and cancel():
                            raise SetupError("download cancelled")
                        chunk = resp.read(CHUNK)
                        if not chunk:
                            break
                        try:
                            f.write(chunk)
                        except OSError as e:
                            if getattr(e, "errno", None) == 28:   # ENOSPC
                                raise SetupError(
                                    f"not enough disk space in {wd}") from e
                            raise
                        done += len(chunk)
                        if progress is not None:
                            now = time.perf_counter()
                            if now - last > 0.25 or done >= total:
                                last = now
                                progress(name, "download", min(done, total), total)
            if part.stat().st_size >= total:
                break
            raise OSError(f"connection closed early ({part.stat().st_size} of {total} bytes)")
        except SetupError:
            raise
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError,
                ConnectionError, OSError) as e:
            attempt += 1
            if attempt > RETRIES:
                raise SetupError(
                    f"download of {name} failed after {RETRIES} retries: {e}. "
                    f"A partial file is kept in {part}; run setup again to resume."
                ) from e
            time.sleep(min(10.0, 1.5 * attempt))

    # verify the checksum before the file becomes the real weight file
    digest = sha256_file(part, (lambda d, t: progress(name, "verify", d, t))
                         if progress is not None else None)
    if digest != info["sha256"]:
        try:
            part.unlink()
        except OSError:
            pass
        raise SetupError(
            f"checksum mismatch for {name}: got {digest}, expected {info['sha256']}. "
            f"The corrupt download was removed; run setup again.")
    os.replace(part, final)
    return final


def ensure_weights(wd, progress=None, cancel=None) -> list[Path]:
    """Download every missing weight file, verifying size and sha256.

    progress(name, phase, done_bytes, total_bytes) with phase "download" or
    "verify".  Returns the list of final paths.  Raises SetupError.
    """
    wd = Path(wd)
    wd.mkdir(parents=True, exist_ok=True)
    out = []
    for name in WEIGHTS:
        out.append(_download_one(name, wd, progress=progress, cancel=cancel))
    return out


def _mb(n: int) -> str:
    return f"{n / 1e6:,.0f}".replace(",", " ")


def _print_progress(name: str, phase: str, done: int, total: int) -> None:
    frac = done / total if total else 0.0
    if phase == "download":
        sys.stdout.write(f"\r[setup] {name}: {frac * 100:5.1f}%  "
                         f"{_mb(done)} / {_mb(total)} MB ")
    else:
        sys.stdout.write(f"\r[setup] {name}: verifying sha256 {frac * 100:5.1f}% ")
    sys.stdout.flush()
    if done >= total:
        sys.stdout.write("\n")
        sys.stdout.flush()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="host.setup", description=__doc__.split("\n")[0])
    ap.add_argument("--weights-dir", default=None,
                    help="target directory (default: $MRT3_WEIGHTS or <project>/weights)")
    ap.add_argument("--verify", action="store_true",
                    help="only verify files already present; do not download")
    args = ap.parse_args(argv)
    wd = weights_dir(args.weights_dir)

    if args.verify:
        print(f"[setup] verifying weights in {wd}")
        ok = True
        for name, info in WEIGHTS.items():
            p = wd / name
            if not p.is_file():
                print(f"[setup] MISSING {name} ({_mb(info['size'])} MB)")
                ok = False
                continue
            size = p.stat().st_size
            if size != info["size"]:
                print(f"[setup] BAD SIZE {name}: {size} B, expected {info['size']} B")
                ok = False
                continue
            digest = sha256_file(p, lambda d, t: _print_progress(name, "verify", d, t))
            if digest != info["sha256"]:
                print(f"[setup] BAD SHA256 {name}: {digest}")
                ok = False
            else:
                print(f"[setup] ok {name} ({_mb(size)} MB, sha256 verified)")
        if not ok:
            print("[setup] weights are not ready; run setup.cmd (python -m host.setup)")
            return 1
        print(ATTRIBUTION)
        return 0

    try:
        ensure_weights(wd, progress=_print_progress)
    except SetupError as e:
        print(f"\n[setup] error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[setup] interrupted; run setup again to resume", file=sys.stderr)
        return 1

    print(f"[setup] weights ready in {wd}")
    for name, info in WEIGHTS.items():
        p = wd / name
        print(f"[setup]   {name}: {_mb(p.stat().st_size)} MB sha256 ok ({info['role']})")
    print(ATTRIBUTION)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
