"""Model files: download from Hugging Face at pinned revisions and verify.

    python -m host.setup                  # download weights + prompt encoder, verify
    python -m host.setup --no-prompt      # only the two A2A weight files (4.9 GB)
    python -m host.setup --verify         # check existing files only
    python -m host.setup --weights-dir D  # custom model directory

Two groups of files, both stored under the weights directory:

  <wd>/mrt3_base.safetensors, <wd>/spectrostream.safetensors   (CC-BY-4.0)
      A2A depthformer LM and SpectroStream codec, from
      magenta-community/magenta-realtime-3 at a pinned revision.
  <wd>/musiccoca/{text_encoder,mapper,pretrained_vector_quantizer}.tflite,
  <wd>/musiccoca/spm.model                                     (CC-BY-4.0)
      MusicCoCa text-prompt encoder used by the style prompt field, from
      google/magenta-realtime-3 at a pinned revision.  Audio-only files of
      MusicCoCa are not needed and not downloaded.

Plain HTTPS via urllib - no huggingface_hub dependency, works in the portable
Python runtime.  Partial downloads resume with a Range request and are only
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

PROMPT_REPO = "google/magenta-realtime-3"
PROMPT_REVISION = "d432ee581d834114ee99e1b11cca1b1d91f5b61b"
PROMPT_SUBDIR = "musiccoca"

# Sizes and sha256 measured on the files downloaded at the pinned revisions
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

# MusicCoCa text-prompt path only (the audio path is not used by the app).
PROMPT_FILES = {
    "text_encoder.tflite": {
        "size": 418_674_324,
        "sha256": "e1222e3418cbe8cc2623939571bae8e9ab6f0d511404b0d83da69f4e6e11b272",
        "role": "MusicCoCa text encoder",
    },
    "mapper.tflite": {
        "size": 86_166_664,
        "sha256": "2f9743cc8f121a588b69c7f4d79a2a4111ce81864cbde8830054cd5e97f3d717",
        "role": "MusicCoCa text-to-audio mapper",
    },
    "pretrained_vector_quantizer.tflite": {
        "size": 72_422_108,
        "sha256": "7a8a19e2119ad405818eae84a331a970f1a582b3389d4bfd27814f75b455a444",
        "role": "MusicCoCa RVQ tokenizer",
    },
    "spm.model": {
        "size": 517_448,
        "sha256": "ff325a99b61ba5726cf6437cde6eefbb633dbaa363a684f7a97ed99b55202cca",
        "role": "SentencePiece vocabulary",
    },
}

ATTRIBUTION = """\
Model weights (CC-BY-4.0):
  magenta-community/magenta-realtime-3  https://huggingface.co/magenta-community/magenta-realtime-3
  PyTorch port of google/magenta-realtime-3, pinned revision {rev}
  mrt3_base.safetensors         4,613,080,268 B  sha256 10082c3f...87a922
  spectrostream.safetensors       246,867,968 B  sha256 d0f5f710...59522
Style prompt encoder, MusicCoCa (CC-BY-4.0):
  google/magenta-realtime-3  https://huggingface.co/google/magenta-realtime-3
  pinned revision {prev}, resources/musiccoca/
  text_encoder.tflite             418,674,324 B  sha256 e1222e34...11b272
  mapper.tflite                    86,166,664 B  sha256 2f9743cc...f3d717
  pretrained_vector_quantizer.tflite 72,422,108 B  sha256 7a8a19e2...b455a444
  spm.model                           517,448 B  sha256 ff325a99...55202cca
Code: Apache-2.0. "Magenta" is a trademark of its respective owner and is used
only to describe the model's origin; this project is not affiliated with or
endorsed by Google or the Magenta project. See NOTICE and LICENSE.""".format(
    rev=HF_REVISION[:8], prev=PROMPT_REVISION[:8])

CHUNK = 1 << 20          # 1 MiB
TIMEOUT = 60.0
RETRIES = 6


class SetupError(RuntimeError):
    """User-facing setup failure."""


def resolve_url(name: str, repo: str = HF_REPO, revision: str = HF_REVISION) -> str:
    return f"https://huggingface.co/{repo}/resolve/{revision}/{name}"


def prompt_dir(wd) -> Path:
    """Directory holding the MusicCoCa prompt files inside the weights folder."""
    return Path(wd) / PROMPT_SUBDIR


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


def _check_files(files: dict, d: Path, verify_hash: bool = True, progress=None) -> dict:
    """Inspect directory d.  Returns {name: {present, size_ok, sha256_ok|None}}.

    progress(name, done_bytes, total_bytes) is called while hashing.
    """
    d = Path(d)
    report = {}
    for name, info in files.items():
        p = d / name
        entry = {"present": p.is_file(), "size_ok": False, "sha256_ok": None,
                 "size": p.stat().st_size if p.is_file() else 0,
                 "expected_size": info["size"]}
        if entry["present"]:
            entry["size_ok"] = entry["size"] == info["size"]
            if verify_hash and entry["size_ok"]:
                cb = ((lambda done, total, n=name: progress(n, done, total))
                      if progress is not None else None)
                entry["sha256_ok"] = sha256_file(p, cb) == info["sha256"]
        report[name] = entry
    return report


def check_weights(wd, verify_hash: bool = True, progress=None) -> dict:
    """Inspect weights_dir.  Returns {name: {present, size_ok, sha256_ok|None}}.

    progress(name, done_bytes, total_bytes) is called while hashing.
    """
    return _check_files(WEIGHTS, Path(wd), verify_hash, progress)


def check_prompt_files(wd, verify_hash: bool = True, progress=None) -> dict:
    """Like check_weights, for the MusicCoCa prompt files in <wd>/musiccoca."""
    return _check_files(PROMPT_FILES, prompt_dir(wd), verify_hash, progress)


def _ok(report: dict) -> bool:
    return all(e["present"] and e["size_ok"] and e["sha256_ok"] is not False
               for e in report.values())


def weights_ok(wd, verify_hash: bool = False) -> bool:
    return _ok(check_weights(wd, verify_hash=verify_hash))


def prompt_files_ok(wd, verify_hash: bool = False) -> bool:
    return _ok(check_prompt_files(wd, verify_hash=verify_hash))


def _missing(report: dict) -> list[str]:
    return [name for name, e in report.items() if not (e["present"] and e["size_ok"])]


def missing_weights(wd) -> list[str]:
    return _missing(check_weights(wd, verify_hash=False))


def missing_prompt_files(wd) -> list[str]:
    return _missing(check_prompt_files(wd, verify_hash=False))


def _download_one(name: str, info: dict, url: str, dest_dir: Path,
                  progress=None, cancel=None) -> Path:
    total = int(info["size"])
    dest_dir.mkdir(parents=True, exist_ok=True)
    final = dest_dir / name
    if final.is_file() and final.stat().st_size == total:
        return final
    part = dest_dir / (name + ".part")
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
        req = urllib.request.Request(url, headers=headers)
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
                                    f"not enough disk space in {dest_dir}") from e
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


def _ensure_group(files: dict, base_url: str, dest_dir: Path,
                  progress=None, cancel=None) -> list[Path]:
    out = []
    for name, info in files.items():
        out.append(_download_one(name, info, base_url.format(name=name), dest_dir,
                                 progress=progress, cancel=cancel))
    return out


def ensure_weights(wd, progress=None, cancel=None) -> list[Path]:
    """Download every missing weight file, verifying size and sha256.

    progress(name, phase, done_bytes, total_bytes) with phase "download" or
    "verify".  Returns the list of final paths.  Raises SetupError.
    """
    wd = Path(wd)
    wd.mkdir(parents=True, exist_ok=True)
    return _ensure_group(WEIGHTS, resolve_url("{name}"), wd,
                         progress=progress, cancel=cancel)


def ensure_prompt_files(wd, progress=None, cancel=None) -> list[Path]:
    """Download the missing MusicCoCa text-prompt files into <wd>/musiccoca."""
    base = resolve_url("resources/musiccoca/{name}", repo=PROMPT_REPO,
                       revision=PROMPT_REVISION)
    return _ensure_group(PROMPT_FILES, base, prompt_dir(wd),
                         progress=progress, cancel=cancel)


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


def _verify_group(files: dict, d: Path, title: str) -> bool:
    ok = True
    for name, info in files.items():
        p = d / name
        if not p.is_file():
            print(f"[setup] MISSING {title}/{name} ({_mb(info['size'])} MB)")
            ok = False
            continue
        size = p.stat().st_size
        if size != info["size"]:
            print(f"[setup] BAD SIZE {title}/{name}: {size} B, expected {info['size']} B")
            ok = False
            continue
        digest = sha256_file(p, lambda dn, t, n=name: _print_progress(n, "verify", dn, t))
        if digest != info["sha256"]:
            print(f"[setup] BAD SHA256 {title}/{name}: {digest}")
            ok = False
        else:
            print(f"[setup] ok {title}/{name} ({_mb(size)} MB, sha256 verified)")
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="host.setup", description=__doc__.split("\n")[0])
    ap.add_argument("--weights-dir", default=None,
                    help="target directory (default: --weights > $MRT3_WEIGHTS > "
                         "saved setting > <project>/weights)")
    ap.add_argument("--verify", action="store_true",
                    help="only verify files already present; do not download")
    ap.add_argument("--no-prompt", action="store_true",
                    help="skip the MusicCoCa style-prompt encoder (~578 MB)")
    args = ap.parse_args(argv)
    wd = weights_dir(args.weights_dir)

    if args.verify:
        print(f"[setup] verifying model files in {wd}")
        ok = True
        ok_w = _verify_group(WEIGHTS, wd, "weights")
        if args.no_prompt:
            ok = ok_w
        else:
            pdir = prompt_dir(wd)
            if not pdir.is_dir() and not any((pdir / n).exists() for n in PROMPT_FILES):
                print(f"[setup] prompt encoder not downloaded in {pdir} "
                      f"(optional; run setup.cmd to fetch {_mb(sum(i['size'] for i in PROMPT_FILES.values()))} MB)")
                ok = ok_w
            else:
                ok = _verify_group(PROMPT_FILES, pdir, PROMPT_SUBDIR) and ok_w
        if not ok:
            print("[setup] model files are not ready; run setup.cmd (python -m host.setup)")
            return 1
        print(ATTRIBUTION)
        return 0

    try:
        ensure_weights(wd, progress=_print_progress)
        if not args.no_prompt:
            ensure_prompt_files(wd, progress=_print_progress)
    except SetupError as e:
        print(f"\n[setup] error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[setup] interrupted; run setup again to resume", file=sys.stderr)
        return 1

    print(f"[setup] model files ready in {wd}")
    for name, info in WEIGHTS.items():
        p = wd / name
        print(f"[setup]   {name}: {_mb(p.stat().st_size)} MB sha256 ok ({info['role']})")
    if not args.no_prompt:
        for name, info in PROMPT_FILES.items():
            p = prompt_dir(wd) / name
            print(f"[setup]   {PROMPT_SUBDIR}/{name}: {_mb(p.stat().st_size)} MB "
                  f"sha256 ok ({info['role']})")
    print(ATTRIBUTION)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
