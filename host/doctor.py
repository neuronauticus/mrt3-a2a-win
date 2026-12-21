"""Pre-flight check: can this machine run the MRT3 A2A app?

    python -m host.doctor [--weights-dir D] [--quick]

Checks Python/tkinter, torch+CUDA, GPU VRAM, the int4 tensor-core op used by
the engine, model code and weight files (size + sha256 unless --quick), and
48 kHz WASAPI endpoints.  Exit code 0 only if the app can start.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import ROOT, weights_dir

MIN_VRAM_GB = 7.0           # refuse below this
RECOMMENDED_VRAM_GB = 8.0   # warn below this
SAMPLE_RATE = 48000


def run_checks(wd=None, quick: bool = False, emit=print) -> bool:
    """Run all checks, call emit(level, text) lines; return True if ready."""
    fails = 0
    warns = 0

    def line(level: str, msg: str) -> None:
        nonlocal fails, warns
        if level == "FAIL":
            fails += 1
        elif level == "WARN":
            warns += 1
        emit(f"[{level.lower():4s}] {msg}")

    wd = Path(wd) if wd else weights_dir()

    # ---- Python / GUI toolkit --------------------------------------------
    v = sys.version_info
    if v >= (3, 10):
        line("OK", f"Python {v.major}.{v.minor}.{v.micro} (need >= 3.10)")
    else:
        line("FAIL", f"Python {v.major}.{v.minor}.{v.micro}: need >= 3.10")
    try:
        import tkinter
        line("OK", f"tkinter {tkinter.TkVersion} (GUI)")
    except Exception as e:
        line("FAIL", f"tkinter is not available ({type(e).__name__}: {e}); "
                     f"reinstall Python with the tcl/tk option")

    # ---- model code --------------------------------------------------------
    code_dir = ROOT / "code" / "mrt3_torch"
    if (code_dir / "__init__.py").is_file():
        line("OK", f"model code: {code_dir} (Apache-2.0)")
    else:
        line("FAIL", f"model code missing: {code_dir / '__init__.py'}")

    # ---- torch / CUDA / GPU ------------------------------------------------
    torch = None
    cuda_ok = False
    try:
        import torch
        line("OK", f"torch {torch.__version__} (CUDA runtime {torch.version.cuda})")
    except Exception as e:
        line("FAIL", f"torch is not importable ({type(e).__name__}: {e}); run install.cmd")

    if torch is not None:
        try:
            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                total_gb = props.total_memory / 1e9
                free_b, _total_b = torch.cuda.mem_get_info(0)
                free_gb = free_b / 1e9
                cuda_ok = True
                line("OK", f"GPU {props.name}: {total_gb:.1f} GB total, {free_gb:.1f} GB free")
                if total_gb < MIN_VRAM_GB:
                    line("FAIL", f"GPU has {total_gb:.1f} GB VRAM; at least {MIN_VRAM_GB:.0f} GB "
                                 f"is required (engine needs ~6.5-7 GB)")
                elif total_gb < RECOMMENDED_VRAM_GB:
                    line("WARN", f"GPU has {total_gb:.1f} GB VRAM; {RECOMMENDED_VRAM_GB:.0f}+ GB "
                                 f"recommended - loading may fail if the desktop uses the GPU")
            else:
                line("FAIL", "CUDA is not available: check the NVIDIA driver and that torch cu130 is installed")
        except Exception as e:
            line("FAIL", f"CUDA query failed: {type(e).__name__}: {e}")

    # ---- int4 tensor-core op used by the engine ----------------------------
    if cuda_ok:
        try:
            from torchao.quantization.utils import groupwise_affine_quantize_tensor
            dt = torch.bfloat16
            # same packing path as host/engine_rt.py: Dense kernel [din, dout]
            # packed as (dout, din) transposed, group size 32, 4-bit
            w = torch.randn(256, 512, device="cuda", dtype=dt)
            wq, sz = groupwise_affine_quantize_tensor(w.contiguous(), 4, 32, dt)
            packed = torch.ops.aten._convert_weight_to_int4pack(wq, 8)
            x = torch.randn(4, 512, device="cuda", dtype=dt)
            y = torch.ops.aten._weight_int4pack_mm(x, packed, 32, sz)
            if tuple(y.shape) != (4, 256) or y.dtype != dt or not bool(torch.isfinite(y).all()):
                raise RuntimeError(f"unexpected result {tuple(y.shape)} {y.dtype}")
            torch.cuda.synchronize()
            line("OK", "int4 tensor-core op (_weight_int4pack_mm) works")
        except Exception as e:
            line("FAIL", f"int4 op check failed ({type(e).__name__}: {e}); "
                         f"torch/torchao versions do not match the pinned set")
        try:
            free_after = torch.cuda.mem_get_info(0)[0] / 1e9
            if free_after < RECOMMENDED_VRAM_GB:
                line("WARN", f"only {free_after:.1f} GB VRAM free after the check; close other GPU apps")
        except Exception:
            pass

    # ---- weights -----------------------------------------------------------
    from .setup import WEIGHTS, check_weights
    try:
        rep = check_weights(wd, verify_hash=not quick)
    except Exception as e:
        rep = {}
        line("FAIL", f"cannot inspect weights in {wd}: {type(e).__name__}: {e}")
    if rep:
        for name, info in WEIGHTS.items():
            e = rep[name]
            gb = info["size"] / 1e9
            if not e["present"]:
                line("FAIL", f"weights: {name} missing in {wd} ({gb:.2f} GB) - run setup.cmd or click 'Download model files'")
            elif not e["size_ok"]:
                line("FAIL", f"weights: {name} has {e['size']} B, expected {info['size']} B - "
                             f"delete it and run setup.cmd again")
            elif e["sha256_ok"] is False:
                line("FAIL", f"weights: {name} checksum mismatch - delete it and run setup.cmd again")
            elif e["sha256_ok"]:
                line("OK", f"weights: {name} ({gb:.2f} GB, sha256 verified)")
            else:
                line("OK", f"weights: {name} ({gb:.2f} GB, size ok; --quick skips sha256)")

    # ---- style prompt encoder (MusicCoCa, optional) -------------------------
    from .setup import PROMPT_FILES, check_prompt_files, missing_prompt_files, prompt_dir
    pdir = prompt_dir(wd)
    ptotal_mb = sum(i["size"] for i in PROMPT_FILES.values()) / 1e6
    try:
        from .prompt import prompt_deps
        missing_p = missing_prompt_files(wd)
        deps_ok, deps_why = prompt_deps()
    except Exception as e:
        missing_p, deps_ok, deps_why = list(PROMPT_FILES), False, f"{type(e).__name__}: {e}"
    if len(missing_p) == len(PROMPT_FILES):
        line("WARN", f"style prompt encoder not downloaded in {pdir} ({ptotal_mb:.0f} MB); "
                     f"the prompt field stays disabled until setup.cmd or "
                     f"'Download model files' in the app")
    elif missing_p:
        line("WARN", f"style prompt encoder incomplete in {pdir}: "
                     f"{', '.join(missing_p)} - run setup.cmd to finish")
    else:
        try:
            prep = check_prompt_files(wd, verify_hash=not quick)
            bad = [n for n, e in prep.items()
                   if not (e["present"] and e["size_ok"]) or e["sha256_ok"] is False]
            if bad:
                line("WARN", f"style prompt encoder files in {pdir} are corrupt "
                             f"({', '.join(bad)}); delete them and run setup.cmd")
            elif quick:
                line("OK", f"style prompt encoder ({len(PROMPT_FILES)} files, "
                           f"{ptotal_mb:.0f} MB, size ok; --quick skips sha256)")
            else:
                line("OK", f"style prompt encoder ({len(PROMPT_FILES)} files, "
                           f"{ptotal_mb:.0f} MB, sha256 verified)")
        except Exception as e:
            line("WARN", f"cannot inspect style prompt encoder in {pdir}: "
                         f"{type(e).__name__}: {e}")
    if not deps_ok:
        line("WARN", f"style prompt packages (ai-edge-litert / sentencepiece) not "
                     f"importable ({deps_why}); run install.cmd to enable the prompt field")
    elif not missing_p:
        line("OK", "style prompt packages: ai-edge-litert + sentencepiece importable")

    # ---- audio endpoints ---------------------------------------------------
    try:
        import sounddevice as sd
        outs, ins = [], []
        for idx, d in enumerate(sd.query_devices()):
            if "WASAPI" not in sd.query_hostapis(d["hostapi"])["name"]:
                continue
            if int(round(d["default_samplerate"])) != SAMPLE_RATE:
                continue
            if d["max_output_channels"] >= 1:
                outs.append(f"{idx} {d['name']} ({d['max_output_channels']}ch)")
            if d["max_input_channels"] >= 1:
                ins.append(f"{idx} {d['name']} ({d['max_input_channels']}ch)")
        if outs:
            line("OK", f"WASAPI 48 kHz outputs ({len(outs)}): " + "; ".join(outs))
        else:
            line("FAIL", "no WASAPI output endpoint at 48 kHz found")
        if ins:
            line("OK", f"WASAPI 48 kHz inputs ({len(ins)}): " + "; ".join(ins))
        else:
            line("FAIL", "no WASAPI input endpoint at 48 kHz found - the app needs a microphone")
    except Exception as e:
        line("FAIL", f"audio enumeration failed: {type(e).__name__}: {e}")

    emit("")
    if fails:
        emit(f"result: NOT READY ({fails} failed, {warns} warning(s))")
        return False
    emit(f"result: READY ({warns} warning(s))")
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="host.doctor", description=__doc__.split("\n")[0])
    ap.add_argument("--weights-dir", default=None)
    ap.add_argument("--quick", action="store_true", help="skip sha256 verification of weights")
    args = ap.parse_args(argv)

    def emit(s: str) -> None:
        print(s, flush=True)

    ok = run_checks(args.weights_dir, quick=args.quick, emit=emit)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
