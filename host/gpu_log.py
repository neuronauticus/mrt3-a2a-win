"""GPU telemetry logger for live sessions (no PowerShell scripts involved).

  python -m host.gpu_log                       # 32 min, every 30 s -> logs/gpu_30min.csv
  python -m host.gpu_log --minutes 10 --interval 5

Spawns nvidia-smi with its stdout redirected straight to a CSV file, so the
file keeps growing while the run is in progress (a closed window still leaves
all samples written so far). Stops by itself after the requested duration.
"""
from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(prog="host.gpu_log")
    ap.add_argument("--out", default=str(ROOT / "logs" / "gpu_30min.csv"))
    ap.add_argument("--minutes", type=float, default=32.0)
    ap.add_argument("--interval", type=int, default=30)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    cmd = [
        "nvidia-smi",
        "--query-gpu=timestamp,temperature.gpu,clocks.sm,power.draw,"
        "utilization.gpu,memory.used",
        "--format=csv", "-l", str(args.interval),
    ]
    try:
        f = open(out, "w", encoding="utf-8", newline="")
    except OSError as exc:
        raise SystemExit(f"cannot write {out}: {exc}")
    try:
        try:
            p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
        except FileNotFoundError:
            raise SystemExit("nvidia-smi not found in PATH")
        print(f"GPU log -> {out} (every {args.interval} s, {args.minutes:g} min, "
              f"pid {p.pid})", flush=True)
        print("Leave this window open; it stops by itself.", flush=True)
        deadline = time.perf_counter() + args.minutes * 60.0
        while p.poll() is None and time.perf_counter() < deadline:
            time.sleep(0.5)
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
    finally:
        f.close()

    lines = out.read_text(encoding="utf-8", errors="replace").splitlines()
    samples = max(0, len(lines) - 1)
    print(f"GPU log stopped: {samples} sample(s) in {out}", flush=True)


if __name__ == "__main__":
    main()
