# MRT3 A2A on Windows / RTX 4060 Ti 16 GB

PyTorch/CUDA port of Magenta RealTime 3 (audio-to-audio live accompaniment) that
runs in real time on consumer Ada hardware: W4A16 weight quantization
(`_weight_int4pack_mm`, group size 32) plus CUDA graphs on all three stages
(encoder / LM / decoder). Measured 34 ms p50 (quality mode) and 28 ms p50
(low-latency mode) per 40 ms frame. The Windows audio host is implemented as
well: WASAPI exclusive, **0 underruns/overruns in a 30-minute session**
(p50 27.5 / p95 28.1 ms per frame, VRAM flat). Steady-state end-to-end latency
is 242 ms on the microphone path, 150 ms of which is the deliberate 4-frame
output queue (30-second runs read 171 ms before the queue fills; file input
estimates 193 ms). Input latency is bounded: microphone audio older than
120 ms is discarded.

The model is the PyTorch port
[`magenta-community/magenta-realtime-3`](https://huggingface.co/magenta-community/magenta-realtime-3),
verified token-for-token against the JAX original. Nothing was ported from MLX:
`.mlxfn` only works on macOS.

## Status

| Part | State |
|---|---|
| Model on CUDA, streaming, real time | ✅ done |
| int4 quantization + CUDA graphs | ✅ done, bit-exact with eager |
| Windows host (WASAPI exclusive, ring buffer, MMCSS) | ✅ verified, 0 underruns/overruns in a 30-min session |
| Desktop app v0.1 (Tkinter window, weight setup, doctor, `.cmd` launchers) | ✅ done; validated by two 30-minute GUI runs (below) |

## Measurements (40 ms budget per frame, 25 fps)

| Mode | p50 | p95 | p99 | max | VRAM |
|---|---:|---:|---:|---:|---:|
| bf16, LM graph | 53.3 | 54.8 | — | 55.5 | 4.9 / 6.2 GB |
| **int4 big + depth bf16, all graphs** | **33.95** | **37.48** | 38.27 | 40.08 | 6.28 / 6.63 GB |
| int4 big + depth, all graphs | 28.19 | 29.46 | 29.97 | 31.11 | 6.33 / 6.68 GB |

Quality against bf16 (teacher-forced, 40 frames): big-int4 — top-1 83.7%,
KL 0.0272, y-cos 0.9962; big+depth-int4 — top-1 71.5%, KL 0.1087.

300 frames, bit-exact: tokens 100%, audio `maxdiff 0.0`.

Host (SADES Dazzle, WASAPI exclusive, block 480):

| Configuration | p50 | p95 | underruns in 30 s |
|---|---:|---:|---:|
| lowlatency, file→output, queue 3 | 30.2 | 33.7 | 0 |
| lowlatency, mic→output, queue 4 | 30.2 | 34.6 | 0 |
| quality, file→output, queue 2 | 35.7 | 41.8 | 20 ms |
| **lowlatency, mic→output, queue 4, 30 min** | **27.5** | **28.1** | **0 (0 overrun, 0 xrun)** |

Cable loopback (Realtek WDM-KS output 29 -> WASAPI shared microphone 25, 15
chirps per run): round trip median 21.6 / 21.3 / 20.8 ms, std 0.6-0.8 ms,
15/15 chirps detected (best z 31-32). The tool measures callback-to-callback wall
time, which is what replaces the driver pair in the live estimate.

End-to-end: **242 ms** steady state on the microphone path in the 30-minute
run (27.5 step + 0 input wait + 150 output queue + 40 algorithmic frame +
24.7 driver 12.0/12.7; queue 4 frames). Thirty-second runs read **171 ms**
before the output queue fills to its gate; **193 ms** estimate for file input.
`--buffer-frames 3` moves the queue term to ~110 ms (e2e ~200 ms) pending a
30-minute confirmation. The input-lag cap discarded 240 ms of mic audio in
30 min (0.013%) and kept the input backlog at 30 ms median / 80 ms max. The
loopback measured the Realtek path; the live session ran on SADES - same
magnitude, different driver.

## App (v0.1)

A local Windows desktop app around the verified host - no launcher ecosystem,
no admin rights, no Pinokio. From the repository folder (Python 3.10 with
tkinter installed):

```
install.cmd    one-time: creates .venv-cu130 with the pinned cu130 packages
setup.cmd      downloads the two weight files (4.9 GB) from the pinned HF
               revision into weights\, resumes partial files, verifies size
               and sha256, prints the CC-BY-4.0 attribution
doctor.cmd     pre-flight: GPU/VRAM, CUDA, int4 tensor-core op, weights, WASAPI
start.cmd      opens the window
```

In the window:

- **Audio devices**: pick the output (speakers) and input (microphone) from the
  WASAPI 48 kHz endpoints listed by name; Refresh re-enumerates after a
  hot-plug. The choice is saved in `%APPDATA%\mrt3-a2a\config.json` (next to
  the app in a portable folder) and restored on the next launch; a mono
  microphone is opened as 1 channel and duplicated to stereo.
- **Session**: mode radio (low latency default; quality marked experimental
  and not real-time on this GPU), output queue 4 frames (default, validated) or
  3 frames (lower latency), record-output checkbox, Start / Stop.
- **Model load** happens on the first Start in a background thread (~10-30 s,
  ~6.5 GB VRAM) and the engine is reused for later Start/Stop runs.
- **Status** (polled every 250 ms from the Tk main loop; the audio path is
  untouched): elapsed, step p50/p95/max and frames over 45 ms, underruns,
  overruns/xruns, dropped input ms, estimated end-to-end latency, queue fill,
  VRAM.
- **Saved sessions**: `%APPDATA%\mrt3-a2a\sessions\YYYYMMDD_HHMMSS.json` (same
  schema as the CLI results; plus `.wav` when recording). Closing the window
  while running stops the audio, saves the session and releases the device.
- **Download weights** fetches and verifies the weights in-app if `setup.cmd`
  was skipped; **Doctor** shows the pre-flight report; **About** shows NOTICE
  (Apache-2.0 code, CC-BY-4.0 weights, no affiliation with Google or Magenta).

The CLI (`python -m host.app live ...`) remains the headless benchmark and
writes to `results/` as before.

### GUI validation (Stage C, 2026-12-20)

Two 30-minute GUI sessions (window open, status polling active, SADES WASAPI
out 22 / mic 23, exclusive, lowlatency, block 480, recording off) ran with an
`nvidia-smi` log each:

| Run | Queue | Steps | p50 | p95 | p99 | max | >45 ms | underrun/overrun/xrun | input dropped | e2e est | VRAM start=end | GPU |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| b4 (`gui30min`) | 4 frames | 45,257 | 28.06 | 29.45 | 30.37 | 33.40 | 0 | 0 / 0 / 0 | 0 | 192.8 ms | 6.52/6.89 GB | 47-61 °C, 85.3 W mean |
| b3 (`gui30min`) | 3 frames | 45,254 | 28.60 | 30.24 | 30.60 | 34.46 | 0 | 0 / 0 / 0 | 0 | 163.3 ms | 6.52/6.89 GB | 49-62 °C, 86.2 W mean |

Both runs: 1810 s wall, output queue settled at its gate (4800-6240 frames for
b4, 3360-5280 for b3; queue samples every 40 ms mean 4912 / 3479), input
backlog at 1 frame, callback max 1.45 / 0.87 ms, GPU clocks 2745-2760 MHz.
Files: `results/results_gui_live_lowlatency_wasapi_b4_20261220_gui30min.json`,
`results/results_gui_live_lowlatency_wasapi_b3_20261220_gui30min.json`,
`logs/gui_30min_b4.csv`, `logs/gui_30min_b3.csv`. The b3 trial met Stage C
criterion 2 (0 underruns, worst frame ≤ 40 ms): v0.1.0 ships buffer 4 as the
default; buffer 3 is planned to become the default in the next version.

Lifecycle checks: Start -> Stop -> Start reuses the loaded engine; closing the
window while running stops audio and saves the session; missing weights and
bad devices show a message and leave the window responsive; settings persist
in `config.json`; the weights dialog rejects folders with missing or corrupt
files and keeps the active folder.

## Running

Weights from HF are required (4.5 GB) - `setup.cmd` above downloads and
verifies them; the manual alternative is:

```bash
huggingface-cli download magenta-community/magenta-realtime-3 \
  --local-dir weights
```

```powershell
$py = "..\mrt3-probe-cu130\.venv\Scripts\python.exe"

# quality: big int4, depth bf16, all graphs
$env:DEPTH_INT4="0"; $env:FRAMES="300"; $env:WARM="100"
& $py probe\probe_int4_allgraph.py

# low-latency: big + depth int4
$env:DEPTH_INT4="1"
& $py probe\probe_int4_allgraph.py

# live driver: devices and a 30-second session
& $py -m host.app list
& $py -m host.app live --out 22 --input-wav audio\input.wav --seconds 30 `
      --mode lowlatency --blocksize 480 --buffer-frames 3
```

Environment: Python 3.10, torch 2.14.1+cu130, torchao 0.18.0, sounddevice 0.5.6.

## Layout

```
audio/                   input.wav + 3 reference WAVs (listening)
code/mrt3_torch/         PyTorch port of the model
host/                    Windows host: engine_rt, audio_io, app (CLI), rings, metrics
host/session.py          shared live session (CLI + GUI): worker, input cap, recorder
host/gui.py              Tkinter desktop window (device pickers, status, setup)
host/setup.py            weight download + size/sha256 verification (plain HTTPS)
host/doctor.py           pre-flight checks (GPU, CUDA, int4 op, weights, WASAPI)
host/config.py           app home (%APPDATA%\mrt3-a2a or portable data\), settings
install.cmd setup.cmd doctor.cmd start.cmd findpy.cmd   launchers (pure batch)
pyproject.toml           package metadata, pinned dependencies
requirements-cu130.txt   pinned pip set (torch 2.14.1+cu130, torchao, ...)
host/PLAN.md             host architecture and numbers
host/LOOPBACK.md         cable loopback: wiring, settings, reading the numbers
host/loopback.ps1        wrapper: .\host\loopback.ps1 (29 -> 25, --shared)
logs/                    run logs
out/                     generated files (not in git)
probe/                   probe_*.py, qbench*.py, download.py
results/                 raw JSON measurements and per-frame latencies
REPORT.md                full report
HANDOFF.md               context handoff: decisions, pitfalls, host results
APP_PLAN.md              app v0.1 plan and stage status
```

`probe/probe_int4_allgraph.py` — the final pipeline (int4 + all CUDA graphs);
`probe/probe_int4_quality.py` — teacher-forced int4 vs bf16 quality;
`probe/qbench*.py` — int8/FP8/int4 kernel microbenchmarks.
Scripts write results to `results/` and audio to `out/` (both resolved from the
repository root, so they can be run from any directory).

## Documents

- [`REPORT.md`](REPORT.md) — report with methodology, per-stage breakdown,
  quantization comparison and the verdict.
- [`HANDOFF.md`](HANDOFF.md) — context handoff: decisions, pitfalls and host
  results.
- [`host/PLAN.md`](host/PLAN.md) — host architecture, live measurements and
  conclusions.
- [`host/LOOPBACK.md`](host/LOOPBACK.md) - cable loopback: how to wire output
  to input and measure the real path latency.
- [`APP_PLAN.md`](APP_PLAN.md) - plan to turn the verified host into a usable
  Windows app: packaging, GUI, validation, distribution.

## Licenses and attribution

- The code of this repository and the derived `code/mrt3_torch/` are
  **Apache-2.0** (see [`LICENSE`](LICENSE), [`NOTICE`](NOTICE)).
- Model weights are **CC-BY-4.0** and are not included in the repository.
- The project is not affiliated with Google or Magenta; the name "Magenta" is
  used only to indicate the origin of the model.
