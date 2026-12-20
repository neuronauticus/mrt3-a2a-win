# From verified host to a usable Windows app: plan

Date: 2026-12-20. Basis: `REPORT.md`, `HANDOFF.md`, `host/PLAN.md`,
`host/LOOPBACK.md`.

State today: the engine and the Windows audio host are verified on the RTX
4060 Ti 16 GB machine - 30-minute lowlatency session, SADES WASAPI exclusive
out 22 / mic 23, block 480, buffer 4: 0 underrun/overrun/xrun, step p50 27.49 /
p95 28.10 / max 30.43 ms, VRAM flat 6.52/6.89 GB, GPU max 64 C, steady-state
end-to-end 242 ms (27.5 step + 150 output queue + 40 algorithmic + 24.7
driver), input lag bounded by discarding mic audio older than 120 ms (240 ms
dropped in 30 min). What is missing is the product layer: installation, model
download, a window and an honest error path.

## 1. Target for v0.1

A local, self-contained Windows desktop app (working name "MRT3 A2A", repo
`mrt3-a2a-win`, planned home `github.com/neuronauticus/mrt3-a2a-win`) for one
use case: connect a microphone, hear the accompaniment. No launcher ecosystem:
the build is installed on its own or runs from a portable folder.

User flow on a machine with an NVIDIA GPU and 12+ GB VRAM:

1. `install.cmd` (or the portable folder's `start.cmd`) - bring up the Python
   environment / bundled runtime with the pinned dependencies.
2. `setup.cmd` or the in-app first-run dialog - download the two weight files
   (4.5 GB) from the pinned HF revision, verify them, show the CC-BY-4.0
   attribution.
3. `start.cmd` - open the app window: **pick the audio input and output
   devices** (hard requirement for v0.1; WASAPI 48 kHz, mono mics like the
   SADES one are opened mono and duplicated to stereo), mode (lowlatency
   default; quality marked experimental), buffer (4 frames default, 3
   optional), record toggle; Start/Stop.
4. Live status: elapsed time, step p50/p95/max, underruns/overruns, discarded
   input ms, estimated end-to-end ms, VRAM, queue fills. On Stop the session
   JSON (same schema as `results_host_live_*`) and, if enabled, the output WAV
   are saved; the app can be started again without a model reload.

Not in v0.1: ASIO, input monitor/gain, tuning UI, auto-update, non-Windows
platforms, PyInstaller single exe.

## 2. Why these choices

- **Keep the audio path exactly as verified.** The GUI must not add work to
  the audio callbacks or the worker: a Tkinter window in the main thread polls
  `metrics.summary()` every 250-500 ms; audio callbacks, MMCSS threads, rings
  and the CUDA graph stay untouched. Revalidate with a 30-minute GUI run.
- **Tkinter (stdlib) + `.cmd` launchers** instead of a browser UI or
  PowerShell: zero extra runtime dependencies, no HTTP server, and this machine
  blocks `.ps1` by ExecutionPolicy (`HANDOFF.md` section 7).
- **Do not rename/move the `host/` package now**: README, HANDOFF, REPORT and
  results refer to it. Add modules beside `host/app.py` and keep the CLI as the
  headless benchmark.
- **Independent install or portable, no Pinokio** (decided 2026-12-20): the
  app must not depend on any launcher ecosystem. Two lanes on the same
  `host.gui` entry point: (a) `install.cmd` creates a venv with the pinned
  packages (`start.cmd` runs it); (b) a portable folder ships a relocatable
  CPython runtime with the pinned cu130 stack - no system Python, no admin
  rights, weights downloaded on first run. PyInstaller with torch cu130 is
  fragile; a bundled full CPython (python-build-standalone) is the reliable
  portable route (Stage D).
- **Audio device choice is in the window**: input and output pickers list
  WASAPI 48 kHz endpoints by name; the SADES microphone is mono and must be
  opened with `channels=1` and duplicated to stereo (see `HANDOFF.md` §7).
  The selection (with the last session's devices) is persisted in the
  config; Refresh re-enumerates after hot-plug.
- **Weights are never committed**: download from HF at the pinned revision,
  verify, and surface the license (Apache-2.0 code, CC-BY-4.0 weights, no
  Magenta branding).

## 3. Stages

### Stage A - packaging, setup, doctor

**Status: done 2026-12-20.** Implemented and verified on this machine:
`requirements-cu130.txt` (pip resolves the pinned set: `torch-2.14.1+cu130` +
`torchao 0.18.0` + `numpy 2.2.6` + `sounddevice 0.5.6` + `soundfile 0.14.0` +
`safetensors 0.8.0`), `pyproject.toml` (metadata, same pins), `install.cmd`,
`host/setup.py` (plain HTTPS + Range resume, no `huggingface_hub` dependency;
download -> cancel at 32.5 MB -> resume from 33.5 MB -> sha256 ok tested on the
247 MB codec file in an empty dir; corrupt size flagged), `host/doctor.py`
(exit 0, `READY`, 0 warnings on this machine: RTX 4060 Ti 17.2 GB, int4 op ok,
both weights sha256 verified, 5 WASAPI outputs / 2 inputs at 48 kHz),
`host/config.py` (paths: `MRT3_A2A_HOME`, `portable.flag`, `%APPDATA%`),
`host/engine_rt.py` weights resolution `--weights` / `MRT3_WEIGHTS` /
`./weights` with a clear missing-files error.

- `pyproject.toml`: name `mrt3-a2a-win`, `requires-python = ">=3.10"`,
  dependencies pinned to the validated set: `torch==2.14.1` from
  `https://download.pytorch.org/whl/cu130`, `torchao==0.18.0`,
  `numpy==2.2.6`, `sounddevice==0.5.6`, `soundfile==0.14.0`,
  `safetensors==0.8.0`, plus `huggingface_hub` (for the downloader only).
  A `requirements-cu130.txt` mirror is optional.
- `install.cmd`: find `py -3.10` (fallback `python`), create `.venv-cu130`
  beside the project (the existing `mrt3-probe-cu130\.venv` is kept for
  history/benchmarks), `pip install -r requirements-cu130.txt` (or
  `pip install -e .`). Pure batch/Python, no PowerShell scripts.
- `host/setup.py` (`python -m host.setup`): download `mrt3_base.safetensors`
  (4,613,080,268 B) and `spectrostream.safetensors` (246,867,968 B) at revision
  `1261f15eb4b46d3caaa0a384491c6166d1d10126` into `weights/` (or
  `--weights-dir`), verify size and sha256 (compute and record sha256 now),
  skip complete files, resume partial, print attribution. `huggingface_hub` is
  not in the current benchmark venv - either add it in Stage A or download via
  plain HTTPS resolve URLs; test on an empty directory.
- `host/doctor.py` (`python -m host.doctor`): Python/torch/CUDA versions, GPU
  name and free VRAM (warn < 8 GB, refuse < 7 GB), check that
  `torch.ops.aten._weight_int4pack_mm` exists and runs on a tiny tensor,
  weights present/verified, WASAPI endpoints at 48 kHz; exit code 0 only if
  the app can start.
- `host/engine_rt.py`: wire the weights directory through `MRT3_WEIGHTS` /
  `--weights` (the constructor already accepts `weights_dir`).

### Stage B - GUI (`host/gui.py`) and a shared session class

**Status: implemented 2026-12-20** (validation = Stage C).
- `host/session.py`: `LiveSession` + `worker_loop` + `FrameRecorder` +
  `estimate()` + `friendly_error()`; `host/app.py:cmd_live` now drives
  `LiveSession` and keeps its flags, prints and JSON schema. Null-backend CLI
  smoke passed; error paths tested (bad output / bad input / wrong-channel
  device -> `SessionError` with hint, streams released).
- `host/gui.py`: Tkinter window with output/input WASAPI-48k combos (Refresh,
  default = last used > SADES > system default), mono-input note, mode radio
  (lowlatency default, quality marked experimental), buffer 4/3, record
  checkbox, Start/Stop, Download weights (in-app progress + verification),
  Doctor dialog, About (NOTICE), live status panel polled every 250 ms, message
  line. Background threads for model load / download / doctor talk to Tk only
  through a queue. Window-close while running stops and saves the session.
- Launchers: `findpy.cmd` (runtime > `.venv-cu130` > `.venv`), `install.cmd`,
  `setup.cmd`, `doctor.cmd`, `start.cmd` (pure batch, no `.ps1`).
- Driven tests (temp `MRT3_A2A_HOME`): Start -> model load (~10 s, window
  responsive) -> 8 s recorded session -> Stop (JSON + WAV, 0 underruns) ->
  Start again without reload (immediate, 0 underruns) -> close while running
  (JSON saved); missing-weights Start shows the message and does not load;
  config persisted across runs.
- Screenshot checked visually: compact window, SADES out 22 / mic 23 selected,
  mono-microphone note shown.

- Extract the live-session body from `host/app.py:cmd_live` into a reusable
  `host/session.py:LiveSession` used by both CLI and GUI: ring buffers,
  metrics, `LiveStream` backend, worker thread, priming, stop and summary
  (identical JSON schema, extra fields allowed). CLI keeps its flags and
  output files.
- `LiveSession(engine, out_dev, in_dev, mode, blocksize, buffer_frames,
  max_in_lag_frames, record_path=None)`: `start()`, `stop() -> dict`,
  `snapshot() -> dict`, `status`, last error; the engine is created once and
  reused across Start/Stop (fresh rings/metrics per session, `engine.reset()`).
- Tkinter window: device combos with a Refresh button (WASAPI inputs/outputs
  at 48 kHz; default to last-used, then SADES, then system default), mode
  radio (lowlatency default, quality experimental with a note), buffer
  selector 4 (default) / 3, record checkbox, Start/Stop, status grid,
  About/Attribution (NOTICE text, weights CC-BY-4.0, code Apache-2.0, not
  affiliated with Google/Magenta).
- Loading: model load takes seconds and ~6.5 GB VRAM - do it on a background
  thread with a "Loading model..." state; do not open audio devices until the
  engine is ready; on failure show the message and keep the UI responsive.
- Settings in `%APPDATA%\mrt3-a2a\config.json` (devices, mode, buffer,
  record); sessions in `%APPDATA%\mrt3-a2a\sessions\YYYYMMDD_HHMMSS.json`
  (and `.wav`), overridable via `MRT3_A2A_HOME` for tests. CLI/benchmark JSON
  still goes to `results/` as today.
- Recording: after `engine.step_timed` the worker hands the float32 frame to
  a writer thread/queue (never write files from the worker loop); close on
  stop.
- Error handling: device busy / missing / unplugged (catch PortAudioError,
  stop cleanly, message), no CUDA, weights missing, VRAM OOM on load (point
  to `doctor`), Start disabled while loading.
- Launchers: `start.cmd` (venv python `-m host.gui`), `setup.cmd`,
  `doctor.cmd` if useful.

### Stage C - validation of the shipped app (acceptance)

1. **30-minute quiet GUI run** (lowlatency, buffer 4, SADES WASAPI out 22 /
   in 23, window open, status polling active): 0 underrun/overrun/xrun, step
   p95 <= 38 ms, no frame > 45 ms, VRAM flat start = end, session JSON saved,
   GPU log in parallel. Compare with the CLI run (27.49 / 28.10 p50/p95).
2. **Buffer 3 trial**: 30 minutes quiet, same machine. If 0 underruns and
   worst frame <= 40 ms, make 3 the default (steady-state e2e ~200 ms instead
   of 242 ms); otherwise keep 4 and record why.
3. **Quality mode smoke** (60 s): confirm the app marks it experimental and
   does not promise 0 underruns; record the current numbers.
4. **Lifecycle**: Start -> Stop -> Start again; close window while running;
   Ctrl+C in CLI; recording saved and closed; config persisted across restart.
5. **Clean install**: fresh venv via `install.cmd`, weights via `setup.cmd`
   into an empty dir, `doctor`, `start.cmd`. A second Windows machine is a
   bonus, not a blocker for v0.1.
6. Update README (install, usage, numbers, limits), REPORT/HANDOFF, tag
   `v0.1.0`.

### Stage D - independent distribution: portable folder + installer

No Pinokio (dropped 2026-12-20). The product must install on its own or run
from a portable folder.

- **D1 portable folder (primary):** `mrt3-a2a-win/` with `runtime/` (a
  relocatable CPython 3.10 from python-build-standalone, x86_64 Windows),
  the pinned cu130 packages in its `Lib/site-packages`, the app code and
  `start.cmd`. Weights are **not** bundled: first run offers `host.setup`
  (pinned revision, size/sha256 verification, CC-BY-4.0 notice) into
  `weights/`. If a `portable.flag` file is present, config/sessions live
  inside the app folder instead of `%APPDATA%\mrt3-a2a`. Ship as a zip; no
  registry writes, no admin rights, no system Python.
- **Verify relocation:** unzip to a path with spaces on another drive with no
  Python on PATH, run `doctor.cmd`, `start.cmd`, Start a 5-minute session with
  0 underruns; check NVIDIA driver requirement (CUDA runtime ships in the
  torch wheels) and VC++ runtime DLLs. A second Windows PC is the real test.
- **D2 light install for developers:** `install.cmd` (`.venv-cu130` + pinned
  requirements) + optional shortcut; an Inno Setup wrapper can come later.
- Acceptance: copy the folder to a clean machine -> `start.cmd` -> download
  weights in-app -> pick input/output -> sound out of the speakers.

### Stage E - later model/host work (not blocking the app)

- Adaptive output queue: start at 2 frames, grow on underruns, shrink slowly;
  target e2e ~150-180 ms without steady-state fill to the gate.
- Move audio callbacks/rings into a C extension (or C++/Rust host) to remove
  the GIL from the 10-ms path; re-test quality mode (engine p50 33.4 ms, only
  2-6 ms headroom, so it needs the audio path out of Python).
- LM kernel fusion / torch.compile to cut the 26 ms LM serialization; GPTQ/AWQ
  for int4 quality; "medium" mode (depth FFN int4 only).

## 4. Acceptance criteria for v0.1

1. From a clean checkout with RTX 4060 Ti 16 GB + Python 3.10:
   `install.cmd` -> `setup.cmd` -> `start.cmd`; **the user picks the audio
   input (and output) in the window**, presses Start - sound out of the
   speakers; no env vars, no device indices typed. The choice persists across
   restarts and is restored after a device re-plug.
2. 30-minute GUI lowlatency run: 0 underruns/overruns, p95 <= 38 ms, no frame
   > 45 ms, VRAM flat, session JSON delivered.
3. App displays the estimated end-to-end latency live (200-242 ms depending
   on the chosen queue).
4. Stop and window close return the audio device safely; restart works
   without reloading the engine.