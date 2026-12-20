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

A local Windows desktop app (working name "MRT3 A2A", repo `mrt3-a2a-win`)
for one use case: connect a microphone, hear the accompaniment.

User flow on a machine with an NVIDIA GPU and 12+ GB VRAM:

1. `install.cmd` - create/refresh the Python environment and install the
   pinned dependencies.
2. `setup.cmd` (or the app's first-run dialog) - download the two weight files
   (4.5 GB) from the pinned HF revision, verify them, show the CC-BY-4.0
   attribution.
3. `start.cmd` - open the app window: pick input/output devices, mode
   (lowlatency default; quality marked experimental), buffer (4 frames
   default, 3 optional), record toggle; Start/Stop.
4. Live status: elapsed time, step p50/p95/max, underruns/overruns, discarded
   input ms, estimated end-to-end ms, VRAM, queue fills. On Stop the session
   JSON (same schema as `results_host_live_*`) and, if enabled, the output WAV
   are saved; the app can be started again without a model reload.

Not in v0.1: ASIO, input monitor/gain, stereo input, tuning UI, auto-update,
non-Windows platforms, PyInstaller single exe.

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
- **Python environment stays a venv**: PyInstaller with torch cu130 (several
  GB) is fragile and saves no installation time in practice. A Pinokio
  launcher is a distribution step on top of the same `host.gui` entry point
  (Stage D).
- **Weights are never committed**: download from HF at the pinned revision,
  verify, and surface the license (Apache-2.0 code, CC-BY-4.0 weights, no
  Magenta branding).

## 3. Stages

### Stage A - packaging, setup, doctor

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

### Stage D - distribution (after v0.1)

- Pinokio 1-click launcher (install script = `install.cmd` logic, weights
  download, launch `host.gui`) or a portable zip with `install.cmd`;
  attribution in the launcher.
- Optional shortcut creation.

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
   `install.cmd` -> `setup.cmd` -> `start.cmd`, select devices, Start - sound
   out of the speakers; no env vars, no device indices typed.
2. 30-minute GUI lowlatency run: 0 underruns/overruns, p95 <= 38 ms, no frame
   > 45 ms, VRAM flat, session JSON delivered.
3. App displays the estimated end-to-end latency live (200-242 ms depending
   on the chosen queue).
4. Stop and window close return the audio device safely; restart works
   without reloading the engine.
5. README/NOTICE/licenses updated; weights never in git; HF revision pinned;
   attributed as Apache-2.0 code + CC-BY-4.0 weights, no Magenta branding.

## 5. Open decisions

| # | Decision | Recommendation |
|---|---|---|
| 1 | UI toolkit | Tkinter window + `.cmd` launchers; Pinokio launcher later (Stage D) |
| 2 | Default output queue | 4 frames now (validated, e2e 242 ms); switch to 3 frames only after the Stage C 30-min run shows 0 underruns |
| 3 | Quality mode in UI | Keep visible but marked experimental; lowlatency default |
| 4 | Package layout | Keep `host/`; add `host/gui.py`, `host/session.py`, `host/setup.py`, `host/doctor.py`; no rename churn |
| 5 | Session storage | `%APPDATA%\mrt3-a2a\sessions\`; CLI results stay in `results/` |
| 6 | Downloads | Add `huggingface_hub` to the app env or plain HTTPS with resume; pin revision `1261f15e...`, verify size + sha256 |
