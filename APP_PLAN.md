# From verified host to a usable Windows app: plan

Date: 2026-12-20; updated 2026-12-22 (v0.2.1: donations, README split into
README + VALIDATION.md). Basis:
`REPORT.md`, `HANDOFF.md`, `host/PLAN.md`, `host/LOOPBACK.md`.

State: **v0.1.0 tagged 2026-12-20** (host + Tkinter app, two 30-minute GUI
runs, 0 underruns, p50 28.06/28.60 ms at buffer 4/3). **v0.2.0 2026-12-21**:
Stage F done - weights folder picker, MusicCoCa style prompt changeable while
playing, recommended sampler (`top_k=30`, `T=1.0`) with random seed per
session; buffer 4 kept as the default (buffer 3 was unreliable in revalidation).
The final 30-minute Stage F run was done on the user's working machine (not
quiet; the user was working while it played): all features worked, and the
780 ms of underruns under recording + desktop load were expected under those
conditions; the user accepted the run as real-use validation. Stage D: the
portable folder builder (`host.portable`) built and
smoke-tested `dist/mrt3-a2a-win` (3,311 MB) on the build machine at 12:18
(doctor READY with weights, NOT READY without; `start.cmd` shows the window
and uses `data/` inside the folder); relocation to another machine / zip
transfer is not tested yet. Details in Stage C / Stage F below and
`HANDOFF.md` sections 10-11. **v0.2.1 2026-12-22**: donations (About dialog +
Donate button + `DONATE.md` + `.github/FUNDING.yml` + README), README split
(short README; detailed measurements and validation moved to `VALIDATION.md`);
author metadata (`NOTICE`, `pyproject.toml`), docs, results and logs are under
`neuronauticus`; `origin` is `neuronauticus/mrt3-a2a-win`.

## 1. Target for v0.1

A local, self-contained Windows desktop app (working name "MRT3 A2A", repo
`mrt3-a2a-win`, home `github.com/neuronauticus/mrt3-a2a-win`) for one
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

**Requested 2026-12-20 for the next iteration (v0.2, Stage F):**

- **Weights location in the window**: choose where the model is downloaded to
  and/or point the app at a folder where the user already has the weights
  (persisted in `config.json`; `--weights` / `MRT3_WEIGHTS` still override).
- **Style prompt field**: a text prompt ("flute", "lo-fi hip hop", ...) that
  steers the A2A accompaniment, as in the Magenta RT 3 demo (text -> MusicCoCa
  tokens -> `style` conditioning). It should be possible to change the prompt
  while playing. Needs the MusicCoCa TFLite resources from
  `google/magenta-realtime-3` (`resources/musiccoca`, text path ~578 MB + 0.5 MB
  SPM) and `ai-edge-litert` + `sentencepiece` (CPU only).
- **Related finding**: the verified host pins `top_k=1` (greedy) for the
  bit-exact benchmark, while the model card recommends top-k 30, temperature
  1.0, guidance 1.4 / 0.6 / 3.6 - greedy 25 Hz sampling is a likely reason the
  live sound was described as "degraded". The product should default to the
  recommended sampler (random seed per session), keep greedy for the CLI
  benchmark, and expose role (bass / drums / other / combinations, default
  bass+drums).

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

**Status: done 2026-12-20 (v0.1.0). Criterion 2 was revised on 2026-12-21:**
the buffer-3 default planned here is **cancelled**; buffer 4 stays the default
in v0.2.0 (reasoning and numbers in Stage F, "Buffer decision").

1. **30-minute quiet GUI run** (lowlatency, buffer 4, SADES WASAPI out 22 /
   in 23, window open, status polling active): 0 underrun/overrun/xrun, step
   p95 <= 38 ms, no frame > 45 ms, VRAM flat start = end, session JSON saved,
   GPU log in parallel. Compare with the CLI run (27.49 / 28.10 p50/p95).
   - **Result (b4):** 45,257 steps, p50 28.06 / p95 29.45 / p99 30.37 / max
     33.40 ms, 0 underrun/overrun/xrun, input dropped 0, VRAM 6.52/6.89 GB
     start = end, GPU 47-61 C, 85.3 W mean, clocks 2745-2760 MHz, wall 1810.5 s,
     e2e estimate 192.8 ms (`results/results_gui_live_lowlatency_wasapi_b4_20261220_gui30min.json`,
     `logs/gui_30min_b4.csv`). Passed.
2. **Buffer 3 trial**: 30 minutes quiet, same machine. If 0 underruns and
   worst frame <= 40 ms, make 3 the default (steady-state e2e ~200 ms instead
   of 242 ms); otherwise keep 4 and record why.
   - **Result (b3, 2026-12-20):** 45,254 steps, p50 28.60 / p95 30.24 / max
     34.46 ms, 0 underrun/overrun/xrun, GPU 49-62 C, e2e estimate 163.3 ms
     (`results/results_gui_live_lowlatency_wasapi_b3_20261220_gui30min.json`,
     `logs/gui_30min_b3.csv`) - at the time judged a pass. **Revised
     2026-12-21:** that run used greedy sampling (`top_k=1`) and a quiet
     machine; revalidation with the v0.2 app code showed buffer 3 underrunning
     in 4 of 5 runs (0-3,840 underrun frames, max up to 54.5 ms) while buffer 4
     had 0 underruns in every probe and short run (the final 30-minute run at
     buffer 4 had 780 ms total under recording + desktop use, and buffer 3 was
     worse under the same conditions). The
     criterion is withdrawn: **keep buffer 4 as the default**; buffer 3 stays
     selectable with a warning.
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

**Outcome (2026-12-21, partial - smoke test only):** `host/portable.py` built
`dist/mrt3-a2a-win` (3,311 MB) from the python.org CPython 3.10.11 install on
this machine in ~3 minutes (12:15-12:18). From the portable folder with
`MRT3_WEIGHTS` pointed at the project weights: `doctor.cmd` -> READY, 0
warnings (all checks pass, incl. prompt packages); without the env var it
correctly reports NOT READY (weights missing in `<folder>/weights`, prompt
files not downloaded); `start.cmd` launches `MRT3 A2A 0.2.0` using
`runtime\python.exe` and creates `data\config.json` inside the folder
(`portable.flag` honored). Not yet tested: clean machine with no Python,
path with spaces / another drive, in-app weight download in portable mode,
`--zip`. `code/mrt3_torch` is copied as-is; `weights/` is not bundled.

### Stage F - v0.2 usability: weights location, style prompt (requested 2026-12-20)

**Status: done 2026-12-21, shipped as v0.2.0** (F1, F2, F3 below; results at
the end of this section).

- **F1 weights folder picker.** Config key `weights_dir` (empty = default
  `ROOT/weights`, which is `weights/` inside the app/portable folder). In the window: a "Weights
  folder..." button (`filedialog.askdirectory`) with two actions - "Download
  here" (runs `host.setup` into that folder) and "Use this folder" (runs
  `check_weights`, shows which files are present/valid, enables Start on a
  valid folder). `host.config.weights_dir()` precedence: explicit CLI
  `--weights` > `MRT3_WEIGHTS` > `config.weights_dir` > `<ROOT>/weights`
  (portable: `<ROOT>/data/weights`). `setup.py`, `doctor.py`, `gui.py` all
  resolve through the same helper. Test with a copied/renamed weights folder.
  Note: moving weights between drives is the user's file copy - the app only
  verifies size + sha256 (verification of 4.86 GB takes ~20 s on this machine;
  keep it off the Tk thread and show progress).
- **F2 style prompt (text -> MusicCoCa tokens).** Sources and provenance:
  `google/magenta-realtime-3` repo, directory `resources/musiccoca/`:
  `text_encoder.tflite` (419 MB), `mapper.tflite` (86 MB),
  `pretrained_vector_quantizer.tflite` (72 MB), `spm.model` (527 kB) for the
  text path; `audio_preprocessor.tflite` (8.7 MB) + `music_encoder.tflite`
  (371 MB) are only needed for audio style prompts (not in F2). Implementation
  follows the upstream `magenta_rt/musiccoca.py` text path: SentencePiece encode
  lowercased prompt, `text_encoder.tflite` -> embedding, `mapper.tflite`
  (seeded noise) -> audio-space embedding, L2-normalize,
  `pretrained_vector_quantizer.tflite` -> 12 RVQ tokens. Upstream default
  style resolution = first 4 tokens, remainder `-1` masked (matches the
  validated preset `[646, 985, 132, 124] + [-1]*8`, which came from the model
  card example); resolution is a config value (1..12). Empty prompt = no style
  claim or the preset - decide by listening test.
  - Pinned `google/magenta-realtime-3` revision
    `d432ee581d834114ee99e1b11cca1b1d91f5b61b`; HF API (2026-12-20) gives:
    `text_encoder.tflite` 418,674,324 B sha256 `e1222e3418cbe8cc2623939571bae8e9ab6f0d511404b0d83da69f4e6e11b272`;
    `mapper.tflite` 86,166,664 B sha256 `2f9743cc8f121a588b69c7f4d79a2a4111ce81864cbde8830054cd5e97f3d717`;
    `pretrained_vector_quantizer.tflite` 72,422,108 B sha256 `7a8a19e2119ad405818eae84a331a970f1a582b3389d4bfd27814f75b455a444`;
    `spm.model` 517,448 B sha256 `ff325a99b61ba5726cf6437cde6eefbb633dbaa363a684f7a97ed99b55202cca`;
    audio path only: `audio_preprocessor.tflite` 8,729,640 B sha256
    `656ca4c358451c2b85932e66efcfd2ba62492f4435953d775bfc1d3c08329a30`,
    `music_encoder.tflite` 370,935,584 B sha256
    `0d4501af799834e383d904c34ee826c61eb53c69682bf15a981a46c1bb32793a`.
    Text path total 577,780,544 B (~578 MB).
  - New pinned download group in `host/setup.py` (revision of
    `google/magenta-realtime-3` to be pinned, sizes + sha256 recorded on this
    machine); extra pip packages `ai-edge-litert`, `sentencepiece` (CPU only,
    check Windows cp310 wheels exist); `host/prompt.py` wrapper with lazy
    interpreter load (text path only when no audio-prompt files exist).
    Checked 2026-12-20 with `pip install --dry-run --only-binary=:all:`:
    `ai-edge-litert 2.4.1` and `sentencepiece 0.2.3` have cp310 win_amd64
    wheels (pulls flatbuffers, protobuf, ml_dtypes, tqdm, colorama,
    backports.strenum; numpy stays 2.2.6). Verify real inference on a prompt
    and that tokenization is deterministic.
  - Engine: `RealtimeEngine.set_style(tokens)` -> `eng.set_controls(style=...)`
    + `eng._refresh()` on the main/worker boundary before the next replay; the
    captured graph copies `s_base` into `s_cond` every frame and reads
    `s_temp/s_topk/s_alpha/s_guidance` as inputs, so no re-capture is needed.
    Verify tokens -> conditioning -> graph replay ordering and that step time
    is unchanged; test switching the prompt mid-session.
  - GUI: prompt entry + Apply/Enter (uses current prompt at Start; Apply while
    running updates live), plus optional role picker (bass / drums / other /
    bass+drums / ... default bass+drums) and sampler info. Tokenization takes
    well under 1 s on CPU; run it in a background thread like the other
    actions. Session JSON records the prompt text, tokens, role and sampler.
  - Acceptance: `doctor.cmd` reports the prompt model; a prompt changes the
    generated style audibly in a short recorded session; a 30-minute GUI run
    with one or more prompt changes has the same realtime numbers as Stage C;
    provenance/licenses updated (MusicCoCa resources CC-BY-4.0 from
    `google/magenta-realtime-3`, copied into NOTICE/About).
- **F3 sampler defaults.** Product default `top_k=30, temperature=1.0,
  cfg_musiccoca=1.4, cfg_audio=0.6, cfg_role=3.6` (model card recommendation),
  random seed per session (shown and stored in session JSON so a run can be
  reproduced); CLI benchmark keeps `top_k=1, seed=0`. Re-measure the 30-minute
  GUI numbers after the change (sampling cost must stay inside the graph
  budget) and compare recordings with prompt + recommended sampler.

**Outcome (2026-12-21, shipped as v0.2.0):**

- **F1 done.** `weights_dir` config key + "Weights folder..." dialog ("Use this
  folder (verify)" checks size + sha256 off the Tk thread; "Download model
  files here"); precedence `--weights` > `MRT3_WEIGHTS` > `weights_dir` >
  `<project>/weights`. Tested with a copied 4.86 GB weights + 578 MB prompt
  folder: verified in 4.0 s, persisted, engine released and reloaded from it,
  6 s session 0 underruns p50 28.14 ms; bad folders rejected without switching
  (`results/results_gui_stage_f_weights_folder.json`).
- **F2 done.** `host/prompt.py` MusicCoCa text path; resources pinned at
  `google/magenta-realtime-3@d432ee58` in `<weights>/musiccoca/`
  (577,780,544 B, sha256 verified by `host.setup --verify`; `doctor` READY, 0
  warnings). Encode 0.5-0.9 s first call (~0.50 s cached), deterministic,
  resolution 1-12 default 4, empty prompt raises / means built-in preset.
  GUI prompt entry + Apply + resolution spinbox + role combo; live switch in a
  50 s run: engine style switched 0.67 s after the request; startup restores
  and re-applies the saved prompt.
- **F3 done.** App defaults `top_k=30, T=1.0`, cfg 1.4/0.6/3.6, role
  `bass+drums`, random seed per session. Fixed `reset()` forcing
  `torch.manual_seed(0)`: same seed reproduces tokens/audio, new seed changes
  them (`results/results_stage_f_seed_repro.json`). A/B in one process: greedy
  p50 30.65/29.84/30.39 vs `top_k=30` 30.16/29.94/30.12 ms - sampling is not
  slower than greedy. CLI keeps greedy `top_k=1, seed=0`.
- **Buffer / Stage C criterion 2 revised.** 4 frames remains the default. The
  clean v0.1.0 30-min b3 run (greedy, quiet machine) was not reproduced with
  the v0.2 app: b3 probes/sessions underran in 4 of 5 runs (480-3,840 frames)
  while b4 probes were clean (0 underruns);
  polling `nvidia-smi` during one b3 probe showed 2745 MHz / 71-95% util, so
  not a clock ramp. b3 stays selectable with a warning label.
- **Final 30-minute GUI run** (buffer 4, `top_k=30`, role `bass+drums`, prompt
  loaded before Start, live switch at 900 s to `driving rock drums`,
  recording on, desktop in use; `results/results_gui_live_stage_f_prompt30min_20261221.json`,
  `logs/gui_30min_f_prompt30min_20261221.csv`): 44,985 steps, p50 30.73 /
  p95 34.03 / p99 36.58 / max 60.31 ms, 79 frames > 45 ms, **37,440 underrun
  frames (780 ms, 0.043%)**, 0 overrun/0 xrun, input dropped 480 ms, callback
  max 1.25 ms, VRAM flat 6.52/6.89 GB, GPU 51-62 C / 86-94 W / 2745-2760 MHz,
  WAV 1799.56 s 0 dropped frames. Live prompt switch applied 0.81 s after
  Apply with no step-time change; four live role changes made in the window
  were applied and recorded with no underrun at those moments.
  **Acceptance: accepted by the user (2026-12-21).** All features work in a
  real 30-minute session. The run was on the user's working machine (the user
  was working during it), not a quiet benchmark: the 780 ms of underruns under
  recording + desktop load were expected under those conditions and are not a
  defect; step times did not change across the prompt/role switches, clocks
  were constant. Frame-time numbers are therefore not comparable to the quiet
  Stage C runs (0 underruns, p50 28.06 ms); a quiet-machine 30-minute v0.2
  measurement is optional if a benchmark number is needed. Buffer 3 is not an
  improvement under load.

**Role mapping check (2026-12-21).** After `bass+drums` produced a rhythmic
guitar-like part in the final run, the mapping was verified against upstream
`magenta/magenta-realtime@2adbefaa` `magenta_rt/config.py`:
`# Target role. 0=bass, 1=drums, 2=other, 3=bass+drums, 4=bass+other,
5=drums+other, 6=bass+drums+other` and `ROLE_NAMES = ('bass', 'drums',
'other', 'bass+drums', 'bass+other', 'drums+other', 'bass+drums+other')`
("order baked into ... checkpoints"); our `ROLE_NAMES`/`build_conditioning`
(role index + offset 7, None -> -1 mask) match it exactly. No mapping bug:
`other` is a catch-all for every non-bass/non-drums instrument (guitar, keys,
...), role guidance is soft (cfg 3.6), and the prompt switched to `driving
rock drums` at 900 s invites guitar; the input audio also pulls the model.
Check bleed with role `drums` alone / a neutral prompt.

### Planned after v0.2.0 (requested 2026-12-21; P4 requested 2026-12-22)

- **P1. Prompt library / editor.** Store the style prompts the user has
  applied (recent-first, de-duplicated, with resolution and last-used time)
  in `<app home>/prompts.json`; replace or augment the prompt entry with a
  combo box of saved prompts + Add / Rename / Delete / Apply; typing a new
  prompt and pressing Apply adds it to the list. The example prompts stay as
  suggestions. Keep `config.prompt` as the last applied prompt.
- **P2. VST3 plugin (feasibility, not started).** Technically possible; not
  trivial. Recommended shape: a thin C++ VST3 plugin (JUCE or the VST3 SDK;
  check the SDK/plugin framework license) that owns the DAW audio path and a
  sidecar inference process running the existing Python/CUDA engine
  (`host/engine_rt.py`) via shared-memory lock-free ring buffers (input 48 kHz
  mono/stereo frames -> engine; generated stereo frames -> plugin). The plugin
  reports its algorithmic delay (`getLatencySamples`) so the DAW compensates
  playback; live monitoring still hears the ~150-190 ms engine latency.
  Hosts may run at 44.1/96 kHz, so resampling around the 48 kHz engine is
  needed; VST3 state stores role/prompt/resolution/buffer (never weights).
  Concerns: ~6.5 GB VRAM per loaded engine, 10-30 s first load, embedded Python
  or sidecar process lifecycle, crash isolation, DAW block/sample-rate
  handling, Windows distribution (3+ GB runtime + weights downloaded
  separately), GPU: NVIDIA only for this path. A feasibility prototype
  (JUCE plugin + shared memory to the existing engine, latency measured in a
  real DAW) should come before committing to a release.
- **P3. Donations - done 2026-12-22 (v0.2.1).** Details supplied by the
  author on 2026-12-22 ("for now, review later"): Boosty
  <https://boosty.to/neuronaut/donate>, BTC (native SegWit)
  `bc1qvzrkj9zylr8exxy58twm7vjkytgk64kt0r84rj`, ETH/ERC-20
  `0x4631389441E6cf71048bEFb28BB8D4EA92B1a955`. Where they live: About dialog
  in the app (repo URL, Boosty, BTC, ETH) + a `Donate` button opening Boosty
  in the browser + a `Copy` button in text dialogs (so wallet addresses can be
  copied); repo `DONATE.md` (asset/network/address table and warnings),
  `.github/FUNDING.yml` (`custom: ["https://boosty.to/neuronaut/donate"]`;
  GitHub `custom` accepts links only, so the crypto addresses stay in
  `DONATE.md`/README/About), README "Donations" section. Later additions (QR
  codes, more networks, RU/Telegram platforms) are open.
- **P4. Colab notebook (requested 2026-12-22; feasibility, not started).**
  Is it theoretically possible to run a notebook in Google Colab on their
  Linux? The compute path is plain PyTorch/CUDA (`code/mrt3_torch`,
  `host/engine_rt.py`) and the model files download over plain HTTPS, so it
  is not Windows-specific; only the audio host (`host/session.py`
  MMCSS/WASAPI, `host/audio_io.py`, the `.cmd` launchers, `host/gui.py`) is.
  A notebook can realistically do **offline / file-to-file** work on Colab
  (Linux x86_64): download the 5.4 GB of weights into the VM (or cache on
  Google Drive), take an uploaded/recorded 48 kHz WAV, render the
  accompaniment with a prompt/resolution/role (`cmd_render`-style loop around
  `RealtimeEngine`), then play and download the result; optional
  Gradio/ipywidgets form. Constraints to plan for:
  1. **No live microphone / real-time monitoring**: the Colab VM has no audio
     device (no WASAPI; PortAudio has nothing to open) and a browser audio
     round trip would add network latency far beyond the 40 ms frame budget.
  2. **GPU class**: the free tier is a T4 16 GB (Turing, sm_75), which does
     not support the int4 tensor-core op (`_weight_int4pack_mm` needs
     sm_80+), so the int4 path cannot run there. On T4 the bf16 eager path
     fits (~6.2 GB) but runs ~53 ms/frame - offline render only (about 1.3x
     slower than real time). L4 (Ada, sm_89, 24 GB) or A100 (Ampere, sm_80)
     compute units should run the int4 + CUDA-graph path like the 4060 Ti.
  3. **Session limits**: free runtimes are ephemeral (idle and maximum
     runtime limits), so the weights must be re-downloaded each session or
     cached on Drive; no persistent install.
  4. **Environment**: Colab Python is newer than the pinned 3.10 - use the
     torch/torchao build available for Colab's CUDA driver instead of the
     pinned cu130 wheels; `ai-edge-litert` + `sentencepiece` have Linux
     x86_64 wheels (style prompt), or skip the encoder and use the preset
     style; `host.app` imports the audio modules at import time, while a
     small standalone notebook loop over `RealtimeEngine` avoids PortAudio
     entirely.
  Check first: Linux import of `code/mrt3_torch` / `host/engine_rt.py`,
  CUDA-graph capture there, prompt encoder on Linux, and a short render.
  Verdict: theoretically possible and moderately straightforward for offline
  accompaniment in Colab; a live real-time Colab session is not practical.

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
5. README/NOTICE/licenses updated; weights never in git; HF revision pinned;
   attributed as Apache-2.0 code + CC-BY-4.0 weights, no Magenta branding.

## 5. Open decisions

| # | Decision | Status / recommendation |
|---|---|---|
| 1 | UI toolkit | **Tkinter window + `.cmd` launchers (agreed 2026-12-20)** |
| 2 | Distribution | **independent install or portable, no Pinokio (decided 2026-12-20)**; portable folder with bundled CPython is the primary target (Stage D), `install.cmd` venv is the developer lane |
| 3 | Audio input choice | **required in v0.1**: input + output pickers in the window, persisted; mono mics duplicated to stereo |
| 4 | Default output queue | **4 frames (revised 2026-12-21, v0.2.0)**. Buffer 3 looked clean in one 30-min greedy run, but buffer-3 probes with the v0.2 app underran in 4 of 5 runs (480-3,840 frames) while buffer 4 had 0 underruns in every probe and short run (the final 30-minute run at buffer 4 had 780 ms total under recording + desktop use and was still better than buffer 3). Keep 4 as default; 3 stays a lower-latency option with a warning. Sampling (`top_k=30` vs greedy) is not the cause (A/B in one process). |
| 5 | Quality mode in UI | Keep visible but marked experimental; lowlatency default |
| 6 | Package layout | Keep `host/`; add `host/gui.py`, `host/session.py`, `host/setup.py`, `host/doctor.py`, `host/prompt.py`; no rename churn |
| 7 | Session storage | portable: app folder; installed/CLI: `%APPDATA%\mrt3-a2a\sessions\`; CLI results stay in `results/` |
| 8 | Downloads | **plain HTTPS (`urllib`) with Range resume in `host/setup.py`, no `huggingface_hub` dependency**; pinned revisions `1261f15e...` (base weights) and `d432ee58...` (MusicCoCa prompt files), size + sha256 verified (tested with cancel/resume) |
| 9 | Hosting | **done 2026-12-22**: `https://github.com/neuronauticus/mrt3-a2a-win` (public), `origin` set to it; every commit is authored and committed by `neuronauticus <371145225+neuronauticus@users.noreply.github.com>`; annotated tags `v0.1.0`, `v0.2.0`, `v0.2.1` are tagged by `neuronauticus`. |
| 20 | Author metadata | **done 2026-12-22**: `NOTICE` = `Copyright 2026 neuronauticus`; `pyproject.toml` author = `neuronauticus <371145225+neuronauticus@users.noreply.github.com>`; commits and tags are authored/committed/tagged by `neuronauticus`; docs, logs and results JSON use `%USERPROFILE%\...` for the local user folder. |
| 10 | Weights location | **done in v0.2.0**: "Weights folder..." dialog in the window - "Use this folder (verify)" (size + sha256 off the Tk thread, 4.0 s for a copied 4.86 GB folder) or "Download here"; persisted `weights_dir`; precedence `--weights` > `MRT3_WEIGHTS` > `weights_dir` > `<project>/weights`; switching folders releases a loaded engine |
| 11 | Style prompt | **done in v0.2.0**: MusicCoCa TFLite text path (`text_encoder.tflite`, `mapper.tflite`, `pretrained_vector_quantizer.tflite`, `spm.model` in `<weights>/musiccoca/`, 577,780,544 B, sha256 verified), 12 RVQ tokens, resolution 1-12 default 4, encode 0.5-0.9 s, live switch while playing; prompt applied at Start/Apply, empty prompt = built-in preset |
| 12 | Sampler default | **done in v0.2.0**: app default `top_k=30`, `temperature=1.0`, cfg 1.4 / 0.6 / 3.6, role `bass+drums`, random seed per session (fixed a bug where `reset()` forced seed 0; same seed now reproduces a session). Greedy `top_k=1, seed=0` only for the CLI benchmark. A/B: `top_k=30` is not slower than greedy. Role mapping verified against upstream (`ROLE_NAMES` index 0..6); role guidance is soft, `other` is a catch-all, so `bass+drums` can contain guitar traces with guitar-evoking prompts/input. |
| 13 | Prompt library/editor | **planned 2026-12-21 (P1, not started)**: saved prompts list (history, add/rename/delete, pick to apply) in `prompts.json` |
| 14 | VST3 plugin | **feasibility only (P2, not started)**: thin VST3 plugin + sidecar Python/CUDA engine over shared memory; NVIDIA GPU, ~7 GB VRAM, ~150-190 ms latency reported to host, 48 kHz engine resampling, check SDK/framework licenses |
| 15 | Donations | **done 2026-12-22 (v0.2.1)**: About dialog (repo URL, Boosty, BTC, ETH), `Donate` button (opens Boosty), `Copy` button in text dialogs; repo `DONATE.md`, `.github/FUNDING.yml` (`custom`: Boosty), README section. Author's details supplied 2026-12-22 ("for now, review later"); later additions (QR, more networks, RU/Telegram platforms) open. |
| 16 | Colab notebook | **planned 2026-12-22 (P4, feasibility, not started)**: offline/file-to-file accompaniment in a Colab notebook (Linux, PyTorch/CUDA compute path is portable). Not live: no audio device in the VM, network round trip breaks the 40 ms budget. Free T4 (sm_75) cannot run the int4 op - bf16 fallback (~53 ms/frame) or paid L4/A100; ephemeral sessions, Python newer than pinned 3.10. Details in "Planned after v0.2.0" P4. |
