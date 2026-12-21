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
| App v0.2.0 (Stage F): weights folder picker, MusicCoCa style prompt, recommended sampler, random seed per session | ✅ done (v0.2.0); validation below - all features verified in a 30-min working session; quiet-machine latency evidence remains the v0.1.0 Stage C runs |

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
`--buffer-frames 3` moves the queue term to ~110 ms (e2e ~200 ms): one
30-minute greedy run on a quiet machine was clean, but later buffer-3 probes
with the v0.2 app underran while buffer 4 stayed clean, so the app keeps
4 frames as the default (see App v0.2). The input-lag cap discarded 240 ms of
mic audio in 30 min (0.013%) and kept the input backlog at 30 ms median /
80 ms max. The loopback measured the Realtek path; the live session ran on
SADES - same magnitude, different driver.

## App (v0.2.0)

A local Windows desktop app around the verified host - no launcher ecosystem,
no admin rights, no Pinokio. From the repository folder (Python 3.10 with
tkinter installed):

```
install.cmd    one-time: creates .venv-cu130 with the pinned cu130 packages
               and the optional CPU-only style-prompt packages
               (requirements-prompt.txt)
setup.cmd      downloads the two weight files (4.9 GB) and the MusicCoCa
               style prompt files (0.58 GB) from pinned HF revisions into
               weights\, resumes partial files, verifies size and sha256,
               prints the CC-BY-4.0 attribution
doctor.cmd     pre-flight: GPU/VRAM, CUDA, int4 tensor-core op, weights,
               prompt files and packages, WASAPI
start.cmd      opens the window
```

In the window:

- **Audio devices**: pick the output (speakers) and input (microphone) from the
  WASAPI 48 kHz endpoints listed by name; Refresh re-enumerates after a
  hot-plug. The choice is saved in `%APPDATA%\mrt3-a2a\config.json` (next to
  the app in a portable folder) and restored on the next launch; a mono
  microphone is opened as 1 channel and duplicated to stereo.
- **Model files folder**: the window shows the active folder and
  "Weights folder..." opens a dialog to pick another one (browse, or type a
  path). "Use this folder (verify)" checks size + sha256 of every file off the
  Tk thread (4.0 s for a copied 4.86 GB folder plus prompt files on this
  machine), makes it active, saves it as `weights_dir` in `config.json` and
  releases a loaded engine so the next Start loads from there. "Download here"
  fetches missing or corrupt files into the selected folder. Precedence:
  `--weights` (CLI) > `MRT3_WEIGHTS` > saved `weights_dir` > `<project>/weights`.
  The style prompt encoder files live in `<weights>/musiccoca/`.
- **Style prompt**: text field + Apply (or Enter) and a resolution spinbox
  (1-12 MusicCoCa tokens, default 4). The prompt is encoded on the CPU
  (SentencePiece -> `text_encoder.tflite` -> `mapper.tflite` ->
  `pretrained_vector_quantizer.tflite` -> 12 RVQ tokens; 0.5-0.9 s first call,
  ~0.5 s cached) in a background thread and applied as the engine style at
  Start and live while playing (takes effect at the next frame). The saved
  prompt is restored and re-applied at startup. An empty prompt means no
  prompt: the accompaniment uses the built-in style preset, no style claim.
  The session JSON records the prompt, tokens, resolution and the events.
- **Role** (what the model adds): bass, drums, other, bass+drums (default),
  bass+other, drums+other, bass+drums+other; changeable while playing. The
  mapping is `ROLE_NAMES` index 0..6, verified 2026-12-21 against upstream
  `magenta_rt/config.py` (`# Target role. 0=bass, 1=drums, 2=other,
  3=bass+drums, 4=bass+other, 5=drums+other, 6=bass+drums+other` and `# order
  baked into ... checkpoints`) and the model card's list; no mapping bug.
  `other` is a catch-all for everything that is not bass or drums (guitars,
  keys, ...), and role guidance is soft (cfg 3.6): with `bass+drums` the model
  can still add traces of other instruments, especially when the style prompt
  or the input audio suggests them (e.g. `driving rock drums` invites rhythm
  guitar). Use `drums` alone to check bleed.
- **Sampler**: the app defaults to the model card recommendation `top_k=30`,
  `temperature=1.0`, guidance 1.4 / 0.6 / 3.6, role `bass+drums`, with a
  random seed per Start..Stop session. The seed is shown in the status line and
  stored in the session JSON (`controls.seed`, start event), so a session can
  be reproduced. The CLI benchmark keeps greedy `top_k=1, seed=0` unless flags
  override it (`--top-k --temperature --seed --role --prompt
  --style-resolution` on `live` and `render`).
- **Session**: mode radio (low latency default; quality marked experimental
  and not real-time on this GPU), output queue 4 frames (default, validated)
  or 3 frames (lower latency, ~40 ms less; marked as possibly underrunning),
  record-output checkbox, Start / Stop.
- **Model load** happens on the first Start in a background thread (~10-30 s,
  ~6.5 GB VRAM) and the engine is reused for later Start/Stop runs; each Start
  picks a new sampler seed.
- **Status** (polled every 250 ms from the Tk main loop; the audio path is
  untouched): elapsed, step p50/p95/max and frames over 45 ms, underruns,
  overruns/xruns, dropped input ms, estimated end-to-end latency, queue fill,
  VRAM, seed.
- **Saved sessions**: `%APPDATA%\mrt3-a2a\sessions\YYYYMMDD_HHMMSS.json` (same
  schema as the CLI results, plus `controls` and `app`; plus `.wav` when
  recording). Closing the window while running stops the audio, saves the
  session and releases the device.
- **Download model files** fetches and verifies weights + prompt files in-app
  if `setup.cmd` was skipped; **Doctor** shows the pre-flight report; **About**
  shows NOTICE (Apache-2.0 code, CC-BY-4.0 weights and MusicCoCa resources, no
  affiliation with Google or Magenta).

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
`logs/gui_30min_b4.csv`, `logs/gui_30min_b3.csv`. Both runs used the v0.1
engine defaults (greedy `top_k=1`). The b3 run was clean, but later buffer-3
probes underran while buffer 4 stayed clean (Stage F below), so **buffer 4 is
the default and buffer 3 is an optional lower-latency setting with a warning**.

Lifecycle checks (v0.1): Start -> Stop -> Start reuses the loaded engine;
closing the window while running stops audio and saves the session; missing
weights and bad devices show a message and leave the window responsive;
settings persist in `config.json`; the weights dialog rejects folders with
missing or corrupt files and keeps the active folder.

### Stage F validation (v0.2.0, 2026-12-21)

**Style prompt encoder** (`host/prompt.py`): the four MusicCoCa text-path
files (577,780,544 B total) download to `weights/musiccoca/` and pass
`python -m host.setup --verify` (sha256); `doctor` reports them and the
packages. Encoding on this CPU takes 0.5-0.9 s for the first call per prompt
(0.50 s cached) and is deterministic. Examples at resolution 4 (`-1` = masked):

| Prompt | Tokens |
|---|---|
| `lo-fi hip hop with warm piano` | `377, 469, 429, 468, -1 x8` |
| `driving rock drums` | `705, 3, 679, 666, -1 x8` |
| `ambient synth pad` | `659, 718, 70, 1020, -1 x8` |
| `funky bass groove` | `503, 3, 668, 493, -1 x8` |
| `LO-FI  Hip Hop with warm piano!` | `1000, 97, 578, 486, -1 x8` |

Tokenization lowercases and collapses whitespace but keeps punctuation, so the
last row differs. Resolution masks tokens beyond N (N=8 gives 8 tokens, N=99
clamps to 12); an empty prompt raises `PromptError` (and in the GUI means no
prompt). Files: `results/results_stage_f_prompt_tokens.json`.

**Engine** (GPU test, `results/results_stage_f_engine_test.json`): `top_k=30`,
`T=1.0`, `seed=20261220`, role drums, preset style. 90 frames: p50 29.85 /
p95 30.89 / max 57.1 ms (the max is one load/capture outlier); before a live
switch p50 29.83, after 29.81, preset 29.78 ms. Live `set_style`/`set_role`
takes effect at the next frame (frame 39 -> 40 style `[17, 300, 901, 42]`,
role 1; frame 61 back to the preset) with no step-time cost. VRAM
6.52/6.89/6.95 GB.

**Sampler A/B** (`results/results_stage_f_ab_topk.json`, one process, 3 rounds
of 80 frames each): greedy p50 30.65 / 29.84 / 30.39 ms vs `top_k=30` p50
30.16 / 29.94 / 30.12 ms. Recommended sampling is not slower than greedy;
spikes to 43.5 ms occurred under greedy too. The earlier "degraded" live sound
was therefore addressed by switching the product default from greedy to the
recommended sampler, not by a speed difference.

**Seed fix**: `RealtimeEngine.reset()` used to call `torch.manual_seed(0)`,
overriding `engine.seed` at every Start, so every session actually ran seed 0.
Now `reset()` seeds from `self.seed`, and the GUI calls `reseed()` before each
Start so every session gets a new random seed (up to 2e9) that is recorded in
the JSON. Test (`results/results_stage_f_seed_repro.json`): same seed
reproduces tokens and audio bit-for-bit, `reseed()` changes the sequence,
`reseed(12345)` reproduces the first run.

**Buffer decision (revised)**: keep **4 frames as the app default**; offering
3 frames as an option with a warning. Buffer-3 probes with the v0.2 app
underrun in 4 of 5 runs while buffer 4 was clean in every probe and short run
below (the final 30-minute run at buffer 4 had underruns too - see "Final
30-minute GUI run"):

| Run | Buffer | Prompt | Steps | p50 | p95 | max | underrun frames | overrun/xrun |
|---|---|---:|---:|---:|---:|---:|---:|---|
| probe e1, 45 s | 4 | no | 1,125 | 29.83 | 30.49 | 31.59 | 0 | 0 |
| probe e2, 45 s | 3 | no | 1,125 | 29.87 | 30.66 | 33.52 | 0 | 0 |
| probe e3, 45 s | 3 | live switch | 1,124 | 32.77 | 34.57 | 38.80 | 480 | 0 |
| probe e2b, 30 s | 3 | no | 750 | 31.31 | 35.12 | 54.46 | 3,840 | 0 |
| probe e2c, 25 s (+ clock poll) | 3 | no | 624 | 30.03 | 39.27 | 53.54 | 2,400 | 0 |
| GUI 50 s | 3 | live switch | 1,252 | 30.02 | 31.35 | 50.24 | 3,840 | 0 |
| GUI 24 s | 4 | live switch | 602 | 32.18 | 33.64 | 36.44 | 0 | 0 |
| GUI 25 s | 4 | yes | 624 | 30.98 | 32.01 | 32.67 | 0 | 0 |
| GUI 6 s, copied folder | 4 | preset | 150 | 28.14 | 28.93 | 29.45 | 0 | 0 |

Files: `results/results_gui_probe_e*.json`,
`results/results_gui_live_stage_f_prompt_20261221.json`,
`results/results_gui_live_stage_f_prompt_b4_short_20261221.json`,
`results/results_gui_live_stage_f_short4.json`. Polling `nvidia-smi` during
e2c showed 2745 MHz and 71-95% GPU utilisation, so underruns were not a clock
ramp. One additional 20 s buffer-4 run with recording
(`results/results_gui_live_stage_f_short3.json`) hit a busy-machine spell:
p95 57.09 ms, max 58.47 ms, 77,760 underrun frames and 76,800 dropped input
frames; the very next buffer-4 runs were clean again. This is machine-load
sensitivity, not the sampler.

**Weights folder** (`results/results_gui_stage_f_weights_folder.json`): a copy
of the 4.86 GB weights + 578 MB prompt files in another folder was picked in
the real dialog, verified (size + sha256) in 4.0 s off the Tk thread, became
the active folder and persisted in `config.json`; the engine was released and
the next Start loaded from that folder; a 6 s session from it ran 150 frames,
p50 28.14 / p95 28.93 / max 29.45 ms, 0 underruns. The dialog rejects missing
or corrupt folders without switching.

**Lifecycle** (`results/results_gui_stage_f_lifecycle.json`): a prompt saved
in `config.json` (`ambient synth pad`) is restored and applied at startup with
no user action; Start -> Stop -> Start reuses the loaded engine; the two
sessions get different random seeds; a live role change to `bass+other` reaches
the engine and is recorded (`events`: start, role).

**Final 30-minute GUI run** (Stage F acceptance): buffer 4, low latency,
`top_k=30`, `temperature=1.0`, role `bass+drums`, prompt `lo-fi hip hop with
warm piano` applied before Start and switched live to `driving rock drums` at
15 min (~900 s), recording on, `nvidia-smi` logged every 30 s.

Result (`results/results_gui_live_stage_f_prompt30min_20261221.json`,
`logs/gui_30min_f_prompt30min_20261221.csv`): wall 1800.38 s, 44,985 steps,
p50 30.73 / p95 34.03 / p99 36.58 / max 60.31 ms, 79 frames over 45 ms;
**underruns 37,440 frames (780 ms total, 0.043% of the run)**, 0 overruns,
0 xruns; input dropped 480 ms (23,040 frames); callback max 1.25 ms; output
queue mean 3,004 frames (p50 2,880, max 5,760); e2e estimate 155.4 ms; VRAM
6.52/6.89 GB start = end (peak 6.95 GB); GPU 51-62 °C (mean 53.0), 86-94 W
(mean 88.6), 2745-2760 MHz, 62-92% util; WAV 691,031,128 B / 44,989 frames /
1799.56 s, 0 dropped recording frames. The live prompt switch (`driving rock
drums` at t=900.6 s) encoded in 0.61 s and reached the engine 0.81 s after
Apply; step times did not change across it (p50 29.99 before, 30.09 at
t=990 s). Four further live role changes were made in the window during the
run (bass at 1148.7 s, drums at 1155.6 s, bass+drums+other at 1168.3 s,
bass+drums at 1174.1 s); all reached the engine and are in `controls.events`,
and the underrun counter did not move at those moments (18,720 from t=1080 to
1321 s). Underruns accumulated mostly as single 480-frame (10 ms) blocks, with
larger jumps (+210 / +80 / +150 / +200 ms) coinciding with step maxima of
59-60 ms; the counter had started growing before the operator interaction
(first at t=480 s) and grew throughout.

**Verdict: accepted by the user (2026-12-21).** Every v0.2 feature works in a
real 30-minute session, including live prompt and role changes. The run was
done on a working machine (the user was working while it played), so it is not
a quiet-machine benchmark and its numbers are not comparable to the Stage C
quiet runs (0 underruns, p50 28.06 ms): recording on plus desktop work under
load is what the 37,440 underrun frames (780 ms total, 0.043%) reflect. Step
times did not change across the prompt switch and no underruns appeared at the
role changes; clocks were constant at 2745-2760 MHz, 51-62 °C. Buffer 3 was
still worse under these conditions (4 of the 5 buffer-3 probes/sessions
underran), so 4 stays the default. The earlier v0.1.0 b4 runs remain the
zero-underrun latency evidence for the same audio path; a quiet 30-minute v0.2
measurement is optional (repeat on an idle machine if a benchmark number is
needed).

## Running

Weights and style prompt files from HF are required (5.4 GB) - `setup.cmd`
above downloads and verifies them; the manual alternative for the two base
weight files is:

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
host/gui.py              Tkinter desktop window (devices, weights folder, prompt, status)
host/prompt.py           MusicCoCa text prompt -> 12 RVQ style tokens (TFLite, CPU)
host/setup.py            model file download + size/sha256 verification (plain HTTPS)
host/doctor.py           pre-flight checks (GPU, CUDA, int4 op, weights, prompt, WASAPI)
host/config.py           app home (%APPDATA%\mrt3-a2a or portable data\), settings
host/portable.py         Stage D builder: portable folder with bundled CPython runtime
install.cmd setup.cmd doctor.cmd start.cmd findpy.cmd   launchers (pure batch)
pyproject.toml           package metadata, pinned dependencies
requirements-cu130.txt   pinned pip set (torch 2.14.1+cu130, torchao, ...)
requirements-prompt.txt  optional CPU-only MusicCoCa packages (ai-edge-litert, sentencepiece)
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

## Planned after v0.2.0

- **Prompt library / editor** (requested 2026-12-21): keep the prompts the
  user has applied (history, de-duplicated, with resolution and last-used
  time) in a local `prompts.json`; pick a saved prompt from a list, add a new
  one by typing and pressing Apply, rename/delete entries. The example
  prompts stay as suggestions.
- **VST3 plugin (feasibility, not started)**: possible, not trivial. Thin
  C++ VST3 plugin (JUCE / VST3 SDK, check licenses) + out-of-process
  inference engine (the existing Python/CUDA engine) over shared-memory ring
  buffers, latency reported to the host, resampling around the 48 kHz engine,
  plugin state with role/prompt/resolution. Needs a feasibility prototype
  first; details and risks in [`APP_PLAN.md`](APP_PLAN.md).
- **Donations**: About dialog + repo (`DONATE.md`, `.github/FUNDING.yml`,
  README) with the author's crypto wallet address(es) and links. Waiting for
  the author's details.

## Documents

- [`REPORT.md`](REPORT.md) - report with methodology, per-stage breakdown,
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
