# MRT3 A2A on Windows and RTX 4060 Ti 16 GB: verification and quantization results

## Verdict

**Yes, MRT3 A2A runs on Windows on an RTX 4060 Ti 16 GB in real time — but only
as an optimized PyTorch/CUDA variant, not "as is".**

| Mode | p50 | p95 | p99 | max | VRAM alloc/reserved | Quality (teacher-forced) |
|---|---:|---:|---:|---:|---:|---|
| bf16, LM graph | 53.26 | 54.84 | — | 55.51 | 4.9 / 6.2 GB | reference |
| **int4 big, depth bf16, all graphs** | **33.95** | **37.48** | **38.27** | **40.08** | 6.28 / 6.63 GB | top-1 83.7%, KL 0.027 |
| int4 big+depth, all graphs | 28.19 | 29.46 | 29.97 | 31.11 | 6.33 / 6.68 GB | top-1 71.5%, KL 0.109 |

A frame is 40 ms (25 fps). Quality mode fits with ~6 ms of headroom at p50 and
~2.5 ms at p95; depth mode has ~12 ms of headroom and a noticeably tighter tail.
bf16 does not keep up (18.8 fps; an earlier run on torch 2.11 gave 56.6/58.1 ms,
17.7 fps).

A minimal Windows host was also verified on a live driver (WASAPI exclusive,
SADES Dazzle): lowlatency mode - **27.5 ms p50 / 28.1 ms p95 over a full
30-minute session, 0 underruns/overruns**, VRAM flat. End-to-end: **242 ms** on
the microphone path in steady state (150 ms of it is the output queue; 30-second
runs read 171 ms before the queue fills), and the input latency is explicitly
bounded by discarding mic audio older than 120 ms. Details in §6.

Key conclusions:

1. The MLX core does not need to be ported: it is macOS-only, `.mlxfn` does not
   run on CUDA. The base is the PyTorch port
   `magenta-community/magenta-realtime-3` (code Apache-2.0, weights CC-BY-4.0).
2. The optimal quantization is **weight-only int4, group size 32**
   (`_weight_int4pack_mm`), not int8/FP8. At batch 1–2 the model is bound by
   weight traffic; int8/FP8 kernels on skinny GEMV are either slower than bf16 or
   unsupported on Ada in the required mode.
3. The main accelerator after int4 is **CUDA graphs on all three stages**. They
   take 41.5 → 34.0 ms. The decoder had to be rewritten into a graph-safe state
   for this.
4. After int4 we are bound not by bits but by the serialization of hundreds of
   small kernels: the LM still takes 26 ms per frame. The next lever is
   fusion/compile, not more aggressive quantization.

## 1. What was tested and on what

- Hardware: RTX 4060 Ti 16 GB (Ada, sm_89), Windows.
- Stack: Python 3.10, PyTorch 2.14.1+cu130, torchao 0.18.0, CUDA 13.0. Early
  measurements used torch 2.11+cu128; all comparisons were made within one run.
- Model: PyTorch port of MRT3 (big + depth) 4.30 GB bf16 + SpectroStream decoder
  0.23 GB.
- A2A contract: 48 kHz stereo, 40 ms frame (1920 samples), 12-frame encoder
  window, RVQ input of 8 levels, 12 codebooks on the output, 12 sequential steps
  of the depth transformer, decoder with 1-frame lookahead.
- We did not test "paper" arithmetic: we loaded the weights, built the streaming
  loop, generated audio and measured p50/p95 over 200–300 frames.

## 2. Budget and latency

- 25 fps → 40 ms per frame. Anything longer first eats the headroom (the
  12-frame window = 480 ms of context) and then causes an underrun.
- Algorithmic latency: the LM takes the code of the previous frame (`[-2]`), the
  decoder starts with a dropped lookahead frame — on the order of 1–2 frames
  (40–80 ms) plus ~34 ms of processing. That is ~100–120 ms from input to the
  corresponding output, without the audio buffer. It is not "40 ms": acceptable
  for accompaniment, not for playing in unison.
- That is why the tail latency matters as much as the average: a 55 ms frame
  takes 15 ms out of the headroom.

## 3. Results

### 3.1. Contribution of the optimizations (A/B within one run)

| Step | p50 before | p50 after | Δ |
|---|---:|---:|---:|
| bf16 → int4 big (LM in a graph) | 53.26 | 41.20 | −12.1 ms (−23%) |
| + encoder graph (eager decoder) | 42.58 | 38.13 | −4.5 ms |
| + decoder graph (both codecs in graphs) | 41.52 | 33.95 | −7.6 ms |
| depth bf16 → int4 (both codecs in graphs) | 33.95 | 28.19 | −5.8 ms |

Absolute values vary 5–10% between runs because of GPU clocks (525 → 2745 MHz);
the Δ within a run is stable. Rows 2–3 are different runs with the same protocol;
row 4 is two clean runs of 300 frames (200 measured after warm-up).

### 3.2. Per-stage breakdown (quality mode, full clocks)

| Stage | p50, ms | Share |
|---|---:|---:|
| Encoder: STFT + convolutions (graph) | 2.78 | 8% |
| LM: big int4 + depth bf16 (graph) | 26.12 | 76% |
| Decoder: convolutions + iSTFT (graph) | 4.69 | 14% |
| D2H audio | 0.19 | 1% |
| Total GPU (including event overhead) | 34.43 | 100% |

In depth mode: encoder 2.76, **LM 20.29**, decoder 4.70, D2H 0.16, total 28.16.
All of the savings are in the LM.

### 3.3. VRAM and stability

- 6.28 GB allocated / 6.63 GB reserved (quality); 6.33 / 6.68 GB (depth). Out of
  16 GB — with plenty of headroom.
- Clean run of 300 frames (200 measured): p50 33.95, p95 37.48, p99 38.27, max
  40.08; not a single frame above 45 ms.
- Spread between runs: p50 34–39 ms if the GPU has not reached its clocks or
  background load interferes. Production needs warm-up and thread priority.
- The loop is sensitive to CPU background load: a parallel process (file reads +
  Python) raised p95 to 54 ms. The host needs a dedicated audio thread
  (MMCSS/ASIO) and minimal background load.

## 4. Quantization: why int4, not int8/FP8

First, why weight-only. At batch 1–2 and a context length of ~12 the model does
GEMV: little arithmetic, lots of weights. Activations are tiny, quantizing them
gains nothing and adds dequant overhead. So W4A16 (int4 weights, bf16
activations) is the right class.

Format choice on Ada:

| Format | What we measured | Conclusion |
|---|---|---|
| int8 | `_int_mm` requires m>16 — unavailable at b=1/2; `_weight_int8pack_mm`/torchao int8: relerr ~0.9%, but 0.15–0.5× of bf16 on skinny GEMV | Slower than bf16 — not suitable |
| FP8 | per-tensor `_scaled_mm`: relerr ~3.8%, 1.2–4.7× only on large matmuls; rowwise/blockwise is unsupported on Ada (`Invalid scaling configuration`, `CUBLAS_STATUS_NOT_SUPPORTED`; blockwise needs CUDA ≥12.9 and still fails) | No gain on GEMV, scaling is limited |
| int4 | `_weight_int4pack_mm`, gs=32: 2–8× in microbenchmarks, weight relerr ~7.9% | 4× less traffic + a fast kernel → the best option |
| FP4/NVFP4 | Blackwell only (sm_100+), no FP4 tensor cores on Ada | Unavailable on the 4060 Ti |

Details:

- **Group size 32** — the best quality; 64/128 are slightly worse and not faster.
- End-to-end: int4/bf16 = 0.77 per frame; LM 42.2 → 27.6 ms in the first run.
- **Why not go further**: after int4 the LM (26 ms) is no longer bandwidth-bound —
  traffic is about 1.7 GB per frame (≈9 ms at 186 GB/s), the rest is hundreds of
  small kernels and 12 sequential depth steps. That is why depth-int4 saves 5.8 ms
  in the LM but is already the limit for quantization; the next step is
  fusion/compile.
- **What could be improved**: GPTQ/AWQ (calibration, better quality at the same
  4 bits); quantize only the depth FFN (a medium mode); NF4/double-quant were not
  tested — there is no ready fast kernel for our GEMV.
- int8/FP8 are not "bad" formats, they simply do not fit this regime (batch 1–2,
  Ada, skinny GEMV). At large batch FP8 would be interesting.

## 5. Quality

Teacher-forced on 40 frames of real audio, compared with bf16:

| Configuration | top-1 | top-5 overlap | KL | y-cos |
|---|---:|---:|---:|---:|
| big int4, depth bf16 | 83.7% | 0.85 | 0.0272 | 0.9962 |
| big+depth int4 | 71.5% | 0.734 | 0.1087 | 0.9962 |

- This is agreement with bf16, not absolute "correctness" of the notes.
- A free run diverges (6.6% agreement) — normal for chaotic autoregression; that
  is why the metric is teacher-forced.
- y-cos 0.9962 in both cases: depth does not affect the big model's output but
  noticeably affects the token distribution.
- Listen: `audio/out_bf16.wav` (reference), `audio/out_int4_allgraph.wav`
  (quality), `audio/out_int4_allgraph_depthq.wav` (depth-int4).

## 6. Windows host: implemented and verified

- The host is written: `host/` — WASAPI exclusive through PortAudio, separate
  input/output streams, MMCSS "Pro Audio" in the callbacks, lock-free SPSC rings,
  the engine in a dedicated thread with `THREAD_PRIORITY_HIGHEST`.
- One CUDA graph for all three stages (encoder + conditioning + LM + decoder);
  the encoder window lives on the GPU and shifts inside the graph; per frame —
  one replay, one pinned H2D of 15 KB, one pinned D2H of 15 KB and one event
  wait.
- Bit-exact with eager: 300 frames, audio maxdiff 0.0, tokens 100%.

Measurements (SADES Dazzle, exclusive, 48 kHz stereo, block 480):

| Configuration | p50 | p95 | underruns |
|---|---:|---:|---:|
| lowlatency, wav→output, queue 3, 30 s | 30.2 | 33.7 | 0 |
| lowlatency, mic→output, queue 4, 30 s | 30.2 | 34.6 | 0 (0 overrun) |
| quality, wav→output, queue 2, 30 s | 35.7 | 41.8 | 20 ms |
| quality, wav→output, queue 3, 30 s | 37.4 | 42.2 | 150 ms |
| **lowlatency, mic→output, queue 4, 30 min** | **27.5** | **28.1** | **0 (0 overrun, 0 xrun)** |

- Driver (reported, exclusive, separate streams): input 12.0 ms, output 12.7 ms
  (a duplex `sd.Stream` on this endpoint pair gave 24/34 ms).
- **Cable loopback** (Realtek: WDM-KS output 29 -> WASAPI shared microphone 25,
  3.5 mm AUX cable; 3 runs of 15 chirps): round trip median **21.6 / 21.3 /
  20.8 ms**, std 0.6-0.8 ms, **15/15 chirps** each run, best z 31-32
  (`results/results_host_loopback.json`, three-run summary in
  `results/results_host_loopback_runs.json`). The tool measures callback-to-callback
  wall time, which is exactly the quantity that replaces `driver_in +
  driver_out` in the estimate.
- End-to-end: **242 ms** in the 30-minute session (microphone, lowlatency,
  queue 4) = 27.5 step + 0 in_wait + 150 out_queue + 40 algorithmic frame +
  24.7 driver (12.0 + 12.7). Thirty-second runs read **171 ms** before the
  output queue fills to its 4-frame target; file input with queue 3 gives
  **193 ms**. The input-lag cap keeps the mic backlog at 30 ms median / 80 ms
  max, at the cost of 240 ms of discarded audio over 30 min (0.013%).
  `--buffer-frames 3` would cut the queue term to ~110 ms (e2e ~200 ms) with
  ~90 ms of slack.
- Quality mode is marginal on this machine: the GIL on 10-ms PortAudio callbacks
  under background load raises p50 to 36-39 ms. **Lowlatency is the working
  configuration**, with ~10-12 ms of headroom to the deadline in the 30-min run.
- 30-minute session verified: 0 underrun/overrun/xrun, p50 27.49 / p95 28.10 /
  p99 29.32 / max 30.43 ms, no frame above 45 ms; VRAM 6.52/6.89 GB start =
  end, peak 6.95 GB; GPU peak 64 °C / 90 W over 64 samples
  (`results/results_host_live_lowlatency_wasapi_20261219_231944.json`,
  `results/results_host_gpu_30min_20261219_final.csv`). A first run on a busy
  machine produced 590 ms of underrun in 20 events - the quiet-machine
  condition is part of the result.
- **Latency** ~100–120 ms algorithmically + buffers and measured audio path =
  171–193 ms; this is accompaniment, not playing in unison.
- Method note: the loopback first used PortAudio's WASAPI timestamps ("aligned
  to absolute time") and got 12.2 ms; PortAudio v19.7.0 computes
  `inputBufferAdcTime = currentTime + pending`, putting the ADC clock about one
  block ahead, so that number was dropped in favour of wall-clock timing
  (`host/LOOPBACK.md`). The WASAPI microphone must be opened `--shared`:
  exclusive capture on that endpoint returns only noise bursts.
- **Licenses**: code Apache-2.0, weights CC-BY-4.0 (attribution), the Magenta
  brand may not be used.
- **Risks**: clock variation/background processes (mitigated by warm-up and
  priorities), thermal throttling in long sessions (not tested), int4 quality
  (listen).

### Desktop app v0.1.0 (2026-12-20)

The verified host is wrapped in a local Windows desktop app: `install.cmd`
(pinned `.venv-cu130`), `setup.cmd` (`host.setup`: plain-HTTPS download of the
two weight files with Range resume, size + sha256 verified), `doctor.cmd`,
`start.cmd` (Tkinter window, `host.gui`). The window lists WASAPI 48 kHz
outputs and inputs by name and remembers the choice; mode radio (lowlatency
default, quality marked experimental), output queue 4 frames (default) or 3,
record checkbox, Start/Stop, live status polled every 250 ms (step p50/p95/max,
underruns, dropped input, estimated e2e, VRAM), in-app weight download, Doctor,
About. The audio path is unchanged: the CLI (`python -m host.app live`) and the
GUI share `host.session.LiveSession`.

Two 30-minute GUI runs (window open, status polling, SADES WASAPI out 22 / mic
23, exclusive, lowlatency, block 480, recording off):

| Run | Queue | Steps | p50 | p95 | p99 | max | underrun/overrun/xrun | e2e est |
|---|---|---:|---:|---:|---:|---:|---|---:|
| `gui30min` b4 | 4 frames | 45,257 | 28.06 | 29.45 | 30.37 | 33.40 | 0 / 0 / 0 | 192.8 ms |
| `gui30min` b3 | 3 frames | 45,254 | 28.60 | 30.24 | 30.60 | 34.46 | 0 / 0 / 0 | 163.3 ms |

Both used greedy sampling (`top_k=1`, the then-current engine default) on a
quiet machine; GPU 47-62 °C, clocks 2745-2760 MHz, VRAM flat 6.52/6.89 GB.
Files: `results/results_gui_live_lowlatency_wasapi_b4_20261220_gui30min.json`,
`results/results_gui_live_lowlatency_wasapi_b3_20261220_gui30min.json`,
`logs/gui_30min_b4.csv`, `logs/gui_30min_b3.csv`. The b3 trial was clean in
this pair, but buffer 4 remains the default: see the v0.2 note below where
buffer-3 probes under other machine conditions underran while buffer 4 stayed
clean.

### Desktop app v0.2.0 (Stage F, 2026-12-21)

Adds three requested usability features on top of the same audio path:

- **Weights / model folder picker**: "Weights folder..." dialog in the window;
  "Use this folder (verify)" checks size + sha256 off the Tk thread and saves
  `weights_dir` in `config.json` (precedence `--weights` > `MRT3_WEIGHTS` >
  `weights_dir` > `<project>/weights`), "Download here" fetches into the chosen
  folder. A copied 4.86 GB weights folder (+ 578 MB prompt files) was verified
  in 4.0 s, switched live and persisted, the loaded engine was released and
  reloaded from it; a 6 s session from there: 150 frames p50 28.14 / p95 28.93 /
  max 29.45 ms, 0 underruns.
- **Style prompt (MusicCoCa text path)**: `host/prompt.py` encodes a text prompt
  with the four TFLite MusicCoCa resources (577,780,544 B, sha256-verified,
  stored in `<weights>/musiccoca/`, pinned `google/magenta-realtime-3` rev
  `d432ee58`) into 12 RVQ tokens, resolution 1-12 (default 4, rest -1).
  Encoding is CPU-only, deterministic, 0.5-0.9 s first call (~0.5 s cached).
  The prompt is applied at Start and live while playing (engine style switched
  0.67 s after the request in a 50 s GUI run; no step-time cost: p50 29.83
  before / 29.81 after a live switch). Example tokens at resolution 4:
  `lo-fi hip hop with warm piano` -> `[377,469,429,468,-1...]`,
  `driving rock drums` -> `[705,3,679,666,-1...]`.
- **Recommended sampler + roles**: the app defaults to `top_k=30`,
  `temperature=1.0`, guidance 1.4 / 0.6 / 3.6, role `bass+drums` (roles also
  bass, drums, other, and combinations, changeable live) and a random seed per
  session (stored in the session JSON). Role mapping verified 2026-12-21
  against upstream `magenta_rt/config.py`: index 0..6 = bass, drums, other,
  bass+drums, bass+other, drums+other, bass+drums+other (order baked into the
  checkpoints) - no mapping bug. `other` is a catch-all for non-bass/drums
  instruments (guitars, keys, ...), and role guidance is soft (cfg 3.6), so
  `bass+drums` can still contain traces of other instruments, especially with
  guitar-evoking style prompts (e.g. `driving rock drums`) or input audio. The CLI benchmark keeps greedy
  `top_k=1, seed=0`. A bug where `RealtimeEngine.reset()` forced
  `torch.manual_seed(0)` was fixed (`reset()` now uses `self.seed`; the GUI
  reseeds each Start), so sessions are reproducible from their recorded seed
  and differ across sessions. A same-process A/B (3 x 80 frames) measured
  greedy p50 30.65 / 29.84 / 30.39 ms vs `top_k=30` p50 30.16 / 29.94 / 30.12
  ms: recommended sampling is not slower than greedy.

**Buffer decision revised**: buffer 4 stays the app default; buffer 3 is an
optional lower-latency setting with a warning. The earlier 30-minute b3 run was
clean (greedy, quiet machine), but buffer-3 probes with the v0.2 app underran
in 4 of 5 runs (480, 3,840, 2,400 and 3,840 underrun frames, max 38.8-54.5 ms)
while buffer 4 had 0 underruns in every probe and short GUI run (the final
30-minute run at buffer 4 did have underruns too, see below). Polling
`nvidia-smi` during one probe showed 2745 MHz / 71-95% GPU
utilisation, so it was not a clock ramp.

Final 30-minute GUI run (buffer 4, lowlatency, `top_k=30`, `temperature=1.0`,
role `bass+drums`, prompt `lo-fi hip hop with warm piano` then live switch to
`driving rock drums` at 900 s, recording on, GPU log every 30 s; window open,
desktop in use): 44,985 steps, p50 30.73 / p95 34.03 / p99 36.58 / max 60.31
ms, 79 frames > 45 ms; **37,440 underrun frames (780 ms total, 0.043% of
1800 s)**, 0 overrun/0 xrun; 23,040 input frames dropped (480 ms); callback
max 1.25 ms; output queue mean 3,004 frames; e2e estimate 155.4 ms; VRAM
6.52/6.89 GB start = end; GPU 51-62 °C, 86-94 W, 2745-2760 MHz; WAV
691,031,128 B (44,989 frames, 1799.56 s, 0 dropped). The live prompt switch
encoded in 0.61 s and switched the engine style 0.81 s after Apply without a
step-time change; four live role changes made in the window (bass -> drums ->
bass+drums+other -> bass+drums) reached the engine and were recorded, with no
underrun at those moments. Stage F is **accepted by the user (2026-12-21)**:
the run was done on a working machine (the user was working while it played),
not on a quiet benchmark machine, so its realtime numbers are not comparable
to the quiet v0.1.0 b4 run (0 underruns, p50 28.06 ms); the 780 ms of
underruns under recording + desktop load were expected under those conditions
and all features worked. Step times did not change across the prompt switch
and no underruns appeared at the role changes. A quiet-machine 30-minute v0.2
measurement is optional if a benchmark number is needed. Files: `results/results_gui_live_stage_f_prompt30min_20261221.json`,
`logs/gui_30min_f_prompt30min_20261221.csv` (WAV is temp-only, 691 MB).

## 7. Plan

Next (requested 2026-12-21, after v0.2.0): prompt library/editor (saved
prompts to pick from, add/edit new ones); VST3 plugin feasibility (see
`APP_PLAN.md` - thin native VST3 plugin + out-of-process engine, not trivial);
donations - done 2026-12-22 (v0.2.1: About dialog + `Donate`/`Copy` buttons,
`DONATE.md`, `.github/FUNDING.yml`, README section; see `APP_PLAN.md`);
Colab notebook (requested 2026-12-22, feasibility only: offline/file-to-file
accompaniment on Colab Linux is theoretically possible, live streaming is not;
free T4 cannot run the int4 op - see `APP_PLAN.md` P4).
v0.2.1 also split the README: the short `README.md` covers the description,
results, installation, GUI controls and donations; detailed measurements and
validation moved to `VALIDATION.md`.

1. ~~Minimal Windows host + real audio driver~~ - done: 30-second sessions and
   a 30-minute session with 0 underruns in lowlatency; ~~cable loopback~~ -
   done: 20.8-21.6 ms, 15/15 chirps; ~~30-minute stability~~ - done: VRAM flat,
   64 °C, 0 underruns/overruns/xruns.
2. ~~Product app v0.1~~ - done 2026-12-20 (v0.1.0: pinned cu130 deps,
   `install.cmd`, verified setup, `doctor`, Tkinter window around the existing
   host with audio input/output pickers, two 30-minute GUI runs); ~~v0.2
   usability~~ - done 2026-12-21 (v0.2.0: weights folder picker, MusicCoCa
   style prompt changeable while playing, recommended sampler + per-session
   seed, buffer 4 kept default); see [`APP_PLAN.md`](APP_PLAN.md).
3. Move the audio path out of Python (C++/Rust host or C extension for the
   rings) - bring quality mode back into budget and remove the GIL jitter.
4. GPTQ/AWQ for big/depth; repeat teacher-forced and blind listening.
5. Medium mode: int4 only in the depth FFN, attention bf16.
6. Optional: fusion/compile for the LM. Distribution is independent install
   or a portable folder with a bundled CPython runtime (no Pinokio); see
   [`APP_PLAN.md`](APP_PLAN.md) Stage D.

## 8. Files

- `host/` — Windows host: `engine_rt.py` (one CUDA graph), `audio_io.py`
  (WASAPI/MMCSS), `app.py` (CLI `list/render/live/latency`), `rings.py`,
  `metrics.py`, `verify_exact.py`; plan and numbers in `host/PLAN.md`.
- `probe/probe_int4_allgraph.py` — the final pipeline (env: `DEPTH_INT4`,
  `FRAMES`, `WARM`, `PROFILE`).
- `results/results_int4_allgraph.json`, `results/results_int4_allgraph_depthq.json`,
  `results/results_stages_int4_allgraph_prof.json`,
  `results/results_stages_int4_allgraph_depthq_prof.json`.
- `results/results_host_exact_quality.json`, `results/results_host_live_*.json`,
  `results/results_host_loopback.json`, `results/results_host_loopback_runs.json`,
  `results/results_host_gpu_30min_20261219*.csv` - exactness, the host's live
  sessions, the cable-loopback runs and GPU telemetry.
- `audio/out_bf16.wav`, `audio/out_int4_allgraph.wav`,
  `audio/out_int4_allgraph_depthq.wav`, `audio/input.wav`.
- Logs: `logs/probe_int4*.log`, `logs/host_verify_exact.log`.
