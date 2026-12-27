# HANDOFF: MRT3 A2A on Windows / RTX 4060 Ti 16 GB

A file for a new session. Read it in full plus `REPORT.md`. That is enough to
continue without the chat history.

Date: 2026-12-10. Previous session: agent + user.
App v0.1 (Stages A/B/C) added 2026-12-20: see section 9.
App v0.2.0 (Stage F: weights folder, style prompt, sampler/seed) added 2026-12-21: see section 10.
App v0.2.1 (2026-12-22: donations, README split into README + VALIDATION.md): see section 10.3.

---

## 0. TL;DR

**The model and the minimal Windows host both work.**

MRT3 A2A (big + depth) on PyTorch/CUDA fits into real time on a 4060 Ti:

| Mode | p50 | p95 | p99 | max |
|---|---:|---:|---:|---:|
| bf16, LM graph | 53.3 | 54.8 | — | 55.5 |
| **int4 big, depth bf16, all graphs** | **33.95** | **37.48** | **38.27** | **40.08** |
| int4 big+depth, all graphs | 28.19 | 29.46 | 29.97 | 31.11 |

The host (WASAPI exclusive, 48 kHz stereo, block 480, MMCSS, SPSC rings) was
verified with 30-second sessions and a **full 30-minute session** (2026-12-19,
quiet machine, SADES WASAPI out 22 / mic 23, lowlatency, queue 4):

- 30-minute session: **0 underrun, 0 overrun, 0 xrun**, p50 27.49 / p95 28.10 /
  p99 29.32 / max 30.43 ms, no frame above 45 ms, VRAM flat
  (6.52/6.89 GB start = end), GPU max 64 °C;
- input latency bounded: oldest mic audio above 3 frames (120 ms) is dropped
  down to 1 frame, 240 ms discarded in total over 30 min (0.013% of the audio),
  input backlog p50 30 ms / max 80 ms (was 400/960 ms before the fix);
- end-to-end estimate: **242 ms** = 27.5 step + 0 in_wait + 150 out_queue +
  40 algorithmic frame + 12.0 + 12.7 driver; the queue settles at the 4-frame
  target once the input cap lets the worker run slightly ahead
  (`--buffer-frames 3` would give ~200 ms);
- 30 s: file→output queue 3 = 30.2 / 33.7 ms; mic→output queue 4 =
  30.2 / 34.6 ms, 0 underruns;
- cable loopback (Realtek WDM-KS out 29 → WASAPI shared mic 25): 21.6 / 21.3 /
  20.8 ms median over three 15-chirp runs, 15/15, std 0.6-0.8 ms.

Quality mode is marginal on this machine (35-39 ms p50 under background load).
The app layer built on this host (Tkinter window, setup/doctor, `.cmd`
launchers) is described with its 30-minute GUI validation in section 9.
Plan: `APP_PLAN.md`.
Implementation and numbers - §6.6, `host/PLAN.md`.

---

## 1. What is where

Working directory: `%USERPROFILE%\Documents\Default Project\mrt3-probe`

```
mrt3-probe/
  REPORT.md                     final report (with numbers)
  HANDOFF.md                    this file
  audio/                        input.wav + 3 reference WAVs (listening)
  code/mrt3_torch/              PyTorch port (DO NOT change without a reason)
    engine.py                   A2AEngine: state, process, capture, _lm_step
    mrt3.py                     Dense, Attention, depth_logits_step
    spectrostream.py            streaming decoder + _s_istft + state dict
    spectrostream_encoder.py    stft_forward, forward_features, rvq_encode
    convert.py                  weight conversion
  host/                         Windows host: engine_rt, audio_io, app, rings, metrics
  host/PLAN.md                  host plan, architecture and results
  logs/                         run logs
  out/                          generated files (not in git)
  probe/                        probe_*.py, qbench*.py, download.py
  results/                      raw JSON and per-frame latencies
  weights/                      NOT IN THE REPO (see section 2)
  .venv/                        NOT IN THE REPO
```

Environments:
- `%USERPROFILE%\Documents\Default Project\mrt3-probe-cu130\.venv` — **the
  working one**: torch 2.14.1+cu130, torchao 0.18.0, CUDA 13.0. All final numbers
  come from here.
- `%USERPROFILE%\Documents\Default Project\mrt3-probe\.venv` — old
  (torch 2.11+cu128), kept for history only.

Weights (4.5 GB, not committed):
- `weights/mrt3_base.safetensors` (4.30 GB) — big + depth
- `weights/spectrostream.safetensors` (0.23 GB) — codec
- Source: `magenta-community/magenta-realtime-3` on Hugging Face.
  Code Apache-2.0, weights CC-BY-4.0 (attribution required; the Magenta brand may
  not be used). Exact pinned revisions and the log of upstream checks: see
  `UPSTREAM.md`.

---

## 2. How to run (sanity check that everything is alive)

```powershell
Set-Location "%USERPROFILE%\Documents\Default Project\mrt3-probe"
$py = "%USERPROFILE%\Documents\Default Project\mrt3-probe-cu130\.venv\Scripts\python.exe"

# quality mode (big int4, depth bf16), 200 measured frames out of 300
$env:DEPTH_INT4="0"; $env:FRAMES="300"; $env:WARM="100"; $env:LAT_DUMP="1"
& $py probe\probe_int4_allgraph.py

# low-latency (big+depth int4)
$env:DEPTH_INT4="1"
& $py probe\probe_int4_allgraph.py

# per-stage breakdown (CUDA events)
$env:DEPTH_INT4="0"; $env:FRAMES="120"; $env:WARM="100"; $env:PROFILE="1"
& $py probe\probe_int4_allgraph.py
```

Expected (~3 s to load, ~40 s per run): `all_graph p50 ≈ 34` (quality) / `≈ 28`
(depth), `tokens_equal_pct 100`, `audio_maxdiff 0.0`, `vram_allocated ≈ 6.3 GB`.

**Important:** do not run anything in parallel before measuring. A background CPU
process raised p95 from 37 to 54 ms. The GPU must reach its clocks (525 → 2745
MHz): that is why `WARM=100`.

---

## 3. Raw results

| File | Contents |
|---|---|
| `results/results_int4_allgraph.json` | quality: normal vs all_graph, VRAM, bit-exactness |
| `results/results_int4_allgraph_depthq.json` | same for big+depth int4 |
| `results/results_stages_int4_allgraph_prof.json` | enc/lm/dec/d2h/gpu_total (p50/p95/p99/max) |
| `results/results_stages_int4_allgraph_depthq_prof.json` | same, depth-int4: LM 26.12 → 20.29 |
| `results/results_int4_quality.json` | teacher-forced top-1/top-5/KL/y-cos |
| `results/results_int4_enc.json` | encoder graph integration |
| `results/results_int4.json`, `results/results.json` | early int4 / bf16 baselines |
| `results/lat_int4_allgraph.json`, `results/lat_int4_allgraph_depthq.json` | per-frame latencies |

Key numbers:
- bf16 baseline: process 56.6/58.1 ms; LM 42.5, enc 7.1, dec 8.4; VRAM 4.93/6.19.
- Practical GPU bandwidth: 186–189 GB/s (not the 288 on the spec sheet).
- Quality breakdown (full clocks): enc 2.78, LM 26.12, dec 4.69, D2H 0.19,
  gpu_total 34.43.
- depth-int4 breakdown: enc 2.76, LM 20.29, dec 4.70, D2H 0.16, total 28.16.
- Quality of big-int4 vs bf16: top-1 83.7%, top-5 0.85, KL 0.0272, y-cos 0.9962.
- big+depth-int4: top-1 71.5%, top-5 0.734, KL 0.1087, y-cos 0.9962.
- VRAM: 6.28–6.33 GB allocated, 6.63–6.68 GB reserved out of 16.

---

## 4. Decisions taken (do not revisit without a reason)

1. **Do not port MLX.** `.mlxfn` does not run on CUDA and the upstream host is
   macOS-only. The base is the PyTorch port
   `magenta-community/magenta-realtime-3` (token-exact with JAX).
2. **Weight-only int4 (W4A16), group size 32**, `_weight_int4pack_mm` +
   `torchao.groupwise_affine_quantize_tensor`. int8 and FP8 were measured and are
   worse — see §5.
3. **CUDA graphs on all three stages.** This is the main accelerator
   (41.5 → 34.0 ms). The decoder was rewritten into a graph-safe state for it.
4. **Two product modes:** quality (big int4 + depth bf16) and low-latency
   (big + depth int4). Start with quality.
5. **A Rust/C++ host will not speed the model up** (it is GPU-bound). It is only
   needed for audio/packaging — and not at this stage.

---

## 5. Quantization: why int4/gs=32 (the ready answer to "why not int8/FP8")

The model is **weight-traffic-bound**, not FLOPs-bound: batch 1–2, context ~12,
GEMV shape. Activations are tiny — quantizing them is pointless.

| Format | Measurement | Conclusion |
|---|---|---|
| int8 | `_int_mm` requires m>16; `_weight_int8pack_mm`/torchao: relerr ~0.9%, but 0.15–0.5× of bf16 | slower than bf16 |
| FP8 | per-tensor `_scaled_mm`: relerr ~3.8%, 1.2–4.7× only on large matmuls; rowwise/blockwise is unsupported on Ada (`Invalid scaling configuration`, `CUBLAS_STATUS_NOT_SUPPORTED`; blockwise needs CUDA ≥12.9 and still fails) | does not pay off on GEMV |
| int4 | 2–8× in microbenchmarks, weight relerr ~7.9% at gs=32 | the best option |
| FP4/NVFP4 | Blackwell only (sm_100+) | not available on Ada |

gs=32 is the best for quality; 64/128 are slightly worse and not faster.
Quantization will not help further: after int4 the traffic is ~1.7 GB/frame
(≈9 ms at 186 GB/s), the rest is hundreds of small kernels. The next lever is
fusion/compile, and GPTQ/AWQ for quality.

---

## 6. TASK: the minimal Windows host

### 6.1. What already exists

`probe/probe_int4_allgraph.py` contains a working single-frame flow: input
emulation → `g_enc.replay()` → setting `eng.s_cond`/`s_forced` →
`eng.graph.replay()` → `g_dec.replay()` → copying audio to the CPU. That is the
reference. The host is a wrapper around it, but **without per-frame numpy and
without avoidable synchronizations**.

Known places to redo in the host:
- `np.concatenate` per frame → a GPU ring tensor of fixed size
  `ENCODER_WINDOW * FRAME`, written by slice.
- `.cpu().numpy()` per frame → `copy_` into a preallocated pinned buffer + one
  synchronization per frame (or double buffering).
- Warm-up: the first frame is dropped, `_tail` is zeroed, `_warm = 4`
  (`DECODER_LOOKAHEAD * TOTAL_TIME_STRIDE`). This is already fixed — do not break
  it.

### 6.2. Architecture (the minimum to write)

```
[WASAPI exclusive / ASIO, 48 kHz, stereo, float32]
   audio callback thread (MMCSS "Pro Audio", high priority)
        ├── push input samples into the input ring (lock-free, SPSC)
        └── pop output samples from the output ring; on shortfall — silence + underrun counter
                    ▲
                    │  (atomic indices, no mutexes in the callback)
                    ▼
   worker thread (the GIL is free during CUDA calls)
        loop: wait until the input ring has ≥ FRAME samples
              → GPU step (as in the probe)
              → result into the output ring
```

Requirements:
- No allocation, no locks, no logging in the audio callback.
- No `torch.*` calls from the audio callback at all.
- A ring buffer on fixed-size numpy arrays, indices via `threading`-free
  primitives (`ctypes` + `Interlocked` semantics, or plain ints in CPython —
  sufficient because of the GIL, but the callback must still not take a `Lock`).
- Metrics: underrun/overrun counters, a step-time histogram, p50/p95 per session.

### 6.3. What to use

- `sounddevice` (PortAudio): `sd.RawStream` + `WasapiSettings(exclusive=True)`,
  `blocksize` = 256/480/960, `latency='low'`. Verify the device supports 48 kHz
  stereo in exclusive mode.
- ASIO — through the same `sounddevice` if an ASIO driver is present
  (`sd.AsioSettings`). Not required for the MVP.
- MMCSS: `ctypes.windll.avrt.AvSetMmThreadCharacteristicsW("Pro Audio", ...)`.
- Process: `SetPriorityClass(HIGH_PRIORITY_CLASS)`, worker thread
  `THREAD_PRIORITY_HIGHEST` (not REALTIME, or the system can hang).

### 6.4. Acceptance criteria (MVP)

1. 30 minutes of continuous session, **0 underruns**, 0 overruns.
2. End-to-end latency measured with a loopback (click on output → record on
   input): expect ~100–130 ms, of which ~34 ms is processing.
3. Step `p95` ≤ 38 ms over the session (quality mode), with no frame above 45 ms.
4. No VRAM growth over the session (check at 30 min — thermal throttling/leaks).
5. Launch with one command: `python -m host.app --device "...\n"`.

### 6.5. Order of work

1. **Headless loop without audio** — move the step from
   `probe/probe_int4_allgraph.py` into `host/engine_rt.py` with a GPU ring buffer
   (no per-frame numpy). Verify: the same 34 ms and bit-exact vs the probe.
2. **Loopback harness** (files → ring → files), measure that the ring adds no
   latency and loses no samples.
3. **WASAPI exclusive** through `sounddevice`, first a "monitor" (input →
   output without the model), then with the model.
4. **Metrics and protection**: underrun policy (silence vs repeating the last
   frame), session log.
5. **MVP UI**: the console is enough (`--device`, `--mode quality|lowlatency`,
   counters). GUI later.

Estimate: 3–5 days for steps 1–4, if you do not fight the drivers.

### 6.6. Status: implemented and measured (2026-12-10)

Code in `host/`; details and fresh numbers in `host/PLAN.md`.

| File | Role |
|---|---|
| `host/engine_rt.py` | `RealtimeEngine`: one CUDA graph enc+cond+LM+dec, GPU encoder window with the shift inside the graph, pinned 15 KB H2D/D2H, one event wait per frame; `reset/step/step_timed` |
| `host/rings.py` | numpy SPSC ring; `write_drop_oldest`, `read_into`, `read_frame`, `write_mono_drop_oldest` |
| `host/audio_io.py` | WASAPI exclusive/shared, MMCSS, separate InputStream/OutputStream, null backend |
| `host/metrics.py` | session metrics + `mark()` (ignores startup xruns) |
| `host/app.py` | CLI `list/render/live/latency`; primes the queue before start |
| `host/verify_exact.py` | bit-exactness proof against eager |
| `host/LOOPBACK.md` | cable loopback: wiring, settings, reading the numbers |
| `host/loopback.ps1` | wrapper: `.\host\loopback.ps1` (= `-Out 29 -In 25 -Shared`) |
| `host/gpu_log.py` | background `nvidia-smi` CSV logger for the 30-min run (auto-stops) |
| `host/PLAN.md` | architecture, numbers, conclusions |

Key results (SADES Dazzle, exclusive):

| Configuration | p50 | p95 | underrun |
|---|---:|---:|---:|
| lowlatency, wav→output, queue 3, 30 s | 30.22 | 33.74 | 0 |
| lowlatency, mic→output, queue 4, 30 s | 30.19 | 34.55 | 0 (0 overrun) |
| quality, wav→output, queue 2, 30 s | 35.66 | 41.75 | 20 ms |
| quality, wav→output, queue 3, 30 s | 37.38 | 42.16 | 150 ms |
| **lowlatency, mic→output, queue 4, 30 min** | **27.49** | **28.10** | **0 (0 overrun, 0 xrun)** |

- Driver (exclusive, block 480): input 12.0 ms, output 12.7 ms.
- End-to-end estimate: **171 ms** in 30-second runs (mic, audio path replaced
  by the measured cable loopback 20.8 ms; queue had not yet reached its target)
  / **193 ms** (wav, driver pair still reported 12.0 + 12.7), including the
  queue, one algorithmic frame and the audio path. In the 30-minute run the
  output queue settles at the 4-frame target and the steady-state estimate is
  **242 ms** = 27.5 step + 0 in_wait + 150 out_queue + 40 frame + 24.7 driver;
  `--buffer-frames 3` would bring the queue term to ~110 ms (e2e ~200 ms).
  The input cap lets the worker run slightly ahead of the microphone, so the
  output ring now fills to its gate instead of sitting at ~2 frames.
- Bit-exactness after moving into `engine_rt`: 300 frames, audio maxdiff 0.0,
  tokens 100% (`results/results_host_exact_quality.json`).
- VRAM 6.52 GB allocated / 6.89 GB reserved, peak 6.95 GB, **identical at the
  start and end of the 30-minute run**; GPU peak 64 °C / 90 W over 64 samples
  (`results/results_host_gpu_30min_20261219_final.csv`), no throttling.
- Cable loopback (2026-12-19): Realtek WDM-KS out 29 → WASAPI shared mic 25:
  21.6 / 21.3 / 20.8 ms median (std 0.6-0.8, 15/15, best z 31-32,
  `results/results_host_loopback.json` + `results_host_loopback_runs.json`); end-to-end mic = 30.19 + 0 + 80 + 40 +
  20.8 = **171 ms**; file stays 193 ms (estimate).

Commands:

```powershell
$py = "%USERPROFILE%\Documents\Default Project\mrt3-probe-cu130\.venv\Scripts\python.exe"
$env:PYTHONPATH = "%USERPROFILE%\Documents\Default Project\mrt3-probe"

& $py -m host.app list --all
& $py -m host.app live --out 22 --in 23 --mode lowlatency `  # 30-min run (lowlatency)
      --blocksize 480 --buffer-frames 4 --seconds 1800
& $py -m host.app live --out 22 --input-wav audio\input.wav --seconds 30 `
      --mode lowlatency --blocksize 480 --buffer-frames 3
& $py -m host.verify_exact --frames 300 --warm 100
& $py -m host.app latency --out 29 --in 25 --seconds 15 --shared   # cable, WASAPI mic
& $py -m host.app latency --out 29 --in 30 --seconds 15           # cable, WDM-KS line in
```

(Indices on 2026-12-19 evening, after unplugging the Realtek mic-jack cable:
SADES WASAPI out 22, mic 23; the WASAPI Realtek(R) Audio microphone endpoint
disappeared with the cable, which shifted everything by -2. Check `list --all`
before each run; indices shift after a reboot or a jack change.)

GPU telemetry helper: `& $py -m host.gpu_log` (default 32 min every 30 s ->
`logs\gpu_30min.csv`; auto-stops; file streams while running). Python instead
of `.ps1` because this machine blocks scripts (`ExecutionPolicy`).

What remains from the §6.4 criteria:

1. 30 minutes: **done** - three runs on 2026-12-19 (SADES WASAPI out/in,
   lowlatency, block 480, buffer 4). The final quiet run closes the criterion:
   - 19:02 run, machine busy (browser, Chrome install, Google Updater/BITS):
     590 ms underrun in 20 starvation events (19 x 10 ms + one 400 ms worker
     stall), 0 overrun, p50 29.1 / p95 32.8, VRAM flat
     (`results_host_live_lowlatency_wasapi_20261219_190254.json`).
   - 20:07 run, quiet machine: **0 underrun, 0 overrun, 0 xrun**,
     p50 27.45 / p95 28.06 / p99 29.28 / max 88.33, 1 frame >45 ms, VRAM flat.
     **Caveat:** input ring backlog random-walked to 400 ms median (960 ms
     max), `in_wait_ms` 360, e2e estimate 602 ms - the output-gated worker
     never drained old mic audio. Fixed in `6f59956`.
   - **23:19 run, quiet machine, with the input-lag fix:** **0 underrun,
     0 overrun, 0 xrun**, p50 27.49 / p95 28.10 / p99 29.32 / **max 30.43 ms,
     0 frames >45 ms**, 45 044 steps, wall 30.14 min; input backlog p50 30 ms
     (1441 frames), max 80 ms, `in_wait_ms` 0; `in_drop_frames` 11 520 = 240 ms
     total (6 frames, 0.013% of the session); VRAM 6.52/6.89 GB start = end;
     e2e 242 ms (`results_host_live_lowlatency_wasapi_20261219_231944.json`,
     GPU log `results/results_host_gpu_30min_20261219_final.csv`, max 64 °C).
     Remaining latency is the 150 ms output queue (4-frame target), not jitter:
     `--buffer-frames 3` would give ~200 ms at ~90 ms of slack.
2. ~~Loopback~~: measured 2026-12-19 — Realtek WDM-KS out 29 → WASAPI shared
   mic 25, 21.6 / 21.3 / 20.8 ms median over three 15-chirp runs (std 0.6–0.8,
   15/15, peaks -11…-17 dBFS, best z 31-32); `results/results_host_loopback.json`,
three-run summary `results/results_host_loopback_runs.json`.
   The tool measures callback-to-callback wall time; the earlier timestamp
   "aligned" number was dropped (PortAudio v19.7.0 `inputBufferAdcTime` bug).
3. p95 ≤ 38 ms: lowlatency yes (27.5–34.6 ms across 30 s and 30 min runs),
   quality no (42–46 with background).
4. VRAM: verified flat over 30 min in all three runs (6.52/6.89 GB start = end,
   peak 6.95 GB); GPU peak 62–64 °C, no thermal throttling.
5. One command: yes, `live`.

Practical conclusion: **the product mode on this machine is lowlatency**; quality
requires moving the audio path out of Python (the GIL on 10-ms callbacks).

Next product step: `APP_PLAN.md` - Stage A (packaging, pinned deps, weight
setup, doctor), Stage B (`host/session.py` shared session + `host/gui.py`
Tkinter window + `.cmd` launchers), Stage C (30-minute GUI validation, buffer 3
trial, v0.1), Stage D (independent install / portable folder with bundled
CPython, no Pinokio), Stage E (adaptive queue, C extension for quality mode,
LM fusion).

---

## 7. Pitfalls (verified, do not step on them again)

- `Attention.o` is semantically `[out, in]`, and forward does `ctx @ o.t()`.
  Therefore you must pack `pack(o.t())`, not `pack(o)` (q/k/v are the other way
  round).
- Decoder: the original does `st[key] = view_of_cat`, i.e. the state points to a
  tensor created *outside* the graph — the graph freezes it at the capture state.
  It only works with persistent buffers updated in place.
- `_s_conv2d` / `_s_conv_transpose` must read the state **before** updating it
  (cat, then copy). The `t >= ctx` vs `t < ctx` branch is fixed at capture.
- The eager decoder trims 4 output frames on its first call and does not run
  iSTFT; the graph does. So `_tail` must be zeroed after the dropped first replay,
  and `_warm` defaults to 4, not 0.
- Encoder: compare outputs only after `replay()` — otherwise you get a false
  mismatch. The full graph with STFT/FFT is bit-exact (maxdiff 0, codes 96/96).
- Free-running token match (~6.6%) is **not** a quality metric. Only
  teacher-forced top-1/KL/y-cos.
- Run-to-run spread is 5–10% because of clocks. Quote ranges, not a single
  number.
- Measurements over 40 frames are meaningless: the GPU does not reach its clocks.
- `latency_ms()` after `stop()` returns 0: the stream is already closed. Read the
  latency right after `start()` (that is what `app.py` does).
- A duplex `sd.Stream` across different WASAPI endpoints gives 24/34 ms and a
  shared callback; separate `InputStream`/`OutputStream` give 12.0/12.7 and two
  threads.
- The SADES microphone is mono: open the input with `channels=1` and duplicate to
  stereo (`write_mono_drop_oldest`), otherwise `PaErrorCode -9998`.
- Realtek "Микрофон (Realtek(R) Audio)" [WASAPI] must be opened `--shared` for
  loopback: exclusive capture on that endpoint returned only noise bursts and no
  chirp, while shared gave 10/10 clean chirps (2026-12-19).
- PortAudio v19.7.0 WASAPI `inputBufferAdcTime = currentTime + pending`
  (`pa_win_wasapi.c`), about one block ahead of reality: do not use its
  timestamps for latency. The loopback tool measures callback-to-callback wall
  time instead.
- Device indices move after a reboot (2026-12-19: Realtek WDM-KS 29 out, 30 line
  in, 31 mic in, 32 headphones; WASAPI 25 "Realtek(R) Audio" mic): always
  `list --all` or pass names.
- With a live microphone the output queue does **not** stay at ~2 frames: the
  input-lag cap (default `--max-in-lag-frames 3`) makes the worker run slightly
  ahead whenever it discards old mic audio, so over a long session the output
  ring climbs to its gate `buffer_frames * 40 ms` (7200 frames = 150 ms at
  buffer 4) and stays there. That queue, not jitter, dominates the steady-state
  end-to-end estimate; use `--buffer-frames 3` for ~110 ms if the extra slack is
  not needed. In 30-second runs the queue has not converged yet (80-100 ms),
  which is why short and 30-minute e2e numbers differ (171 vs 242 ms).
- `SampleRing.available()` is in frames; divide by `FRAME` (1920) for 40-ms
  blocks, not by 48000.
- A 30-second session does not reveal the input-latency random walk: over 30
  min the mic ring reached 400 ms median / 960 ms max and output pacing never
  drained it (602 ms e2e with 0 underruns). Always validate latency on a
  30-minute run and read `in_fill_frames` and `in_drop_frames` from the JSON,
  not just the underrun counter.
- The first run after idle: the GPU sits at 210 MHz, p50 is off by +5–7 ms; warm
  up with 100 frames (`WARM`) and do not measure under background load.
- `verify_exact.py`: do not reuse the name `m` for the minimum of lengths — in
  the old code it overwrote the frame count in `tokens_frames_equal_pct` (0.05%
  while the match was 100%). Fixed.

---

## 8. Latency and licenses (for the product)

- Algorithmic latency: the input lags by 1 frame, lead of 8 frames (320 ms),
  3 structural frames, `virtual_capacity=6144`. Total ~100–120 ms from input to
  the corresponding output + processing. This is accompaniment, not "unison".
- Code Apache-2.0, weights CC-BY-4.0 → attribution in the UI/docs.
- The Magenta brand/name may not be used.

---

## 9. App v0.1 (Stages A/B/C, 2026-12-20)

`APP_PLAN.md` is the plan; this section is the short record.

### 9.1. What was added

- Packaging: `requirements-cu130.txt` (torch 2.14.1+cu130, torchao 0.18.0,
  numpy 2.2.6, sounddevice 0.5.6, soundfile 0.14.0, safetensors 0.8.0),
  `pyproject.toml`, `install.cmd` (creates `.venv-cu130` from `py -3.10`,
  installs the pins), `setup.cmd` -> `python -m host.setup`, `doctor.cmd` ->
  `python -m host.doctor`, `start.cmd` -> `python -m host.gui`, `findpy.cmd`.
  All launchers are plain `.cmd` (`.ps1` is blocked on this machine).
- `host/setup.py`: plain-HTTPS downloader (Range resume, `.part` files) for
  `mrt3_base.safetensors` 4,613,080,268 B and `spectrostream.safetensors`
  246,867,968 B from `magenta-community/magenta-realtime-3` rev
  `1261f15eb4b46d3caaa0a384491c6166d1d10126`, size + sha256 verified, skip
  complete files, prints CC-BY-4.0 attribution. Tested on an empty directory,
  cancel/resume on the 247 MB codec file, corrupt-size detection.
- `host/doctor.py`: Python/tkinter, torch/CUDA, GPU VRAM, the int4 tensor-core
  op, weights (size + sha256 unless `--quick`), WASAPI 48 kHz endpoints.
  On this machine: exit 0, `READY`, 0 warnings.
- `host/session.py`: `LiveSession` extracted from `host/app.py:cmd_live`
  (worker, rings, input-lag cap, `FrameRecorder`, `estimate`, error hints);
  both CLI and GUI use it.
- `host/config.py`: home = `$MRT3_A2A_HOME` > `<project>/data` when
  `portable.flag` exists > `%APPDATA%\mrt3-a2a`; `config.json` holds devices
  (name + hostapi), mode, buffer, record; sessions under `sessions/`.
- `host/gui.py`: Tkinter window - output/input WASAPI 48 kHz combos (mono mics
  opened as 1 channel and duplicated), Refresh, mode radio (lowlatency default,
  quality marked experimental), buffer 4/3, record toggle, Start/Stop,
  weights download with progress + verification, Doctor, About, status panel
  polled every 250 ms on the Tk thread, message line. Background threads for
  model load, downloads and Doctor; they talk to Tk only via a queue.

### 9.2. GUI validation (Stage C)

30-minute GUI runs, window open with status polling, SADES WASAPI out 22 /
in 23, exclusive, lowlatency, block 480, `nvidia-smi` log in parallel:

| Run | Queue | Steps | p50 | p95 | p99 | max | >45 ms | underrun/overrun/xrun | e2e est | VRAM start=end | GPU |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| b4 `gui30min` | 4 | 45,257 | 28.06 | 29.45 | 30.37 | 33.40 | 0 | 0 / 0 / 0 | 192.8 ms | 6.52/6.89 GB | 47-61 °C, 85.3 W mean |
| b3 `gui30min` | 3 | 45,254 | 28.60 | 30.24 | 30.60 | 34.46 | 0 | 0 / 0 / 0 | 163.3 ms | 6.52/6.89 GB | 49-62 °C, 86.2 W mean |

- Both: `in_drop_frames` 0, input fill p50 1 frame, callback max 1.45 / 0.87 ms,
  wall 1810.5 / 1810.3 s, GPU clocks 2745-2760 MHz. The output queue settles at
  its gate: b4 samples mean 4912 frames (p50 4800, p95 5760, max 6240), b3
  mean 3479 (p50 3360, p95 5280, max 5280) of 480 frames per block - the queue
  term in `estimate()` is 100 ms for b4 and 70 ms for b3.
- Files: `results/results_gui_live_lowlatency_wasapi_b4_20261220_gui30min.json`,
  `results/results_gui_live_lowlatency_wasapi_b3_20261220_gui30min.json`,
  `logs/gui_30min_b4.csv`, `logs/gui_30min_b3.csv`. The b3 JSON predates the
  app-version fields (the run used the pre-v0.2 greedy sampler and buffer 3).
- Stage C criterion 2 (buffer 3 trial: 0 underruns, worst frame <= 40 ms)
  passed; the plan at v0.1.0 is to make buffer 3 the app default in v0.2.0.
  v0.1.0 code keeps the default at 4; see the v0.2 notes for a later revision.

Driven checks (temp `MRT3_A2A_HOME`): Start -> model load -> recorded session
-> Stop (JSON + WAV, 0 underruns) -> Start again without reload; close while
running saves the session; missing weights / bad device produce a message and
leave the UI responsive; config persists; weights dialog rejects bad folders
without switching. Quality mode stays marked experimental in the window
(marginal on the host: 35-39 ms p50).

### 9.3. Pitfalls specific to the app layer

- Background threads must never touch Tk: the GUI worker results
  (`loaded`, `load_error`, `weights_progress`, `weights_done`,
  `weights_error`, `wcheck_progress`, `wcheck_done`, `doctor_done`) are
  handled in `_poll()` on the Tk thread.
- `host.doctor.run_checks(wd, quick=..., emit=...)`: `emit` takes one string,
  not `(level, msg)`.
- `_show_text` windows are `Toplevel`, not modal; tests close them with
  `destroy()`.
- Keep `FrameRecorder` off the worker thread: the worker only calls
  `recorder.put(out.copy())`; the writer thread owns the WAV.
- The engine is reused across Start/Stop; `LiveSession.start()` calls
  `engine.reset()`, which zeroes the model/decoder state before priming.

---

## 10. App v0.2.0 (Stage F, 2026-12-21)

### 10.1. What was added

- `host/config.py`: `APP_VERSION = "0.2.0"`; `ROLE_NAMES = ("bass", "drums",
  "other", "bass+drums", "bass+other", "drums+other", "bass+drums+other")`,
  `DEFAULT_ROLE = "bass+drums"`; new config keys `role`, `prompt`,
  `style_resolution` (1..12, default 4), `weights_dir` ("" = `<project>/weights`).
  `weights_dir(cli)` precedence: `--weights` > `MRT3_WEIGHTS` > saved
  `config.weights_dir` > `<project>/weights`; app home stays
  `$MRT3_A2A_HOME` > `<project>/data` when `portable.flag` exists >
  `%APPDATA%\mrt3-a2a`. `load_config()` normalises every new key.
- `host/setup.py`: second pinned group, MusicCoCa text path
  (`google/magenta-realtime-3` rev
  `d432ee581d834114ee99e1b11cca1b1d91f5b61b`, `resources/musiccoca/`), stored
  under `<weights>/musiccoca/` (577,780,544 B total):
  `text_encoder.tflite` 418,674,324 B sha256
  `e1222e3418cbe8cc2623939571bae8e9ab6f0d511404b0d83da69f4e6e11b272`;
  `mapper.tflite` 86,166,664 B sha `2f9743cc8f121a588b69c7f4d79a2a4111ce81864cbde8830054cd5e97f3d717`;
  `pretrained_vector_quantizer.tflite` 72,422,108 B sha `7a8a19e2119ad405818eae84a331a970f1a582b3389d4bfd27814f75b455a444`;
  `spm.model` 517,448 B sha `ff325a99b61ba5726cf6437cde6eefbb633dbaa363a684f7a97ed99b55202cca`.
  (An earlier truncated spm hash in setup.py was fixed and verified.)
  `python -m host.setup --verify` checks all 6 files; `scan`/`download`/
  `ensure_prompt_files` handle the new group; `host/doctor.py` checks weights,
  prompt files and the optional packages (`doctor` on this machine: READY, 0
  warnings).
- `host/prompt.py`: MusicCoCa text path: whitespace-collapsed + lowercased
  SentencePiece -> ids (max 127 + SOS id 1, pad 0; paddings 0.0 for used, 1.0
  for pad) -> `text_encoder.tflite` -> 768-d raw embedding + fixed
  `np.random.RandomState(0).randn` noise -> `mapper.tflite` -> L2 normalize ->
  `pretrained_vector_quantizer.tflite` -> 12 RVQ tokens; resolution N keeps the
  first N and sets the rest to -1. `encode_prompt(weights_dir, text,
  resolution=4)` returns `{prompt, tokens, raw_tokens, resolution, dir}`; empty
  text raises `PromptError`. Tokens deterministic, CPU only, ~0.5-0.9 s first
  use per prompt (~0.50 s cached), lazy TFLite interpreter load; missing files
  or packages raise `PromptError` with a user-facing message. Packages are in
  `requirements-prompt.txt`
  (ai-edge-litert 2.4.1, sentencepiece 0.2.3, backports.strenum 1.3.1,
  colorama 0.4.6, flatbuffers 26.12.11, ml_dtypes 0.7.0, protobuf 7.37.1,
  tqdm 4.70.2; numpy stays 2.2.6). `install.cmd` installs that file as an
  optional step; `NOTICE` lists the MusicCoCa resources (CC-BY-4.0).
- `host/engine_rt.py`: constructor/controls accept `top_k`, `temperature`,
  `seed`, `style`, `role`; `set_style`, `set_role`, `set_controls` apply live
  (queue pending values + call `self.eng._refresh()`, which rebuilds `s_base`
  via `build_conditioning(cfg, style, None, role, 1.4, 0.6, 3.6)`; the graph
  copies `s_base -> s_cond` every frame, so no recapture is needed).
  `reset()` now does `torch.manual_seed(self.seed)` (was `0`); new
  `reseed(seed=None)` picks a random seed 1..2e9 via `random.SystemRandom`.
- `host/app.py` CLI: `--top-k` (default 1 = greedy benchmark), `--temperature`
  (1.0), `--seed` (0), `--role`, `--prompt`, `--style-resolution` (4) on
  `live` and `render`; JSON gains `controls` and `prompt_tokens`. Verified:
  `live --null --top-k 30 --seed 42 --role bass+other --prompt "driving rock
  drums"` -> controls seed 42, role 4, style `[705,3,679,666,-1...]`, 0
  underruns (`results/results_host_live_lowlatency_null_20261221_114140.json`).
- `host/gui.py`: "Weights folder..." dialog (path entry + Browse, "Use this
  folder (verify)" runs `check_weights` + `check_prompt_files` with sha256 off
  the Tk thread, "Download model files here (5.4 GB)" switches folder and runs
  the download); style prompt entry + Apply + Clear + "Style tokens" spinbox
  1..12; role combo; app sampler fixed at `top_k=30, temperature=1.0`; each
  Start reseeds (`engine.reseed()`) and the start event / `controls.seed`
  records it; status message shows seed; session `controls` records prompt,
  style, style_resolution, role, top_k, temperature, seed and `events`
  (start with style/seed, prompt with tokens/resolution/t_s, role, prompt_cleared);
  saved prompt is restored and auto-applied in the background at startup;
  buffer 3 label warns "may underrun under load". Window screenshot checked
  visually (`gui_v02_shot.png` in the temp dir): all widgets fit, SADES out 22 /
  mic 23 selected, mono-microphone note shown.
- `host/portable.py` (Stage D builder): builds `dist/mrt3-a2a-win` from a
  CPython 3.10 x64 with tkinter (python.org or python-build-standalone
  `install_only` layout, defaults to the running base or
  `%LOCALAPPDATA%/Programs/Python/Python310`; `--python-dir`, `--out`,
  `--skip-install`, `--zip`): copies the runtime, strips non-pip site-packages
  and test/doc dirs, upgrades pip and installs `requirements-cu130.txt` +
  `requirements-prompt.txt` into the runtime, copies `host/*.py`,
  `code/mrt3_torch/*.py`, launchers (`findpy/setup/doctor/start.cmd`),
  `portable.flag`, `NOTICE`/`LICENSE`/requirements/docs; weights are not
  bundled. **Status: smoke-tested 2026-12-21 12:15-12:18** (about 3 min):
  `dist/mrt3-a2a-win` 3,311 MB, log `[portable] ... done.` exit 0. Tested on
  the build machine: `doctor.cmd` with `MRT3_WEIGHTS=<project>\weights` ->
  READY, 0 warnings (all checks ok, incl. prompt packages and 4 prompt files
  sha256); without the env var -> NOT READY (2 failed: weights missing in
  `<folder>\weights`, 1 warning: prompt files not downloaded) - correct;
  `start.cmd` -> `runtime\python.exe -m host.gui`, window title
  `MRT3 A2A 0.2.0`, responding, closed via WM_CLOSE, `data\config.json`
  created inside the folder (portable.flag honored), `%APPDATA%\mrt3-a2a`
  not used. Stderr shows Python 3.10 deprecation `FutureWarning` from
  `ai-edge-litert` at import (harmless; module imports it eagerly at top).
  NOT tested: clean machine / path with spaces / other drive, in-app download
  inside the portable folder, `--zip`.

### 10.2. Validation (2026-12-21)

- Prompt tokens (`results/results_stage_f_prompt_tokens.json`), resolution 4:
  `lo-fi hip hop with warm piano` -> `[377,469,429,468,-1...]`,
  raw `[377,469,429,468,262,153,1014,664,467,139,404,661]`;
  `driving rock drums` -> `[705,3,679,666,-1...]`;
  `ambient synth pad` -> `[659,718,70,1020,-1...]`;
  `funky bass groove` -> `[503,3,668,493,-1...]`;
  `LO-FI  Hip Hop with warm piano!` -> `[1000,97,578,486,-1...]` (punctuation
  kept). Deterministic; resolution 8 -> 8 tokens, 99 -> 12; empty raises
  `PromptError: The style prompt is empty.`
- Engine GPU test (`results/results_stage_f_engine_test.json`): `top_k=30,
  T=1.0, seed=20261220, role drums`, preset style; 90 frames p50 29.85 / p95
  30.89 / max 57.1 ms (one load/capture outlier); before live switch p50 29.83,
  after 29.81, preset 29.78; VRAM 6.52/6.89/6.95 GB; live set_style/set_role
  took effect at frame 40 (style `[17,300,901,42]`, role 1) and frame 61 back
  to the preset; voxel tokens change every frame; `rng_offset_end=4320` for 90
  frames. CUDA-graph RNG question closed: `register_generator_state` is a
  deprecated no-op; the default generator offset advances on each replay
  (16 -> 20 -> 24 -> 28 for 4 replays). No engine registration change needed.
- Seed reproducibility (`results/results_stage_f_seed_repro.json`): same seed
  12345 -> identical tokens and audio on re-reset; `reseed()` (got 1355387815)
  changes the sequence; `reseed(12345)` reproduces the first run; reset keeps
  style/role.
- Sampler A/B (`results/results_stage_f_ab_topk.json`, one process, 3 rounds
  of 80 frames): greedy p50 30.65 / 29.84 / 30.39 ms; `top_k=30` p50 30.16 /
  29.94 / 30.12 ms; spikes to 43.5 ms occurred under greedy too. Recommended
  sampler is not slower than greedy.
- Buffer-3 vs buffer-4 probes through the GUI (`results/results_gui_probe_*.json`,
  45 s each unless noted): e1 b4 no prompt 0 underruns, p50 29.83/p95 30.49/max
  31.59; e2 b3 no prompt 0 underruns, p50 29.87/30.66/33.52; e3 b3 prompt
  switch 480 underrun frames, p50 32.77/34.57/38.80; e2b b3 30 s 3,840 underrun
  frames, p50 31.31/35.12/54.46; e2c b3 25 s with `nvidia-smi` polling 2,400
  underrun frames, p50 30.03/39.27/53.54, GPU 2745 MHz, 71-95% util, 85-91 W
  (not a clock ramp). GUI b3 50 s with prompt switch: 3,840 underrun frames,
  p50 30.02/p95 31.35/max 50.24 (`results_gui_live_stage_f_prompt_20261221.json`).
  GUI b4: 24 s with prompt switch 0 underruns, p50 32.18/33.64/36.44
  (`results_gui_live_stage_f_prompt_b4_short_20261221.json`); 25 s with prompt
  0 underruns, p50 30.98/32.01/32.67 (`results_gui_live_stage_f_short4.json`);
  6 s from copied weights folder 0 underruns, p50 28.14/28.93/29.45
  (`results_gui_stage_f_weights_folder.json`). One 20 s b4 run with recording
  (`results_gui_live_stage_f_short3.json`) hit a busy-machine spell: p50 32.40,
  p95 57.09, max 58.47, 77,760 underrun frames, 76,800 input frames dropped;
  next b4 runs clean again.
- Weights folder GUI test (`results/results_gui_stage_f_weights_folder.json`):
  copied 4.86 GB weights + 578 MB prompt files to another folder; dialog
  verified in 4.0 s, switched active folder and persisted `weights_dir`, released
  the loaded engine, next Start reloaded from the copy and ran clean (150
  frames). Bad folders rejected without switching (weights dialog test).
- Lifecycle GUI test (`results/results_gui_stage_f_lifecycle.json`, clean
  rerun at 12:14): a pre-seeded `config.json` prompt (`ambient synth pad`) is
  restored and applied at startup with no user action (tokens
  `[659,718,70,1020,-1...]`); Start -> Stop -> Start reuses the loaded engine;
  session 1 seed 592445202, role starts `drums`, switched live at ~3 s to
  `bass+other`; 0 underruns, p50 29.93 / p95 30.97 / max 32.88 ms,
  events `[start drums, role bass+other]`; session 2 seed 1864574632 (different
  random seed), role `bass+other` from the start, same restored style, 0
  underruns, p50 29.81 / p95 30.46 / max 31.16 ms, events `[start bass+other]`.
- Final 30-minute GUI run (buffer 4, lowlatency, top_k=30, T=1.0, role
  bass+drums, prompt `lo-fi hip hop with warm piano` at Start then live switch
  to `driving rock drums` at 900 s, recording on, GPU log every 30 s; window
  open on the desktop, desktop in use; files
  `results/results_gui_live_stage_f_prompt30min_20261221.json`,
  `logs/gui_30min_f_prompt30min_20261221.csv`; WAV 691,031,128 B kept in temp
  only): wall 1800.38 s, 44,985 steps, **p50 30.73 / p95 34.03 / p99 36.58 /
  max 60.31 ms**, 79 frames over 45 ms, **underruns 37,440 frames (780 ms,
  0.043%)**, 0 overrun/0 xrun, input dropped 23,040 frames (480 ms), callback
  max 1.25 ms; in-fill p50/p99 1 frame, max 3,841; out-fill mean 3,004 /
  p50 2,880 / p95 4,800 / max 5,760; e2e estimate 155.4 ms (out_queue 60 ms);
  VRAM 6.52/6.89 GB start = end, peak 6.95; GPU 51-62 C (mean 53.0), 86-94 W
  (mean 88.6), 2745-2760 MHz, 62-92% util (62 samples, 60 active, 11:42:44 ->
  12:13:15); recording 44,989 frames / 1799.56 s / dropped 0 / error None.
  Controls/events: start@0 role bass+drums prompt `lo-fi hip hop with warm
  piano` style `[377,469,429,468,-1...]` seed 604537092 top_k 30 T 1.0;
  prompt@900.6 `driving rock drums` tokens `[705,3,679,666,-1...]`
  resolution 4 (encoded in 0.61 s, engine style switched 0.81 s after Apply);
  role@1148.7 `bass`, role@1155.6 `drums`, role@1168.3 `bass+drums+other`,
  role@1174.1 `bass+drums` (these four came from real clicks in the window,
  not from the driver - the driver only switches the prompt). Underruns were
  mostly single 480-frame (10 ms) blocks; larger jumps at ~1020 s (+210 ms),
  ~1050 s (+80 ms), ~1501 s (+150 ms), ~1651 s (+200 ms) coincide with step
  maxima 59.06 / 60.31 ms; first underrun at t=480 s, before the operator
  clicks; no underrun at the role-change times (counter 18,720 from t=1080 to
  1321 s); step p50 29.99 before switch -> 30.09 after.
  **Verdict: accepted by the user (2026-12-21)** - all features work in a real
  30-minute session (prompt switch, live role clicks). The run was on the
  user's working machine (the user was working during it), so it is not a
  quiet benchmark and is not comparable to the Stage C b4 numbers (0
  underruns, p50 28.06): the 780 ms of underruns under recording + desktop
  load were expected there and are not a defect. Step times unchanged across
  the prompt/role switches, clocks constant. Buffer 3 was worse in 4 of the 5
  b3 probe/session runs, so 4 stays the default. A quiet 30-minute v0.2
  measurement is optional (only if a benchmark number is wanted).
- **Role mapping verified (2026-12-21)** after the user heard a rhythmic
  guitar on `bass+drums`: upstream `magenta/magenta-realtime@2adbefaa`
  `magenta_rt/config.py` has `# Target role. 0=bass, 1=drums, 2=other,
  3=bass+drums, 4=bass+other, 5=drums+other, 6=bass+drums+other` and
  `ROLE_NAMES = ('bass', 'drums', 'other', 'bass+drums', 'bass+other',
  'drums+other', 'bass+drums+other')` ("order baked into ... checkpoints");
  our `mrt3.py`/`config.py` list and `build_conditioning`
  (index + offset 7, None -> -1 mask) are identical. No bug: `other` is a
  catch-all for non-bass/drums instruments, role guidance is soft (cfg 3.6),
  and the prompt had been switched to `driving rock drums` at 900 s, which
  invites guitar. To check bleed use role `drums` with a neutral prompt.

### 10.3. Decisions and pitfalls added

- **Buffer default stays 4 frames in v0.2.0** (APP_PLAN decision #4 revised).
  The v0.1 Stage C b3 30-min run (greedy, quiet machine) was clean, but b3
  probes in the v0.2 app underran in 4 of 5 runs (480-3,840 frames) while b4
  was clean in every run. `top_k=30` vs greedy is not the cause (A/B above).
  Buffer 3 remains selectable with a warning label.
- **Seed bug**: `RealtimeEngine.reset()` called `torch.manual_seed(0)`,
  overriding `self.seed` at every `reset()` (capture and every `LiveSession.start()`).
  Fixed to `torch.manual_seed(self.seed)`; the GUI calls `engine.reseed()` per
  Start. CLI benchmark keeps `top_k=1, seed=0`; `--seed N` now reproduces.
- `eng.tokens` has shape `(1, 12)` - `.reshape(-1)` before comparing.
- `eng.eng.set_controls(...)` needs `eng.eng._refresh()` if you bypass
  `set_style`/`set_role` (engine wrapper methods already do this).
- Prompt encoding is pure CPU and takes ~0.5-0.9 s; always call it from a
  background thread (GUI `_prompt_worker`) and return via the queue
  (`prompt_done`). The first use loads the TFLite interpreters.
- GPU validation must run alone: batch/verification copies, test scripts and
  GUI lifecycle tests running concurrently pushed step p50 to 35-37 ms and
  produced underruns (e.g. lifecycle at 11:37-11:38 before the quiet rerun).
  Redirected stdout on this machine is cp1251 for device names: write results
  with `encoding="utf-8"` (`results_gui_stage_f_weights_folder.json` was
  resaved as UTF-8 after a cp1251 write).
- **Repository (2026-12-22)**: `origin` is
  `https://github.com/neuronauticus/mrt3-a2a-win.git` (public); the
  `neuronauticus` GitHub login is stored in the Windows credential manager
  (token `gho_...`, scopes gist/repo/workflow). Every commit is authored and
  committed by `neuronauticus <371145225+neuronauticus@users.noreply.github.com>`;
  annotated tags `v0.1.0`, `v0.2.0`, `v0.2.1` are tagged by `neuronauticus`
  with their dates; GitHub API confirms author/committer `neuronauticus` for
  every commit.
- **v0.2.1 (2026-12-22)**: version bumped to `0.2.1` (`host/config.py`,
  `pyproject.toml`). Donations: `DONATE.md`, `.github/FUNDING.yml` (`custom`:
  Boosty link), README "Donations" section, About dialog shows repo URL +
  Boosty + BTC + ETH, new `Donate` button opens Boosty in the browser,
  `_show_text` dialogs (About/Doctor) got a `Copy` button so wallet addresses
  can be copied. README split per the user's request (2026-12-22): README now
  only has the project description, short results, installation, GUI controls,
  donations, links to the original
  [magenta/magenta-realtime](https://github.com/magenta/magenta-realtime);
  detailed measurements, Stage C/Stage F validation, buffer probes, probe/CLI
  workflow and layout moved to `VALIDATION.md`. Author's donation details
  ("for now, review later"): Boosty <https://boosty.to/neuronaut/donate>, BTC
  (native SegWit) `bc1qvzrkj9zylr8exxy58twm7vjkytgk64kt0r84rj`, ETH/ERC-20
  `0x4631389441E6cf71048bEFb28BB8D4EA92B1a955`. The ignored `dist/` portable
  folder was built for 0.2.0 and must be rebuilt (`python -m host.portable`)
  to show 0.2.1 / the new About text. Author metadata: `NOTICE` is
  `Copyright 2026 neuronauticus`, `pyproject.toml` author is `neuronauticus
  <371145225+neuronauticus@users.noreply.github.com>`. Docs, logs and results
  JSON use `%USERPROFILE%\...` for the local user folder.
- **Launchers on this machine (2026-12-27)**: the validated environment is
  `%USERPROFILE%\Documents\Default Project\mrt3-probe-cu130\.venv`
  (torch 2.14.1+cu130, torchao, sounddevice, ai-edge-litert). The repo's old
  `.venv` (torch 2.11.0+cu128, no torchao/sounddevice/ai-edge-litert) is stale:
  `findpy.cmd` picks `.venv-cu130` first, then `.venv`, so running a launcher
  with only `.venv` present fails the doctor checks. `.venv-cu130` inside the
  repo is a directory junction to the validated env (gitignored), so
  `doctor.cmd` reports READY and `start.cmd` uses the right runtime. If the
  junction is missing: `cmd /c mklink /J .venv-cu130 ..\mrt3-probe-cu130\.venv`
  (or run `install.cmd` to build a fresh `.venv-cu130`).
- **Commit identity**: local repo config is `neuronauticus
  <371145225+neuronauticus@users.noreply.github.com>` since 2026-12-21.
- **After v0.2.0 (requested 2026-12-21; P4 on 2026-12-22; planned in APP_PLAN
  "Planned after v0.2.0")**: P1 prompt library/editor (saved prompts list in
  `prompts.json`, add/rename/delete/apply); P2 VST3 feasibility (thin VST3
  plugin + sidecar Python/CUDA engine over shared memory, latency reported to
  host, 48 kHz resampling; not started); P3 donations - **done 2026-12-22
  (v0.2.1)**, see the v0.2.1 bullet above; P4 Colab notebook (feasibility,
  not started): the PyTorch/CUDA compute path is not Windows-specific, so an
  offline/file-to-file accompaniment notebook is theoretically possible on
  Colab's Linux (upload WAV -> render with prompt/role -> download), but not
  live (no audio device in the VM, network latency); free T4 (sm_75) cannot
  run the int4 op (`_weight_int4pack_mm` needs sm_80+) - bf16 fallback ~53
  ms/frame or paid L4/A100; ephemeral sessions and newer Python; details in
  APP_PLAN P4 / decision #16.
