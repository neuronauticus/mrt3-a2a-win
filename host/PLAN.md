# Windows host for MRT3 A2A: plan and status

Date: 2026-12-10. Based on `HANDOFF.md` (section 6); the report is `REPORT.md`.

## 1. Goal

A minimal but real Windows host: a real audio driver, ring buffers, a dedicated
audio thread, measurement of end-to-end latency and underruns. No GUI, no
packaging — prove that the model lives in real time on a live driver.

## 2. Architecture (implemented)

```
WASAPI exclusive / shared (PortAudio)        48 kHz, stereo, float32, block 480 (10 ms)
  input callback (MMCSS "Pro Audio")         separate InputStream
    └─ writes input to SampleRing (drop-oldest, SPSC, lock-free; mono→stereo)
  output callback (MMCSS "Pro Audio")        separate OutputStream
    └─ reads output from SampleRing (shortfall → zeros + underrun counter)
                    ▲
                    ▼
  worker thread (THREAD_PRIORITY_HIGHEST)
    ├─ waits for a 1920-sample frame, keeps ~N frames of output queue
    ├─ RealtimeEngine.step(): one CUDA graph (enc+cond+LM+dec), one replay
    └─ 15 KB pinned H2D + 15 KB pinned D2H + event wait
```

Important: input and output are opened as **two independent streams**, not as a
duplex pair. A duplex `sd.Stream` on this endpoint pair reported 24/34 ms and
coupled the callbacks; separate streams give 12.0/12.7 ms and decouple the
schedulers.

Files:

| File | What it does |
|---|---|
| `engine_rt.py` | one CUDA graph for all three stages; GPU ring for the encoder window (shift inside the graph), no per-frame numpy |
| `rings.py` | lock-free, allocation-free SPSC ring; `write_mono_drop_oldest` for the microphone |
| `audio_io.py` | WASAPI/ASIO through PortAudio, MMCSS, separate input/output, null backend |
| `metrics.py` | p50/p95/p99/max step, ring fill, underrun/overrun/xrun; `mark()` — a window that ignores startup |
| `app.py` | CLI: `list`, `render`, `live`, `latency`; primes the queue before start |
| `verify_exact.py` | bit-exactness proof and a measurement without audio |

## 3. Step 6.5.1 — the proof

`python -m host.verify_exact --frames 300 --warm 100`, 200 measured frames:

| Run | p50 | p95 | p99 | max |
|---|---:|---:|---:|---:|
| clean, 2026-12-09 (no background load) | 33.35 | 33.83 | 34.35 | 36.70 |
| rerun, 2026-12-10 (HWiNFO64 + Telegram in the background) | 39.11 | 44.42 | 46.38 | 46.67 |

The rerun was made to refresh `tokens_frames_equal_pct` after the `m` shadowing
fix:

- audio: **maxdiff 0.0**, rel 0.0 (300 frames, bit-exact);
- tokens: **100%** match (all 12 codebooks, all frames);
- reference `audio/out_int4_allgraph.wav`: maxdiff 3.05e-05 = exactly 1 LSB PCM16;
- VRAM 6.48 GB allocated / 6.95 peak reserved.

The p50 spread 33→39 ms is background CPU load and GPU clocks, not a code
change: the exactness metrics are identical in both runs. The clean run remains
the reference; on a noisy machine, quote the range.

## 4. Live driver

Device: `22: SADES Dazzle [Windows WASAPI]`, exclusive, 48 kHz stereo,
block 480 (10 ms). 30 seconds per run, 770+ steps. The machine is **noisy**
(HWiNFO64, Telegram, browsers in the background) — visible in the tails.

| Mode | input | queue | p50 | p95 | p99 | max | underrun in 30 s |
|---|---|---|---|---:|---:|---:|---:|---:|
| quality | wav | 2 | 35.66 | 41.75 | 44.90 | 53.22 | 960 samples (20 ms) |
| quality | wav | 3 | 37.38 | 42.16 | 52.23 | 65.97 | 7200 (150 ms) |
| quality | wav | 4 | 38.88 | 46.57 | 54.66 | 59.72 | 30720 (640 ms) |
| lowlatency | wav | 2 | 32.35 | 35.42 | 38.67 | 60.30 | 2400 (50 ms) |
| lowlatency | wav | 3 | 32.14 | 33.63 | 36.18 | 44.89 | **0** |
| lowlatency | wav | 3 (after refactor) | 30.22 | 33.74 | 43.89 | 48.48 | **0** |
| lowlatency | mic | 3 (duplex) | 29.88 | 33.46 | 44.60 | 50.67 | 1440 (30 ms, once) |
| **lowlatency** | **mic** | **4 (separate streams)** | **30.19** | **34.55** | **41.97** | **46.44** | **0 / 0 overrun** |
| **lowlatency, 30 min** | **mic** | **4 (separate streams)** | **27.49** | **28.10** | **29.32** | **30.43** | **0 / 0 overrun / 0 xrun** |

Driver (exclusive, block 480, separate streams): input **12.0 ms**,
output **12.7 ms**. The duplex stream before the refactor reported 24/34 ms —
which is why it was replaced.

The SADES headset cannot be used for loopback (no analog jacks). The cable
test ran on the onboard Realtek (2026-12-19): 3.5 mm AUX from Line Out to the
mic jack, output `29: Speakers (Realtek HD Audio output) [WDM-KS]` (driver
10.7 ms), input `25: Микрофон (Realtek(R) Audio) [WASAPI]` opened `--shared`
(reported 22.0 ms; exclusive capture on that endpoint returned only noise
bursts and no chirp). The harness sends an 8 ms chirp 2→10 kHz and detects it
with a normalized matched filter; the round trip is measured with
`perf_counter()` from the output callback that hands over the chirp block to
the input callback that delivers it back (the PortAudio v19.7.0 WASAPI
`inputBufferAdcTime` is `currentTime + pending` and unusable for timing).

Three runs of 15 chirps: median **21.6 / 21.3 / 20.8 ms**, mean 20.97–21.8,
std 0.6-0.8, 15/15 detected, best z 31-32, input peak -11…-17 dBFS
(`results/results_host_loopback.json` last run, summary
`results/results_host_loopback_runs.json`; self-test `--simulate-ms 100`
still gives exactly 100.0 ms). Wiring and reading the numbers —
`host/LOOPBACK.md`.

### End-to-end latency

File→output, lowlatency, queue of 3 frames:

```
frame processing           30.2 ms
+ output queue (2.75×40)  110.0 ms
+ the model's own delay
  (1 frame)                40.0 ms
+ output driver            12.7 ms
=                         192.9 ms
```

Microphone→output, lowlatency, prime 4 (30-second run):

```
frame processing           30.2 ms
+ in_wait                   0.0 ms
+ output queue (2×40)      80.0 ms
+ model (1 frame)          40.0 ms
+ measured audio path      20.8 ms   (cable loopback 20.8-21.6 ms, Realtek)
=                         171.0 ms
(174.9 ms if quoted with the reported SADES pair 12.0 + 12.7 = 24.7 ms)
```

Microphone→output, lowlatency, queue 4, **30-minute steady state**:

```
frame processing           27.5 ms
+ in_wait                   0.0 ms
+ output queue (3.75×40)  150.0 ms
+ model (1 frame)          40.0 ms
+ driver pair              24.7 ms   (12.0 in + 12.7 out)
=                         242.2 ms
```

Caveat: the loopback measured the Realtek path (WDM-KS out + WASAPI shared
mic), while the live session ran on SADES (WASAPI exclusive) - same magnitude,
different driver.

With file input the output queue really reaches `--buffer-frames` (the producer
is faster than real time). With a live microphone the queue starts around
`prime` minus what the driver takes at open (~2 frames, 80 ms), but the
input-lag cap changes the steady state: every time old mic audio is discarded
the worker runs slightly ahead, so over 30 minutes the output ring climbs to its
gate `buffer_frames × 40 ms` (3.75 frames = 150 ms) and stays there. The
30-second runs never reach it, which is why they read 171 ms and the 30-minute
run reads 242 ms. `--buffer-frames 3` moves the gate to ~110 ms (e2e ~200 ms)
with ~90 ms of slack against a 30.4 ms worst frame. The cap itself discarded
240 ms of mic audio in 30 minutes (6 frames, 0.013%) and kept the input backlog
at 30 ms median / 80 ms max instead of the unbounded random walk.

## 5. Conclusions

1. **The host works**: WASAPI exclusive, MMCSS, SPSC rings, 30-second and
   30-minute sessions, measured underruns, zero allocations in the callback.
2. **Bit-exactness is preserved**: 0.0 maxdiff, 100% tokens.
3. **Low-latency mode is the working configuration**: 30.2/33.7 ms (wav) and
   30.2/34.6 ms (mic) in 30 s; **27.5/28.1 ms p50/p95 over 30 min with
   0 underruns/overruns/xruns**, worst frame 30.4 ms, ~10-12 ms of headroom.
   The steady-state e2e is 242 ms, of which 150 ms is the deliberate 4-frame
   output queue.
4. **Quality mode is marginal on this machine**: headless 33.4 ms, but with a
   live driver and background load p50 is 36–39 ms, p95 above 40. The cause is
   not the model but the GIL/scheduler: every 10-ms PortAudio callback enters
   Python.
5. **Priming is mandatory**: without prefill the output queue does not build up
   and the first jitter causes an underrun.
6. Block 960 (20 ms) is **worse**: p95 60 ms, 1.2 s of underrun. 480 is optimal.
7. **Separate streams, not duplex**: lower reported latency and less coupling
   between callbacks.

## 6. Next

1. ~~**Cable loopback**~~ → done 2026-12-19: 20.8-21.6 ms round trip, 15/15
   chirps on Realtek.
2. ~~**30-60 minute session + thermal throttling + VRAM growth**~~ → done
   2026-12-19: 30 min quiet, 0 underruns/overruns/xruns, VRAM flat 6.52/6.89 GB,
   GPU peak 64 °C / 90 W; input lag capped at 3 frames (240 ms dropped total).
   Also needs a quiet machine: a concurrent browser/install run gave 590 ms of
   underrun.
3. **Remove Python from the audio path**: a C++/Rust host or a C extension for
   the rings; this removes the GIL jitter and brings quality mode back into
   budget.
4. **Adaptive queue**: minimum 2 frames, grow on an actual underrun.
5. **UI/packaging**: Pinokio launcher, device selection, underrun indicator.
6. **Fusion/compile for the LM** (~20–26 ms of 30) — the only remaining lever
   inside the model.
