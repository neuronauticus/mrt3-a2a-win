# Cable loopback: an honest measurement of the audio path latency

Guide to `python -m host.app latency`. It verifies the path physically rather
than on paper: a chirp goes to the DAC, comes back through a cable or air into
the ADC, and we measure how long that took.

## What it measures and what it does not

The end-to-end estimate in `live` is the sum of five parts:

```
end_to_end = in_wait + step + out_queue + 40 ms (algorithmic frame)
             + driver_in + driver_out
```

The cable test replaces **the driver pair** (`driver_in + driver_out`) with a
measured round trip on real hardware:

```
round trip = from the output callback that hands the chirp's block to
             PortAudio until the input callback that delivers the block
             containing the captured chirp
```

That interval contains the output buffering, the DAC -> cable -> ADC path, and
the input buffering (driver and PortAudio, on both sides). The model is not
involved: its time (`step`) and the queues (`in_wait`, `out_queue`) are measured
live by the host and stored in `results_host_live_*.json`.

## Hardware

1. **A 3.5 mm stereo jack-to-jack cable** (a regular AUX cable). Stereo is
   safer: the chirp goes to the left channel.
2. **Output and input on the same codec.** On this machine that is the onboard
   Realtek:
   - output: `Line Out` (green jack) or `Headphones`;
   - input: `Line In` (blue jack) or the microphone input (pink jack).
3. **The SADES USB headset cannot be used for the cable test**: it has no analog
   jacks, the driver and the microphone are inside. If the dongle does expose
   jacks, use them — then the measurement applies to the exact driver the host
   runs on.

## Wiring

```
Realtek Line Out (green) ──── AUX 3.5 mm ────> Realtek Line In (blue)
                                       or  ────> Realtek Mic In (pink)
```

The other option is `Headphones` -> `Line In`. The only requirement is that the
output and the input are **different** jacks of the same codec. An HDMI or
DisplayPort output will not work: there is no input counterpart.

The microphone jack has a preamp (more gain, easier to clip), the line input is
the cleaner choice when it is available.

## Windows settings (one time)

Control Panel -> Sound:

**Recording -> Line In (or the microphone) -> Properties**
- Levels: adjust so the measured input peak lands between -20 and -6 dBFS
  (the host prints `input peak ... dBFS`; 0.0 means clipping);
- Microphone Boost = 0 dB;
- Enhancements: turn everything off (noise suppression, AGC, echo cancellation)
  — the shared-mode capture path goes through the Windows audio engine, so APOs
  are in the loop;
- the "Listen" tab: off (otherwise you get a loop through the headphones).

**Playback -> Speakers -> Levels**: 20–30 %. The analog output is opened via
WDM-KS, which bypasses the Windows mixer, so the real output volume is set in
the Realtek Audio Console (Realtek HD Audio Manager), not here.

No need to enable exclusive mode manually — the host does it itself where the
API supports it.

## Devices on this machine (2026-12-19)

Realtek analog endpoints are visible **only through WDM-KS** for output (there
is no WASAPI speaker/line-out endpoint); the Windows "Realtek(R) Audio"
microphone is a WASAPI endpoint. Indices change after a reboot or a driver
update, so always list them first:

```powershell
$py = "%USERPROFILE%\Documents\Default Project\mrt3-probe-cu130\.venv\Scripts\python.exe"
$env:PYTHONPATH = "%USERPROFILE%\Documents\Default Project\mrt3-probe"

& $py -m host.app list --all
```

`list` without `--all` shows WASAPI only, and the analog inputs are not there.

| idx | device | role |
|---|---|---|
| 29 | Speakers (Realtek HD Audio output) [WDM-KS] | analog output |
| 30 | Line input (Realtek HD Audio Line input) [WDM-KS] | blue jack |
| 31 | Mic input (Realtek HD Audio Mic input) [WDM-KS] | pink jack |
| 32 | Headphones (Realtek HD Audio 2nd output) [WDM-KS] | output |
| 25 | Микрофон (Realtek(R) Audio) [WASAPI] | pink jack via the Windows engine |

Names work instead of indices (substring, case-insensitive), which is safer
against re-indexing.

### WASAPI microphone: always pass `--shared`

On 2026-12-19 the WASAPI microphone endpoint (25) was captured in both modes:

- **default (exclusive)**: the recording contained only unrelated noise bursts —
  no chirp at all (0–5 clicks, 240–640 ms, garbage) even with the cable
  connected;
- **`--shared`**: clean chirps, 10/10 clicks, z 26–28, std 0.0–0.6 ms.

So for `--in 25` (or the `Realtek(R) Audio` name) always add `--shared`. The
WDM-KS inputs (30, 31) do not use `WasapiSettings` and work without the flag.

## Running

Line input via WDM-KS (cleanest path, no Windows engine):

```powershell
& $py -m host.app latency --out 29 --in 30 --seconds 15
```

Microphone jack via the Realtek(R) Audio WASAPI endpoint:

```powershell
& $py -m host.app latency --out 29 --in 25 --seconds 15 --shared
```

Microphone jack via WDM-KS (`--in 31`) also works, but PortAudio/WDM-KS
delivers capture blocks one extra 10 ms block later (measured 30.1 ms
callback-to-callback vs 21.1 ms via WASAPI shared), so it is not the number to
compare with the live WASAPI session.

Other flags:

| flag | meaning |
|---|---|
| `--seconds` | duration, 15 s gives 15 chirps (one per second) |
| `--blocksize` | 480 (10 ms), the same as the host |
| `--rate` | 0 = 48 kHz, or the device rate if the driver cannot do 48 kHz |
| `--shared` | open WASAPI endpoints in shared mode (required for `--in 25`) |
| `--simulate-ms` | self-test without a cable (see below) |
| `--min-z` | detector threshold, 6.0 by default |
| `--min-peak` | minimum chirp amplitude, 0.005 (-46 dBFS) by default |
| `--max-jitter` | outlier filter, 10 ms by default |

Run it 2–3 times. With a cable the medians should agree within ~1 ms.

There is also a PowerShell wrapper (`.\host\loopback.ps1` defaults to `-Out 29
-In 25 -Seconds 15` and passes `--shared`; add `-Exclusive` to drop it, e.g. for
a WDM-KS input where it makes no difference). If PowerShell blocks scripts, run
`python -m host.app` directly as above or wrap with
`powershell -ExecutionPolicy Bypass -File ...`.

## Self-test without a cable

Before looking for a cable, make sure the tool itself works:

```powershell
& $py -m host.app latency --out 29 --in 25 --shared --seconds 5 --simulate-ms 100
```

The tool injects a copy of the chirp at exactly +100 ms into the recording.
Expected:

```
[latency] SELF-TEST: injected clicks at +100.0 ms
[latency] clicks 5/5 detected (best z ~28)
[latency] round trip, SELF-TEST sample index: ... median 100.0 ms ...
```

`median` must be **100.0 ms** (pure detector math). If it is not, the problem is
in the code or the environment, not in the cable.

## Reading the output

With a cable the output looks like this (final run on 2026-12-19, mic jack via
the WASAPI shared endpoint, level raised to -11.4 dBFS):

```
[latency] out=29:Speakers (Realtek HD Audio output) [Windows WDM-KS] -> in=25:Микрофон (Realtek(R) Audio) [Windows WASAPI] | 48000 Hz, block 480, in_ch 2
[latency] driver latency: out 10.7 + in 22.0 = 32.7 ms
[latency] input peak -11.4 dBFS, noise floor -77.8 dBFS, clicks 15/15 detected (best z 31.1)
[latency] dropped 0 outlier click(s) ...   <- printed only if there are any
[latency] round trip, app round trip (callback to callback): n=15 median 20.8 ms (mean 21.0, std 0.6, min 20.2, max 22.0)
[latency] raw sample-index median 1.4 ms (diagnostic only, biased by stream start offset)
[latency] measured vs driver sum: 20.8 vs 32.7 ms (-11.9)
```

Three consecutive 15-chirp runs with the same wiring:

| run | input peak | clicks | round trip median | mean | std | min | max | best z |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -11.0 dBFS | 15/15 | 21.6 ms | 21.8 | 0.8 | 20.3 | 23.1 | 31.2 |
| 2 | -16.9 dBFS | 15/15 | 21.3 ms | 21.3 | 0.6 | 20.3 | 22.2 | 31.8 |
| 3 | -11.4 dBFS | 15/15 | 20.8 ms | 21.0 | 0.6 | 20.2 | 22.0 | 31.1 |

The last run's JSON is in `results/results_host_loopback.json`; the summary of
all three is in `results/results_host_loopback_runs.json`.

- **round trip, app round trip (callback to callback)** — the answer. Onboard
  Realtek WDM-KS output → WASAPI shared microphone measures **20.8–21.6 ms**
  median. It replaces `driver_in + driver_out` (24.7 ms reported for the live
  SADES exclusive session, same ballpark).
- **raw sample-index median** — diagnostic only. It is the sample offset between
  the chirp's position in the output stream and in the input stream; it ignores
  the stream start offset and block buffering, so it is not a latency number.
- **measured vs driver sum** — informational. With a WASAPI *shared* input the
  reported input latency (22.0 ms) includes the Windows engine buffer, so the
  driver sum is larger than the measured callback-to-callback path; a negative
  difference (-11.9 ms) is expected there. With a WDM-KS input the reported
  latency is smaller than the real delivery delay, so it is positive. Judge by
  the clicks, `z` and `std`, not by this line.
- **best z** — how far the correlation peak stands above the noise (noise
  ~3–5, real chirp 15–60).
- **std** — below 1 ms with a cable. Above 5 ms means room noise/processing.
- **input peak** — healthy range -20…-6 dBFS. 0.0 means clipping (drop the mic
  level), below -46 dBFS falls under the default `--min-peak` (raise the level
  or, for a quick look, pass `--min-peak 0.0001`; the earlier quiet run at
  -71.7 dBFS still gave 10/10 with best z 27.8 and std 0.6).

The result is written to `results/results_host_loopback.json` (overwritten on
each run); the recording goes to `out/latency_rec.wav` (listen to it or open it
in Audacity).

### How the round trip is measured

Each callback stamps `time.perf_counter()` next to the sample position it
starts at. For every detected chirp the tool takes the output callback block
that contained it and the input callback block that delivered it back, and
subtracts the two wall-clock stamps. No audio-API timing fields are used: in
PortAudio v19.7.0 the WASAPI `inputBufferAdcTime` is computed as
`currentTime + pending` (pa_win_wasapi.c), which places the ADC clock about one
block ahead instead of behind; the old "aligned to absolute time" figure built
on it read 12.2 ms where the callback-to-callback path measured 21.1 ms.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `clicks 0/N`, `peak < -46 dBFS` | input too quiet (mic level low) | raise the input level in Windows Sound / Realtek panel; or `--min-peak 0.0001` for a quick check |
| `input peak 0.0 dBFS`, outliers, `std` large | clipping at the input | lower the mic level / output volume |
| exclusive WASAPI mic gives noise bursts, no chirp | exclusive capture on this endpoint does not deliver the ADC stream | add `--shared` |
| `peak` fine, `z ≈ 5` | the wrong output is playing (HDMI/monitor) | check `--out`, plug the cable into that jack |
| Realtek does not open | the device is busy (FxSound, browser, DAW) | close the holders and retry |
| large `std` | background music, speech, a fan near the mic | silence the background and retry |
| `overrun`/`xrun` in the log | the block is too small for WDM-KS | `--blocksize 960` |

The error `Blocking API not supported yet` means the stream was opened without a
callback (only WASAPI supports that). All streams in `host.app` are
callback-based, so this error does not occur here.

## What to do with the numbers

1. Commit `results/results_host_loopback.json` — it is the evidence.
2. Recompute the end-to-end latency for a live session:

```
e2e = in_wait + step + out_queue + 40 + loopback_round_trip
```

`in_wait`, `step`, `out_queue` come from `results_host_live_*.json`; `40` is the
model frame size; `loopback_round_trip` is the median from this test. The
`estimate` field in the live JSON uses the driver-reported
`driver_in + driver_out` — the cable number replaces exactly that pair.

3. Be honest about the caveat: the cable measures **Realtek**, while the live
   session ran on **SADES**. They agree in magnitude (both ~21–25 ms), but they
   are different drivers. If the SADES dongle has 3.5 mm jacks, wire the cable
   there and get the number for the actual working device.

## Limitations

- The model is not involved: this tests the driver and the analog path.
- WDM-KS bypasses the Windows mixer: the Windows volume sliders may have no
  effect on the analog output, adjust in the Realtek panel.
- The result has one-block granularity (10 ms at `--blocksize 480`) on the
  callback side; medians over 10–15 chirps are stable to ~1 ms.
- Do not enable "Listen to this device": it creates an acoustic loop and the
  chirps will stack up.
