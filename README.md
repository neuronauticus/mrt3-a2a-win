# MRT3 A2A on Windows
![GUI screenshot](assets/GUI.png)

Real-time audio-to-audio accompaniment for Windows: play or sing into a
microphone and Magenta RealTime 3 adds the accompaniment (bass, drums and other
instruments) live, on a consumer NVIDIA GPU.

This repository is a PyTorch/CUDA port of
[Magenta RealTime 3](https://github.com/magenta/magenta-realtime) (the original
project by Google Magenta). The model weights are published by the community on
Hugging Face as
[`magenta-community/magenta-realtime-3`](https://huggingface.co/magenta-community/magenta-realtime-3).

The port runs in real time on an RTX 4060 Ti 16 GB: W4A16 weight quantization
(`_weight_int4pack_mm`, group size 32) plus CUDA graphs on all three stages
(encoder / LM / decoder), a WASAPI exclusive Windows audio host and a Tkinter
desktop app. No launcher ecosystem, no admin rights, no Pinokio.

Repository: <https://github.com/neuronauticus/mrt3-a2a-win>

## What it does

- **Live accompaniment** - the model listens to the microphone (or a WAV file)
  and generates a stereo backing track in 40 ms frames, 25 frames per second.
- **Style prompt** - a short text description (`lo-fi hip hop with warm piano`)
  is encoded by MusicCoCa into 12 style tokens and applied at Start or live
  while playing.
- **Role** - choose what the model adds: bass, drums, other, or a combination
  (default bass+drums).
- **Sampler** - recommended `top_k=30` sampling with a fresh random seed per
  session, shown in the status line and saved in the session JSON.
- **Desktop app** - device pickers, model folder picker, pre-flight Doctor,
  live status, WAV recording and session logs.

## Results

Measured on an RTX 4060 Ti 16 GB (Windows, 48 kHz WASAPI exclusive):

| Metric | Result |
|---|---|
| Engine step time, quality mode | 34 ms p50 per 40 ms frame |
| Engine step time, low-latency mode | 28 ms p50 per 40 ms frame |
| 30-minute quiet host session (mic→output, queue 4) | 0 underruns/overruns, p50 27.5 ms, p95 28.1 ms, VRAM flat |
| 30-minute quiet GUI session (Stage C, queue 4) | 0 underruns/overruns, p50 28.06 ms, p95 29.45 ms, VRAM flat |
| End-to-end latency, microphone | 242 ms steady state (150 ms of it is the 4-frame output queue) |
| int4 vs bf16 quality | top-1 83.7%, y-cos 0.9962 (big int4); top-1 71.5%, KL 0.1087 (big+depth int4) |
| Quantized graphs vs eager | bit-exact over 300 frames (tokens 100%, audio maxdiff 0.0) |

A v0.2 30-minute working session (recording on, desktop use in parallel) ran
every feature and produced 780 ms of underruns in total (0.043% of the run).
Every measurement, the Stage C/Stage F runs and the buffer probes are in
[`VALIDATION.md`](VALIDATION.md); the full report is [`REPORT.md`](REPORT.md).

## Requirements

- Windows 10/11 x64.
- NVIDIA RTX GPU with at least 8 GB VRAM (about 6.6 GB used); the reference
  machine is an RTX 4060 Ti 16 GB. The CUDA runtime ships in the PyTorch
  wheels, so no CUDA toolkit install is needed.
- ~6 GB of free disk space for the model and style-prompt files (downloaded on
  first run; not included in the repository).
- 48 kHz audio output and microphone (WASAPI); a mono microphone is opened as
  one channel and duplicated to stereo.
- For the source install: Python 3.10 x64 with tkinter.

## Installation

### Portable build (recommended for users)

The portable folder contains a bundled CPython runtime and the pinned
packages, so no Python installation is needed.

1. Unpack the archive anywhere (a path with spaces is fine).
2. `doctor.cmd` - checks the GPU, CUDA, the int4 tensor-core op, the model
   files and WASAPI.
3. `start.cmd` - opens the window; the first Start offers to download the
   model files (5.4 GB) into `weights\` inside the folder.
4. Pick the output and input devices, type a style prompt, press Start.

Settings and sessions stay in `data\` next to the app (`portable.flag`).

### From source (developers)

From the repository folder:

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

Settings live in `%APPDATA%\mrt3-a2a\`; sessions are saved to
`%APPDATA%\mrt3-a2a\sessions\`.

## Using the app

- **Audio devices** - pick the output (speakers) and input (microphone) from
  the WASAPI 48 kHz endpoints listed by name; Refresh re-enumerates after a
  hot-plug. The choice is saved and restored on the next launch.
- **Model files folder** - shows the active folder. "Weights folder..." lets
  you browse or type another folder, verify it (size + sha256) and make it
  active, or download the missing files there.
- **Style prompt** - text field + Apply (or Enter) and a resolution spinbox
  (1-12 MusicCoCa tokens, default 4). The prompt applies at Start and live
  while playing; an empty prompt uses the built-in style preset.
- **Role** - bass, drums, other, bass+drums (default), bass+other, drums+other,
  bass+drums+other; changeable while playing. `other` is a catch-all for
  non-bass/non-drums instruments, and role guidance is soft, so a few traces
  of other instruments can appear with a suggestive prompt or input.
- **Sampler** - `top_k=30`, temperature 1.0, guidance 1.4 / 0.6 / 3.6 by
  default; a new random seed per session, shown in the status line.
- **Mode and queue** - low latency (default) or quality (experimental, not
  real-time on this GPU); output queue 4 frames (default, validated) or
  3 frames (about 40 ms less latency, may underrun).
- **Start / Stop** - the model loads on the first Start (~10-30 s, ~6.5 GB
  VRAM) and is reused for later runs; each Start picks a new seed.
- **Status** - elapsed time, step p50/p95/max, frames over 45 ms, underruns,
  overruns/xruns, dropped input, estimated end-to-end latency, queue fill,
  VRAM, seed.
- **Recording and sessions** - the record-output checkbox writes a WAV; every
  session writes a JSON (`sessions\YYYYMMDD_HHMMSS.json`) with the controls,
  events and measurements.
- **Doctor / Download model files / About** - pre-flight report, in-app
  download, and licenses, attribution and donation details.

The headless CLI (`python -m host.app live ...`) remains the benchmark driver;
see [`VALIDATION.md`](VALIDATION.md) for the probe and CLI workflow.

## Donations

If this project is useful to you, you can support its development:

- **Boosty** (cards, Telegram Stars): <https://boosty.to/neuronaut/donate>
- **Bitcoin (BTC, native SegWit)**: `bc1qvzrkj9zylr8exxy58twm7vjkytgk64kt0r84rj`
- **Ethereum (ETH, ERC-20 address)**: `0x4631389441E6cf71048bEFb28BB8D4EA92B1a955`

Check the network before sending: BTC only on the Bitcoin network, ETH/ERC-20
only on Ethereum. Details: [`DONATE.md`](DONATE.md).

## Documents

- [`VALIDATION.md`](VALIDATION.md) - all measurements, Stage C/Stage F runs,
  buffer probes, and the benchmark/development workflow.
- [`REPORT.md`](REPORT.md) - full report: methodology, quantization
  comparison, verdict.
- [`HANDOFF.md`](HANDOFF.md) - decisions, pitfalls and host results.
- [`host/PLAN.md`](host/PLAN.md) - host architecture and live measurements.
- [`host/LOOPBACK.md`](host/LOOPBACK.md) - cable loopback latency measurement.
- [`APP_PLAN.md`](APP_PLAN.md) - app plan, stages and open decisions.

## Licenses and attribution

- The code of this repository and the derived `code/mrt3_torch/` are
  **Apache-2.0** (see [`LICENSE`](LICENSE), [`NOTICE`](NOTICE)).
- Model weights are **CC-BY-4.0** and are not included in the repository.
- The project is not affiliated with Google or Magenta; the name "Magenta" is
  used only to indicate the origin of the model.
- Original project:
  [magenta/magenta-realtime](https://github.com/magenta/magenta-realtime).
