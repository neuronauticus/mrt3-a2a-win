"""Reusable live A2A session shared by the CLI (`host.app live`) and the GUI.

The audio path is the verified benchmark host: WASAPI exclusive via PortAudio,
lock-free SPSC rings, one worker thread that paces on the output ring and feeds
one 40 ms frame per engine step (with the input-lag cap).  The GUI only polls
`snapshot()` from the Tk main loop; nothing here touches the audio callbacks.
"""
from __future__ import annotations

import queue
import threading
import time
from pathlib import Path

import numpy as np

from .audio_io import (CHANNELS, SAMPLE_RATE, LiveStream, NullBackend, StreamConfig,
                       device_label)
from .engine_rt import FRAME
from .metrics import SessionMetrics, write_json
from .rings import SampleRing

RING_SECONDS = 3.0
FRAME_MS = FRAME / SAMPLE_RATE * 1000.0     # 40.0 ms at 48 kHz
DEFAULT_MAX_IN_LAG_FRAMES = 3


class SessionError(RuntimeError):
    """A session could not start; the message is user-facing."""


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def boost_thread() -> None:
    """Raise the worker above the audio callback (but below realtime)."""
    try:
        import ctypes
        k32 = ctypes.WinDLL("kernel32")
        k32.SetThreadPriority(k32.GetCurrentThread(), 2)  # THREAD_PRIORITY_HIGHEST
    except Exception:
        pass


def estimate(res: dict, drv_in: float, drv_out: float) -> dict:
    """End-to-end latency estimate from a metrics summary.

    Conservative: samples already waiting on input + processing + output queue
    + one algorithmic frame (input lags output by 1 frame) + driver latencies.
    """
    step = res.get("steps", {}).get("p50", 0.0)
    in_f = res.get("in_fill_frames", {}).get("p50", 0.0)
    out_f = res.get("out_fill_frames", {}).get("p50", 0.0)
    in_wait = max(0.0, in_f - FRAME) / FRAME * FRAME_MS
    out_q = out_f / FRAME * FRAME_MS
    return {
        "step_p50_ms": step,
        "in_wait_ms": round(in_wait, 1),
        "out_queue_ms": round(out_q, 1),
        "algorithmic_ms": FRAME_MS,
        "driver_in_ms": drv_in,
        "driver_out_ms": drv_out,
        "end_to_end_ms": round(in_wait + step + out_q + FRAME_MS + drv_in + drv_out, 1),
    }


def _device_label_safe(dev) -> str:
    """device_label, but a device unplugged mid-session must not break stop()."""
    try:
        return device_label(dev)
    except Exception:
        return f"{dev} (unavailable)" if dev is not None else "default"


def friendly_error(exc: BaseException) -> str:
    """Add an actionable hint to a session/audio/engine error message."""
    if isinstance(exc, SessionError):
        msg = str(exc)
    else:
        msg = f"{type(exc).__name__}: {exc}"
    low = str(exc).lower()
    hints = []
    if any(k in low for k in ("busy", "unavailable", "in use", "in use by",
                              "exclusive", "device unavailable")):
        hints.append("The device is busy, held in exclusive mode by another app, "
                     "or unplugged. Close other audio apps, press Refresh or pick "
                     "another endpoint.")
    elif "invalid device" in low or "device not found" in low or "no such device" in low:
        hints.append("The device disappeared; press Refresh and select it again.")
    elif "invalid sample rate" in low or "0x88890008" in low or "not supported" in low:
        hints.append("This endpoint refused the 48 kHz stereo exclusive format; "
                     "pick another output/input or enable a 48 kHz format in "
                     "Windows Sound settings.")
    elif "out of memory" in low or "cuda" in low and "alloc" in low:
        hints.append("GPU memory ran out: close other GPU apps and run Doctor.")
    if hints:
        msg = f"{msg}\n{hints[0]}"
    return msg


# --------------------------------------------------------------------------
# output recording (worker never writes files)
# --------------------------------------------------------------------------
class FrameRecorder:
    """Writes float32 stereo frames to a WAV file on a background thread.

    `put(frame)` is called from the worker with an owned copy; the queue is
    bounded so a slow disk can never block the worker - extra frames are
    dropped and counted in `dropped`.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._q: queue.Queue = queue.Queue(maxsize=256)
        self.frames = 0
        self.dropped = 0
        self.error: str | None = None
        self._th = threading.Thread(target=self._run, name="mrt3-recorder", daemon=True)
        self._th.start()

    def put(self, frame: np.ndarray) -> None:
        try:
            self._q.put_nowait(frame)
        except queue.Full:
            self.dropped += 1

    def _run(self) -> None:
        try:
            import soundfile as sf
            with sf.SoundFile(str(self.path), "w", samplerate=SAMPLE_RATE,
                              channels=CHANNELS, format="WAV", subtype="FLOAT") as f:
                while True:
                    item = self._q.get()
                    if item is None:
                        break
                    f.write(item)
                    self.frames += 1
        except Exception as e:  # disk full, permissions, ...
            self.error = f"{type(e).__name__}: {e}"

    def close(self, timeout: float = 10.0) -> None:
        deadline = time.perf_counter() + timeout
        while self._th.is_alive() and time.perf_counter() < deadline:
            try:
                self._q.put(None, timeout=0.2)
                break
            except queue.Full:
                pass
        self._th.join(timeout=max(0.1, deadline - time.perf_counter()))


# --------------------------------------------------------------------------
# worker
# --------------------------------------------------------------------------
def worker_loop(engine, in_ring, out_ring, metrics, target_frames, stop_evt,
                max_in_lag_frames: int = DEFAULT_MAX_IN_LAG_FRAMES,
                debug_stall_ms: float = 0.0, feed_src=None, recorder=None,
                on_error=None) -> None:
    boost_thread()
    frame = np.zeros((FRAME, CHANNELS), np.float32)
    src_pos = 0
    stall_at = (time.perf_counter() + 2.0) if debug_stall_ms > 0 else None
    try:
        while not stop_evt.is_set():
            if stall_at is not None and time.perf_counter() >= stall_at:
                time.sleep(debug_stall_ms / 1e3)
                stall_at = None
            if out_ring.available() >= target_frames * FRAME:
                time.sleep(0.0005)
                continue
            # Input latency is a random walk: a stall can leave the microphone
            # ring with hundreds of ms of old audio, and the output pacing alone
            # never drains it (average input and output rates are both 48 kHz).
            # Drop whole old frames above the high-water mark to bound end-to-end
            # latency; counted in metrics.in_drop_frames and reported in the JSON.
            if max_in_lag_frames > 0:
                avail = in_ring.available()
                if avail > max_in_lag_frames * FRAME:
                    drop = ((avail - FRAME) // FRAME) * FRAME
                    metrics.in_drop_frames += in_ring.discard_oldest(drop)
            if in_ring.available() < FRAME and feed_src is not None:
                end = src_pos + FRAME
                if end <= feed_src.shape[0]:
                    block = feed_src[src_pos:end]
                else:
                    block = np.concatenate([feed_src[src_pos:],
                                            feed_src[:end - feed_src.shape[0]]])
                src_pos = end % feed_src.shape[0]
                in_ring.write(block)
            if not in_ring.read_frame(frame):
                time.sleep(0.0005)
                continue
            in_before = in_ring.available() + 1
            out_before = out_ring.available()
            out, ms = engine.step_timed(frame)
            out_ring.write(out)
            if recorder is not None:
                recorder.put(out.copy())    # engine reuses its output buffer
            metrics.add_step(ms, in_before, out_before)
    except Exception as e:           # engine/CUDA failure: surface, never hang
        if on_error is not None:
            on_error(e)


# --------------------------------------------------------------------------
# session
# --------------------------------------------------------------------------
class LiveSession:
    """One Start..Stop run of the live pipeline on an already loaded engine.

    The engine is created once by the caller and reused across sessions; each
    `start()` resets the engine state and allocates fresh rings and metrics.
    """

    def __init__(self, engine, out_dev=None, in_dev=None, *, mode: str | None = None,
                 blocksize: int = 480, buffer_frames: int = 4,
                 max_in_lag_frames: int = DEFAULT_MAX_IN_LAG_FRAMES,
                 record_path=None, input_source: np.ndarray | None = None,
                 null: bool = False, exclusive: bool = True, prime: int | None = None,
                 debug_stall_ms: float = 0.0):
        self.engine = engine
        self.mode = mode or getattr(engine, "mode", "lowlatency")
        self.out_dev = out_dev
        self.in_dev = in_dev
        self.blocksize = int(blocksize)
        self.buffer_frames = int(buffer_frames)
        self.max_in_lag_frames = int(max_in_lag_frames)
        self.record_path = Path(record_path) if record_path else None
        self.input_source = input_source
        self.null = bool(null)
        self.exclusive = bool(exclusive)
        self.prime = prime
        self.debug_stall_ms = float(debug_stall_ms)

        self.status = "idle"            # idle | running | stopped | error
        self.error: str | None = None
        self.last_result: dict | None = None
        self.primed_frames = 0
        self._drv = (0.0, 0.0)
        self._backend = None
        self._stop_evt: threading.Event | None = None
        self._th: threading.Thread | None = None
        self._recorder: FrameRecorder | None = None
        self._metrics: SessionMetrics | None = None
        self._in_ring = None
        self._out_ring = None
        self._t_start: float | None = None
        self._mark_timer: threading.Timer | None = None
        self._vram_start: dict | None = None
        self._last_n = -1
        self._last_n_t = 0.0

    # ---- lifecycle -------------------------------------------------------
    def _worker_failed(self, exc: BaseException) -> None:
        self.error = friendly_error(exc)
        self.status = "error"

    def start(self) -> None:
        if self._backend is not None or (self._th is not None and self._th.is_alive()):
            raise SessionError("session is already running")
        self.error = None
        self.last_result = None
        self._drv = (0.0, 0.0)
        engine = self.engine
        in_ring = SampleRing(int(RING_SECONDS * SAMPLE_RATE))
        out_ring = SampleRing(int(RING_SECONDS * SAMPLE_RATE))
        metrics = SessionMetrics()
        self._in_ring, self._out_ring, self._metrics = in_ring, out_ring, metrics
        try:
            engine.reset()
            self._vram_start = engine.vram
            if self.null:
                backend = NullBackend(
                    in_ring, out_ring, metrics, blocksize=self.blocksize,
                    input_source=self.input_source if self.in_dev is None else None)
            else:
                cfg = StreamConfig(out_device=self.out_dev, in_device=self.in_dev,
                                   blocksize=self.blocksize, exclusive=self.exclusive)
                backend = LiveStream(cfg, in_ring, out_ring, metrics)
            stop_evt = threading.Event()
            feed_src = (self.input_source if (self.input_source is not None
                                              and self.in_dev is None and not self.null)
                        else None)
            recorder = FrameRecorder(self.record_path) if self.record_path else None
            self._backend, self._stop_evt, self._recorder = backend, stop_evt, recorder

            # Prime the output queue before playback starts: without this the
            # queue depth is set by (40 ms - step time) and jitter eats it.
            prime = self.prime if (self.prime is not None and self.prime >= 0) else self.buffer_frames
            self.primed_frames = 0
            if prime:
                silence = np.zeros((FRAME, CHANNELS), np.float32)
                for _ in range(prime):
                    y, _ms = engine.step_timed(silence)
                    out_ring.write(y)
                    if recorder is not None:
                        recorder.put(y.copy())
                    self.primed_frames += 1

            backend.start()
            self._drv = tuple(float(x) for x in backend.latency_ms())
            th = threading.Thread(
                target=worker_loop, name="mrt3-worker", daemon=True,
                args=(engine, in_ring, out_ring, metrics, self.buffer_frames, stop_evt),
                kwargs=dict(max_in_lag_frames=self.max_in_lag_frames,
                            debug_stall_ms=self.debug_stall_ms, feed_src=feed_src,
                            recorder=recorder, on_error=self._worker_failed))
            self._th = th
            self._t_start = time.perf_counter()
            th.start()
            # ignore startup xruns: counters are reported from t = 1.0 s
            self._mark_timer = threading.Timer(1.0, metrics.mark)
            self._mark_timer.daemon = True
            self._mark_timer.start()
            self._last_n = -1
            self._last_n_t = time.perf_counter()
            self.status = "running"
        except Exception as e:
            self._cleanup_failed_start()
            self.status = "error"
            self.error = friendly_error(e)
            raise SessionError(self.error) from e

    def _cleanup_failed_start(self) -> None:
        if self._stop_evt is not None:
            self._stop_evt.set()
        if self._mark_timer is not None:
            self._mark_timer.cancel()
            self._mark_timer = None
        if self._backend is not None:
            try:
                self._backend.stop()
            except Exception:
                pass
        if self._recorder is not None:
            try:
                self._recorder.close()
            except Exception:
                pass
            self._recorder = None
        self._backend = None
        self._th = None
        self._stop_evt = None

    def stop(self) -> dict | None:
        """Stop audio and the worker, close the recorder, return the summary."""
        if self._metrics is None and self._backend is None and self._recorder is None:
            return None
        if self._mark_timer is not None:
            self._mark_timer.cancel()
            self._mark_timer = None
        if self._stop_evt is not None:
            self._stop_evt.set()
        th = self._th
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=3.0)
        cpu = 0.0
        backend = self._backend
        if backend is not None:
            try:
                cpu = float(backend.cpu_load())
            except Exception:
                cpu = 0.0
            try:
                backend.stop()
            except Exception:
                pass
        metrics = self._metrics
        res: dict = metrics.summary() if metrics is not None else {}
        engine = self.engine
        if engine is not None:
            try:
                res["vram_start"] = self._vram_start
                res["vram_end"] = engine.vram
            except Exception:
                pass
        drv_in, drv_out = self._drv
        res["estimate"] = estimate(res, drv_in, drv_out)
        res["devices"] = {"out": _device_label_safe(self.out_dev),
                          "in": _device_label_safe(self.in_dev)}
        res["mode"] = self.mode
        res["blocksize"] = self.blocksize
        res["buffer_frames"] = self.buffer_frames
        res["cpu_load_pct"] = round(100 * cpu, 1)
        res["max_in_lag_frames"] = self.max_in_lag_frames
        rec = self._recorder
        if rec is not None:
            rec.close()
            res["recording"] = {
                "wav": str(rec.path),
                "frames": rec.frames,
                "seconds": round(rec.frames * FRAME / SAMPLE_RATE, 2),
                "dropped_frames": rec.dropped,
                "error": rec.error,
            }
        self.last_result = res
        self._backend = None
        self._stop_evt = None
        self._th = None
        self._recorder = None
        self._metrics = None
        self._t_start = None
        if self.error is None:
            self.status = "stopped"
        else:
            self.status = "error"
        return res

    # ---- monitoring (GUI main thread only) -------------------------------
    @property
    def running(self) -> bool:
        return self._backend is not None and self.status in ("running", "error")

    @property
    def driver_latency(self) -> tuple[float, float]:
        """Driver latency (input ms, output ms) of the running stream."""
        return self._drv

    def snapshot(self, stalled_after: float = 3.0) -> dict:
        """Cheap poll: metrics summary, estimate and health for the status panel."""
        metrics = self._metrics
        now = time.perf_counter()
        out: dict = {"status": self.status, "error": self.error,
                     "elapsed_s": round(now - self._t_start, 1) if self._t_start else 0.0,
                     "stalled": False, "stalled_s": 0.0}
        if metrics is not None:
            s = metrics.summary()
            out.update(s)
            out["estimate"] = estimate(s, *self._drv)
            if metrics.n != self._last_n:
                self._last_n = metrics.n
                self._last_n_t = now
            since = now - self._last_n_t
            out["stalled_s"] = round(since, 1)
            out["stalled"] = bool(self.status == "running" and since > stalled_after)
        try:
            v = self.engine.vram
            out["vram"] = v
        except Exception:
            out["vram"] = None
        return out


def save_session(res: dict, directory, stamp: str) -> Path:
    """Write the session JSON (same schema as results_host_live_*) to directory."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{stamp}.json"
    write_json(path, res)
    return path
