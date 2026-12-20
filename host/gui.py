"""Tkinter desktop window for the MRT3 A2A live host.

    python -m host.gui [--weights DIR] [--home DIR]

The window is a thin control/monitoring layer over the verified audio host
(`host/session.py`): it never runs DSP or file I/O on the Tk main thread
beyond short status polls every 250 ms.  Model loading, weight downloads and
Doctor checks run on background threads and report back through a queue.
"""
from __future__ import annotations

import argparse
import gc
import os
import queue
import threading
import time
from datetime import datetime

from .config import (APP_NAME, APP_VERSION, ROOT, app_home, load_config, save_config,
                     sessions_dir, weights_dir)

SAMPLE_RATE = 48000
BLOCKSIZE = 480
MAX_IN_LAG_FRAMES = 3
MODES = {
    "lowlatency": "Low latency (default)",
    "quality": "Quality (experimental)",
}
QUALITY_NOTE = (
    "Quality (experimental): the depth network stays in bf16 - about 33 ms per "
    "frame on an RTX 4060 Ti, which does not reliably fit the 40 ms realtime "
    "budget. Expect underruns; kept for experiments."
)


# --------------------------------------------------------------------------
# pure helpers (testable without a window)
# --------------------------------------------------------------------------
def enumerate_wasapi(sd):
    """WASAPI endpoints whose shared format is 48 kHz -> (outputs, inputs)."""
    outs, ins = [], []
    for idx, d in enumerate(sd.query_devices()):
        api = str(sd.query_hostapis(d["hostapi"])["name"])
        if "WASAPI" not in api:
            continue
        try:
            rate = int(round(float(d["default_samplerate"])))
        except (TypeError, ValueError, KeyError):
            continue
        if rate != SAMPLE_RATE:
            continue
        base = {"index": idx, "name": str(d["name"]), "hostapi": api}
        if int(d["max_output_channels"]) >= 1:
            outs.append(dict(base, channels=int(d["max_output_channels"])))
        if int(d["max_input_channels"]) >= 1:
            ins.append(dict(base, channels=int(d["max_input_channels"])))
    return outs, ins


def device_text(dev: dict) -> str:
    return f"{dev['name']}  [{dev['index']}]"


def device_ref(dev: dict) -> dict:
    return {"name": dev["name"], "hostapi": dev["hostapi"], "index": dev["index"]}


def choose_device(devices, saved, default_index):
    """saved (name+hostapi, then name) > SADES > system default > first."""
    if not devices:
        return None
    if isinstance(saved, dict) and saved.get("name"):
        name, api = saved["name"], saved.get("hostapi")
        for d in devices:
            if d["name"] == name and (api is None or d["hostapi"] == api):
                return d
        for d in devices:
            if d["name"] == name:
                return d
    for d in devices:
        if "sades" in d["name"].lower():
            return d
    if default_index is not None:
        for d in devices:
            if d["index"] == default_index:
                return d
    return devices[0]


def select_from(devices, text):
    for d in devices:
        if device_text(d) == text:
            return d
    return None


# --------------------------------------------------------------------------
# window
# --------------------------------------------------------------------------
class App:
    POLL_MS = 100
    STATUS_S = 0.25

    def __init__(self, root, weights=None):
        import tkinter as tk
        from tkinter import ttk

        self.tk, self.ttk = tk, ttk
        self.root = root
        self.weights_dir = weights_dir(weights)
        self.cfg = load_config()
        self.q: queue.Queue = queue.Queue()

        self.engine = None
        self.session = None
        self.session_stamp: str | None = None
        self.loading = False
        self.downloading = False
        self._pending = None
        self._closing = False
        self._devices_dirty = False
        self._last_status = 0.0
        self._outs: list[dict] = []
        self._ins: list[dict] = []

        self._build()
        self._apply_config_to_ui()
        self._refresh_devices(initial=True)
        self._set_state("Idle")
        self._update_buttons()

        from .setup import missing_weights
        missing = missing_weights(self.weights_dir)
        if missing:
            self._message(
                f"Model weights not found in {self.weights_dir} "
                f"({', '.join(missing)}). Click 'Download weights (4.9 GB)' to fetch "
                f"and verify them, then press Start.")

        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(self.POLL_MS, self._poll)

    # ---- layout ----------------------------------------------------------
    def _build(self) -> None:
        tk, ttk = self.tk, self.ttk
        root = self.root
        root.title(f"{APP_NAME} {APP_VERSION}")

        main = ttk.Frame(root, padding=12)
        main.grid(row=0, column=0, sticky="nsew")
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)

        ttk.Label(main, text=f"{APP_NAME} - live accompaniment",
                  font=("Segoe UI", 14, "bold")).grid(row=0, column=0, sticky="w")
        ttk.Label(main, text="Pick the microphone (input) and the speakers (output), "
                             "then press Start. WASAPI exclusive, 48 kHz, 40 ms frames."
                  ).grid(row=1, column=0, sticky="w", pady=(2, 10))

        # ---- devices -----------------------------------------------------
        dev = ttk.LabelFrame(main, text="Audio devices (WASAPI, 48 kHz)", padding=8)
        dev.grid(row=2, column=0, sticky="ew")
        dev.columnconfigure(1, weight=1)

        ttk.Label(dev, text="Output (speakers):").grid(row=0, column=0, sticky="w",
                                                       padx=(0, 6), pady=2)
        self.out_var = tk.StringVar()
        self.out_box = ttk.Combobox(dev, textvariable=self.out_var, state="readonly",
                                    width=60)
        self.out_box.grid(row=0, column=1, sticky="ew", pady=2)
        self.out_box.bind("<<ComboboxSelected>>", lambda e: self._on_device_selected())

        self.refresh_btn = ttk.Button(dev, text="Refresh", width=9,
                                      command=self._on_refresh)
        self.refresh_btn.grid(row=0, column=2, rowspan=3, sticky="ns", padx=(8, 0))

        ttk.Label(dev, text="Input (microphone):").grid(row=1, column=0, sticky="w",
                                                        padx=(0, 6), pady=2)
        self.in_var = tk.StringVar()
        self.in_box = ttk.Combobox(dev, textvariable=self.in_var, state="readonly",
                                   width=60)
        self.in_box.grid(row=1, column=1, sticky="ew", pady=2)
        self.in_box.bind("<<ComboboxSelected>>", lambda e: self._on_device_selected())

        self.in_note = ttk.Label(dev, text="", foreground="#555555")
        self.in_note.grid(row=2, column=0, columnspan=2, sticky="w", pady=(4, 0))

        # ---- session options --------------------------------------------
        opt = ttk.LabelFrame(main, text="Session", padding=8)
        opt.grid(row=3, column=0, sticky="ew", pady=(10, 0))
        opt.columnconfigure(0, weight=1)
        opt.columnconfigure(1, weight=1)

        mode_f = ttk.Frame(opt)
        mode_f.grid(row=0, column=0, sticky="nw")
        ttk.Label(mode_f, text="Engine mode").grid(row=0, column=0, sticky="w")
        self.mode_var = tk.StringVar(value="lowlatency")
        self.mode_btns = []
        for i, (val, text) in enumerate(MODES.items()):
            rb = ttk.Radiobutton(mode_f, text=text, value=val, variable=self.mode_var,
                                 command=self._on_setting_change)
            rb.grid(row=1 + i, column=0, sticky="w", pady=1)
            self.mode_btns.append(rb)

        buf_f = ttk.Frame(opt)
        buf_f.grid(row=0, column=1, sticky="nw", padx=(12, 0))
        ttk.Label(buf_f, text="Output queue").grid(row=0, column=0, sticky="w")
        self.buffer_var = tk.StringVar(value="4")
        self.buffer_btns = []
        for i, (val, text) in enumerate((
                ("4", "4 frames = 160 ms (default, validated)"),
                ("3", "3 frames = 120 ms (lower latency, ~40 ms less)"))):
            rb = ttk.Radiobutton(buf_f, text=text, value=val, variable=self.buffer_var,
                                 command=self._on_setting_change)
            rb.grid(row=1 + i, column=0, sticky="w", pady=1)
            self.buffer_btns.append(rb)

        self.record_var = tk.BooleanVar(value=False)
        self.record_chk = ttk.Checkbutton(
            opt, text="Record the output to a WAV file next to the session JSON",
            variable=self.record_var, command=self._on_setting_change)
        self.record_chk.grid(row=1, column=0, columnspan=2, sticky="w", pady=(8, 0))

        self.mode_note = ttk.Label(opt, text="", foreground="#8a4b00", wraplength=660,
                                   justify="left")
        self.mode_note.grid(row=2, column=0, columnspan=2, sticky="w", pady=(6, 0))

        # ---- buttons -----------------------------------------------------
        bar = ttk.Frame(main)
        bar.grid(row=4, column=0, sticky="ew", pady=(10, 0))
        self.start_btn = ttk.Button(bar, text="Start", width=10, command=self._on_start)
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(bar, text="Stop", width=10, command=self._on_stop)
        self.stop_btn.pack(side="left", padx=(6, 0))
        self.dl_btn = ttk.Button(bar, text="Download weights (4.9 GB)",
                                 command=self._on_download)
        self.dl_btn.pack(side="left", padx=(18, 0))
        self.doc_btn = ttk.Button(bar, text="Doctor", width=8, command=self._on_doctor)
        self.doc_btn.pack(side="left", padx=(6, 0))
        self.about_btn = ttk.Button(bar, text="About", width=8, command=self._on_about)
        self.about_btn.pack(side="left", padx=(6, 0))

        # ---- status ------------------------------------------------------
        st = ttk.LabelFrame(main, text="Status", padding=8)
        st.grid(row=5, column=0, sticky="ew", pady=(10, 0))
        st.columnconfigure(1, weight=1)
        rows = [("state", "State"), ("elapsed", "Elapsed"), ("step", "Step time"),
                ("underrun", "Underruns"), ("overrun", "Overruns / xruns"),
                ("dropped", "Input dropped (old audio)"),
                ("e2e", "End-to-end (estimate)"),
                ("fill", "Queue fill in / out (p50)"), ("vram", "VRAM"),
                ("session", "Session file")]
        self.vars = {}
        for r, (key, label) in enumerate(rows):
            ttk.Label(st, text=label + ":").grid(row=r, column=0, sticky="w",
                                                 padx=(0, 12), pady=1)
            var = tk.StringVar(value="\u2014")
            ttk.Label(st, textvariable=var).grid(row=r, column=1, sticky="w", pady=1)
            self.vars[key] = var

        self.msg_var = tk.StringVar(value="")
        self.msg_label = tk.Label(main, textvariable=self.msg_var, wraplength=680,
                                  justify="left", anchor="w", fg="#1a4d1a")
        self.msg_label.grid(row=6, column=0, sticky="ew", pady=(8, 0))

    # ---- small UI state helpers -----------------------------------------
    def _message(self, text: str, error: bool = False) -> None:
        self.msg_var.set(text)
        self.msg_label.configure(fg="#9b1c1c" if error else "#1a4d1a")

    def _set_state(self, text: str) -> None:
        self.vars["state"].set(text)

    def _update_buttons(self) -> None:
        busy = self.loading or self.downloading
        running = self.session is not None
        idle = not busy and not running
        self.start_btn.config(state="normal" if idle else "disabled")
        self.stop_btn.config(state="normal" if running else "disabled")
        cb = "readonly" if idle else "disabled"
        self.out_box.config(state=cb)
        self.in_box.config(state=cb)
        wstate = "normal" if idle else "disabled"
        for w in (self.refresh_btn, self.record_chk, self.dl_btn,
                  *self.mode_btns, *self.buffer_btns):
            w.config(state=wstate)

    def _clear_live_fields(self) -> None:
        for key in ("elapsed", "step", "underrun", "overrun", "dropped",
                    "e2e", "fill", "session"):
            self.vars[key].set("\u2014")

    # ---- configuration ---------------------------------------------------
    def _apply_config_to_ui(self) -> None:
        self.mode_var.set(self.cfg.get("mode", "lowlatency"))
        self.buffer_var.set(str(self.cfg.get("buffer_frames", 4)))
        self.record_var.set(bool(self.cfg.get("record", False)))
        self._update_mode_note()

    def _update_mode_note(self) -> None:
        self.mode_note.config(text=QUALITY_NOTE if self.mode_var.get() == "quality" else "")

    def _persist(self, devices: bool = False) -> None:
        self.cfg["mode"] = self.mode_var.get()
        try:
            self.cfg["buffer_frames"] = int(self.buffer_var.get())
        except ValueError:
            self.cfg["buffer_frames"] = 4
        self.cfg["record"] = bool(self.record_var.get())
        if devices:
            out = select_from(self._outs, self.out_var.get())
            inp = select_from(self._ins, self.in_var.get())
            if out is not None:
                self.cfg["out"] = device_ref(out)
            if inp is not None:
                self.cfg["in"] = device_ref(inp)
        try:
            save_config(self.cfg)
        except OSError as e:
            self._message(f"Could not save settings to {app_home()}: {e}", error=True)

    # ---- device list -----------------------------------------------------
    def _refresh_devices(self, initial: bool = False) -> None:
        try:
            import sounddevice as sd
            outs, ins = enumerate_wasapi(sd)
            try:
                default_in, default_out = int(sd.default.device[0]), int(sd.default.device[1])
            except Exception:
                default_in = default_out = None
        except Exception as e:
            outs, ins, default_in, default_out = [], [], None, None
            self._message(f"Audio enumeration failed: {type(e).__name__}: {e}", error=True)
        self._outs, self._ins = outs, ins
        self.out_box["values"] = [device_text(d) for d in outs]
        self.in_box["values"] = [device_text(d) for d in ins]
        out = choose_device(outs, self.cfg.get("out"), default_out)
        inp = choose_device(ins, self.cfg.get("in"), default_in)
        self.out_var.set(device_text(out) if out else "")
        self.in_var.set(device_text(inp) if inp else "")
        self._update_in_note()
        if initial and (not outs or not ins):
            missing = []
            if not outs:
                missing.append("no WASAPI 48 kHz output endpoint")
            if not ins:
                missing.append("no WASAPI 48 kHz input endpoint")
            self._message("Devices: " + "; ".join(missing) + " found. Connect or "
                          "enable the device in Windows Sound settings, then press Refresh.",
                          error=True)

    def _update_in_note(self) -> None:
        inp = select_from(self._ins, self.in_var.get())
        if inp is None:
            self.in_note.config(text="")
        elif inp["channels"] == 1:
            self.in_note.config(text="Mono microphone: opened as 1 channel and duplicated "
                                     "to both stereo channels.")
        else:
            self.in_note.config(text=f"Stereo microphone ({inp['channels']} channels).")

    def _on_refresh(self) -> None:
        if self.session is not None or self.loading or self.downloading:
            return
        self._refresh_devices()

    def _on_device_selected(self) -> None:
        self._devices_dirty = True
        self._update_in_note()
        self._persist(devices=True)

    def _on_setting_change(self) -> None:
        self._update_mode_note()
        self._persist(devices=False)
        if (self.engine is not None and self.session is None
                and self.engine.mode != self.mode_var.get()):
            self._message("Engine mode changed: the model will be reloaded when you press Start.")
        elif self.mode_var.get() == "quality" and self.session is None:
            self._message("Quality mode is experimental: expect underruns on this GPU. "
                          "Low latency is the validated mode.")

    # ---- background threads -> queue -------------------------------------
    def _load_worker(self, mode: str) -> None:
        try:
            import torch  # noqa: F401  (loaded here so the window opens immediately)
            from .engine_rt import RealtimeEngine
            from .session import LiveSession  # noqa: F401  (warm module for the main thread)
            eng = RealtimeEngine(weights_dir=self.weights_dir, mode=mode, verbose=False)
            self.q.put(("loaded", (mode, eng)))
        except BaseException as e:
            self.q.put(("load_error", (mode, e)))

    def _download_worker(self) -> None:
        try:
            from .setup import ensure_weights
            ensure_weights(
                self.weights_dir,
                progress=lambda name, phase, done, total:
                    self.q.put(("weights_progress", (name, phase, done, total))))
            self.q.put(("weights_done", None))
        except BaseException as e:
            self.q.put(("weights_error", str(e)))

    def _doctor_worker(self) -> None:
        try:
            from .doctor import run_checks
            lines: list[str] = []
            ok = run_checks(self.weights_dir, quick=False, emit=lines.append)
            self.q.put(("doctor_done", (ok, lines)))
        except BaseException as e:
            self.q.put(("doctor_done", (False, [f"doctor failed: {type(e).__name__}: {e}"])))

    # ---- actions ---------------------------------------------------------
    def _on_start(self) -> None:
        if self.loading or self.downloading or self.session is not None:
            return
        out = select_from(self._outs, self.out_var.get())
        inp = select_from(self._ins, self.in_var.get())
        if out is None or inp is None:
            self._message("Select both an output (speakers) and an input (microphone) "
                          "first. If a list is empty, connect the device and press Refresh.",
                          error=True)
            return
        self._persist(devices=True)
        from .setup import missing_weights
        missing = missing_weights(self.weights_dir)
        if missing:
            self._message(
                f"Model weights are missing in {self.weights_dir} ({', '.join(missing)}). "
                f"Click 'Download weights (4.9 GB)' to fetch and verify them.", error=True)
            return
        mode = self.mode_var.get()
        self._pending = (out, inp, int(self.buffer_var.get()), bool(self.record_var.get()))
        if self.engine is not None and self.engine.mode != mode:
            self._release_engine()
        if self.engine is None:
            self._start_loading(mode)
        else:
            self._begin_pending()

    def _start_loading(self, mode: str) -> None:
        self.loading = True
        self._set_state("Loading model...")
        self._message(f"Loading the {MODES[mode]} model into GPU memory "
                      f"(about 10-30 s, ~6.5 GB VRAM)...")
        self._update_buttons()
        threading.Thread(target=self._load_worker, args=(mode,),
                         name="mrt3-load", daemon=True).start()

    def _begin_pending(self) -> None:
        pending, self._pending = self._pending, None
        if pending is not None and not self._closing:
            self._start_session(*pending)

    def _start_session(self, out: dict, inp: dict, buffer_frames: int, record: bool) -> None:
        from .session import LiveSession, SessionError
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        rec_path = sessions_dir() / f"{stamp}.wav" if record else None
        session = LiveSession(self.engine, out["index"], inp["index"],
                              mode=self.engine.mode, blocksize=BLOCKSIZE,
                              buffer_frames=buffer_frames,
                              max_in_lag_frames=MAX_IN_LAG_FRAMES,
                              record_path=rec_path)
        try:
            session.start()
        except SessionError as e:
            self.session = None
            self._set_state("Error")
            self._message(str(e), error=True)
            self._update_buttons()
            return
        self.session = session
        self.session_stamp = stamp
        self._last_status = 0.0
        self._clear_live_fields()
        self._set_state("Running")
        self._message(
            f"Running: {MODES[self.engine.mode]}, buffer {buffer_frames} frames "
            f"({buffer_frames * 40} ms output queue), WASAPI exclusive 48 kHz. "
            f"Out: {out['name']} | In: {inp['name']}. Press Stop to finish.")
        self._update_buttons()
        self._update_status_panel()

    def _on_stop(self) -> None:
        if self.session is None:
            return
        self._set_state("Stopping...")
        self._update_buttons()
        self._finish_session()

    def _finish_session(self, error: str | None = None) -> None:
        session, self.session = self.session, None
        if session is None:
            return
        res = session.stop()
        stamp = self.session_stamp or datetime.now().strftime("%Y%m%d_%H%M%S")
        path = None
        if res:
            res["app"] = {"name": APP_NAME, "version": APP_VERSION,
                          "home": str(app_home())}
            try:
                from .session import save_session
                path = save_session(res, sessions_dir(), stamp)
                self.vars["session"].set(str(path))
            except OSError as e:
                error = ((error + "\n") if error else "") + f"Could not save session JSON: {e}"
            self._show_final(res)
            rec = res.get("recording")
            if rec and rec.get("error"):
                error = ((error + "\n") if error else "") + \
                        f"Recording failed: {rec['error']}"
        if error:
            self._set_state("Error")
            self._message(error, error=True)
        else:
            self._set_state("Stopped")
            steps = res.get("steps", {}) if res else {}
            est = res.get("estimate", {}) if res else {}
            text = (f"Stopped. Session saved to {path}. "
                    f"Underruns {res.get('underrun_frames', 0) / SAMPLE_RATE * 1000:.1f} ms, "
                    f"step p95 {steps.get('p95', 0):.2f} ms, "
                    f"e2e estimate {est.get('end_to_end_ms', 0):.1f} ms.")
            rec = (res or {}).get("recording")
            if rec:
                text += (f" WAV: {rec['wav']} ({rec['seconds']:.1f} s, "
                         f"dropped {rec['dropped_frames']} frames).")
            self._message(text)
        self._update_buttons()

    def _show_final(self, res: dict) -> None:
        steps = res.get("steps", {})
        if steps.get("n"):
            self.vars["step"].set(
                f"p50 {steps.get('p50', 0):.2f}  p95 {steps.get('p95', 0):.2f}  "
                f"max {steps.get('max', 0):.2f} ms  (over 45 ms: {steps.get('over45', 0)})")
        self.vars["elapsed"].set(f"{int(res.get('wall_seconds', 0) // 60):02d}:"
                                 f"{res.get('wall_seconds', 0) % 60:04.1f}")
        self.vars["underrun"].set(f"{res.get('underrun_frames', 0) / SAMPLE_RATE * 1000:.1f} ms")
        self.vars["overrun"].set(f"{res.get('overrun_frames', 0)} / {res.get('xrun_events', 0)}")
        self.vars["dropped"].set(f"{res.get('in_drop_frames', 0) / SAMPLE_RATE * 1000:.0f} ms")

    def _update_status_panel(self) -> None:
        session = self.session
        if session is None:
            return
        try:
            s = session.snapshot()
        except Exception as e:
            self._finish_session(error=f"Status poll failed: {type(e).__name__}: {e}")
            return
        steps = s.get("steps", {})
        if steps.get("n"):
            self.vars["step"].set(
                f"p50 {steps.get('p50', 0):.2f}  p95 {steps.get('p95', 0):.2f}  "
                f"max {steps.get('max', 0):.2f} ms  (over 45 ms: {steps.get('over45', 0)})")
        est = s.get("estimate", {})
        el = s.get("elapsed_s", 0.0)
        self.vars["elapsed"].set(f"{int(el // 60):02d}:{el % 60:04.1f}")
        self.vars["underrun"].set(f"{s.get('underrun_frames', 0) / SAMPLE_RATE * 1000:.1f} ms")
        self.vars["overrun"].set(f"{s.get('overrun_frames', 0)} / {s.get('xrun_events', 0)}")
        self.vars["dropped"].set(f"{s.get('in_drop_frames', 0) / SAMPLE_RATE * 1000:.0f} ms")
        if est:
            self.vars["e2e"].set(
                f"{est.get('end_to_end_ms', 0):.1f} ms  = step {est.get('step_p50_ms', 0):.1f}"
                f" + queue {est.get('out_queue_ms', 0):.1f} + 40.0 algorithmic"
                f" + drivers {est.get('driver_in_ms', 0):.1f}/{est.get('driver_out_ms', 0):.1f}"
                f" + input wait {est.get('in_wait_ms', 0):.1f}")
        fi, fo = s.get("in_fill_frames", {}), s.get("out_fill_frames", {})
        if fi.get("n"):
            self.vars["fill"].set(f"{fi.get('p50', 0):.0f} / {fo.get('p50', 0):.0f} frames")
        v = s.get("vram")
        if v:
            self.vars["vram"].set(f"{v['allocated_gb']:.2f} GB allocated, "
                                  f"{v['reserved_gb']:.2f} GB reserved, "
                                  f"peak {v['peak_reserved_gb']:.2f} GB")
        if s.get("status") == "error":
            self._finish_session(error=s.get("error") or "The worker stopped with an error.")
        elif s.get("stalled"):
            self._finish_session(
                error=f"The audio stream stopped delivering data for {s.get('stalled_s', 0):.1f} s "
                      f"- the device was probably unplugged, disabled or taken by another app. "
                      f"The session was stopped and saved; press Refresh.")

    def _on_download(self) -> None:
        if self.downloading or self.loading or self.session is not None:
            return
        self.downloading = True
        self._set_state("Downloading weights...")
        self._message(f"Downloading model weights (4.9 GB) into {self.weights_dir}. "
                      f"Complete files are kept, partial downloads resume, each file is "
                      f"verified by sha256.")
        self._update_buttons()
        threading.Thread(target=self._download_worker, name="mrt3-setup",
                         daemon=True).start()

    def _on_doctor(self) -> None:
        self._message("Running Doctor checks (GPU, int4 op, weight checksums, WASAPI endpoints)...")
        threading.Thread(target=self._doctor_worker, name="mrt3-doctor",
                         daemon=True).start()

    def _on_about(self) -> None:
        notice = ""
        p = ROOT / "NOTICE"
        if p.is_file():
            notice = p.read_text(encoding="utf-8", errors="replace").strip()
        text = (f"{APP_NAME} {APP_VERSION}\n"
                f"Windows realtime accompaniment host for MRT3.\n\n"
                f"Code: Apache-2.0. Model weights: CC-BY-4.0, downloaded separately,\n"
                f"not included in the repository.\n"
                f"Not affiliated with or endorsed by Google or the Magenta project.\n\n"
                f"Settings and sessions: {app_home()}\n"
                f"Weights: {self.weights_dir}\n\n"
                f"--- NOTICE ---\n{notice}")
        self._show_text(f"About {APP_NAME}", text)

    # ---- queue / polling -------------------------------------------------
    def _handle_event(self, kind: str, payload) -> None:
        if kind == "loaded":
            mode, eng = payload
            self.loading = False
            self.engine = eng
            v = eng.vram
            self._set_state("Ready")
            self._message(f"Model loaded ({MODES[mode]}): {v['allocated_gb']:.2f} GB "
                          f"allocated, {v['reserved_gb']:.2f} GB reserved. Press Start to play.")
            self._update_buttons()
            self._begin_pending()
        elif kind == "load_error":
            _mode, e = payload
            self.loading = False
            self._pending = None
            self._set_state("Load failed")
            self._message(self._friendly_load_error(e), error=True)
            self._update_buttons()
        elif kind == "weights_progress":
            name, phase, done, total = payload
            pct = 100.0 * done / total if total else 0.0
            if phase == "download":
                self._message(f"Downloading {name}: {done / 1e6:,.0f} / {total / 1e6:,.0f} MB "
                              f"({pct:.1f}%). Start is disabled until the download completes.")
            else:
                self._message(f"Verifying {name} (sha256): {pct:.0f}% ...")
        elif kind == "weights_done":
            self.downloading = False
            self._set_state("Idle")
            self._message("Model weights downloaded and verified (size + sha256). "
                          "You can press Start now.")
            self._update_buttons()
        elif kind == "weights_error":
            self.downloading = False
            self._set_state("Idle")
            self._message(f"Weight download failed: {payload}", error=True)
            self._update_buttons()
        elif kind == "doctor_done":
            _ok, lines = payload
            self._show_text("Doctor", "\n".join(lines))

    def _poll(self) -> None:
        if self._closing:
            return
        try:
            while True:
                kind, payload = self.q.get_nowait()
                self._handle_event(kind, payload)
        except queue.Empty:
            pass
        if self.session is not None:
            now = time.perf_counter()
            if now - self._last_status >= self.STATUS_S:
                self._last_status = now
                self._update_status_panel()
        if not self._closing:
            self.root.after(self.POLL_MS, self._poll)

    def _friendly_load_error(self, e: BaseException) -> str:
        low = (type(e).__name__ + " " + str(e)).lower()
        msg = str(e) if isinstance(e, FileNotFoundError) else f"{type(e).__name__}: {e}"
        if "out of memory" in low or ("cuda" in low and "alloc" in low):
            msg += ("\nThe GPU ran out of memory while loading. Close other GPU applications "
                    "(games, browsers, ComfyUI...) and run Doctor.")
        elif isinstance(e, FileNotFoundError):
            msg += "\nClick 'Download weights (4.9 GB)' to fetch and verify them."
        return "Model load failed: " + msg

    # ---- misc windows ----------------------------------------------------
    def _show_text(self, title: str, text: str) -> None:
        tk, ttk = self.tk, self.ttk
        win = tk.Toplevel(self.root)
        win.title(title)
        win.transient(self.root)
        frame = ttk.Frame(win, padding=8)
        frame.pack(fill="both", expand=True)
        txt = tk.Text(frame, width=100, height=26, wrap="word", font=("Consolas", 10))
        sb = ttk.Scrollbar(frame, orient="vertical", command=txt.yview)
        txt.configure(yscrollcommand=sb.set)
        txt.grid(row=0, column=0, sticky="nsew")
        sb.grid(row=0, column=1, sticky="ns")
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        txt.insert("1.0", text)
        txt.configure(state="disabled")
        ttk.Button(frame, text="Close", command=win.destroy).grid(row=1, column=0,
                                                                  columnspan=2, pady=(8, 0))
        win.bind("<Escape>", lambda e: win.destroy())
        win.update_idletasks()
        win.geometry(f"+{self.root.winfo_rootx() + 40}+{self.root.winfo_rooty() + 40}")

    def _release_engine(self) -> None:
        eng, self.engine = self.engine, None
        if eng is not None:
            del eng
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass

    # ---- shutdown --------------------------------------------------------
    def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        if self.session is not None:
            try:
                self._finish_session()
            except Exception:
                pass
        self._persist(devices=self._devices_dirty)
        self._release_engine()
        try:
            self.root.destroy()
        except Exception:
            pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="host.gui", description="MRT3 A2A desktop app")
    ap.add_argument("--weights", default=None, help="weights directory")
    ap.add_argument("--home", default=None, help="override app home (config/sessions)")
    args = ap.parse_args(argv)
    if args.home:
        os.environ["MRT3_A2A_HOME"] = args.home
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    import tkinter as tk
    root = tk.Tk()
    app = App(root, weights=args.weights)
    root.mainloop()
    # background threads (model load / download) are daemons inside CUDA or
    # network code; skip interpreter finalization rather than risk a hang
    if app.loading or app.downloading:
        os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
