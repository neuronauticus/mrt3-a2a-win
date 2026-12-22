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
import random
import threading
import time
import webbrowser
from datetime import datetime
from pathlib import Path

from .config import (APP_NAME, APP_VERSION, DEFAULT_ROLE, ROLE_NAMES as ROLES,
                     ROOT, app_home, load_config, save_config, sessions_dir,
                     weights_dir)

SAMPLE_RATE = 48000
BLOCKSIZE = 480
MAX_IN_LAG_FRAMES = 3
# Model card recommendation for the product (the CLI benchmark keeps greedy
# top_k=1, seed=0 for bit-exact reproducibility).
TOP_K = 30
TEMPERATURE = 1.0
DL_LABEL = "Download model files (5.4 GB)"
REPO_URL = "https://github.com/neuronauticus/mrt3-a2a-win"
DONATE_URL = "https://boosty.to/neuronaut/donate"
DONATE_BTC = "bc1qvzrkj9zylr8exxy58twm7vjkytgk64kt0r84rj"
DONATE_ETH = "0x4631389441E6cf71048bEFb28BB8D4EA92B1a955"
PROMPT_NOTE_DEFAULT = (
    "No prompt: the accompaniment uses the built-in style preset. "
    "Type a style prompt above and press Apply."
)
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


def report_problems(report: dict) -> list[str]:
    """Human-readable problems from a host.setup.check_* report ([] = all good)."""
    problems = []
    for name, e in report.items():
        if not e["present"]:
            problems.append(f"{name}: missing")
        elif not e["size_ok"]:
            problems.append(f"{name}: wrong size ({e['size']:,} B, expected "
                            f"{e['expected_size']:,} B)")
        elif e["sha256_ok"] is False:
            problems.append(f"{name}: sha256 mismatch (corrupt or different file)")
    return problems


def prompt_files_state(wd) -> tuple[str, bool]:
    """(status word, usable) for the MusicCoCa prompt files in `<wd>/musiccoca`."""
    from .prompt import prompt_deps
    from .setup import PROMPT_FILES, prompt_dir
    d = prompt_dir(wd)
    complete = all((d / n).is_file() and (d / n).stat().st_size == info["size"]
                   for n, info in PROMPT_FILES.items())
    if complete:
        files = "present"
    elif any((d / n).is_file() or (d / (n + ".part")).is_file() for n in PROMPT_FILES):
        files = "incomplete"
    else:
        files = "not downloaded"
    deps_ok, _why = prompt_deps()
    return files, bool(complete and deps_ok)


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
        self.weights_cli = weights
        self.weights_dir = weights_dir(weights)
        self.cfg = load_config()
        self.q: queue.Queue = queue.Queue()

        self.engine = None
        self.session = None
        self.session_stamp: str | None = None
        self.loading = False
        self.downloading = False
        self.prompt_busy = False
        self.prompt_text = ""         # applied prompt ("" = built-in preset)
        self.style_tokens: list[int] | None = None
        self.style_resolution_applied: int | None = None
        self.ctrl_events: list[dict] = []
        self._pending = None
        self._closing = False
        self._devices_dirty = False
        self._last_status = 0.0
        self._outs: list[dict] = []
        self._ins: list[dict] = []
        self._wdialog = None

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
                f"({', '.join(missing)}). Click '{DL_LABEL}' to fetch "
                f"and verify them, or use 'Weights folder...' to point at a folder "
                f"that already has them, then press Start.")
        elif self.prompt_var.get().strip():
            # restore the saved style prompt in the background
            self.root.after(150, self._on_apply_prompt)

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
        opt.columnconfigure(2, weight=1)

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
                ("3", "3 frames = 120 ms (lower latency; may underrun under load)"))):
            rb = ttk.Radiobutton(buf_f, text=text, value=val, variable=self.buffer_var,
                                 command=self._on_setting_change)
            rb.grid(row=1 + i, column=0, sticky="w", pady=1)
            self.buffer_btns.append(rb)

        role_f = ttk.Frame(opt)
        role_f.grid(row=0, column=2, sticky="nw", padx=(12, 0))
        ttk.Label(role_f, text="Role (accompaniment)").grid(row=0, column=0, sticky="w")
        self.role_var = tk.StringVar(value=DEFAULT_ROLE)
        self.role_box = ttk.Combobox(role_f, textvariable=self.role_var, state="readonly",
                                     width=18, values=list(ROLES))
        self.role_box.grid(row=1, column=0, sticky="w", pady=1)
        self.role_box.bind("<<ComboboxSelected>>", lambda e: self._on_setting_change())

        self.record_var = tk.BooleanVar(value=False)
        self.record_chk = ttk.Checkbutton(
            opt, text="Record the output to a WAV file next to the session JSON",
            variable=self.record_var, command=self._on_setting_change)
        self.record_chk.grid(row=1, column=0, columnspan=3, sticky="w", pady=(8, 0))

        self.mode_note = ttk.Label(opt, text="", foreground="#8a4b00", wraplength=660,
                                   justify="left")
        self.mode_note.grid(row=2, column=0, columnspan=3, sticky="w", pady=(6, 0))

        # ---- style prompt --------------------------------------------------
        pf = ttk.LabelFrame(main, text="Style prompt (MusicCoCa text encoder)", padding=8)
        pf.grid(row=4, column=0, sticky="ew", pady=(10, 0))
        pf.columnconfigure(0, weight=1)
        prow = ttk.Frame(pf)
        prow.grid(row=0, column=0, sticky="ew")
        self.prompt_var = tk.StringVar(value="")
        self.prompt_entry = ttk.Entry(prow, textvariable=self.prompt_var)
        self.prompt_entry.pack(side="left", fill="x", expand=True)
        self.prompt_entry.bind("<Return>", lambda e: self._on_apply_prompt())
        self.prompt_apply_btn = ttk.Button(prow, text="Apply", width=8,
                                           command=self._on_apply_prompt)
        self.prompt_apply_btn.pack(side="left", padx=(6, 0))
        self.prompt_clear_btn = ttk.Button(prow, text="Clear", width=8,
                                           command=self._on_clear_prompt)
        self.prompt_clear_btn.pack(side="left", padx=(6, 0))
        ttk.Label(prow, text="Style tokens:").pack(side="left", padx=(12, 4))
        self.res_var = tk.StringVar(value="4")
        self.res_spin = ttk.Spinbox(prow, from_=1, to=12, width=3, justify="right",
                                    textvariable=self.res_var,
                                    command=self._on_setting_change)
        self.res_spin.pack(side="left")
        self.res_spin.bind("<FocusOut>", lambda e: self._on_setting_change())
        self.prompt_status = ttk.Label(pf, text=PROMPT_NOTE_DEFAULT, wraplength=680,
                                       justify="left", foreground="#333333")
        self.prompt_status.grid(row=1, column=0, sticky="w", pady=(6, 0))
        ttk.Label(pf, justify="left", foreground="#666666", wraplength=680,
                  text="Example prompts: lo-fi hip hop with warm piano, driving rock drums, "
                       "ambient synth pad, funky bass groove. Applied to the next 40 ms "
                       "frame, also while playing.").grid(row=2, column=0, sticky="w",
                                                          pady=(2, 0))

        # ---- model files --------------------------------------------------
        wf = ttk.LabelFrame(main, text="Model files", padding=8)
        wf.grid(row=5, column=0, sticky="ew", pady=(10, 0))
        wf.columnconfigure(0, weight=1)
        self.weights_label = ttk.Label(wf, text="", wraplength=680, justify="left")
        self.weights_label.grid(row=0, column=0, sticky="w")
        self.prompt_files_label = ttk.Label(wf, text="", wraplength=680, justify="left")
        self.prompt_files_label.grid(row=1, column=0, sticky="w")
        wf_btns = ttk.Frame(wf)
        wf_btns.grid(row=2, column=0, sticky="w", pady=(6, 0))
        self.weights_btn = ttk.Button(wf_btns, text="Weights folder...", width=18,
                                      command=self._on_weights_dialog)
        self.weights_btn.pack(side="left")
        self.dl_btn = ttk.Button(wf_btns, text=DL_LABEL,
                                 command=self._on_download)
        self.dl_btn.pack(side="left", padx=(6, 0))

        # ---- buttons -----------------------------------------------------
        bar = ttk.Frame(main)
        bar.grid(row=6, column=0, sticky="ew", pady=(10, 0))
        self.start_btn = ttk.Button(bar, text="Start", width=10, command=self._on_start)
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(bar, text="Stop", width=10, command=self._on_stop)
        self.stop_btn.pack(side="left", padx=(6, 0))
        self.doc_btn = ttk.Button(bar, text="Doctor", width=8, command=self._on_doctor)
        self.doc_btn.pack(side="left", padx=(18, 0))
        self.about_btn = ttk.Button(bar, text="About", width=8, command=self._on_about)
        self.about_btn.pack(side="left", padx=(6, 0))
        self.donate_btn = ttk.Button(bar, text="Donate", width=8,
                                     command=self._on_donate)
        self.donate_btn.pack(side="left", padx=(6, 0))

        # ---- status ------------------------------------------------------
        st = ttk.LabelFrame(main, text="Status", padding=8)
        st.grid(row=7, column=0, sticky="ew", pady=(10, 0))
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
        self.msg_label.grid(row=8, column=0, sticky="ew", pady=(8, 0))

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
        # role and prompt can change while a session runs (applied live)
        self.role_box.config(state="disabled" if busy else "readonly")
        pstate = "normal" if (not busy and not self.prompt_busy) else "disabled"
        self.prompt_apply_btn.config(state=pstate)
        self.prompt_clear_btn.config(state=pstate)
        self.prompt_entry.config(state="normal" if not busy else "disabled")
        self.res_spin.config(state="normal" if not busy else "disabled")
        wstate = "normal" if idle else "disabled"
        for w in (self.refresh_btn, self.record_chk, self.dl_btn, self.weights_btn,
                  *self.mode_btns, *self.buffer_btns):
            w.config(state=wstate)

    def _clear_live_fields(self) -> None:
        for key in ("elapsed", "step", "underrun", "overrun", "dropped",
                    "e2e", "fill", "session"):
            self.vars[key].set("\u2014")

    # ---- configuration ---------------------------------------------------
    def _weights_label_text(self) -> str:
        if self.weights_cli:
            src = "--weights"
        elif os.environ.get("MRT3_WEIGHTS"):
            src = "MRT3_WEIGHTS"
        elif self.cfg.get("weights_dir"):
            src = "saved setting"
        else:
            src = "default"
        return f"Weights folder ({src}): {self.weights_dir}"

    def _role_index(self) -> int:
        role = self.role_var.get()
        return ROLES.index(role) if role in ROLES else ROLES.index(DEFAULT_ROLE)

    def _update_model_labels(self) -> None:
        self.weights_label.config(text=self._weights_label_text())
        from .prompt import prompt_deps
        from .setup import PROMPT_FILES
        files, _usable = prompt_files_state(self.weights_dir)
        mb = sum(i["size"] for i in PROMPT_FILES.values()) / 1e6
        deps_ok, why = prompt_deps()
        if files == "present" and not deps_ok:
            extra = (f" ({mb:.0f} MB) - Python packages missing: {why}. "
                     f"Run install.cmd to install ai-edge-litert and sentencepiece.")
        elif files == "present":
            extra = f" ({mb:.0f} MB, size ok, verified on download)"
        elif files == "incomplete":
            extra = (f" - partial or invalid files; click '{DL_LABEL}' to resume/fix "
                     f"({mb:.0f} MB)")
        else:
            extra = (f" - not downloaded; click '{DL_LABEL}' to fetch it "
                     f"({mb:.0f} MB, enables the prompt field)")
        self.prompt_files_label.config(
            text=f"Style prompt encoder (musiccoca/): {files}{extra}")

    def _set_prompt_status(self) -> None:
        if not self.prompt_text:
            self.prompt_status.config(foreground="#333333", text=PROMPT_NOTE_DEFAULT)
        else:
            toks = " ".join(str(t) for t in (self.style_tokens or []))
            res = (self.style_resolution_applied
                   or self.cfg.get("style_resolution", 4))
            self.prompt_status.config(
                foreground="#1a4d1a",
                text=f"Active: '{self.prompt_text}' -> tokens [{toks}] "
                     f"({res} of 12). Applies from the next 40 ms frame.")

    def _apply_config_to_ui(self) -> None:
        self.mode_var.set(self.cfg.get("mode", "lowlatency"))
        self.buffer_var.set(str(self.cfg.get("buffer_frames", 4)))
        self.record_var.set(bool(self.cfg.get("record", False)))
        role = self.cfg.get("role")
        self.role_var.set(role if role in ROLES else DEFAULT_ROLE)
        self.prompt_var.set(self.cfg.get("prompt", "") or "")
        self.res_var.set(str(self.cfg.get("style_resolution", 4)))
        self._update_model_labels()
        self._set_prompt_status()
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
        self.cfg["role"] = (self.role_var.get() if self.role_var.get() in ROLES
                            else DEFAULT_ROLE)
        try:
            res = int(self.res_var.get())
        except (TypeError, ValueError):
            res = 4
        self.cfg["style_resolution"] = min(12, max(1, res))
        self.cfg["prompt"] = self.prompt_text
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
        if self.engine is not None and self.session is None:
            try:
                want_res = min(12, max(1, int(self.res_var.get())))
            except (TypeError, ValueError):
                want_res = 4
            if self.prompt_text and self.style_resolution_applied != want_res:
                self._message("Style token count changed: press Apply to re-encode "
                              "the prompt.")
        if (self.engine is not None and self.session is None
                and self.engine.mode != self.mode_var.get()):
            self._message("Engine mode changed: the model will be reloaded when you press Start.")
        elif self.mode_var.get() == "quality" and self.session is None:
            self._message("Quality mode is experimental: expect underruns on this GPU. "
                          "Low latency is the validated mode.")
        if self.engine is not None:
            idx = self._role_index()
            if idx != self.engine.role:
                self.engine.set_role(idx)
                self._note_control("role", role=ROLES[idx])
                self._message(f"Role changed to {ROLES[idx]} - applies from the "
                              f"next frame.")

    # ---- style prompt ----------------------------------------------------
    def _apply_style_to_engine(self) -> None:
        if self.engine is None:
            return
        try:
            self.engine.set_style(list(self.style_tokens) if self.style_tokens else None)
        except Exception as e:
            self._message(f"Could not update the style: {type(e).__name__}: {e}",
                          error=True)

    def _note_control(self, event: str, **kw) -> None:
        """Record a live control change (with session time) for the session JSON."""
        d = {"event": event, **kw}
        if self.session is not None:
            try:
                d["t_s"] = round(float(self.session.snapshot().get("elapsed_s", 0.0)), 2)
            except Exception:
                pass
        self.ctrl_events.append(d)

    def _on_clear_prompt(self) -> None:
        self.prompt_var.set("")
        self._on_apply_prompt()

    def _on_apply_prompt(self) -> None:
        if self.prompt_busy or self.loading or self.downloading:
            return
        text = self.prompt_var.get().strip()
        try:
            res = int(self.res_var.get())
        except (TypeError, ValueError):
            res = 4
        if res < 1 or res > 12:
            res = min(12, max(1, res))
            self.res_var.set(str(res))
        if not text:
            had = bool(self.prompt_text)
            self.prompt_text = ""
            self.style_tokens = None
            self.style_resolution_applied = None
            self._persist(devices=False)
            self._set_prompt_status()
            self._apply_style_to_engine()
            if had:
                self._note_control("prompt_cleared")
                self._message("Style prompt cleared: back to the built-in preset "
                              "(applies from the next frame).")
            return
        if (text == self.prompt_text
                and res == self.style_resolution_applied):
            # same prompt and token count: refresh the status, re-assert the style
            self._set_prompt_status()
            self._apply_style_to_engine()
            return
        from .prompt import prompt_ready
        ok, why = prompt_ready(self.weights_dir)
        if not ok:
            self.prompt_status.config(foreground="#9b1c1c",
                                      text=f"Prompt not applied. {why}")
            self._message(why, error=True)
            return
        self.prompt_busy = True
        self._update_buttons()
        self.prompt_status.config(
            foreground="#333333",
            text=f"Encoding '{text}' with MusicCoCa (first use loads the TFLite "
                 f"models, a few seconds)...")
        threading.Thread(target=self._prompt_worker, args=(text, res, self.weights_dir),
                         name="mrt3-prompt", daemon=True).start()

    def _prompt_worker(self, text: str, res: int, wd) -> None:
        try:
            from .prompt import encode_prompt
            out = encode_prompt(wd, text, resolution=res)
            self.q.put(("prompt_done", (text, res, out, None)))
        except BaseException as e:
            self.q.put(("prompt_done", (text, res, None,
                                        f"{type(e).__name__}: {e}")))

    # ---- weights folder --------------------------------------------------
    def _on_weights_dialog(self) -> None:
        if self.loading or self.downloading or self.session is not None:
            return
        from tkinter import filedialog
        tk, ttk = self.tk, self.ttk
        win = tk.Toplevel(self.root)
        win.title("Model weights folder")
        win.transient(self.root)
        win.resizable(False, False)
        frame = ttk.Frame(win, padding=12)
        frame.grid(row=0, column=0, sticky="nsew")
        ttk.Label(
            frame, justify="left",
            text="Folder that contains (or will receive) mrt3_base.safetensors and\n"
                 "spectrostream.safetensors (and optionally musiccoca\\ for the style\n"
                 "prompt encoder). Point the app at a folder where you already have the\n"
                 "files, or pick an empty folder and download them there."
        ).grid(row=0, column=0, columnspan=3, sticky="w")
        var = tk.StringVar(value=str(self.weights_dir))
        entry = ttk.Entry(frame, textvariable=var, width=74)
        entry.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        status = ttk.Label(frame, text="", justify="left", wraplength=640,
                           foreground="#333333")
        status.grid(row=2, column=0, columnspan=3, sticky="w", pady=(8, 0))

        def browse() -> None:
            p = filedialog.askdirectory(parent=win, initialdir=var.get() or str(ROOT),
                                        title="Model weights folder")
            if p:
                var.set(p)

        browse_btn = ttk.Button(frame, text="Browse...", width=12, command=browse)
        browse_btn.grid(row=1, column=2, sticky="w", padx=(6, 0), pady=(8, 0))
        btns = ttk.Frame(frame)
        btns.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(10, 0))
        use_btn = ttk.Button(btns, text="Use this folder (verify)")
        dl_btn = ttk.Button(btns, text="Download model files here (5.4 GB)")
        close_btn = ttk.Button(btns, text="Cancel", width=10, command=win.destroy)
        use_btn.pack(side="left")
        dl_btn.pack(side="left", padx=(6, 0))
        close_btn.pack(side="right")

        info = {"run": 0, "busy": False}

        def set_busy(busy: bool) -> None:
            info["busy"] = busy
            st = "disabled" if busy else "normal"
            use_btn.config(state=st)
            dl_btn.config(state=st)
            browse_btn.config(state=st)
            entry.config(state=st)

        def on_use() -> None:
            if info["busy"]:
                return
            raw = var.get().strip().strip('"')
            if not raw:
                status.config(text="Choose a folder first.", foreground="#9b1c1c")
                return
            path = Path(raw)
            if not path.is_dir():
                status.config(text=f"Folder does not exist: {path}",
                              foreground="#9b1c1c")
                return
            info["run"] += 1
            set_busy(True)
            status.config(foreground="#333333",
                          text=f"Checking {path}: size and sha256 of the model files "
                               f"(about 25 s)...")
            threading.Thread(target=self._weights_check_worker,
                             args=(path, info["run"]),
                             name="mrt3-wcheck", daemon=True).start()

        def on_download() -> None:
            if info["busy"]:
                return
            raw = var.get().strip().strip('"')
            path = Path(raw) if raw else self.weights_dir
            win.destroy()
            self._set_weights_dir(path)
            self._on_download()

        use_btn.config(command=on_use)
        dl_btn.config(command=on_download)
        win.bind("<Escape>", lambda e: win.destroy())
        self._wdialog = {"win": win, "status": status, "info": info,
                         "set_busy": set_busy}

    @staticmethod
    def _dialog_alive(d) -> bool:
        try:
            return bool(d is not None and d["win"].winfo_exists())
        except Exception:
            return False

    def _weights_check_worker(self, path: Path, run: int) -> None:
        try:
            from .setup import check_prompt_files, check_weights

            def prog(name, done, total):
                self.q.put(("wcheck_progress", (run, name, done, total)))

            rep = check_weights(path, verify_hash=True, progress=prog)
            prep = check_prompt_files(path, verify_hash=True, progress=prog)
            self.q.put(("wcheck_done", (run, path, rep, prep, None)))
        except BaseException as e:
            self.q.put(("wcheck_done",
                        (run, path, None, None, f"{type(e).__name__}: {e}")))

    def _set_weights_dir(self, path) -> None:
        path = Path(path)
        try:
            resolved = path.resolve()
            default = (ROOT / "weights").resolve()
        except OSError:
            resolved, default = path, ROOT / "weights"
        self.cfg["weights_dir"] = "" if resolved == default else str(path)
        try:
            save_config(self.cfg)
        except OSError as e:
            self._message(f"Could not save settings to {app_home()}: {e}", error=True)
        try:
            changed = resolved != self.weights_dir.resolve()
        except OSError:
            changed = resolved != self.weights_dir
        self.weights_dir = path
        self._update_model_labels()
        if changed:
            extra = ""
            if os.environ.get("MRT3_WEIGHTS") and not self.weights_cli:
                extra = (" Note: MRT3_WEIGHTS is set in the environment and takes "
                         "precedence on the next launch.")
            if self.engine is not None:
                self._release_engine()
                self._message(f"Weights folder set to {path}. The model will be "
                              f"reloaded from it on Start.{extra}")
            else:
                self._message(f"Weights folder set to {path}.{extra}")

    # ---- background threads -> queue -------------------------------------
    def _load_worker(self, mode: str, role_idx: int, style) -> None:
        try:
            import torch  # noqa: F401  (loaded here so the window opens immediately)
            from .engine_rt import RealtimeEngine
            from .session import LiveSession  # noqa: F401  (warm module for the main thread)
            seed = random.SystemRandom().randrange(1, 2_000_000_000)
            eng = RealtimeEngine(weights_dir=self.weights_dir, mode=mode, verbose=False,
                                 top_k=TOP_K, temperature=TEMPERATURE, seed=seed,
                                 style=style, role=role_idx)
            self.q.put(("loaded", (mode, eng)))
        except BaseException as e:
            self.q.put(("load_error", (mode, e)))

    def _download_worker(self) -> None:
        base_done = False
        try:
            from .setup import ensure_prompt_files, ensure_weights
            prog = (lambda name, phase, done, total:
                    self.q.put(("weights_progress", (name, phase, done, total))))
            ensure_weights(self.weights_dir, progress=prog)
            base_done = True
            ensure_prompt_files(self.weights_dir, progress=prog)
            self.q.put(("weights_done", None))
        except BaseException as e:
            self.q.put(("weights_error", (str(e), base_done)))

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
                f"Click '{DL_LABEL}' to fetch and verify them.", error=True)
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
        role_idx = self._role_index()
        style = list(self.style_tokens) if self.style_tokens else None
        self._set_state("Loading model...")
        self._message(f"Loading the {MODES[mode]} model into GPU memory "
                      f"(about 10-30 s, ~6.5 GB VRAM) from {self.weights_dir}...")
        self._update_buttons()
        threading.Thread(target=self._load_worker, args=(mode, role_idx, style),
                         name="mrt3-load", daemon=True).start()

    def _begin_pending(self) -> None:
        pending, self._pending = self._pending, None
        if pending is not None and not self._closing:
            self._start_session(*pending)

    def _start_session(self, out: dict, inp: dict, buffer_frames: int, record: bool) -> None:
        from .session import LiveSession, SessionError
        # a fresh random sampler seed per Start..Stop session (stored in the JSON)
        if hasattr(self.engine, "reseed"):
            self.engine.reseed()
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
        c0 = self.engine.controls if self.engine is not None else {}
        self.ctrl_events = [{"event": "start", "t_s": 0.0,
                             "role": ROLES[self._role_index()],
                             "prompt": self.prompt_text,
                             "style": list(c0.get("style", [])),
                             "top_k": c0.get("top_k"),
                             "temperature": c0.get("temperature"),
                             "seed": c0.get("seed")}]
        self._set_state("Running")
        role_name = ROLES[self._role_index()]
        prompt_note = f", prompt '{self.prompt_text}'" if self.prompt_text else ""
        self._message(
            f"Running: {MODES[self.engine.mode]}, buffer {buffer_frames} frames "
            f"({buffer_frames * 40} ms output queue), role {role_name}{prompt_note}, "
            f"top-k {TOP_K} / T {TEMPERATURE:.1f}, seed {self.engine.controls['seed']}; "
            f"WASAPI exclusive 48 kHz. Out: {out['name']} | In: {inp['name']}. "
            f"Press Stop to finish.")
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
            if self.engine is not None:
                c = self.engine.controls
                res_used = self.style_resolution_applied
                if res_used is None and self.prompt_text:
                    res_used = self.cfg.get("style_resolution", 4)
                res["controls"] = {
                    "prompt": self.prompt_text,
                    "style": c["style"],
                    "style_resolution": res_used if self.prompt_text else None,
                    "role": (ROLES[c["role"]] if 0 <= c["role"] < len(ROLES)
                             else c["role"]),
                    "top_k": c["top_k"],
                    "temperature": c["temperature"],
                    "seed": c["seed"],
                    "events": self.ctrl_events,
                }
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
        self._set_state("Downloading model files...")
        self._message(f"Downloading model files (4.9 GB weights + 0.6 GB style prompt "
                      f"encoder) into {self.weights_dir}. Complete files are kept, "
                      f"partial downloads resume, each file is verified by sha256.")
        self._update_buttons()
        threading.Thread(target=self._download_worker, name="mrt3-setup",
                         daemon=True).start()

    def _on_doctor(self) -> None:
        self._message("Running Doctor checks (GPU, int4 op, weight checksums, WASAPI endpoints)...")
        threading.Thread(target=self._doctor_worker, name="mrt3-doctor",
                         daemon=True).start()

    def _on_about(self) -> None:
        from .setup import prompt_dir  # noqa: F401  (bound for the path below)
        notice = ""
        p = ROOT / "NOTICE"
        if p.is_file():
            notice = p.read_text(encoding="utf-8", errors="replace").strip()
        text = (f"{APP_NAME} {APP_VERSION}\n"
                f"Windows realtime accompaniment host for MRT3.\n"
                f"Repository: {REPO_URL}\n\n"
                f"Code: Apache-2.0. Model weights: CC-BY-4.0, downloaded separately,\n"
                f"not included in the repository.\n"
                f"Not affiliated with or endorsed by Google or the Magenta project.\n\n"
                f"Settings and sessions: {app_home()}\n"
                f"Weights: {self.weights_dir}\n"
                f"Style prompt encoder: {prompt_dir(self.weights_dir)} "
                f"(MusicCoCa TFLite models, CC-BY-4.0)\n\n"
                f"--- Donations ---\n"
                f"Boosty (cards, Telegram Stars): {DONATE_URL}\n"
                f"Bitcoin (BTC, native SegWit): {DONATE_BTC}\n"
                f"Ethereum (ETH, ERC-20): {DONATE_ETH}\n"
                f"Send BTC only on Bitcoin and ETH/ERC-20 only on Ethereum.\n\n"
                f"--- NOTICE ---\n{notice}")
        self._show_text(f"About {APP_NAME}", text)

    def _on_donate(self) -> None:
        try:
            webbrowser.open(DONATE_URL, new=2)
        except Exception as e:  # pragma: no cover - depends on the desktop
            self._message(f"Could not open the browser ({e}). Donation link: {DONATE_URL}")

    # ---- queue / polling -------------------------------------------------
    def _handle_event(self, kind: str, payload) -> None:
        if kind == "loaded":
            mode, eng = payload
            self.loading = False
            self.engine = eng
            try:
                eng.set_role(self._role_index())
                eng.set_style(list(self.style_tokens) if self.style_tokens else None)
            except Exception:
                pass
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
        elif kind == "prompt_done":
            _text, _res, out, error = payload
            self.prompt_busy = False
            self._update_buttons()
            if error:
                self.prompt_status.config(foreground="#9b1c1c",
                                          text=f"Prompt not applied: {error}")
                self._message(f"Style prompt failed: {error}", error=True)
            else:
                self.prompt_text = out["prompt"]
                self.style_tokens = list(out["tokens"])
                self.style_resolution_applied = out["resolution"]
                self.prompt_var.set(out["prompt"])
                self._persist(devices=False)
                self._set_prompt_status()
                self._apply_style_to_engine()
                self._note_control("prompt", prompt=out["prompt"], tokens=out["tokens"],
                                   resolution=out["resolution"])
                toks = " ".join(str(t) for t in out["tokens"])
                if self.session is not None:
                    where = " Applies from the next frame."
                elif self.engine is not None:
                    where = " The model uses it at the next Start."
                else:
                    where = ""
                self._message(f"Style prompt '{self.prompt_text}' -> tokens [{toks}] "
                              f"(resolution {out['resolution']}).{where}")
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
            self._update_model_labels()
            self._message("Model files downloaded and verified (weights + style prompt "
                          "encoder, size + sha256). You can press Start or apply a "
                          "style prompt now.")
            self._update_buttons()
            want = self.prompt_var.get().strip()
            if want and not self.prompt_text:
                self._on_apply_prompt()
        elif kind == "weights_error":
            error_text, base_done = payload
            self.downloading = False
            self._set_state("Idle")
            self._update_model_labels()
            if base_done:
                self._message(f"Model weights are ready, but the style prompt encoder "
                              f"download failed: {error_text}. You can press Start; "
                              f"retry '{DL_LABEL}' later for the prompt field.", error=True)
            else:
                self._message(f"Model download failed: {error_text}", error=True)
            self._update_buttons()
        elif kind == "wcheck_progress":
            run, name, done, total = payload
            d = self._wdialog
            if self._dialog_alive(d) and run == d["info"]["run"]:
                pct = 100.0 * done / total if total else 0.0
                d["status"].config(foreground="#333333",
                                   text=f"Checking {name}: sha256 {pct:.0f}% ...")
        elif kind == "wcheck_done":
            run, path, report, prep, error = payload
            d = self._wdialog
            if not self._dialog_alive(d) or run != d["info"]["run"]:
                return
            d["set_busy"](False)
            if error:
                d["status"].config(text=f"Check failed: {error}", foreground="#9b1c1c")
                return
            problems = report_problems(report or {})
            if problems:
                d["status"].config(
                    foreground="#9b1c1c",
                    text="Not usable:\n  " + "\n  ".join(problems) +
                         "\nUse 'Download model files here' to fetch missing or corrupt files.")
            else:
                prep = prep or {}
                pp = report_problems(prep)
                if not prep or all(not e["present"] for e in prep.values()):
                    note = ("\nStyle prompt encoder (musiccoca/): not present "
                            "(optional; needed for the style prompt field).")
                elif pp:
                    note = ("\nStyle prompt encoder (musiccoca/): " + "; ".join(pp) +
                            " - click 'Download model files here' to fix it.")
                else:
                    note = "\nStyle prompt encoder (musiccoca/): verified."
                d["status"].config(
                    foreground="#1a4d1a",
                    text="Both weight files verified (size + sha256). "
                         "This folder is now in use." + note)
                self._set_weights_dir(path)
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
            msg += f"\nClick '{DL_LABEL}' to fetch and verify them."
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

        def _copy() -> None:
            win.clipboard_clear()
            win.clipboard_append(text)

        btns = ttk.Frame(frame)
        btns.grid(row=1, column=0, columnspan=2, pady=(8, 0))
        ttk.Button(btns, text="Copy", command=_copy).pack(side="left", padx=(0, 6))
        ttk.Button(btns, text="Close", command=win.destroy).pack(side="left")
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
    if app.loading or app.downloading or app.prompt_busy:
        os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
