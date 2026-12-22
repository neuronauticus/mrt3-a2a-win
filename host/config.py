"""App paths and persisted settings for the GUI (and shared helpers).

Home directory resolution:
  1. ``$MRT3_A2A_HOME`` if set (tests, custom setups);
  2. ``<project>/data`` when a ``portable.flag`` file sits next to the project
     root (portable folder build - config/sessions stay inside the folder);
  3. ``%APPDATA%/mrt3-a2a`` on a normal Windows install.

Layout under the home directory::

    config.json        last devices, mode, buffer, role, prompt, weights_dir
    sessions/          YYYYMMDD_HHMMSS.json (+ .wav when recording)

Weights / model files directory: explicit argument, then ``$MRT3_WEIGHTS``,
then ``weights_dir`` saved in ``config.json``, then ``<project>/weights``.
The CLI keeps writing benchmark results to ``results/``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

APP_NAME = "MRT3 A2A"
APP_VERSION = "0.2.1"

ROLE_NAMES = ("bass", "drums", "other", "bass+drums", "bass+other", "drums+other",
              "bass+drums+other")
DEFAULT_ROLE = "bass+drums"

DEFAULT_CONFIG = {
    "out": None,            # {"name", "hostapi", "index"} or None
    "in": None,
    "mode": "lowlatency",   # "lowlatency" | "quality"
    "buffer_frames": 4,     # 4 (default) | 3
    "record": False,
    "role": DEFAULT_ROLE,   # accompaniment role, see ROLE_NAMES
    "prompt": "",           # style prompt text ("" = built-in preset, no style claim)
    "style_resolution": 4,  # 1..12 MusicCoCa tokens used for the prompt
    "weights_dir": "",      # "" = <project>/weights; otherwise a folder chosen in the window
}


def app_home() -> Path:
    env = os.environ.get("MRT3_A2A_HOME")
    if env:
        return Path(env)
    if (ROOT / "portable.flag").exists():
        return ROOT / "data"
    base = os.environ.get("APPDATA")
    if base:
        return Path(base) / "mrt3-a2a"
    return Path.home() / ".mrt3-a2a"


def config_path() -> Path:
    return app_home() / "config.json"


def sessions_dir() -> Path:
    return app_home() / "sessions"


def _read_config_file() -> dict:
    try:
        data = json.loads(config_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def weights_dir(cli=None) -> Path:
    """Resolve the model directory: CLI flag > env > saved setting > default."""
    if cli:
        return Path(cli)
    env = os.environ.get("MRT3_WEIGHTS")
    if env:
        return Path(env)
    saved = _read_config_file().get("weights_dir")
    if isinstance(saved, str) and saved.strip():
        return Path(saved.strip())
    return ROOT / "weights"


def load_config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    data = _read_config_file()
    for k in DEFAULT_CONFIG:
        if k in data:
            cfg[k] = data[k]
    if not isinstance(cfg.get("weights_dir"), str):
        cfg["weights_dir"] = ""
    if cfg.get("mode") not in ("lowlatency", "quality"):
        cfg["mode"] = "lowlatency"
    try:
        cfg["buffer_frames"] = int(cfg.get("buffer_frames"))
    except (TypeError, ValueError):
        cfg["buffer_frames"] = 4
    if cfg["buffer_frames"] not in (3, 4):
        cfg["buffer_frames"] = 4
    if cfg.get("role") not in ROLE_NAMES:
        cfg["role"] = DEFAULT_ROLE
    if not isinstance(cfg.get("prompt"), str):
        cfg["prompt"] = ""
    try:
        res = int(cfg.get("style_resolution"))
    except (TypeError, ValueError):
        res = 4
    cfg["style_resolution"] = min(12, max(1, res))
    cfg["record"] = bool(cfg.get("record"))
    for key in ("out", "in"):
        dev = cfg.get(key)
        if not (isinstance(dev, dict) and isinstance(dev.get("name"), str)):
            cfg[key] = None
    return cfg


def save_config(cfg: dict) -> Path:
    p = config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    data = {k: cfg.get(k, DEFAULT_CONFIG[k]) for k in DEFAULT_CONFIG}
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)
    return p
