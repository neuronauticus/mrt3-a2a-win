"""Text style prompt -> MusicCoCa RVQ tokens for the A2A style conditioning.

Mirrors the upstream `magenta_rt.musiccoca.MusicCoCa` text path (text only, no
audio prompt):

    prompt.lower() -> SentencePiece ids (max 127 + SOS 1) -> text_encoder.tflite
    -> embedding (raw) + seeded mapper noise -> mapper.tflite
    -> L2 normalize -> pretrained_vector_quantizer.tflite -> 12 RVQ tokens

The first `resolution` tokens (default 4, as in the upstream Space and the
preset shipped with the engine) are kept and the rest masked to -1; the
engine's `build_conditioning` expects that 12-token style vector.

The TFLite resources live in `<weights dir>/musiccoca/` and are downloaded and
verified by `host.setup.ensure_prompt_files`.  The Python packages are
optional (`ai-edge-litert`, `sentencepiece`) and imported only when a prompt
is actually encoded, so the base app starts without them.
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from .setup import PROMPT_FILES, SetupError, check_prompt_files, prompt_dir

RVQ_DEPTH = 12
DEFAULT_RESOLUTION = 4
MAX_TEXT_TOKENS = 128
SOS_ID = 1
EMBED_DIM = 768
_MAPPER_SEED = 0            # fixed noise seed: same prompt -> same tokens


class PromptError(RuntimeError):
    """User-facing prompt encoding failure."""


def missing_prompt_files(weights_dir) -> list[str]:
    return [name for name, e in check_prompt_files(weights_dir, verify_hash=False).items()
            if not (e["present"] and e["size_ok"])]


def prompt_deps() -> tuple[bool, str]:
    """Are ai-edge-litert and sentencepiece importable?  (False, reason) if not."""
    try:
        import ai_edge_litert.interpreter  # noqa: F401
        import sentencepiece  # noqa: F401
    except Exception as e:  # ImportError or a DLL load failure
        return False, f"{type(e).__name__}: {e}"
    return True, ""


def prompt_ready(weights_dir) -> tuple[bool, str]:
    """(usable, reason) for the style prompt in this weights directory."""
    missing = missing_prompt_files(weights_dir)
    if missing:
        pdir = prompt_dir(weights_dir)
        return False, (f"Style prompt encoder files are missing in {pdir} "
                       f"({', '.join(missing)}). Click 'Download model files (5.4 GB)' "
                       f"in the app or run setup.cmd.")
    ok, why = prompt_deps()
    if not ok:
        return False, ("Style prompt needs the optional packages ai-edge-litert and "
                       f"sentencepiece ({why}). Run install.cmd to install them.")
    return True, ""


class _Encoder:
    """Lazily loaded TFLite interpreters for the MusicCoCa text path."""

    def __init__(self, directory: Path):
        from ai_edge_litert.interpreter import Interpreter
        import sentencepiece

        self._sp = sentencepiece.SentencePieceProcessor()
        if not self._sp.Load(str(directory / "spm.model")):
            raise PromptError(f"Could not load SentencePiece model {directory / 'spm.model'}")

        def interp(name: str):
            it = Interpreter(model_path=str(directory / name))
            it.allocate_tensors()
            return it

        self._text = interp("text_encoder.tflite")
        self._mapper = interp("mapper.tflite")
        self._quant = interp("pretrained_vector_quantizer.tflite")

        det = self._text.get_input_details()
        ids = [d for d in det if d["dtype"] == np.int32]
        pad = [d for d in det if d["dtype"] == np.float32]
        if len(ids) != 1 or len(pad) != 1:
            raise PromptError("Unexpected text_encoder.tflite inputs: "
                              + ", ".join(f"{d['name']} {d['dtype']} {tuple(d['shape'])}"
                                          for d in det))
        self._ids_det, self._pad_det = ids[0], pad[0]
        self._text_out = self._text.get_output_details()[0]

        m_in = self._mapper.get_input_details()
        if len(m_in) < 2:
            raise PromptError("Unexpected mapper.tflite inputs: "
                              + ", ".join(d["name"] for d in m_in))
        self._mapper_in = m_in[:2]
        self._mapper_out = self._mapper.get_output_details()[0]

        self._quant_in = self._quant.get_input_details()[0]
        self._quant_out = self._quant.get_output_details()[0]

    def encode_full(self, text: str) -> list[int]:
        low = " ".join(str(text).split()).lower()
        if not low:
            raise PromptError("The style prompt is empty.")
        labels = list(self._sp.EncodeAsIds(low))[: MAX_TEXT_TOKENS - 1]
        ids_list = [SOS_ID] + [int(t) for t in labels]
        used = len(ids_list)
        ids = np.zeros(MAX_TEXT_TOKENS, dtype=np.int32)
        ids[:used] = ids_list
        paddings = np.ones(MAX_TEXT_TOKENS, dtype=np.float32)
        paddings[:used] = 0.0

        self._text.set_tensor(self._ids_det["index"],
                              ids.reshape(self._ids_det["shape"]))
        self._text.set_tensor(self._pad_det["index"],
                              paddings.reshape(self._pad_det["shape"]))
        self._text.invoke()
        emb = self._text.get_tensor(self._text_out["index"]).reshape(-1).astype(np.float32)
        if emb.size != EMBED_DIM:
            raise PromptError(f"text_encoder returned {emb.size} values, expected {EMBED_DIM}")

        # Mapper inputs: (raw text embedding, deterministic Gaussian noise).
        rng = np.random.RandomState(_MAPPER_SEED)
        noise = rng.randn(emb.size).astype(np.float32)
        first, second = self._mapper_in
        self._mapper.set_tensor(first["index"], emb.reshape(first["shape"]))
        self._mapper.set_tensor(second["index"], noise.reshape(second["shape"]))
        self._mapper.invoke()
        mapped = self._mapper.get_tensor(self._mapper_out["index"]).reshape(-1).astype(np.float32)
        if mapped.size != EMBED_DIM:
            raise PromptError(f"mapper returned {mapped.size} values, expected {EMBED_DIM}")
        norm = float(np.linalg.norm(mapped))
        if norm > 0:
            mapped = mapped / norm

        qi = self._quant_in
        x = np.asarray(mapped, dtype=qi["dtype"]).reshape(qi["shape"])
        self._quant.set_tensor(qi["index"], x)
        self._quant.invoke()
        raw = self._quant.get_tensor(self._quant_out["index"]).reshape(-1)
        if raw.size < RVQ_DEPTH:
            raise PromptError(f"quantizer returned {raw.size} tokens, expected {RVQ_DEPTH}")
        return [int(t) for t in raw[:RVQ_DEPTH]]


_LOCK = threading.Lock()
_ENCODERS: dict[str, _Encoder] = {}


def _encoder(weights_dir) -> _Encoder:
    d = prompt_dir(weights_dir)
    key = str(d.resolve()) if d.exists() else str(d)
    enc = _ENCODERS.get(key)
    if enc is not None:
        return enc
    ok, why = prompt_ready(weights_dir)
    if not ok:
        raise PromptError(why)
    try:
        enc = _Encoder(d)
    except PromptError:
        raise
    except Exception as e:
        raise PromptError(f"Could not load the style prompt encoder from {d}: "
                          f"{type(e).__name__}: {e}") from e
    _ENCODERS[key] = enc
    return enc


def encode_prompt(weights_dir, text: str,
                  resolution: int = DEFAULT_RESOLUTION) -> dict:
    """Encode a text prompt to the 12-token style vector for the A2A engine.

    Returns {"prompt", "tokens", "raw_tokens", "resolution", "dir"}.
    Tokens beyond `resolution` are -1 (masked).  Blocking CPU work: call it
    from a background thread in the GUI.
    """
    res = max(1, min(int(resolution), RVQ_DEPTH))
    with _LOCK:
        enc = _encoder(weights_dir)
        raw = enc.encode_full(text)
    return {
        "prompt": str(text).strip(),
        "tokens": [t if i < res else -1 for i, t in enumerate(raw)],
        "raw_tokens": raw,
        "resolution": res,
        "dir": str(prompt_dir(weights_dir)),
    }


def warmup(weights_dir) -> None:
    """Load the interpreters (background thread) so the first Apply is fast."""
    with _LOCK:
        _encoder(weights_dir)


__all__ = ["PromptError", "SetupError", "DEFAULT_RESOLUTION", "RVQ_DEPTH",
           "encode_prompt", "missing_prompt_files", "prompt_deps", "prompt_ready",
           "prompt_dir", "warmup"]
