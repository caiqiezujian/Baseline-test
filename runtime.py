"""Small in-process API. No file format, transport or scoring policy."""
from __future__ import annotations

import importlib
import json
import os
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RATE = 16_000
MODELS = (
    "qwen3_asr", "voxtral_realtime", "nemotron_3_5_asr_streaming",
    "parakeet_rnnt_multilingual", "canary_1b_v2", "paraformer_zh_streaming",
    "whisper_large_v3",
)


@dataclass(frozen=True)
class Update:
    """Current full hypothesis. None means the backend did not declare a stable prefix."""
    text: str
    confirmed: str | None = None
    final: bool = False
    warning: str | None = None


def read_config(name, *, batch_size=None):
    if name not in MODELS:
        raise ValueError(f"Unknown baseline {name!r}. Choose from {MODELS}")
    runtime = json.loads((ROOT / "runtime.json").read_text(encoding="utf-8"))
    cfg = json.loads((ROOT / name / "config.json").read_text(encoding="utf-8"))
    if batch_size is None:
        batch_size = cfg.get("batch_size", 1)
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError(f"{name}: batch_size must be a positive integer")
    cfg["batch_size"] = batch_size
    if name in {"qwen3_asr", "whisper_large_v3"}:
        runtime["vllm_options"]["max_num_seqs"] = batch_size
    if "model_path" in cfg:
        if not cfg["model_path"].strip():
            raise ValueError(f"{name}: empty model_path")
        path = ROOT / Path(runtime["weights_root"]).expanduser() / Path(cfg["model_path"]).expanduser()
        cfg["model_path"] = str(path.resolve())
    return runtime, cfg


def check_versions(expected):
    from packaging.version import Version

    errors = []
    for package, target in expected.items():
        try:
            actual = Version(metadata.version(package))
        except metadata.PackageNotFoundError:
            errors.append(f"{package} missing")
            continue
        # Some CUDA wheels report a bare public version in their distribution metadata.
        if actual != Version(target) and str(actual) != Version(target).public:
            errors.append(f"{package}={actual}, expected {target}")
    if errors:
        raise RuntimeError("OmniCommit Fourth / Flex_web version mismatch: " + ", ".join(errors))


def load(name, *, batch_size=None):
    """Load one engine per process. Each engine.stream(chunks) starts an independent stream."""
    runtime, cfg = read_config(name, batch_size=batch_size)
    if "model_path" in cfg:
        path = Path(cfg["model_path"])
        valid = path.is_file() if name in {"nemotron_3_5_asr_streaming", "canary_1b_v2"} else path.is_dir()
        if not valid:
            raise FileNotFoundError(f"{name}: missing local model {path}. Check {name}/config.json")
    check_versions(runtime["versions"])
    # Set before importing any inference package. Nothing is installed or fetched.
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", VLLM_NO_USAGE_STATS="1")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    module = importlib.import_module(f"{name}.inference")
    engine = module.Engine(cfg, runtime)
    engine.batch_size = cfg["batch_size"]
    return engine


def audio(chunks):
    """16 kHz mono PCM in memory. Never consume another packet before it is needed."""
    for chunk in chunks:
        x = np.asarray(chunk)
        if x.ndim != 1:
            raise ValueError("Expected mono audio, shape (samples,)")
        if not x.size:
            continue
        if x.dtype == np.int16:
            x = x.astype(np.float32) / 32768.0
        elif x.dtype.kind == "f":
            x = np.ascontiguousarray(x, dtype=np.float32)
        else:
            raise TypeError("Expected float PCM or signed int16 samples")
        if not np.isfinite(x).all():
            raise ValueError("Non-finite PCM samples")
        yield x


def blocks(chunks, size, *, first=None):
    """Yield (block, eof). A final empty block flushes exact multiples without lookahead."""
    if size <= 0 or (first is not None and first <= 0):
        raise ValueError("Block sizes must be positive")
    buf = np.empty(first or size, dtype=np.float32)
    used = 0
    for x in audio(chunks):
        while x.size:
            take = min(buf.size - used, x.size)
            buf[used:used + take] = x[:take]
            x = x[take:]
            used += take
            if used == buf.size:
                yield buf, False
                buf = np.empty(size, dtype=np.float32)
                used = 0
    yield buf[:used], True


def _unspaced(char):
    # Han, Kana, Thai, Lao, Burmese and Khmer normally do not use word spaces.
    return ("\u3040" <= char <= "\u30ff" or "\u3400" <= char <= "\u9fff"
            or "\U00020000" <= char <= "\U000323af" or "\u0e00" <= char <= "\u0eff"
            or "\u1000" <= char <= "\u109f" or "\u1780" <= char <= "\u17ff")


def join_text(left, right):
    """Join independently decoded phrases while preserving existing whitespace."""
    if not left or not right:
        return left + right
    a, b = left[-1], right[0]
    space = (not _unspaced(a) and not _unspaced(b) and b.isalnum()
             and (a.isalnum() or a in ".,!?;:…)]}”»"))
    return left + (" " if space else "") + right


def restore_nemo(cfg):
    import torch
    from nemo.collections.asr.models import ASRModel

    device = torch.device(cfg["device"])
    model = ASRModel.restore_from(restore_path=cfg["model_path"], map_location=device)
    model = model.to(device=device, dtype=torch.float32).eval()
    model.preprocessor.featurizer.dither = 0.0
    model.preprocessor.featurizer.pad_to = 0
    if model.cfg.preprocessor.sample_rate != RATE:
        raise ValueError("Expected a 16 kHz NeMo checkpoint")
    return model
