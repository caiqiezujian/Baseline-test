"""Whisper large-v3 on the vLLM 0.11.1 encoder-decoder path, LocalAgreement-2."""
import json
import re
from pathlib import Path

from runtime import RATE
from vllm_stream import WindowEngine


# Compare words, individual CJK characters and punctuation, preserving the spelling.
_CJK = r"\u3400-\u9fff\u3040-\u30ff"
_WORD = rf"[^\W_{_CJK}]+"
_UNITS = re.compile(rf"[{_CJK}]|{_WORD}(?:['’]{_WORD})*|\S")


def agree(previous, current):
    """Two-pass agreement candidate. Never edit the model's current hypothesis."""
    end = 0
    for a, b in zip(_UNITS.finditer(previous), _UNITS.finditer(current)):
        if a.group() != b.group():
            break
        end = b.end()
    return current[:end]


class Engine(WindowEngine):
    def prepare(self, options):
        if self.cfg["window_ms"] > 30000 or self.cfg["max_model_len"] > 448:
            raise ValueError("Whisper large-v3 supports at most 30 s and 448 decoder positions")
        if self.cfg["max_new_tokens"] + 4 > self.cfg["max_model_len"]:
            raise ValueError("Reserve four decoder prompt tokens")
        if not re.fullmatch("[a-z]{2,3}", self.cfg["language"]):
            raise ValueError("Use the Whisper source language code, e.g. en or zh")
        path = Path(options["model"]) / "config.json"
        meta = json.loads(path.read_text(encoding="utf-8"))
        if (meta.get("model_type"), meta.get("num_mel_bins"), meta.get("decoder_layers")) != ("whisper", 128, 32):
            raise ValueError(f"Expected Whisper large-v3, check {path}")
        # vLLM 0.11.1 disables chunked encoder input for Whisper. Its automatic
        # batch budget can be capped at max_num_seqs * 448, below one full
        # 1500-position audio input. Keep decoder positions separate.
        options.setdefault("max_num_batched_tokens", meta.get("max_source_positions", 1500))

    def sampling_options(self):
        code = self.cfg["language"]
        self.prompt = f"<|startoftranscript|><|{code}|><|transcribe|><|notimestamps|>"
        if len(self.tokenizer.encode(self.prompt, add_special_tokens=False)) != 4:
            raise ValueError(f"Invalid Whisper prompt: {self.prompt}")
        return {"skip_special_tokens": True}

    def build_request(self, waveform, state):
        return {
            "encoder_prompt": {"prompt": "", "multi_modal_data": {"audio": (waveform, RATE)}},
            "decoder_prompt": self.prompt,
        }

    def read_output(self, output, state):
        text = output.strip()
        stable = agree(state.get("previous", ""), text)
        state["previous"] = text
        return text, stable
