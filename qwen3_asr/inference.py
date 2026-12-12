"""Qwen3-ASR prefix rollback on vLLM 0.11.1. No qwen-asr[vllm] dependency."""
import json
import os
from pathlib import Path

from runtime import RATE
from vllm_stream import WindowEngine


def rollback(tokenizer, text, count):
    ids = tokenizer.encode(text, add_special_tokens=False)
    end = max(0, len(ids) - count)
    while end:
        prefix = tokenizer.decode(ids[:end], skip_special_tokens=False)
        if "\ufffd" not in prefix:
            return prefix
        end -= 1
    return ""


class Engine(WindowEngine):
    def prepare(self, options):
        if options["tensor_parallel_size"] != 1:
            raise ValueError("The vLLM 0.11.1 Qwen3-ASR adapter uses one GPU")
        if min(self.cfg["unfixed_token_num"], self.cfg["unfixed_chunk_num"]) < 0:
            raise ValueError("Negative Qwen rollback")
        path = Path(options["model"])
        meta = json.loads((path / "config.json").read_text(encoding="utf-8"))
        if meta.get("model_type") != "qwen3_asr":
            raise ValueError(f"Not a Qwen3-ASR checkpoint: {path}")
        language = self.cfg["language"]
        if language and language not in meta["support_languages"]:
            raise ValueError(f"Unsupported language: {language}. Use English, Chinese or null for auto")
        self.prompt = (f"<|im_start|>system\n{self.cfg['context']}<|im_end|>\n"
                       "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n"
                       "<|im_start|>assistant\n")
        if language:
            self.prompt += f"language {language}<asr_text>"
        # Register the architecture and run in the same process (no site-packages edits).
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        from .vllm_011 import register
        register()
        options["limit_mm_per_prompt"] = {
            "audio": {"count": 1, "length": self.cfg["window_ms"] * RATE // 1000}
        }

    def sampling_options(self):
        vocab = self.tokenizer.get_vocab()
        return {"stop_token_ids": [vocab["<|im_end|>"], vocab["<|endoftext|>"]],
                "skip_special_tokens": False}

    def build_request(self, waveform, state):
        step = state.get("step", 0)
        prefix = ""
        if step >= self.cfg["unfixed_chunk_num"]:
            prefix = rollback(self.tokenizer, state.get("raw", ""), self.cfg["unfixed_token_num"])
        state.update(prefix=prefix, step=step + 1)
        return {"prompt": self.prompt + prefix, "multi_modal_data": {"audio": [waveform]}}

    def read_output(self, output, state):
        raw = state["prefix"] + output
        state["raw"] = raw
        # The prompt prefix constrains the next decode, but is not a model-issued commit.
        return raw.split("<asr_text>", 1)[-1].strip(), None
