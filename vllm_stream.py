"""Shared greedy vLLM inference for Qwen3-ASR and Whisper."""
from __future__ import annotations

import numpy as np

from runtime import RATE, Update, blocks, join_text


class WindowEngine:
    def __init__(self, cfg, runtime):
        self.cfg = cfg
        if cfg["step_ms"] <= 0 or cfg["window_ms"] <= 0 or cfg["window_ms"] % cfg["step_ms"]:
            raise ValueError("window_ms must be a positive multiple of step_ms")
        if not 0 < cfg["max_new_tokens"] < cfg["max_model_len"]:
            raise ValueError("Invalid vLLM generation budget")
        options = dict(runtime["vllm_options"])
        options.update(model=cfg["model_path"], trust_remote_code=False,
                       max_model_len=cfg["max_model_len"],
                       enable_prefix_caching=cfg["enable_prefix_caching"],
                       mm_processor_cache_gb=cfg["mm_processor_cache_gb"],
                       limit_mm_per_prompt={"audio": 1}, generation_config="vllm")
        self.prepare(options)
        from vllm import LLM, SamplingParams

        self.model = LLM(**options)
        self.tokenizer = self.model.get_tokenizer()
        self.sampling = SamplingParams(temperature=0.0, top_p=1.0, top_k=-1,
                                       max_tokens=cfg["max_new_tokens"], **self.sampling_options())

    def sampling_options(self):
        return {}

    def generate(self, request):
        result, = self.model.generate([request], self.sampling, use_tqdm=False)
        output, = result.outputs
        if output.finish_reason != "stop":
            raise RuntimeError(f"Incomplete generation ({output.finish_reason}). Check token budget.")
        return output.text

    def stream(self, chunks):
        step = self.cfg["step_ms"] * RATE // 1000
        buf = np.empty(self.cfg["window_ms"] * RATE // 1000, dtype=np.float32)
        used = 0
        history = ""
        state = {}
        for x, eof in blocks(chunks, step):
            if x.size:
                buf[used:used + x.size] = x
                used += x.size
                hypothesis, stable = self.decode(buf[:used], state)
            if eof or used == buf.size:
                if used:
                    history = join_text(history, hypothesis.strip())
                yield Update(history, history, eof)
                state, used = {}, 0
            else:
                prefix = join_text(history, stable) if stable is not None else (history or None)
                yield Update(join_text(history, hypothesis), prefix)
