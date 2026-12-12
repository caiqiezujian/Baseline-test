"""Shared greedy vLLM inference for Qwen3-ASR and Whisper."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from runtime import RATE, Update, blocks, join_text


@dataclass
class _Window:
    """One recording's PCM window, transcript history and model-specific state."""

    audio: np.ndarray
    used: int = 0
    history: str = ""
    hypothesis: str = ""
    state: dict = field(default_factory=dict)

    def append(self, pcm):
        self.audio[self.used:self.used + pcm.size] = pcm
        self.used += pcm.size
        return self.audio[:self.used]

    def update(self, eof, stable=None):
        text = join_text(self.history, self.hypothesis)
        if eof or self.used == self.audio.size:
            if self.used:
                self.history = join_text(self.history, self.hypothesis.strip())
            self.used = 0
            self.hypothesis = ""
            self.state.clear()
            return Update(self.history, self.history, eof)
        prefix = join_text(self.history, stable) if stable is not None else (self.history or None)
        return Update(text, prefix)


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

    def generate_batch(self, requests):
        results = self.model.generate(requests, self.sampling, use_tqdm=False)
        if len(results) != len(requests):
            raise RuntimeError(f"vLLM returned {len(results)} results for {len(requests)} requests")
        texts = []
        for result in results:
            output, = result.outputs
            if output.finish_reason != "stop":
                raise RuntimeError(f"Incomplete generation ({output.finish_reason}). Check token budget.")
            texts.append(output.text)
        return texts

    def stream(self, chunks):
        for _, update in self.stream_batch([chunks]):
            yield update

    def stream_batch(self, streams):
        """Advance each live recording one step per vLLM call, in request order."""
        step = self.cfg["step_ms"] * RATE // 1000
        size = self.cfg["window_ms"] * RATE // 1000
        active = {i: (blocks(chunks, step), _Window(np.empty(size, np.float32)))
                  for i, chunks in enumerate(streams)}
        while active:
            pending, requests = [], []
            for i, (packets, window) in list(active.items()):
                pcm, eof = next(packets)
                if eof:
                    del active[i]
                if not pcm.size:
                    # An exact step boundary needs a final update but no extra decode.
                    yield i, window.update(True)
                    continue
                requests.append(self.build_request(window.append(pcm), window.state))
                pending.append((i, window, eof))
            if not requests:
                break
            outputs = self.generate_batch(requests)
            for (i, window, eof), output in zip(pending, outputs):
                window.hypothesis, stable = self.read_output(output, window.state)
                yield i, window.update(eof, stable)
