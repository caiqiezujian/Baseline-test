"""Causal audio-in, one greedy text token every 80 ms after prefill."""
from __future__ import annotations

import base64
import codecs
import json
from pathlib import Path

import numpy as np

from runtime import RATE, Update, blocks


def frames(chunks, left, delay):
    """One analysis window per step. Preserve exactly n_fft-hop samples of overlap."""
    tick, fft, hop = 1280, 400, 160
    guard = fft // 2 - hop
    context = np.zeros(left * tick + fft // 2, np.float32)
    first = (1 + delay) * tick + guard
    seen = 0
    for pcm, eof in blocks(chunks, tick, first=first):
        seen += pcm.size
        if not seen:
            return
        if eof:
            # Mistral streaming padding includes the delayed frames and 10 drain tokens.
            pcm = np.pad(pcm, (0, (-seen) % tick + (delay + 11) * tick + guard))
        while len(pcm):
            n = first or tick
            if len(pcm) < n:
                raise RuntimeError("Incomplete Voxtral frame")
            signal = np.concatenate((context, pcm[:n]))
            yield signal, eof
            context = signal[-(fft - hop):]
            first = 0
            pcm = pcm[n:]


class Engine:
    def __init__(self, cfg, runtime):
        import torch
        from safetensors import safe_open
        from transformers.audio_utils import mel_filter_bank
        from .torch_model import Realtime

        path = Path(cfg["model_path"])
        meta = json.loads((path / "config.json").read_text(encoding="utf-8"))
        processor = json.loads((path / "processor_config.json").read_text(encoding="utf-8"))
        features = processor["feature_extractor"]
        if (features["sampling_rate"], features["n_fft"], features["hop_length"],
                features["feature_size"], meta["audio_length_per_tok"]) != (RATE, 400, 160, 128, 8):
            raise ValueError("Expected the Voxtral Realtime 2602 frontend")
        self.log_max = features["global_log_mel_max"]
        self.delay = cfg["delay_tokens"]
        if type(self.delay) is not int or not 1 <= self.delay <= 30:
            raise ValueError("Use 1 to 30 delay tokens of 80 ms")
        tok = json.loads((path / "tekken.json").read_text(encoding="utf-8"))
        self.left = tok["audio"]["streaming_n_left_pad_tokens"]
        specials = {v["token_str"]: v["rank"] for v in tok["special_tokens"]}
        self.pad = specials["[STREAMING_PAD]"]
        self.bos = meta["text_config"]["bos_token_id"]
        self.eos = meta["text_config"]["eos_token_id"]
        offset = tok["config"]["default_num_special_tokens"]
        self.vocab = {offset + v["rank"]: base64.b64decode(v["token_bytes"]) for v in tok["vocab"]}
        self.device = torch.device(cfg["device"])
        self.hann = torch.hann_window(400, device=self.device)
        filters = mel_filter_bank(201, 128, 0.0, 8000.0, RATE, norm="slaney", mel_scale="slaney")
        self.filters = torch.as_tensor(filters.T, device=self.device, dtype=torch.float32)
        dtype = getattr(torch, cfg["dtype"])
        # Select the Transformers weights explicitly when both Mistral and HF files exist.
        with safe_open(str(path / "model.safetensors"), framework="pt", device="cpu") as weights:
            tensors = {k: weights.get_tensor(k).to(device=self.device, dtype=dtype) for k in weights.keys()}
        self.model = Realtime(meta, tensors, self.delay)

    def stream(self, chunks):
        for _, update in self.stream_batch([chunks]):
            yield update

    def _next_tokens(self, signals, ids, state, keep):
        import torch

        with torch.inference_mode():
            if state and keep is not None:
                self.model.keep_rows(state, keep)
            wave = torch.from_numpy(np.stack(signals)).to(self.device)
            spectrum = torch.stft(wave, 400, 160, window=self.hann, center=False, return_complex=True)
            mel = (self.filters @ spectrum.abs().square()).clamp_min(1e-10).log10()
            mel = (mel.clamp_min(self.log_max - 8) + 4) / 4
            logits = self.model.logits(mel, ids, state)
            return logits.argmax(dim=-1).tolist()

    def stream_batch(self, streams):
        """Run a fixed group in lockstep, shrinking the caches as utterances end."""
        readers = [frames(chunks, self.left, self.delay) for chunks in streams]
        active = list(range(len(readers)))
        ids = [[self.bos] + [self.pad] * (self.left + self.delay) for _ in active]
        decoders = [codecs.getincrementaldecoder("utf-8")(errors="replace") for _ in active]
        texts = [""] * len(active)
        state = {}
        while active:
            keep, signals, draining = [], [], []
            for row, i in enumerate(active):
                packet = next(readers[i], None)
                if packet is None:
                    texts[i] += decoders[i].decode(b"", final=True)
                    yield i, Update(texts[i], texts[i], True)
                    continue
                signal, eof = packet
                keep.append(row)
                signals.append(signal)
                draining.append(eof)
            if not keep:
                return

            if len(keep) < len(active):
                active = [active[row] for row in keep]
            else:
                keep = None
            tokens = self._next_tokens(signals, [ids[i] for i in active], state, keep)
            if len(tokens) != len(active):
                raise RuntimeError("Voxtral returned an unexpected batch size")
            for i, token, eof in zip(active, tokens, draining):
                if token == self.eos:
                    if not eof:
                        raise RuntimeError(f"Voxtral generated EOS before input {i} ended")
                    readers[i].close()
                    continue
                ids[i] = [token]
                texts[i] += decoders[i].decode(self.vocab.get(token, b""))
                yield i, Update(texts[i], texts[i])
