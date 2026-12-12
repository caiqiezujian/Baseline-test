"""NeMo streaming AED. Decode the central frames while reserving real right context."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np

from runtime import RATE, Update, audio, join_text, restore_nemo


@dataclass
class _Session:
    computer: object
    state: object
    buffer: object
    seen: int = 0


def packets(chunks, step, right, limit):
    """First chunk includes right context. Drain it on EOF, even on an exact boundary."""
    if step <= 0 or right <= 0 or limit < step + right:
        raise ValueError("Require positive chunk and right context fitting within window_ms")
    offset = 0
    buf = np.empty(step + right, np.float32)
    used = 0
    for x in audio(chunks):
        while x.size:
            take = min(x.size, buf.size - used)
            buf[used:used + take] = x[:take]
            used += take
            x = x[take:]
            if used < buf.size:
                continue
            offset += used
            yield buf, offset == limit
            if offset == limit:
                offset = 0
            used = 0
            buf = np.empty(min(limit - offset, step if offset else step + right), np.float32)
    if offset or used:
        yield buf[:used], True


class Engine:
    def __init__(self, cfg, runtime):
        import torch
        from omegaconf import OmegaConf
        from nemo.collections.asr.parts.submodules.aed_decoding import return_decoder_input_ids
        from nemo.collections.asr.parts.submodules.multitask_decoding import (
            AEDStreamingDecodingConfig, MultiTaskDecodingConfig,
        )
        from nemo.collections.asr.parts.utils.streaming_utils import ContextSize

        self.cfg = cfg
        self.model = restore_nemo(cfg)
        self.model.change_decoding_strategy(MultiTaskDecodingConfig(strategy="greedy"))
        self.decoding = AEDStreamingDecodingConfig(**cfg["decoding"])
        self.samples = ContextSize(**{k: cfg[k + "_ms"] * RATE // 1000 for k in ("left", "chunk", "right")})
        self.frame = round(RATE * self.model.cfg.preprocessor.window_stride) * self.model.encoder.subsampling_factor
        if any(n % self.frame for n in (self.samples.left, self.samples.chunk, self.samples.right)):
            raise ValueError(f"Canary contexts must be multiples of {self.frame} samples")
        self.frames = self.samples.subsample(factor=self.frame)
        prompt = dict(source_lang=cfg["language"], target_lang=cfg["language"], task="asr", pnc=cfg["pnc"])
        with torch.inference_mode():
            self.ids = return_decoder_input_ids(OmegaConf.create({"batch_size": 1, "prompt": prompt}), self.model)

    def _session(self):
        import torch
        from nemo.collections.asr.parts.submodules.aed_decoding import GreedyBatchedStreamingAEDComputer
        from nemo.collections.asr.parts.utils.streaming_utils import StreamingBatchedAudioBuffer

        computer = GreedyBatchedStreamingAEDComputer(
            self.model, frame_chunk_size=self.frames.chunk, decoding_cfg=replace(self.decoding)
        )
        state = computer.initialize_aed_model_state(
            asr_model=self.model, decoder_input_ids=self.ids, batch_size=1, context_encoder_frames=self.frames,
            chunk_secs=self.samples.chunk / RATE, right_context_secs=self.samples.right / RATE,
        )
        # NeMo's state buffer can be smaller than the Wait-k config's default.
        computer.decoding_cfg.max_generation_length = state.max_generation_length
        buffer = StreamingBatchedAudioBuffer(1, self.samples, dtype=torch.float32, device=self.model.device)
        return _Session(computer, state, buffer)

    def _append(self, session, pcm, last):
        import torch

        if not session.seen and pcm.size < self.frame:
            pcm = np.pad(pcm, (0, self.frame - pcm.size))
        x = torch.from_numpy(pcm).to(self.model.device).unsqueeze(0)
        lengths = torch.tensor([pcm.size], device=x.device)
        final = torch.tensor([last], device=x.device)
        session.buffer.add_audio_batch_(x, audio_lengths=lengths, is_last_chunk=last, is_last_chunk_batch=final)
        session.seen += pcm.size
        session.state.is_last_chunk_batch = final
        session.state.prev_encoder_shift = (session.seen - session.buffer.samples.shape[1]) // self.frame

    def _decode(self, session, encoded, length, last):
        from nemo.collections.asr.models.aed_multitask_models import lens_to_mask

        central = session.buffer.context_size_batch.subsample(factor=self.frame)
        visible = length if last else central.left + central.chunk
        if self.decoding.streaming_policy == "alignatt":
            # NeMo slices off sink frames on every query, including the
            # second query of short *non-final* chunks. Leave one visible.
            frames = encoded.shape[1] if last else (session.buffer.samples.size(1) - self.samples.right) // self.frame
            session.computer.decoding_cfg.exclude_sink_frames = min(
                self.decoding.exclude_sink_frames, max(0, frames - 1)
            )
        mask = lens_to_mask(visible, encoded.shape[1]).to(encoded.dtype)
        session.state = session.computer(
            encoder_output=encoded, encoder_output_len=visible,
            encoder_input_mask=mask, prev_batched_state=session.state,
        )
        end = int(session.state.current_context_lengths[0])
        if end >= session.state.max_generation_length - 1:
            raise RuntimeError("Canary decoder buffer full. Reduce window_ms.")
        ids = session.state.pred_tokens_ids[0, self.ids.shape[1]:end].tolist()
        return self.model.tokenizer.ids_to_text(ids).strip()

    def stream_batch(self, streams):
        """Batch equal-sized encoder windows. Keep AED caches and EOS local to each recording."""
        import torch

        limit = self.cfg["window_ms"] * RATE // 1000
        active = {i: packets(chunks, self.samples.chunk, self.samples.right, limit)
                  for i, chunks in enumerate(streams)}
        history = [""] * len(active)
        sessions = {}
        while active:
            groups = defaultdict(list)
            for i in list(active):
                packet = next(active[i], None)
                if packet is None:
                    del active[i]
                    yield i, Update(history[i], history[i], True)
                    continue
                pcm, last = packet
                with torch.inference_mode():
                    if i not in sessions:
                        sessions[i] = self._session()
                    self._append(sessions[i], pcm, last)
                    groups[sessions[i].buffer.samples.shape[1]].append((i, last))

            for group in groups.values():
                with torch.inference_mode():
                    buffers = [sessions[i].buffer for i, _ in group]
                    _, lengths, encoded, _ = self.model(
                        input_signal=torch.cat([b.samples for b in buffers]),
                        input_signal_length=torch.cat([b.context_size_batch.total() for b in buffers]),
                    )
                for row, (i, last) in enumerate(group):
                    with torch.inference_mode():
                        part = slice(row, row + 1)
                        text = self._decode(sessions[i], encoded[part], lengths[part], last)
                        current = join_text(history[i], text)
                        if last:
                            history[i] = current
                            del sessions[i]
                    yield i, Update(current, current)

    def stream(self, chunks):
        for _, update in self.stream_batch([chunks]):
            yield update
