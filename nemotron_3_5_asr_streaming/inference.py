"""Prompt-conditioned, cache-aware FastConformer RNN-T using NeMo streaming state."""
from __future__ import annotations

import numpy as np

from runtime import Update, blocks, restore_nemo


def _sizes(value):
    return tuple(value) if isinstance(value, (list, tuple)) else (value, value)


def windows(chunks, hop, fft, sizes, pre_cache, sampling):
    """Bounded mel analysis including left pre-emphasis history and real STFT right context.

    Returns (local PCM, first new mel frame, number of new frames, flush). Extra
    right samples are retained for the next step. Zero padding is only used at EOF.
    """
    initial, stride = sizes
    guard = (fft // 2 + hop - 1) // hop
    retained = np.empty(0, np.float32)
    left = 0
    first = True
    for pcm, eof in blocks(chunks, stride * hop, first=(initial + guard) * hop):
        data = np.concatenate((retained, pcm))
        while len(data) > left * hop:
            available = (len(data) + hop - 1) // hop - left
            width = initial if first else stride
            count = min(width, available)
            last = eof and count == available
            if last:
                count = max(count, sampling[0 if first else 1])
                need = (left + count + guard) * hop
                data = np.pad(data, (0, max(0, need - len(data))))
            yield data, left, count, last
            first = False
            end = left + count
            left = min(end, pre_cache + guard + 1)
            data = data[(end - left) * hop:]
            if not eof or last:
                break
        retained = data.copy()


class Engine:
    def __init__(self, cfg, runtime):
        from nemo.collections.asr.parts.submodules.rnnt_decoding import RNNTDecodingConfig

        self.cfg = cfg
        self.model = model = restore_nemo(cfg)
        attention = cfg["att_context_size"]
        if attention[0] != 56 or attention[1] not in (0, 1, 3, 6, 13):
            raise ValueError("Unsupported Nemotron 3.5 attention context")
        model.encoder.set_default_att_context_size(att_context_size=attention)
        if not hasattr(model, "set_inference_prompt"):
            raise TypeError("Need Nemotron 3.5 with NeMo prompt-conditioned RNN-T support")
        params = RNNTDecodingConfig(strategy="greedy_batch", fused_batch_size=-1)
        model.change_decoding_strategy(params)
        model.set_inference_prompt(cfg["language"])
        model.decoding.set_strip_lang_tags(cfg["strip_lang_tags"])

    def stream(self, chunks):
        import torch
        from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer

        model = self.model
        online = model.cfg.preprocessor.normalize in ("per_feature", "all_feature")
        frontend = CacheAwareStreamingAudioBuffer(model, online_normalization=online)
        spec = frontend.preprocessor.featurizer
        cfg = frontend.streaming_cfg
        if _sizes(cfg.chunk_size) != _sizes(cfg.shift_size):
            raise ValueError("Expected Nemotron's non-overlapping chunked attention")
        context = _sizes(cfg.pre_encode_cache_size)[1]
        sizes = _sizes(cfg.chunk_size)
        samples = _sizes(frontend.sampling_frames or 1)
        cache = model.encoder.get_initial_cache_state(batch_size=1)
        hyp = predictions = None
        text = ""
        for data, left, count, last in windows(
            chunks, spec.hop_length, spec.n_fft, sizes, context, samples
        ):
            with torch.inference_mode():
                mel, _ = frontend.preprocess_audio(data)
                # Feed exactly one step to the same buffer iterator used by NeMo.
                # Keep the pre-encoder context, never the whole recording.
                frontend.buffer = mel[..., :left + count]
                frontend.buffer_idx = left
                frontend.streams_length = torch.tensor([left + count], device=mel.device)
                features, lengths = next(iter(frontend))
                predictions, texts, c, t, n, hyp = model.conformer_stream_step(
                    processed_signal=features, processed_signal_length=lengths,
                    cache_last_channel=cache[0], cache_last_time=cache[1], cache_last_channel_len=cache[2],
                    previous_hypotheses=hyp, previous_pred_out=predictions, keep_all_outputs=last,
                    drop_extra_pre_encoded=cfg.drop_extra_pre_encoded if left else 0,
                    return_transcription=True,
                )
                cache = (c, t, n)
                text = texts[0] if isinstance(texts[0], str) else texts[0].text
            yield Update(text)
        yield Update(text, text, True)
