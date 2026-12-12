"""Prompt-conditioned, cache-aware FastConformer RNN-T using NeMo streaming state."""
from __future__ import annotations

from collections import defaultdict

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

    def _features(self, chunks):
        import torch
        from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer

        model = self.model
        normalization = model.cfg.preprocessor.normalize
        online = normalization in ("per_feature", "all_features")
        frontend = CacheAwareStreamingAudioBuffer(model, online_normalization=online)
        spec = frontend.preprocessor.featurizer
        cfg = frontend.streaming_cfg
        if _sizes(cfg.chunk_size) != _sizes(cfg.shift_size):
            raise ValueError("Expected Nemotron's non-overlapping chunked attention")
        context = _sizes(cfg.pre_encode_cache_size)[1]
        sizes = _sizes(cfg.chunk_size)
        samples = _sizes(frontend.sampling_frames or 1)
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
                # NeMo 3.0 constructs the online normalization lengths on the
                # default device. Match the mel device, including on CUDA.
                single = normalization == "per_feature" and left + count == 1
                frontend.online_normalization = online and not single
                with torch.device(mel.device):
                    features, lengths = next(iter(frontend))
                if single:
                    # Per-feature centering of one frame is zero. NeMo's CUDA
                    # normalizer rejects length one (undefined sample variance).
                    features = torch.zeros_like(features)
            yield features, lengths, cfg.drop_extra_pre_encoded if left else 0, last

    def _step(self, group, states, drop, last):
        import torch

        indices, features, lengths = zip(*group)
        if indices[0] in states:
            # NeMo caches use [layers, batch, ...] for channel/time but
            # [batch] for lengths. Keep decoder states in the same row order.
            channels, times, valid, predictions, hypotheses = zip(*(states[i] for i in indices))
            c = torch.cat(channels, dim=1)
            t = torch.cat(times, dim=1)
            n = torch.cat(valid)
            predictions, hypotheses = list(predictions), list(hypotheses)
        else:
            c, t, n = self.model.encoder.get_initial_cache_state(batch_size=len(group))
            predictions = hypotheses = None
        predictions, texts, c, t, n, hypotheses = self.model.conformer_stream_step(
            processed_signal=torch.cat(features), processed_signal_length=torch.cat(lengths),
            cache_last_channel=c, cache_last_time=t, cache_last_channel_len=n,
            previous_hypotheses=hypotheses, previous_pred_out=predictions,
            keep_all_outputs=last, drop_extra_pre_encoded=drop, return_transcription=True,
        )
        if len(texts) != len(group):
            raise RuntimeError("NeMo returned a different number of transcripts than input streams")
        for row, i in enumerate(indices):
            if last:
                states.pop(i, None)
            else:
                part = slice(row, row + 1)
                states[i] = (c[:, part], t[:, part], n[part], predictions[row], hypotheses[row])
        return [item if isinstance(item, str) else item.text for item in texts]

    def stream_batch(self, streams):
        """Batch matching acoustic steps, keeping each recording's own cache."""
        import torch

        active = {i: self._features(chunks) for i, chunks in enumerate(streams)}
        states = {}
        while active:
            groups = defaultdict(list)
            for i in list(active):
                step = next(active[i], None)
                if step is None:
                    if i in states:
                        raise RuntimeError("Nemotron stream ended without a final audio step")
                    del active[i]
                    yield i, Update("", "", True)
                    continue
                x, length, drop, last = step
                # Drop and keep_all_outputs are batch-wide in NeMo. Never pad
                # one stream into another's final step or reuse its history.
                key = drop, last, i in states, x.shape, x.dtype, x.device
                groups[key].append((i, x, length))
            for (drop, last, *_), group in groups.items():
                with torch.inference_mode():
                    texts = self._step(group, states, drop, last)
                for (i, _, _), text in zip(group, texts):
                    yield i, Update(text)
                    if last:
                        del active[i]
                        yield i, Update(text, text, True)

    def stream(self, chunks):
        for _, update in self.stream_batch([chunks]):
            yield update
