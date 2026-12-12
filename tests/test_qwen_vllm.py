"""Exercise vLLM's actual batching and the Qwen audio tower without loading weights."""
from types import SimpleNamespace

import pytest


def test_qwen_audio_batching():
    pytest.importorskip("vllm", reason="Run in the vLLM 0.11.1 environment")
    import torch
    from vllm.multimodal.inputs import MultiModalKwargsItems
    from vllm.multimodal.utils import group_mm_kwargs_by_modality
    from qwen3_asr.vllm_011 import (
        Processor, Qwen3ASRForConditionalGeneration, Qwen3OmniMoeAudioEncoder,
        Qwen3OmniMoeAudioEncoderConfig, _get_feat_extract_output_lengths,
    )

    # Preserve the checkpoint's mel and window geometry with a tiny CPU encoder.
    config = Qwen3OmniMoeAudioEncoderConfig(
        num_mel_bins=128, n_window=50, n_window_infer=800, downsample_hidden_size=4,
        encoder_layers=1, encoder_attention_heads=2, d_model=16, encoder_ffn_dim=32, output_dim=32,
    )
    config._attn_implementation = "sdpa"
    model = SimpleNamespace(audio_tower=Qwen3OmniMoeAudioEncoder(config).eval())
    adapter = Qwen3ASRForConditionalGeneration

    # 60 s profile input, equal lengths, then ragged items with a single-frame tail.
    for lengths in ([6000], [100, 100], [100, 801]):
        items = []
        for frames in lengths:
            inputs = {"input_features": torch.zeros(1, 128, frames),
                      "audio_feature_lengths": torch.tensor([frames])}
            fields = Processor._get_mm_fields_config(None, inputs, {})
            items.extend(MultiModalKwargsItems.from_hf_inputs(inputs, fields)["audio"])
        (_, count, batch), = group_mm_kwargs_by_modality(
            items, device="cpu", merge_by_field_config=adapter.merge_by_field_config,
        )
        assert count == len(lengths)
        assert [tuple(x.shape) for x in batch["input_features"]] == [(128, n) for n in lengths]
        assert batch["audio_feature_lengths"].tolist() == lengths
        with torch.inference_mode():
            outputs = adapter.embed_multimodal(model, **batch)
        expected = _get_feat_extract_output_lengths(torch.tensor(lengths)).tolist()
        assert [tuple(out.shape) for out in outputs] == [(n, config.output_dim) for n in expected]
