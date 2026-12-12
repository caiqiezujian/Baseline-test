"""Qwen3-ASR adapter for the exact vLLM 0.11.1 and Transformers 4.57.1 APIs.

The official qwen-asr 0.0.6 vLLM plugin targets 0.14.0. Reuse the ASR
checkpoint's own audio weights with the matching Qwen3-Omni encoder class,
and the dense Qwen3 text implementation already present in 0.11.1.
"""
import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, BatchFeature, Qwen3Config, WhisperFeatureExtractor
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeAudioEncoderConfig
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoder, _get_feat_extract_output_lengths,
)
from vllm import ModelRegistry
from vllm.model_executor.models.interfaces import SupportsMultiModal
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper, maybe_prefix
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFieldConfig
from vllm.multimodal.parse import MultiModalDataParser
from vllm.multimodal.processing import BaseMultiModalProcessor, BaseProcessingInfo, PromptReplacement
from vllm.multimodal.profiling import BaseDummyInputsBuilder

PAD = "<|audio_pad|>"


class ASRConfig(Qwen3Config):
    model_type = "qwen3_asr"

    def __init__(self, thinker_config=None, **kwargs):
        if thinker_config:
            text = dict(thinker_config["text_config"])
            # For audio-only input all three M-RoPE axes use the same linear positions.
            # Keep rope_theta and the checkpoint's head dimension.
            text["rope_scaling"] = None
            text["dtype"] = thinker_config.get("dtype", "bfloat16")
            kwargs = {**text, **kwargs}
            kwargs.pop("model_type", None)
            self.asr_audio_config = thinker_config["audio_config"]
            self.audio_token_id = thinker_config["audio_token_id"]
        super().__init__(**kwargs)


class Info(BaseProcessingInfo):
    def get_supported_mm_limits(self):
        return {"audio": 1}

    def get_feature_extractor(self):
        if not hasattr(self, "_extractor"):
            self._extractor = WhisperFeatureExtractor.from_pretrained(self.model_id, local_files_only=True)
        return self._extractor


class Dummy(BaseDummyInputsBuilder):
    def get_dummy_text(self, mm_counts):
        return PAD * mm_counts.get("audio", 0)

    def get_dummy_mm_data(self, seq_len, mm_counts, mm_options=None):
        return {"audio": self._get_dummy_audios(
            length=16000 * 60, num_audios=mm_counts.get("audio", 0),
            overrides=(mm_options or {}).get("audio"),
        )}


class Processor(BaseMultiModalProcessor):
    def _get_data_parser(self):
        return MultiModalDataParser(target_sr=16000)

    def _hf_processor_applies_updates(self, **kwargs):
        return False

    def _call_hf_processor(self, prompt, mm_data, mm_kwargs, tok_kwargs):
        fields = {"input_ids": [self.info.get_tokenizer().encode(prompt, add_special_tokens=False)]}
        audios = mm_data.get("audios", [])
        if audios:
            pcm, = audios
            extractor = self.info.get_feature_extractor()
            # A single utterance, padded only to the next mel hop. Do not truncate at 30 s.
            hop = extractor.hop_length
            length = max(2 * hop, ((len(pcm) + hop - 1) // hop) * hop)
            pcm = np.pad(pcm, (0, length - len(pcm)))
            mel = extractor(pcm, sampling_rate=16000, padding=False, truncation=False,
                            return_tensors="pt").input_features
            fields.update(input_features=mel, audio_feature_lengths=[mel.size(-1)])
        return BatchFeature(fields, tensor_type="pt")

    def _get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs):
        return {key: MultiModalFieldConfig.batched("audio")
                for key in ("input_features", "audio_feature_lengths")}

    def _get_prompt_updates(self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs):
        lengths = out_mm_kwargs.get_data().get("audio_feature_lengths")
        if lengths is None:
            return []
        counts = _get_feat_extract_output_lengths(lengths).flatten().tolist()
        token = self.info.get_tokenizer().get_vocab()[PAD]
        if token != self.info.get_hf_config().audio_token_id:
            raise ValueError("Qwen3-ASR placeholder/tokenizer mismatch")
        return [PromptReplacement(modality="audio", target=PAD,
                                  replacement=lambda i: [token] * counts[i])]


@MULTIMODAL_REGISTRY.register_processor(Processor, info=Info, dummy_inputs=Dummy)
class Qwen3ASRForConditionalGeneration(nn.Module, SupportsMultiModal):
    # Use the processor's batched("audio") fields exactly once. The vLLM 0.11.1
    # legacy path stacks each already-batched item into [batch, 1, mel, time].
    merge_by_field_config = True

    @classmethod
    def get_placeholder_str(cls, modality, i):
        if not modality.startswith("audio"):
            raise ValueError(modality)
        return "<|audio_start|>" + PAD + "<|audio_end|>"

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        self.vllm_config = vllm_config
        self.multimodal_config = vllm_config.model_config.multimodal_config
        self.config = vllm_config.model_config.hf_config
        ac = Qwen3OmniMoeAudioEncoderConfig(**self.config.asr_audio_config)
        ac._attn_implementation = "sdpa"
        self.audio_tower = Qwen3OmniMoeAudioEncoder(ac)
        self.language_model = Qwen3ForCausalLM(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "language_model")
        )
        self.make_empty_intermediate_tensors = self.language_model.make_empty_intermediate_tensors

    def get_language_model(self):
        return self.language_model

    def embed_multimodal(self, **kwargs):
        features = kwargs.get("input_features")
        if features is None:
            return []
        embeddings = []
        for mel in features:
            if mel.ndim != 2 or mel.size(0) != self.audio_tower.num_mel_bins:
                raise ValueError(
                    "Expected one Qwen3-ASR mel spectrogram per item with shape "
                    f"[{self.audio_tower.num_mel_bins}, frames], got {tuple(mel.shape)}"
                )
            # SDPA cannot read FlashAttention's cu_seqlens. Process each attention
            # window independently to keep its attention mask identical.
            pieces = []
            for part in mel.split(self.audio_tower.n_window_infer, dim=-1):
                lengths = torch.tensor([part.size(-1)], device=part.device)
                encoded = self.audio_tower(part.to(self.audio_tower.dtype), feature_lens=lengths)
                pieces.append(encoded.last_hidden_state)
            embeddings.append(torch.cat(pieces))
        return embeddings

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
        return self.language_model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states):
        return self.language_model.compute_logits(hidden_states)

    def load_weights(self, weights):
        mapper = WeightsMapper(orig_to_new_prefix={
            "thinker.audio_tower.": "audio_tower.",
            "thinker.model.": "language_model.model.",
            "thinker.lm_head.": "language_model.lm_head.",
        })
        return AutoWeightsLoader(self).load_weights(weights, mapper=mapper)


def register():
    AutoConfig.register("qwen3_asr", ASRConfig, exist_ok=True)
    ModelRegistry.register_model("Qwen3ASRForConditionalGeneration", Qwen3ASRForConditionalGeneration)
