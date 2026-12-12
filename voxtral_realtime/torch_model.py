"""Voxtral Realtime 2602 using HF-format tensors on Flex_web's torch.

No transformers 5.x import. The convolution and both causal stacks keep separate
state. Only the last query needs the vocabulary projection on a prefill.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _norm(x, weight, eps):
    fp = x.float()
    return (fp * torch.rsqrt(fp.square().mean(-1, keepdim=True) + eps)).to(x.dtype) * weight


def _rotary(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


class Realtime:
    def __init__(self, config, weights, delay):
        self.cfg, self.w = config, weights
        self.embed = weights.get("model.language_model.embed_tokens.weight", weights.get("lm_head.weight"))
        if self.embed is None or config.get("model_type") != "voxtral_realtime":
            raise ValueError("Expected HF Voxtral Realtime model.safetensors (not consolidated.safetensors)")
        self.head = weights.get("lm_head.weight", self.embed)
        self.device, self.dtype = self.embed.device, self.embed.dtype
        half = self.embed.size(1) // 2
        freq = torch.exp(-math.log(10000) * torch.arange(half, device=self.device).float() / half)
        angle = delay * freq.to(self.dtype)
        time = torch.cat((angle.cos(), angle.sin()))
        self.condition = []
        for i in range(config["text_config"]["num_hidden_layers"]):
            p = f"model.language_model.layers.{i}.ada_rms_norm."
            self.condition.append(1 + self.linear(F.gelu(self.linear(time, p + "linear1")), p + "linear2"))

    def linear(self, x, name):
        return F.linear(x, self.w[name + ".weight"], self.w.get(name + ".bias"))

    def keep_rows(self, state, rows):
        """Drop completed utterances while retaining the original order of the rest."""
        indices = torch.tensor(rows, dtype=torch.long, device=self.device)
        for key, value in state.items():
            if isinstance(value, torch.Tensor):  # convolution history
                state[key] = value.index_select(0, indices)
            elif isinstance(value, tuple):  # attention keys and values
                state[key] = tuple(x.index_select(0, indices) for x in value)
            # The two integer position counters are shared by all active rows.

    def convolution(self, mel, state):
        x = mel.to(self.dtype)
        for i, stride in enumerate((1, 2), 1):
            key = f"model.audio_tower.embedder.conv{i}"
            width = 3 - stride
            prev = state.get(key)
            x = F.pad(x, (width, 0)) if prev is None else torch.cat((prev, x), dim=-1)
            state[key] = x[..., -width:].clone()
            x = F.gelu(F.conv1d(x, self.w[key + ".weight"], self.w[key + ".bias"], stride=stride))
        return x.transpose(1, 2)

    def stack(self, x, state, *, audio):
        cfg = self.cfg["audio_config" if audio else "text_config"]
        base = "model.audio_tower." if audio else "model.language_model."
        before, after = (("self_attn_layer_norm", "final_layer_norm") if audio
                         else ("input_layernorm", "post_attention_layernorm"))
        batch, t, d = x.size(0), x.size(1), cfg["head_dim"]
        start = state.get(base, 0)
        window = cfg["sliding_window"]
        theta = cfg["rope_parameters"]["rope_theta"]
        inv = 1.0 / (theta ** (torch.arange(0, d, 2, device=x.device).float() / d))
        pos = torch.arange(start, start + t, device=x.device)
        angles = torch.outer(pos.float(), inv).repeat(1, 2)
        cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        # Cache the previous window-1 keys. One-token decode needs no causal mask.
        mask = None
        if t > 1:
            key_pos = torch.arange(max(0, start - window + 1), start + t, device=x.device)
            distance = pos[:, None] - key_pos[None, :]
            mask = (distance >= 0) & (distance < window)
        eps = cfg["rms_norm_eps"]
        for i in range(cfg["num_hidden_layers"]):
            p = f"{base}layers.{i}."
            attn = p + "self_attn."
            h = _norm(x, self.w[p + before + ".weight"], eps)
            q, k, v = (self.linear(h, attn + kind + "_proj").view(batch, t, -1, d).transpose(1, 2)
                       for kind in ("q", "k", "v"))
            q, k = _rotary(q, cos, sin), _rotary(k, cos, sin)
            if attn in state:
                old_k, old_v = state[attn]
                k, v = torch.cat((old_k, k), 2), torch.cat((old_v, v), 2)
            first = max(0, k.size(2) - window + 1)
            state[attn] = k[:, :, first:], v[:, :, first:]
            groups = q.size(1) // k.size(1)
            if groups != 1 and x.is_cuda:
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
            else:
                if groups != 1:
                    k, v = k.repeat_interleave(groups, 1), v.repeat_interleave(groups, 1)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            x = x + self.linear(y.transpose(1, 2).reshape(batch, t, -1), attn + "o_proj")
            h = _norm(x, self.w[p + after + ".weight"], eps)
            if not audio:
                h = h * self.condition[i]
            mlp = p + "mlp."
            h = F.silu(self.linear(h, mlp + "gate_proj")) * self.linear(h, mlp + "up_proj")
            x = x + self.linear(h, mlp + "down_proj")
        state[base] = start + t
        return _norm(x, self.w[base + "norm.weight"], eps)

    def logits(self, mel, ids, state):
        single = mel.ndim == 2
        ids = torch.as_tensor(ids, device=self.device)
        if single:
            mel, ids = mel.unsqueeze(0), ids.unsqueeze(0)
        a = self.stack(self.convolution(mel, state), state, audio=True)
        a = a.reshape(a.size(0), -1, a.size(-1) * self.cfg["downsample_factor"])
        if a.shape[:2] != ids.shape:
            raise ValueError("Audio and text steps lost alignment")
        p = "model.multi_modal_projector."
        projected = self.linear(F.gelu(self.linear(a, p + "linear_1")), p + "linear_2")
        x = projected + F.embedding(ids, self.embed)
        scores = F.linear(self.stack(x, state, audio=False)[:, -1], self.head)
        return scores[0] if single else scores
