"""Voxtral batch scheduling and numerical equivalence without checkpoint files."""
import numpy as np
import pytest

from voxtral_realtime.inference import Engine


def test_voxtral_batch_eos_and_independent_byte_decoders():
    engine = Engine.__new__(Engine)
    engine.bos, engine.eos, engine.pad = 1, 2, 3
    engine.left, engine.delay = 2, 1
    engine.vocab = {4: b"\xc3", 5: b"\xa9", 6: b"b"}
    calls = []
    # Row one is empty, row zero sees EOS while draining, and row two continues.
    generated = iter([[4, 6], [5, 6], [2, 6], [6], [2]])

    def next_tokens(signals, ids, state, keep):
        calls.append((ids, keep))
        return next(generated)

    engine._next_tokens = next_tokens
    streams = [[np.zeros(1, np.float32)], [], [np.zeros(5000, np.float32)]]
    results = [[], [], []]
    for i, update in engine.stream_batch(streams):
        results[i].append(update)
    assert calls == [
        ([[1, 3, 3, 3], [1, 3, 3, 3]], [0, 2]),
        ([[4], [6]], None), ([[5], [6]], None), ([[6]], [1]), ([[6]], None),
    ]
    assert [row[-1].text for row in results] == ["é", "", "bbbb"]
    assert all(row[-1].final and sum(u.final for u in row) == 1 for row in results)
    assert list(engine.stream_batch([])) == []


def test_voxtral_batched_kv_and_conv_match_independent_full_prefixes():
    torch = pytest.importorskip("torch")
    from voxtral_realtime.torch_model import Realtime

    generator = torch.Generator().manual_seed(42)

    def rand(*shape):
        return torch.randn(*shape, generator=generator) * 0.2

    def config(window):
        return dict(num_hidden_layers=1, head_dim=4, sliding_window=window,
                    rope_parameters={"rope_theta": 1e6}, rms_norm_eps=1e-5)

    cfg = dict(model_type="voxtral_realtime", audio_config=config(11),
               text_config=config(5), downsample_factor=4)
    weights = {
        "model.language_model.embed_tokens.weight": rand(32, 8),
        "model.language_model.layers.0.ada_rms_norm.linear1.weight": rand(4, 8),
        "model.language_model.layers.0.ada_rms_norm.linear2.weight": rand(8, 4),
        "model.multi_modal_projector.linear_1.weight": rand(8, 32),
        "model.multi_modal_projector.linear_2.weight": rand(8, 8),
    }
    for i in (1, 2):
        weights[f"model.audio_tower.embedder.conv{i}.weight"] = rand(8, 8, 3)
        weights[f"model.audio_tower.embedder.conv{i}.bias"] = rand(8)
    for name, kv_dim, norms in (
        ("audio_tower", 8, ("self_attn_layer_norm", "final_layer_norm")),
        ("language_model", 4, ("input_layernorm", "post_attention_layernorm")),
    ):
        weights[f"model.{name}.norm.weight"] = torch.ones(8)
        base = f"model.{name}.layers.0."
        for norm in norms:
            weights[base + norm + ".weight"] = torch.ones(8)
        for projection in "qkvo":
            dim = kv_dim if projection in "kv" else 8
            weights[base + f"self_attn.{projection}_proj.weight"] = rand(dim, 8)
        for projection in ("up", "down", "gate"):
            weights[base + f"mlp.{projection}_proj.weight"] = rand(8, 8)

    model = Realtime(cfg, weights, delay=6)
    mel = rand(3, 8, 8 * 8)
    ids = torch.randint(32, (3, 8), generator=generator)
    state, active, start = {}, [0, 1, 2], 0
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for end in range(3, 9):
            if end in (5, 7):
                keep = [0, 2] if end == 5 else [1]
                model.keep_rows(state, keep)
                active = [active[row] for row in keep]
            got = model.logits(mel[active, :, 8*start:8*end], ids[active, start:end], state)
            expected = torch.stack([
                model.logits(mel[i, :, :8*end], ids[i, :end], {}) for i in active
            ])
            torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)
            start = end
    finally:
        torch.set_num_threads(previous)
