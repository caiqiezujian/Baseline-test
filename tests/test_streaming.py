"""Offline CPU checks. No models, servers, audio files or hub access are required."""
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest

import runtime
from canary_1b_v2.inference import packets
from nemotron_3_5_asr_streaming.inference import windows
from parakeet_rnnt_multilingual.inference import hypotheses, pcm_packets
from paraformer_zh_streaming.inference import Engine as Paraformer
from qwen3_asr.inference import Engine as Qwen, rollback
from voxtral_realtime.inference import frames
from whisper_large_v3.inference import Engine as Whisper, agree


def test_configs_and_imports(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert len(runtime.MODELS) == 7
    for name in runtime.MODELS:
        common, cfg = runtime.read_config(name)
        assert common["versions"]["vllm"] == "0.11.1+cu129"
        assert common["versions"]["transformers"] == "4.57.1"
        assert cfg["model_id"]
        assert hasattr(import_module(name + ".inference").Engine, "stream")
        if "model_path" in cfg:
            assert cfg["model_path"].startswith(str(runtime.ROOT / "checkpoints"))
    monkeypatch.setattr(runtime, "read_config", lambda name, **kw: (
        {}, {"model_path": str(tmp_path / "missing"), "batch_size": 1}))
    with pytest.raises(FileNotFoundError):
        runtime.load("qwen3_asr")


def test_environment_guard(monkeypatch):
    expected = runtime.read_config("qwen3_asr")[0]["versions"]
    actual = dict(expected)
    monkeypatch.setattr(runtime.metadata, "version", actual.__getitem__)
    runtime.check_versions(expected)
    actual.update(vllm="0.11.1", torch="2.9.0")
    runtime.check_versions(expected)
    for invalid in ("0.11.1rc1", "0.19.1", "0.11.1+cu128"):
        actual["vllm"] = invalid
        with pytest.raises(RuntimeError, match="vllm="):
            runtime.check_versions(expected)


def test_no_read_ahead_or_shared_buffer():
    read = []
    def source():
        for n in range(4):
            read.append(n)
            yield np.full(4, n, np.float32)
    stream = runtime.blocks(source(), 4)
    first, last = next(stream)
    assert not last and read == [0]
    tail = list(stream)
    assert not first.any() and tail[-1][1] and not tail[-1][0].size
    assert np.concatenate([a for a, _ in tail]).tolist() == [1]*4 + [2]*4 + [3]*4


@pytest.mark.parametrize("value", [np.zeros((2, 2)), [np.nan], [np.inf], [1, 2]])
def test_malformed_audio(value):
    with pytest.raises((TypeError, ValueError)):
        list(runtime.blocks([value], 2))


def test_qwen_rollback_and_session_reset():
    engine = Qwen.__new__(Qwen)
    engine.cfg = dict(step_ms=1, window_ms=4, unfixed_token_num=2, unfixed_chunk_num=2)
    engine.prompt = "prompt:"
    engine.tokenizer = SimpleNamespace(encode=lambda text, **kw: text.encode(),
                                       decode=lambda ids, **kw: ids.decode(errors="replace"))
    assert rollback(engine.tokenizer, "好你", 1) == "好"
    calls = []
    def generate(request):
        calls.append((request["prompt"], len(request["multi_modal_data"]["audio"][0])))
        return "one"
    engine.generate_batch = lambda requests: [generate(request) for request in requests]
    first = list(engine.stream([np.zeros(49)]))
    assert calls == [("prompt:", 16), ("prompt:", 32), ("prompt:o", 48), ("prompt:oo", 49)]
    assert first[-1].final and first[-1].text == "ooone"
    assert list(engine.stream([np.zeros(16)]))[-1].text == "one"


def test_whisper_agreement_and_window_reset():
    assert agree("I say fifty", "I say fifteen") == "I say"
    assert agree("计划是", "计划有变") == "计划"
    assert agree("we can't", "we can") == "we"
    engine = Whisper.__new__(Whisper)
    engine.cfg = dict(step_ms=1, window_ms=3)
    engine.prompt = "prompt"
    responses = iter(["I say fifty", "I say fifteen", "I say fifteen.", "Hello."])
    engine.generate_batch = lambda requests: [next(responses) for request in requests]
    out = list(engine.stream([np.zeros(14), np.zeros(50)]))
    assert out[1].confirmed == "I say"
    assert out[-1].text == "I say fifteen. Hello."
    assert sum(u.final for u in out) == 1
    assert list(engine.stream([])) == [runtime.Update("", "", True)]


def test_paraformer_flush_and_isolation():
    engine = Paraformer.__new__(Paraformer)
    engine.cfg = runtime.read_config("paraformer_zh_streaming")[1]
    calls = []
    def generate(input, cache, is_final, **kwargs):
        calls.append((len(input), cache.get("n", 0), is_final))
        cache["n"] = 1
        return [{"text": "好" if is_final else "你"}]
    engine.model = SimpleNamespace(generate=generate)
    for _ in range(2):
        assert list(engine.stream([np.zeros(9600)]))[-1].text == "你好"
    assert calls == [(9600, 0, False), (0, 1, True)] * 2


def test_short_paraformer_tail_is_not_discarded():
    engine = Paraformer.__new__(Paraformer)
    engine.cfg = runtime.read_config("paraformer_zh_streaming")[1]
    def generate(input, cache, is_final, **kwargs):
        assert is_final and input.size == 960
        assert input[0] == 0.5 and not input[1:].any()
        return [{"text": "好"}]
    engine.model = SimpleNamespace(generate=generate)
    assert list(engine.stream([np.array([0.5])]))[-1].text == "好"


def test_riva_interim_revisions_and_final():
    def response(text, final):
        return SimpleNamespace(results=[SimpleNamespace(
            alternatives=[SimpleNamespace(transcript=text)], is_final=final)])
    result = list(hypotheses([response("may", False), response("my", True),
                              response("na", False), response("name", True)]))
    assert [u.text for u in result] == ["may", "my", "my na", "my name", "my name"]
    assert result[0].confirmed == "" and result[-1].final
    x = np.array([-32768, 0, 32767], np.int16)
    assert b"".join(pcm_packets([x], 80)) == x.tobytes()


@pytest.mark.parametrize("n", [0, 1, 7, 9, 16, 19, 20, 21, 71])
def test_canary_right_context_flushed_once(n):
    pcm = np.arange(n, dtype=np.float32)
    out = list(packets([pcm[:3], pcm[3:]], 7, 2, 20))
    assert sum(last for _, last in out) == (n + 19) // 20
    if n:
        np.testing.assert_array_equal(np.concatenate([a for a, _ in out]), pcm)
        assert out[-1][1]
    if n == 9:
        assert [(len(a), last) for a, last in out] == [(9, False), (0, True)]


@pytest.mark.parametrize("n", [1, 320, 8159, 8160, 8161, 16000, 23761, 40000])
def test_nemotron_no_frame_reuse_or_skips(n):
    pcm = np.arange(n, dtype=np.float32)
    chunks = np.array_split(pcm, 7)
    parts = list(windows(chunks, 160, 512, (49, 56), 9, (1, 8)))
    assert [p[3] for p in parts] == [False] * (len(parts) - 1) + [True]
    recovered = np.concatenate([x[start*160:(start+width)*160] for x, start, width, _ in parts])
    np.testing.assert_array_equal(recovered[:n], pcm)
    assert not recovered[n:].any()
    assert all(len(x) <= (56 + 9 + 5) * 160 for x, *_ in parts)


@pytest.mark.parametrize("n", [0, 1, 1280, 8999, 9000, 9001, 45000])
def test_voxtral_stft_overlap_and_drain(n):
    pcm = np.arange(n, dtype=np.float32)
    out = list(frames(np.array_split(pcm, 11), 32, 6))
    if not n:
        assert not out
        return
    assert out[0][0].size == 39 * 1280 + 240
    assert len(out) == (n + 1279) // 1280 + 11
    expected = np.pad(pcm, (32 * 1280 + 200, (-n) % 1280 + 17 * 1280 + 40))
    for (prev, _), (x, _) in zip(out, out[1:]):
        np.testing.assert_array_equal(prev[-240:], x[:240])
    actual = np.concatenate([out[0][0]] + [x[240:] for x, _ in out[1:]])
    np.testing.assert_array_equal(actual, expected)
