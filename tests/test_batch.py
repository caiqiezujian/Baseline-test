"""Batching, configuration precedence and streaming isolation. No weights required."""
import importlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import infer_folder
import runtime


@pytest.mark.parametrize("model", runtime.MODELS)
def test_per_model_batch_size(model):
    config_path = runtime.ROOT / model / "config.json"
    original = json.loads(config_path.read_text(encoding="utf-8"))
    assert type(original["batch_size"]) is int and original["batch_size"] > 0
    assert callable(importlib.import_module(model + ".inference").Engine.stream_batch)
    _, cfg = runtime.read_config(model, batch_size=7)
    assert cfg["batch_size"] == 7
    assert runtime.read_config(model)[1]["batch_size"] == original["batch_size"]


@pytest.mark.parametrize("size", [True, 0, -2, 1.5, "2"])
def test_invalid_batch_size(size):
    with pytest.raises(ValueError, match="batch_size"):
        runtime.read_config("qwen3_asr", batch_size=size)


@pytest.mark.parametrize("model", ["qwen3_asr", "whisper_large_v3"])
def test_vllm_folder_batch_matches_serial(tmp_path, monkeypatch, model):
    common = (runtime.ROOT / "runtime.json").read_text(encoding="utf-8")
    config = json.loads((runtime.ROOT / model / "config.json").read_text(encoding="utf-8"))
    config.update(model_path="local", batch_size=3, step_ms=1, window_ms=4)
    if model == "qwen3_asr":
        config.update(language=None, unfixed_chunk_num=1, unfixed_token_num=1)
    (tmp_path / "runtime.json").write_text(common, encoding="utf-8")
    (tmp_path / model).mkdir()
    (tmp_path / model / "config.json").write_text(json.dumps(config), encoding="utf-8")
    weights = tmp_path / "checkpoints" / "local"
    weights.mkdir(parents=True)
    meta = (dict(model_type="qwen3_asr") if model == "qwen3_asr" else
            dict(model_type="whisper", num_mel_bins=128, decoder_layers=32, max_source_positions=1500))
    (weights / "config.json").write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr(runtime, "ROOT", tmp_path)
    monkeypatch.setattr(runtime, "check_versions", lambda expected: None)
    monkeypatch.setattr(runtime.os, "environ", runtime.os.environ.copy())
    monkeypatch.setitem(sys.modules, "qwen3_asr.vllm_011", SimpleNamespace(register=lambda: None))
    root = tmp_path / "speech"
    root.mkdir()
    lengths = [65, 16, 47, 64, 32, 1, 99]
    for i in range(len(lengths)):
        (root / f"{i}.wav").touch()

    def audio(path):
        i = int(path.stem)
        a = np.full(lengths[i], i + 1, np.float32)
        yield a[:3]
        yield a[3:]

    monkeypatch.setattr(infer_folder, "audio_chunks", audio)
    loads, calls = [], []

    class LLM:
        def __init__(self, **options):
            loads.append(options)
            self.limit = options["max_num_seqs"]

        def get_tokenizer(self):
            return SimpleNamespace(
                get_vocab=lambda: {"<|im_end|>": 1, "<|endoftext|>": 2},
                encode=lambda text, **kw: [1, 2, 3, 4] if text.startswith("<|startoftranscript|>") else text,
                decode=lambda ids, **kw: ids,
            )

        def generate(self, requests, sampling, use_tqdm):
            assert not use_tqdm and 0 < len(requests) <= self.limit
            batch, results = [], []
            for request in requests:
                if model == "qwen3_asr":
                    pcm, = request["multi_modal_data"]["audio"]
                    prefix = request["prompt"].split("<|im_start|>assistant\n")[1]
                    assert prefix == str(int(pcm[0])) * ((len(pcm) - 1) // 16)
                else:
                    pcm, rate = request["encoder_prompt"]["multi_modal_data"]["audio"]
                    assert rate == 16000 and "<|transcribe|>" in request["decoder_prompt"]
                assert np.all(pcm == pcm[0])
                row = int(pcm[0])
                batch.append((row, len(pcm)))
                text = f"{row}." if model == "qwen3_asr" else f"{row}/{len(pcm)}"
                results.append(SimpleNamespace(outputs=[SimpleNamespace(finish_reason="stop", text=text)]))
            calls.append(batch)
            return results

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=LLM, SamplingParams=SimpleNamespace))
    batched = infer_folder.run_folder(model, root, tmp_path / "b.jsonl")
    assert calls[:4] == [[(1, 16), (2, 16), (3, 16)], [(1, 32), (3, 32)],
                         [(1, 48), (3, 47)], [(1, 64)]]
    assert calls[4] == [(1, 1)]
    calls.clear()
    serial = tmp_path / "s.jsonl"
    monkeypatch.setattr(sys, "argv", ["run_folder.py", "--input-dir", str(root),
                                     "--output", str(serial), "--batch-size", "1"])
    infer_folder.main(model)
    assert [v["max_num_seqs"] for v in loads] == [3, 1]
    if model == "whisper_large_v3":
        assert all(v["max_num_batched_tokens"] == 1500 and v["max_model_len"] == 448 for v in loads)
    assert all(len(batch) == 1 for batch in calls)
    assert batched.read_bytes() == serial.read_bytes()
    for i, line in enumerate(batched.read_text(encoding="utf-8").splitlines()):
        row = json.loads(line)
        assert set(row) == {"audio", "transcript_" + model}
        assert row["audio"] == str(root / f"{i}.wav")
        assert row["transcript_" + model].startswith(str(i + 1))
    assert i + 1 == len(lengths)


def test_batch_reorders_results_and_closes_readers_on_error(monkeypatch):
    closed = []

    def audio(path):
        try:
            yield np.zeros(1)
        finally:
            closed.append(path)

    monkeypatch.setattr(infer_folder, "audio_chunks", audio)

    def reverse(streams):
        for i in (1, 0):
            list(streams[i])
            yield i, runtime.Update(str(i), final=True)

    paths = ["a.wav", "b.wav"]
    assert infer_folder.transcribe_batch(SimpleNamespace(stream_batch=reverse), paths) == ["0", "1"]
    closed.clear()

    def fail(streams):
        for stream in streams:
            next(stream)
        yield 1, runtime.Update("partial")
        raise RuntimeError("failed on the second step")

    with pytest.raises(RuntimeError, match="second step"):
        infer_folder.transcribe_batch(SimpleNamespace(stream_batch=fail), paths)
    assert sorted(closed) == paths


def test_multilingual_segment_spacing():
    assert runtime.join_text("café", "ouvert") == "café ouvert"
    assert runtime.join_text("Bonjour.", "Écoutez") == "Bonjour. Écoutez"
    assert runtime.join_text("доброе", "утро") == "доброе утро"
    assert runtime.join_text("新年", "快乐") == "新年快乐"
    assert runtime.join_text("今は", "晴れ") == "今は晴れ"
