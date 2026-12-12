"""Exercise vLLM length limits without loading a checkpoint or an inference server."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

import infer_folder
import runtime
from qwen3_asr.inference import Engine as Qwen
from whisper_large_v3.inference import Engine as Whisper


def scripted_engine(cls, rounds, window_ms=6):
    """One list per generate call. None simulates a truncated, unusable answer."""
    engine = cls.__new__(cls)
    engine.cfg = dict(step_ms=1, window_ms=window_ms, max_new_tokens=8, max_model_len=64,
                      unfixed_chunk_num=1, unfixed_token_num=1)
    engine.prompt = "prompt:"
    engine.tokenizer = SimpleNamespace(encode=lambda s, **kw: s, decode=lambda ids, **kw: ids)
    engine.sampling = None
    calls = []

    def generate(requests, sampling, use_tqdm):
        answers = rounds[len(calls)]
        assert len(answers) == len(requests)
        calls.append(requests)
        results = []
        for text in answers:
            output = SimpleNamespace(finish_reason="length" if text is None else "stop",
                                     text="BAD_TRUNCATED_TEXT" if text is None else text,
                                     token_ids=list(range(8 if text is None else 2)))
            results.append(SimpleNamespace(outputs=[output], prompt_token_ids=list(range(12))))
        return results

    engine.model = SimpleNamespace(generate=generate)
    return engine, calls


def test_qwen_consecutive_limits_keep_last_good_raw_prefix_and_all_pcm():
    engine, calls = scripted_engine(Qwen, [["abc!"], [None], [None], ["d"]])
    pcm = np.arange(49, dtype=np.float32)
    updates = list(engine.stream([pcm]))
    assert [u.text for u in updates] == ["abc!", "abc!", "abc!", "abcd"]
    assert [bool(u.warning) for u in updates] == [False, True, True, False]
    assert [r["prompt"] for (r,) in calls] == ["prompt:", "prompt:abc", "prompt:abc", "prompt:abc"]
    for (request,), n in zip(calls, (16, 32, 48, 49)):
        np.testing.assert_array_equal(request["multi_modal_data"]["audio"][0], pcm[:n])
    assert updates[-1].final


def test_qwen_prefix_warmup_counts_received_chunks_even_if_second_decode_failed():
    engine, calls = scripted_engine(Qwen, [["language English<asr_text>abcdef"], [None], ["bcdefg"]])
    engine.cfg.update(unfixed_chunk_num=2, unfixed_token_num=5)
    updates = list(engine.stream([np.zeros(33)]))
    assert [r["prompt"] for (r,) in calls] == ["prompt:", "prompt:", "prompt:language English<asr_text>a"]
    assert [u.text for u in updates] == ["abcdef", "abcdef", "abcdefg"]


def test_whisper_length_preserves_last_agreement_without_confirming_more():
    engine, _ = scripted_engine(Whisper, [["one two"], ["one three"], [None], ["one three four"]])
    updates = list(engine.stream([np.zeros(64)]))
    assert updates[2].text == "one three"
    assert updates[2].confirmed == updates[1].confirmed == "one"
    assert updates[3].confirmed == "one three"
    assert updates[-1] == runtime.Update("one three four", "one three four", True)


@pytest.mark.parametrize("cls", [Qwen, Whisper])
def test_truncated_window_boundary_resets_state_and_keeps_history_once(cls):
    engine, calls = scripted_engine(cls, [["first"], [None], [None], [None], ["last"]], window_ms=2)
    updates = list(engine.stream([np.zeros(80)]))
    assert [u.text for u in updates] == ["first"] * 4 + ["first last"] * 2
    assert "received_s=0.004" in updates[3].warning
    assert "window_s=0.002" in updates[3].warning
    assert sum(u.final for u in updates) == 1
    assert len(calls) == 5
    if cls is Qwen:
        assert [calls[i][0]["prompt"] for i in (2, 4)] == ["prompt:", "prompt:"]


@pytest.mark.parametrize("cls", [Qwen, Whisper])
def test_folder_mixed_batch_exact_and_partial_eof_all_lengths_and_tail_batch(
    cls, tmp_path, monkeypatch, capsys
):
    engine, calls = scripted_engine(cls, [["A", "B", None, "D"], [None, None, "Done"], [None], ["E"]])
    engine.batch_size = 4
    name = cls.__module__.split(".")[0]
    monkeypatch.setattr(runtime, "load", lambda *args, **kw: engine)
    lengths = [1, 32, 33, 31, 1]
    paths = [tmp_path / f"{i}.wav" for i in range(len(lengths))]
    for path in paths:
        path.touch()
    monkeypatch.setattr(infer_folder, "audio_chunks", lambda path: iter([np.zeros(lengths[int(path.stem)])]))
    output = infer_folder.run_folder(name, tmp_path, tmp_path / "results.jsonl")
    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert records == [{"audio": str(p), f"transcript_{name}": text}
                       for p, text in zip(paths, ["A", "B", "", "Done", "E"])]
    assert [len(batch) for batch in calls] == [4, 3, 1, 1]
    stderr = capsys.readouterr().err
    warnings = [line for line in stderr.splitlines() if "finish_reason=length" in line]
    assert len(warnings) == 4
    for line, index in zip(warnings, (2, 1, 2, 2)):
        assert f"audio={paths[index]} batch_index={index}" in line
        assert "prompt_tokens=12 generated_tokens=8 max_new_tokens=8 max_model_len=64" in line
    assert "BAD_TRUNCATED_TEXT" not in stderr


@pytest.mark.parametrize("samples", [17, 32])
def test_last_step_discard_keeps_entire_hypothesis_not_rolled_back_prefix(samples):
    engine, calls = scripted_engine(Qwen, [["hello!"], [None]])
    out = list(engine.stream([np.zeros(samples)]))
    assert out[-1].final and out[-1].text == "hello!"
    assert len(calls) == 2


def test_successful_empty_hypothesis_replaces_earlier_text():
    engine, _ = scripted_engine(Whisper, [["noise"], [""], [None]])
    assert list(engine.stream([np.zeros(40)]))[-1].text == ""


@pytest.mark.parametrize("reason", ["abort", None, "unexpected"])
def test_other_finish_reasons_still_fail(reason):
    engine, _ = scripted_engine(Qwen, [])
    engine.model.generate = lambda *a, **kw: [SimpleNamespace(outputs=[SimpleNamespace(finish_reason=reason)])]
    with pytest.raises(RuntimeError, match="Incomplete generation"):
        list(engine.stream([np.zeros(1)]))
