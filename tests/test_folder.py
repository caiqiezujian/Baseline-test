"""Directory inference contract, with synthetic audio and no model weights."""
import json
import runpy
import shutil
import sys
import wave
from types import SimpleNamespace

import numpy as np
import pytest

import infer_folder
import runtime


def write_wav(path, samples, rate=runtime.RATE, channels=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(np.asarray(samples, dtype="<i2").tobytes())


@pytest.mark.parametrize("model", runtime.MODELS)
def test_model_entrypoints(tmp_path, monkeypatch, model):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "测试集 A"
    first, second = root / "a" / "同名.WAV", root / "b" / "同名.WAV"
    write_wav(second, [0] * 1600)
    write_wav(first, [1] * 1600 + [2])
    (root / "notes.txt").write_text("ignored", encoding="utf-8")
    loads, calls = [], []
    transcript = '你好，"世界"\n第二行'

    def stream(chunks):
        parts = list(runtime.audio(chunks))
        calls.append([len(x) for x in parts])
        yield runtime.Update("临时结果")
        text = transcript if parts[-1][-1] else ""
        yield runtime.Update(text, confirmed="", final=True)

    def load(name, *, batch_size=None):
        loads.append(name)
        return SimpleNamespace(stream=stream, batch_size=1)

    monkeypatch.setattr(runtime, "load", load)
    script = runtime.ROOT / model / "run_folder.py"
    monkeypatch.setattr(sys, "argv", [str(script), "--input-dir", root.name])
    monkeypatch.setattr(sys, "path", sys.path.copy())
    runpy.run_path(str(script), run_name="__main__")

    assert loads == [model]
    assert calls == [[1600, 1], [1600]]
    output = tmp_path / "results" / f"{root.name}.{model}.jsonl"
    content = output.read_bytes().decode("utf-8")
    assert content.count("\n") == 2 and content.endswith("\n") and "你好" in content
    assert [json.loads(line) for line in content.splitlines()] == [
        {"audio": str(first), f"transcript_{model}": transcript},
        {"audio": str(second), f"transcript_{model}": ""},
    ]


def test_shared_cli_and_custom_output(tmp_path, monkeypatch):
    root = tmp_path / "test"
    path = root / "speech.wav"
    write_wav(path, [3])
    output = tmp_path / "new" / "custom.jsonl"

    def stream(chunks):
        assert next(chunks).tolist() == [3]
        assert list(chunks) == []
        yield runtime.Update("done", final=True)

    monkeypatch.setattr(runtime, "load", lambda name, **kw: SimpleNamespace(stream=stream, batch_size=1))
    monkeypatch.setattr(sys, "argv", ["infer_folder.py", "--model", "whisper_large_v3",
                                     "--input-dir", str(root), "--output", str(output)])
    infer_folder.main()
    assert json.loads(output.read_text(encoding="utf-8")) == {
        "audio": str(path), "transcript_whisper_large_v3": "done",
    }


def test_stereo_wav_without_ffmpeg(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    path = tmp_path / "stereo.wav"
    write_wav(path, [32767, 32767, -32768, -32768, -123, 123, 1, 2], channels=2)
    samples, = runtime.audio(infer_folder.audio_chunks(path))
    np.testing.assert_array_equal(samples * 32768, [32767, -32768, 0, 1.5])


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg required to resample")
def test_resample_and_downmix(tmp_path):
    path = tmp_path / "立体声 test.wav"
    write_wav(path, [1000, 3000] * 8000, rate=8000, channels=2)
    samples = np.concatenate(list(infer_folder.audio_chunks(path)))
    assert samples.shape == (runtime.RATE,)
    np.testing.assert_allclose(samples, 2000, atol=1)


@pytest.mark.parametrize("failure", ["missing", "early", "duplicate", "exception", "truncated", "empty"])
def test_bad_recording_preserves_previous_run(tmp_path, monkeypatch, failure):
    root = tmp_path / "test"
    write_wav(root / "a.wav", [1])
    path = root / "b.wav"
    write_wav(path, [] if failure == "empty" else [2] * 3200)
    if failure == "truncated":
        path.write_bytes(path.read_bytes()[:-2])
    output = tmp_path / "test.jsonl"
    output.write_bytes(b"previous run\n")

    def stream(chunks):
        if next(chunks)[0] == 1:
            list(chunks)
            yield runtime.Update("first", final=True)
            return
        if failure == "exception":
            raise RuntimeError("decode interrupted")
        if failure != "early":
            list(chunks)
        yield runtime.Update("last", final=failure != "missing")
        if failure == "duplicate":
            yield runtime.Update("duplicate", final=True)

    monkeypatch.setattr(runtime, "load", lambda name, **kw: SimpleNamespace(stream=stream, batch_size=1))
    with pytest.raises(RuntimeError, match=r"b\.wav"):
        infer_folder.run_folder("qwen3_asr", root, output)
    assert output.read_bytes() == b"previous run\n"
    assert not list(tmp_path.glob(".asr-*"))


def test_validate_before_loading_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "load", lambda name: pytest.fail("unexpected model load"))
    with pytest.raises(ValueError, match="No supported audio"):
        infer_folder.run_folder("qwen3_asr", tmp_path)
    path = tmp_path / "test.wav"
    write_wav(path, [1])
    with pytest.raises(ValueError, match="jsonl"):
        infer_folder.run_folder("qwen3_asr", tmp_path, path)
