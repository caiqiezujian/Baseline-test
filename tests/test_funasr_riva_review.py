"""Offline regression checks for FunASR token boundaries and Riva RPC lifecycle."""
import sys
from threading import Barrier, Event
from types import SimpleNamespace

import numpy as np
import pytest

import runtime
from paraformer_zh_streaming.inference import Engine as Paraformer
from parakeet_rnnt_multilingual.inference import Engine as Parakeet, hypotheses


def test_paraformer_cross_chunk_tokens_and_cache_reset(monkeypatch):
    engine = Paraformer.__new__(Paraformer)
    engine.cfg = runtime.read_config("paraformer_zh_streaming")[1]
    engine.tokenizer = SimpleNamespace(ids2tokens=list)

    def postprocess(tokens):
        # Like FunASR's sentence_postprocess, an unfinished subword is not emitted.
        complete = list(tokens)
        while complete and complete[-1].endswith("@@"):
            complete.pop()
        return "".join(complete).replace("@@", ""), complete

    monkeypatch.setitem(sys.modules, "funasr.utils.postprocess_utils",
                        SimpleNamespace(sentence_postprocess=postprocess))
    parts = iter([["he@@"], ["llo", "2", "0"], ["2", "4"], ["好"]])

    def generate(input, tokenizer, cache, is_final, **kwargs):
        cache["active"] = True
        return [{"text": postprocess(tokenizer.ids2tokens(next(parts)))[0]}]

    engine.model = SimpleNamespace(generate=generate)
    updates = list(engine.stream([np.zeros(19200)]))
    assert [u.text for u in updates] == ["", "hello20", "hello2024"]
    assert updates[-1].confirmed == "hello2024"
    assert list(engine.stream([np.zeros(123)]))[-1].text == "好"


def test_paraformer_requires_local_normalization(tmp_path):
    cfg = runtime.read_config("paraformer_zh_streaming")[1]
    for name in ("config.yaml", "model.pt", "tokens.json"):
        (tmp_path / name).touch()
    with pytest.raises(FileNotFoundError, match="am.mvn"):
        Paraformer(dict(cfg, model_path=str(tmp_path)), {})


def test_paraformer_batch_separates_frontend_encoder_and_decoder_history(monkeypatch):
    torch = pytest.importorskip("torch")
    calls = []

    def extract_fbank(audio, frontend, cache, is_final):
        pcm, = audio
        assert pcm.numel() >= 960
        owner = int(pcm[0])
        assert cache.setdefault("owner", owner) == owner
        return pcm[:1].reshape(1, 1, 1), torch.ones(1, dtype=torch.long)

    class Model:
        beam_search = None
        blank_id, sos, eos = 0, 8, 9

        def init_cache(self, cache, **kwargs):
            encoder = dict(tail_chunk=False, opt=None, start_idx=0, feats=torch.zeros(1, 1, 1))
            return dict(encoder=encoder, frontend={}, decoder={})

        def encode_chunk(self, x, lengths, cache):
            enc = cache["encoder"]
            calls.append((x.flatten().tolist(), enc["tail_chunk"]))
            if enc["start_idx"]:
                assert torch.equal(enc["feats"], x)
                assert torch.equal(enc["opt"][0]["k"], x)
                assert torch.equal(enc["opt"][0]["v"], -x)
            enc.update(feats=x, opt=[{"k": x, "v": -x}], start_idx=enc["start_idx"] + 1)
            return x, lengths

        def calc_predictor_chunk(self, x, lengths, cache, is_final):
            assert x.size(0) == 1 and int(x.item()) == cache["frontend"]["owner"]
            return x, torch.tensor([2]), None, None

        def cal_decoder_with_predictor_chunk(self, x, lengths, acoustic, count, cache):
            owner = int(x.item())
            assert cache["decoder"].setdefault("owner", owner) == owner
            scores = torch.zeros(1, 2, 10)
            scores[0, 0, owner] = 1
            scores[0, 1, self.eos] = 1
            return scores, count

    monkeypatch.setattr(torch, "from_numpy", lambda x: torch.tensor(x.tolist()))
    monkeypatch.setitem(sys.modules, "funasr.utils.load_utils", SimpleNamespace(extract_fbank=extract_fbank))
    monkeypatch.setitem(sys.modules, "funasr.utils.postprocess_utils",
                        SimpleNamespace(sentence_postprocess=lambda tokens: ("".join(tokens), [])))
    engine = Paraformer.__new__(Paraformer)
    engine.cfg = runtime.read_config("paraformer_zh_streaming")[1]
    engine.tokenizer = SimpleNamespace(ids2tokens=lambda ids: list(map(str, ids)))
    engine.model = SimpleNamespace(model=Model(), kwargs=dict(
        frontend=None, encoder_conf={}, frontend_conf={}, device="cpu"))
    streams = [[np.full(n, i, np.float32)] for i, n in enumerate((19200, 9600, 19201, 0), 1)]
    outputs = [(i, u.text) for i, u in engine.stream_batch(streams) if u.final]
    assert sorted(outputs) == [(0, "111"), (1, "22"), (2, "333"), (3, "")]
    assert calls == [([1, 2, 3], False), ([1, 3], False), ([2], True), ([1], True), ([3], False)]


def result(text, final):
    alternatives = [] if text is None else [SimpleNamespace(transcript=text)]
    return SimpleNamespace(results=[SimpleNamespace(alternatives=alternatives, is_final=final)])


def test_riva_metadata_only_update_does_not_erase_interim():
    last = list(hypotheses([result("one", True), result("two", False), result(None, False)]))[-1]
    assert (last.text, last.confirmed, last.final) == ("one two", "one", True)


def riva_engine(monkeypatch, handler):
    def requests(packets, config):
        yield config
        yield from packets

    monkeypatch.setitem(sys.modules, "riva.client.asr",
                        SimpleNamespace(streaming_request_generator=requests))
    engine = Parakeet.__new__(Parakeet)
    engine.config = object()
    engine.packet_ms = 80
    calls = []

    def start(messages, metadata):
        assert next(messages) is engine.config
        index = len(calls)
        cancelled = Event()
        calls.append(cancelled)

        class Call:
            def __iter__(self):
                yield from handler(index, messages, cancelled)

            def cancel(self):
                cancelled.set()

        return Call()

    engine.service = SimpleNamespace(stub=SimpleNamespace(StreamingRecognize=start),
                                     auth=SimpleNamespace(get_auth_metadata=lambda: ()))
    return engine, calls


def test_riva_concurrent_rpcs_have_independent_text_and_audio(monkeypatch):
    start = Barrier(2, timeout=3)

    def handler(index, messages, cancelled):
        start.wait()
        data = list(messages)
        assert [len(x) for x in data] == [2560, 2]
        assert np.all(np.frombuffer(b"".join(data), dtype="<i2") == index + 1)
        yield result("tentative", False)
        yield result(str(index), True)

    engine, calls = riva_engine(monkeypatch, handler)
    streams = [[np.full(1281, n, np.int16)] for n in (1, 2)]
    assert sorted(engine.stream_batch(streams)) == [
        (i, runtime.Update(str(i), str(i), True)) for i in (0, 1)
    ]
    assert all(event.is_set() for event in calls)


@pytest.mark.parametrize("abort", [True, False])
def test_riva_peer_cancelled_before_reader_join(monkeypatch, abort):
    start = Barrier(2, timeout=3)
    released = Event()

    def handler(index, messages, cancelled):
        list(messages)
        start.wait()
        if index == 0:
            if abort:
                raise RuntimeError("server rejected audio")
            yield result("first", True)
        elif cancelled.wait(3):
            released.set()

    engine, calls = riva_engine(monkeypatch, handler)
    batch = engine.stream_batch([[np.zeros(100)], [np.zeros(100)]])
    if abort:
        with pytest.raises(RuntimeError, match="server rejected audio"):
            list(batch)
    else:
        assert next(batch)[0] == 0
        batch.close()
    assert released.is_set()
    assert all(event.is_set() for event in calls)


def test_riva_rejects_truncation_and_preserves_input_error(monkeypatch):
    def truncated(index, messages, cancelled):
        next(messages)
        yield result("incomplete", True)

    engine, calls = riva_engine(monkeypatch, truncated)
    with pytest.raises(RuntimeError, match="before audio EOF"):
        list(engine.stream([np.zeros(3000)]))
    assert calls[0].is_set()

    def bad_source():
        yield np.zeros(1280)
        raise OSError("corrupt WAV")

    def grpc(index, messages, cancelled):
        try:
            list(messages)
        except OSError:
            raise RuntimeError("Exception iterating requests!")
        yield result("", True)

    engine, calls = riva_engine(monkeypatch, grpc)
    with pytest.raises(OSError, match="corrupt WAV"):
        list(engine.stream(bad_source()))
    assert calls[0].is_set()
