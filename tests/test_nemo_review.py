"""Check stream isolation without checkpoint weights or a CUDA device."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from canary_1b_v2.inference import Engine as Canary, _Session
from nemotron_3_5_asr_streaming.inference import Engine as Nemotron


def test_nemotron_rebatches_live_rows_and_separates_tails():
    torch = pytest.importorskip("torch")
    calls = []

    def initial(batch_size):
        return (torch.zeros(2, batch_size, 1, 1), torch.zeros(2, batch_size, 1, 1),
                torch.zeros(batch_size, dtype=torch.long))

    def step(processed_signal, processed_signal_length, cache_last_channel, cache_last_time,
             cache_last_channel_len, previous_hypotheses, previous_pred_out,
             keep_all_outputs, drop_extra_pre_encoded, return_transcription):
        b, _, width = processed_signal.shape
        assert processed_signal_length.tolist() == [width] * b
        assert return_transcription
        ids = processed_signal[:, 0, 0].tolist()
        calls.append((ids, keep_all_outputs))
        assert cache_last_channel.shape == cache_last_time.shape == (2, b, 1, 1)
        if drop_extra_pre_encoded:
            assert cache_last_channel[0, :, 0, 0].tolist() == ids
            assert cache_last_time[1, :, 0, 0].tolist() == [-i for i in ids]
            assert cache_last_channel_len.tolist() == ids
            assert previous_pred_out == ids
            assert [item.owner for item in previous_hypotheses] == ids
        else:
            assert not cache_last_channel.any() and not cache_last_time.any()
            assert previous_pred_out is previous_hypotheses is None
        hyps = []
        for row, i in enumerate(ids):
            prefix = previous_hypotheses[row].text if previous_hypotheses else ""
            hyps.append(SimpleNamespace(owner=i, text=prefix + f"{i}/{width} "))
        c = processed_signal[:, :, :1].unsqueeze(0).repeat(2, 1, 1, 1)
        return ids, hyps, c, -c, torch.tensor(ids), hyps

    def features(stream):
        for i, width, drop, last in stream:
            yield torch.full((1, 1, width), i), torch.tensor([width]), drop, last

    engine = Nemotron.__new__(Nemotron)
    engine.model = SimpleNamespace(encoder=SimpleNamespace(get_initial_cache_state=initial),
                                   conformer_stream_step=step)
    engine._features = features
    streams = [
        [(1, 49, 0, False), (1, 65, 2, False), (1, 30, 2, True)],
        [(2, 49, 0, False), (2, 65, 2, True)],
        [(3, 49, 0, False), (3, 65, 2, False), (3, 17, 2, True)],
        [(4, 49, 0, True)],
        [],
    ]
    updates = list(engine.stream_batch(streams))
    assert calls == [([1, 2, 3], False), ([4], True), ([1, 3], False), ([2], True),
                     ([1], True), ([3], True)]
    for i, stream in enumerate(streams):
        row = [update for index, update in updates if index == i]
        assert row == list(engine.stream(stream))
        assert sum(u.final for u in row) == 1 and row[-1].final
        assert row[-1].text == "".join(f"{owner}/{width} " for owner, width, _, _ in stream)


@pytest.mark.parametrize("normalization", ["per_feature", "all_features"])
def test_nemotron_normalization_lengths_follow_mel_device(monkeypatch, normalization):
    torch = pytest.importorskip("torch")
    seen = []

    class Frontend:
        def __init__(self, model, online_normalization):
            assert online_normalization
            self.preprocessor = SimpleNamespace(featurizer=SimpleNamespace(hop_length=160, n_fft=512))
            self.streaming_cfg = SimpleNamespace(chunk_size=[1, 8], shift_size=[1, 8],
                                                 pre_encode_cache_size=[0, 9], drop_extra_pre_encoded=2)
            self.sampling_frames = [1, 8]

        def preprocess_audio(self, data):
            return torch.empty(1, 128, len(data) // 160, device="meta"), None

        def __iter__(self):
            seen.append(self.online_normalization)
            # NeMo 3.0 constructs a length tensor without an explicit device.
            assert torch.tensor([1]).device == self.buffer.device
            yield self.buffer, self.streams_length

    monkeypatch.setitem(sys.modules, "nemo.collections.asr.parts.utils.streaming_utils",
                        SimpleNamespace(CacheAwareStreamingAudioBuffer=Frontend))
    engine = Nemotron.__new__(Nemotron)
    engine.model = SimpleNamespace(cfg=SimpleNamespace(preprocessor=SimpleNamespace(normalize=normalization)))
    steps = list(engine._features([np.ones(1600, dtype=np.float32)]))
    assert [s[-1] for s in steps] == [False, False, True]
    assert seen == [normalization != "per_feature", True, True]
    assert torch.tensor([1]).device.type == "cpu"


@pytest.mark.parametrize("policy", ["alignatt", "waitk"])
def test_canary_batches_encoder_but_isolates_decoder_and_windows(monkeypatch, policy):
    torch = pytest.importorskip("torch")
    calls = []

    class Buffer:
        def __init__(self):
            self.samples = torch.zeros(1, 0)
            self.context_size_batch = self

        def add_audio_batch_(self, x, **kwargs):
            self.samples = torch.cat([self.samples, x], dim=1)

        def total(self):
            return torch.tensor([self.samples.size(1)])

        def subsample(self, factor):
            return SimpleNamespace(left=0, chunk=self.total() // factor - 1)

    class Model:
        device = "cpu"
        tokenizer = SimpleNamespace(ids_to_text=lambda ids: "".join(map(str, ids)))

        def __call__(self, input_signal, input_signal_length):
            calls.append(tuple(input_signal[:, 0].tolist()))
            assert (input_signal_length == input_signal.size(1)).all()
            n = input_signal_length // 2
            return None, n, input_signal[:, ::2, None], None

    class Decoder:
        def __init__(self):
            self.decoding_cfg = SimpleNamespace(exclude_sink_frames=8)

        def __call__(self, encoder_output, encoder_output_len, encoder_input_mask, prev_batched_state):
            state = prev_batched_state
            assert encoder_output.size(0) == 1
            assert int(encoder_input_mask.sum()) == int(encoder_output_len[0])
            if not state.is_last_chunk_batch[0]:
                assert int(encoder_output_len[0]) == encoder_output.size(1) - 1
            if policy == "alignatt":
                assert self.decoding_cfg.exclude_sink_frames < encoder_output_len[0]
            state.pred_tokens_ids[0, state.current_context_lengths[0]] = int(encoder_output[0, 0, 0])
            state.current_context_lengths += 1
            return state

    def new_session():
        state = SimpleNamespace(current_context_lengths=torch.tensor([1]), max_generation_length=20,
                                pred_tokens_ids=torch.zeros(1, 20, dtype=torch.long))
        return _Session(Decoder(), state, Buffer())

    def mask(length, width):
        return torch.arange(width).unsqueeze(0) < length.unsqueeze(1)

    monkeypatch.setitem(sys.modules, "nemo.collections.asr.models.aed_multitask_models",
                        SimpleNamespace(lens_to_mask=mask))
    # Avoid requiring a working torch/NumPy ABI bridge for this synthetic buffer.
    monkeypatch.setattr(torch, "from_numpy", lambda pcm: torch.tensor(pcm.tolist()))
    engine = Canary.__new__(Canary)
    engine.model, engine._session = Model(), new_session
    engine.cfg = {"window_ms": 1}  # 16 samples, enough for several tiny packets
    engine.frame, engine.samples = 2, SimpleNamespace(chunk=4, right=2)
    engine.ids = torch.tensor([[0]])
    engine.decoding = SimpleNamespace(streaming_policy=policy, exclude_sink_frames=8)
    recordings = [np.full(n, i, np.float32) for i, n in enumerate((6, 17, 10, 0), start=1)]
    outputs = list(engine.stream_batch([[x] for x in recordings]))
    assert calls[:3] == [(1, 2, 3), (1,), (2, 3)]
    for i, (pcm, expected) in enumerate(zip(recordings, ["11", "2222 2", "333", ""])):
        updates = [u for index, u in outputs if index == i]
        assert updates == list(engine.stream([pcm]))
        assert [u.text for u in updates if u.final] == [expected]
