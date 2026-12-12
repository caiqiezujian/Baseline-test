"""NVIDIA Parakeet 1.1B RNNT Multilingual via a pre-provisioned local Riva/NIM."""
import numpy as np

from runtime import RATE, Update, blocks, join_text


def pcm_packets(chunks, packet_ms):
    for block, _ in blocks(chunks, RATE * packet_ms // 1000):
        if block.size:
            yield np.clip(np.rint(block * 32768), -32768, 32767).astype("<i2").tobytes()


def hypotheses(responses):
    confirmed = ""
    partial = ""
    for response in responses:
        if not response.results:
            continue
        partial = ""
        for result in response.results:
            if not result.alternatives:
                continue
            text = result.alternatives[0].transcript
            if result.is_final:
                confirmed = join_text(confirmed, text)
            else:
                partial = join_text(partial, text)
        yield Update(join_text(confirmed, partial), confirmed)
    # An interim result is never promoted to a Riva final on the client.
    yield Update(join_text(confirmed, partial), confirmed, True)


class Engine:
    def __init__(self, cfg, runtime):
        import riva.client as riva

        self.packet_ms = cfg["packet_ms"]
        self.service = riva.ASRService(riva.Auth(uri=cfg["riva_uri"]))
        self.config = riva.StreamingRecognitionConfig(
            config=riva.RecognitionConfig(
                encoding=riva.AudioEncoding.LINEAR_PCM, sample_rate_hertz=RATE,
                audio_channel_count=1, language_code=cfg["language"], model=cfg["riva_model"],
                enable_automatic_punctuation=cfg["automatic_punctuation"], max_alternatives=1,
            ),
            interim_results=True,
        )

    def stream(self, chunks):
        from riva.client.asr import streaming_request_generator

        packets = pcm_packets(chunks, self.packet_ms)
        requests = streaming_request_generator(packets, self.config)
        call = self.service.stub.StreamingRecognize(
            requests, metadata=self.service.auth.get_auth_metadata()
        )
        try:
            yield from hypotheses(call)
        finally:
            call.cancel()
