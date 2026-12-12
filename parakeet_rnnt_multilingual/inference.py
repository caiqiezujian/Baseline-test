"""NVIDIA Parakeet 1.1B RNNT Multilingual via a pre-provisioned local Riva/NIM."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
from threading import Lock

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
        if not any(result.alternatives for result in response.results):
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


class _Requests:
    """gRPC pulls requests on its own thread, independently of response iteration."""
    def __init__(self, messages):
        self.messages = iter(messages)
        self.lock = Lock()
        self.done = False
        self.error = None

    def __iter__(self):
        return self

    def __next__(self):
        with self.lock:
            if self.messages is None:
                raise StopIteration
            try:
                return next(self.messages)
            except StopIteration:
                self.done = True
                raise
            except Exception as exc:
                # gRPC otherwise replaces the cause with "Exception iterating requests!".
                self.error = exc
                raise

    def close(self):
        # Wait for an in-flight PCM read before the caller closes its file.
        with self.lock:
            self.messages = None

    def updates(self, call):
        try:
            for update in hypotheses(call):
                if update.final and not self.done:
                    raise RuntimeError("Riva ended the stream before audio EOF")
                yield update
        except Exception:
            if self.error is not None:
                raise self.error
            raise


def _final(updates):
    for update in updates:
        if update.final:
            return update
    raise RuntimeError("Missing Riva final transcript")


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

    @contextmanager
    def _rpc(self, chunks):
        from riva.client.asr import streaming_request_generator

        packets = pcm_packets(chunks, self.packet_ms)
        requests = _Requests(streaming_request_generator(packets, self.config))
        try:
            call = self.service.stub.StreamingRecognize(
                requests, metadata=self.service.auth.get_auth_metadata()
            )
            try:
                yield requests.updates(call)
            finally:
                call.cancel()
        finally:
            requests.close()

    def stream(self, chunks):
        with self._rpc(chunks) as updates:
            yield from updates

    def stream_batch(self, streams):
        """One RPC per recording in this bounded batch. Return finals as they arrive."""
        if not streams:
            return
        # Cancel all RPCs before joining the readers on failure or early generator close.
        with ThreadPoolExecutor(max_workers=len(streams)) as pool, ExitStack() as calls:
            pending = {}
            for index, chunks in enumerate(streams):
                updates = calls.enter_context(self._rpc(chunks))
                pending[pool.submit(_final, updates)] = index
            for future in as_completed(pending):
                yield pending[future], future.result()
