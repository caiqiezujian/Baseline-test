"""FunASR's native online Paraformer, with one cache per utterance."""
from pathlib import Path

import numpy as np

from runtime import Update, blocks, join_text


class _StreamTokens:
    """Keep FunASR subwords across chunks without changing the shared tokenizer."""
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.tokens = []
        self.pending = []

    def ids2tokens(self, ids):
        tokens = self.tokenizer.ids2tokens(ids)
        self.tokens.extend(tokens)
        # A per-chunk sentence_postprocess drops a trailing "he@@" before "llo".
        words = self.pending + tokens
        end = len(words)
        while end and words[end - 1].endswith("@@"):
            end -= 1
        self.pending = words[end:]
        return words[:end]


class Engine:
    tokenizer = None

    def __init__(self, cfg, runtime):
        path = Path(cfg["model_path"])
        for filename in ("config.yaml", "model.pt", "am.mvn"):
            if not (path / filename).is_file():
                raise FileNotFoundError(path / filename)
        if not (path / "tokens.json").is_file() and not (path / "tokens.txt").is_file():
            raise FileNotFoundError(f"Missing Paraformer token list in {path}")
        left, main, right = cfg["chunk_size"]
        if min(left, right) < 0 or main <= 0:
            raise ValueError("Invalid Paraformer chunk_size")
        from funasr import AutoModel

        self.cfg = cfg
        # Fbank dither would assign different random noise when stream order changes.
        self.model = AutoModel(model=str(path), model_path=str(path), device=cfg["device"],
                               frontend_conf={"dither": 0.0},
                               disable_update=True, check_latest=False, trust_remote_code=False,
                               disable_pbar=True, ignore_init_mismatch=False)
        if not hasattr(self.model.model, "init_cache"):
            raise TypeError("Expected the streaming Paraformer checkpoint")
        self.tokenizer = self.model.kwargs["tokenizer"]

    def stream_batch(self, streams):
        from .batch import stream_batch

        yield from stream_batch(self, streams, _StreamTokens)

    def stream(self, chunks):
        cache, text = {}, ""
        tokens = _StreamTokens(self.tokenizer) if self.tokenizer is not None else None
        options = {"tokenizer": tokens} if tokens is not None else {}
        stride = self.cfg["chunk_size"][1] * 960  # 60 ms per stacked input frame
        for pcm, eof in blocks(chunks, stride):
            if pcm.size or cache:
                # FunASR treats <60 ms on the final call as a cache-only flush.
                # Retain a real short tail, including a one-sample remainder.
                if eof and 0 < pcm.size < 960:
                    pcm = np.pad(pcm, (0, 960 - pcm.size))
                results = self.model.generate(
                    input=pcm, cache=cache, is_final=eof, chunk_size=self.cfg["chunk_size"],
                    encoder_chunk_look_back=self.cfg["encoder_chunk_look_back"],
                    decoder_chunk_look_back=self.cfg["decoder_chunk_look_back"],
                    **options,
                )
                for result in results:
                    text = join_text(text, result["text"])
            if eof and tokens is not None and tokens.tokens:
                # Apply the SDK's mixed-language, abbreviation and digit handling
                # once over all tokens so the final text is independent of chunk cuts.
                from funasr.utils.postprocess_utils import sentence_postprocess

                text, _ = sentence_postprocess(tokens.tokens)
            yield Update(text, text if eof else None, eof)
