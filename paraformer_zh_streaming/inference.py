"""FunASR's native online Paraformer, with one cache per utterance."""
from pathlib import Path

import numpy as np

from runtime import Update, blocks, join_text


class Engine:
    def __init__(self, cfg, runtime):
        path = Path(cfg["model_path"])
        for filename in ("config.yaml", "model.pt"):
            if not (path / filename).is_file():
                raise FileNotFoundError(path / filename)
        left, main, right = cfg["chunk_size"]
        if min(left, right) < 0 or main <= 0:
            raise ValueError("Invalid Paraformer chunk_size")
        from funasr import AutoModel

        self.cfg = cfg
        self.model = AutoModel(model=str(path), model_path=str(path), device=cfg["device"],
                               disable_update=True, check_latest=False, trust_remote_code=False,
                               disable_pbar=True)
        if not hasattr(self.model.model, "init_cache"):
            raise TypeError("Expected the streaming Paraformer checkpoint")

    def stream(self, chunks):
        cache, text = {}, ""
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
                )
                for result in results:
                    text = join_text(text, result["text"])
            yield Update(text, text, eof)
