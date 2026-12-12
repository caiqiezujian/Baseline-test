"""FunASR 1.4.29 ParaformerStreaming: batch only the equal-size SANM encoder steps."""
from collections import defaultdict

import numpy as np
import torch

from runtime import Update, blocks, join_text


def _encode(model, rows, device):
    """Combine the left context and per-layer K/V on axis zero, then restore row order."""
    encoders = [cache["encoder"] for cache, _, _ in rows]
    merged = dict(encoders[0])
    speech = torch.cat([x for _, x, _ in rows]).to(device)
    lengths = torch.cat([n.reshape(-1) for _, _, n in rows]).to(device)
    # In the SDK a cache-only flush uses the same tensor for speech and feats.
    merged["feats"] = speech if merged["tail_chunk"] else torch.cat([e["feats"] for e in encoders])
    if merged["opt"] is not None:
        merged["opt"] = [
            {key: torch.cat([e["opt"][i][key] for e in encoders]) for key in layer}
            for i, layer in enumerate(merged["opt"])
        ]
    encoded, _ = model.encode_chunk(speech, lengths, cache={"encoder": merged})
    if encoded.shape[0] != len(rows):
        raise RuntimeError("Unexpected Paraformer encoder batch size")
    for i, encoder in enumerate(encoders):
        encoder["start_idx"] = merged["start_idx"]
        encoder["feats"] = merged["feats"][i:i + 1]
        if merged["opt"] is not None:
            encoder["opt"] = [
                {key: tensor[i:i + 1] for key, tensor in layer.items()} for layer in merged["opt"]
            ]
    return encoded


def _decode(model, encoded, cache, final):
    # CifPredictorV2.forward_chunk stores [1, B, hidden] state. Keep one
    # predictor and decoder cache per recording, including on cache-only flush.
    lengths = torch.tensor([encoded.size(1)])
    acoustic, count, *_ = model.calc_predictor_chunk(encoded, lengths, cache=cache, is_final=final)
    count = count.round().long()
    n = int(count.item())
    if not n:
        return []
    scores, _ = model.cal_decoder_with_predictor_chunk(encoded, lengths, acoustic, count, cache=cache)
    ids = scores[0, :n].argmax(dim=-1).tolist()
    return [i for i in ids if i not in (model.sos, model.eos, model.blank_id)]


def stream_batch(engine, streams, token_collector):
    from funasr.utils.load_utils import extract_fbank
    from funasr.utils.postprocess_utils import sentence_postprocess

    cfg, model, opts = engine.cfg, engine.model.model, engine.model.kwargs
    if (model.beam_search is not None or opts.get("decoding_ctc_weight", 0) > 0
            or opts.get("lm_weight", 0) > 0):
        raise ValueError("Paraformer batch inference supports greedy decoding only")
    stride = cfg["chunk_size"][1] * 960
    active = {i: blocks(chunks, stride) for i, chunks in enumerate(streams)}
    caches = {}
    tokens = [token_collector(engine.tokenizer) for _ in active]
    texts = [""] * len(active)
    while active:
        groups = defaultdict(list)
        for i in list(active):
            pcm, eof = next(active[i])
            if eof:
                del active[i]
            if not pcm.size and i not in caches:
                yield i, Update("", "", True)
                continue
            with torch.no_grad():
                if i not in caches:
                    caches[i] = model.init_cache(
                        {}, encoder_conf=opts["encoder_conf"], frontend_conf=opts["frontend_conf"],
                        chunk_size=cfg["chunk_size"], encoder_chunk_look_back=cfg["encoder_chunk_look_back"],
                        decoder_chunk_look_back=cfg["decoder_chunk_look_back"],
                    )
                cache = caches[i]
                enc = cache["encoder"]
                if not pcm.size:
                    enc["tail_chunk"] = True
                    x = enc["feats"]
                    length = torch.tensor([x.size(1)])
                else:
                    if pcm.size < 960:
                        pcm = np.pad(pcm, (0, 960 - pcm.size))
                    # WavFrontendOnline accepts one recording and owns its LFR history.
                    x, length = extract_fbank(
                        [torch.from_numpy(pcm)], frontend=opts["frontend"],
                        cache=cache["frontend"], is_final=eof,
                    )
                key = (enc["start_idx"], enc["tail_chunk"], x.size(1), eof)
                groups[key].append((i, x, length))

        for (_, _, _, final), group in groups.items():
            with torch.no_grad():
                encoded = _encode(model, [(caches[i], x, n) for i, x, n in group], opts["device"])
            for row, (i, _, _) in enumerate(group):
                with torch.no_grad():
                    ids = _decode(model, encoded[row:row + 1], caches[i], final)
                segment = tokens[i].ids2tokens(ids)
                if final:
                    texts[i], _ = sentence_postprocess(tokens[i].tokens)
                    del caches[i]
                else:
                    text, _ = sentence_postprocess(segment)
                    texts[i] = join_text(texts[i], text)
                yield i, Update(texts[i], texts[i] if final else None, final)
