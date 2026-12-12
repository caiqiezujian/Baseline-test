"""Stream a directory of local recordings through one ASR engine."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import wave
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np

import runtime

AUDIO_EXTENSIONS = {
    ".wav", ".wave", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".oga", ".opus",
    ".aif", ".aiff", ".wma", ".webm", ".mp4", ".mka", ".amr", ".caf", ".au",
}
# Transport granularity only. Each engine applies its own streaming step.
CHUNK_SAMPLES = runtime.RATE // 10


def recordings(root):
    def fail(error):
        raise error

    paths = []
    for folder, _, names in os.walk(root, onerror=fail):
        for name in names:
            path = Path(folder) / name
            if path.suffix.lower() in AUDIO_EXTENSIONS and path.is_file():
                paths.append(path)
    if not paths:
        raise ValueError(f"No supported audio files in {root}")
    return sorted(paths, key=lambda path: path.as_posix())


def wav_chunks(source):
    channels = source.getnchannels()
    remaining = source.getnframes()
    if not remaining:
        raise ValueError("Empty WAV")
    while remaining:
        count = min(remaining, CHUNK_SAMPLES)
        data = source.readframes(count)
        if len(data) != count * channels * 2:
            raise ValueError("Truncated WAV")
        pcm = np.frombuffer(data, dtype="<i2")
        if channels == 2:
            # Average in float32 to avoid overflowing when both channels are loud.
            pcm = pcm.reshape(-1, 2).mean(axis=1, dtype=np.float32) / 32768.0
        yield pcm
        remaining -= count


def audio_chunks(path):
    """Read 16 kHz mono/stereo PCM16 WAVs directly. Convert other audio with FFmpeg."""
    if path.suffix.lower() in {".wav", ".wave"}:
        try:
            source = wave.open(str(path), "rb")
        except (wave.Error, EOFError):
            pass  # FFmpeg also handles WAV encodings unsupported by wave.
        else:
            with source:
                if (source.getframerate() == runtime.RATE and source.getsampwidth() == 2
                        and source.getnchannels() in (1, 2)):
                    yield from wav_chunks(source)
                    return

    yield from ffmpeg_chunks(path)


def ffmpeg_chunks(path):
    command = [
        "ffmpeg", "-nostdin", "-loglevel", "error", "-xerror",
        "-protocol_whitelist", "file,pipe", "-i", str(path), "-map", "0:a:0",
        "-ac", "1", "-ar", str(runtime.RATE), "-f", "s16le", "pipe:1",
    ]
    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE)
    except FileNotFoundError as exc:
        raise RuntimeError("FFmpeg is required for this audio format") from exc
    with process:
        try:
            seen = False
            while data := process.stdout.read(CHUNK_SAMPLES * 2):
                seen = True
                yield np.frombuffer(data, dtype="<i2")
            if process.wait():
                raise RuntimeError("FFmpeg failed to decode audio")
            if not seen:
                raise ValueError("Empty audio")
        finally:
            if process.poll() is None:
                process.kill()


def _read_recording(path):
    try:
        yield from audio_chunks(path)
    except Exception as exc:
        raise RuntimeError(f"Failed to read {path}: {exc}") from exc


def transcribe_batch(engine, paths):
    """Keep one final cumulative hypothesis per recording in input order."""
    texts = [None] * len(paths)
    with ExitStack() as stack:
        streams = [stack.enter_context(closing(_read_recording(path))) for path in paths]
        if len(paths) == 1:
            updates = ((0, update) for update in engine.stream(streams[0]))
        else:
            updates = engine.stream_batch(streams)
        with closing(updates):
            for index, update in updates:
                if not 0 <= index < len(paths):
                    raise RuntimeError(f"Unexpected stream index {index}")
                if texts[index] is not None:
                    raise RuntimeError(f"{paths[index]}: update after final transcript")
                if update.warning:
                    print(f"[WARNING] audio={paths[index]} batch_index={index} {update.warning}",
                          file=sys.stderr, flush=True)
                if update.final:
                    if not isinstance(update.text, str):
                        raise RuntimeError(f"{paths[index]}: invalid final transcript")
                    texts[index] = update.text
        for path, chunks, text in zip(paths, streams, texts):
            if text is None:
                raise RuntimeError(f"{path}: missing final transcript")
            if next(chunks, None) is not None:
                raise RuntimeError(f"{path}: stream ended before consuming the recording")
    return texts


def run_folder(model, input_dir, output=None, *, batch_size=None):
    root = Path(input_dir).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(str(root))
    files = recordings(root)
    if output is None:
        output = Path("results") / f"{root.name}.{model}.jsonl"
    output = Path(output).expanduser().absolute()
    if output.suffix.lower() != ".jsonl" or output.is_dir():
        raise ValueError(f"Expected a .jsonl output file, got {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    engine = runtime.load(model, batch_size=batch_size)
    size = engine.batch_size
    print(f"[{model}] batch_size={size}, recordings={len(files)}", file=sys.stderr, flush=True)
    key = f"transcript_{model}"
    # Stage on the same filesystem so a failed run cannot replace an earlier result.
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".asr-") as staging:
        pending = Path(staging) / output.name
        with pending.open("w", encoding="utf-8", newline="\n") as stream:
            for start in range(0, len(files), size):
                paths = files[start:start + size]
                for i, path in enumerate(paths, start + 1):
                    print(f"[{model} {i}/{len(files)}] {path}", file=sys.stderr, flush=True)
                try:
                    texts = transcribe_batch(engine, paths)
                except Exception as exc:
                    names = ", ".join(map(str, paths))
                    raise RuntimeError(f"Failed to transcribe {names}: {exc}") from exc
                for path, text in zip(paths, texts):
                    record = {"audio": str(path), key: text}
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        pending.replace(output)
    return output


def main(model=None):
    parser = argparse.ArgumentParser(description="Transcribe an audio directory to one UTF-8 JSONL file.")
    if model is None:
        parser.add_argument("--model", required=True, choices=runtime.MODELS)
    parser.add_argument("--input-dir", required=True, type=Path, help="Test set directory (recursive)")
    parser.add_argument("--output", type=Path, help="Default: results/<directory>.<model>.jsonl")
    parser.add_argument("--batch-size", type=int, help="Override the model config's batch_size for this run")
    args = parser.parse_args()
    output = run_folder(model or args.model, args.input_dir, args.output, batch_size=args.batch_size)
    print(f"Saved {output}", file=sys.stderr)


if __name__ == "__main__":
    main()
