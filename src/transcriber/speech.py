"""Speech recognition with whisper.cpp."""

import array
import io
import json
import re
import shutil
import subprocess
import sys
import wave
from pathlib import Path

from .types import SAMPLE_RATE, Audio, TranscriberError, Word

_SPECIAL_TOKEN = re.compile(r"^(?:\[_[^\]]*\]|<\|.*\|>)$")
_SOUND_TAG = re.compile(r"^(?:\[[^\]]*\]|\([^)]*\))$")
_LANGUAGE_GUESS = re.compile(r"auto-detected language: (\S+) \(p = ([0-9.]+)\)")

_BLOCK_SAMPLES = 1600
_QUIET_LIMIT = 99
_MIN_SILENCE_BLOCKS = 20
_KEEP_BLOCKS = 3


def _warn_low_language_confidence(error: str) -> None:
    """Warn when whisper.cpp guessed the language with low confidence."""
    match = _LANGUAGE_GUESS.search(error)
    if match is None:
        return
    language = match.group(1)
    confidence = float(match.group(2))
    if confidence >= 0.8:
        return
    print(
        f"warning: language guessed as {language} ({confidence:.0%}); use --language to choose it",
        file=sys.stderr,
    )


def parse_result(result: dict) -> list[Word]:
    """Convert whisper.cpp's full JSON output into timed words."""
    words: list[Word] = []
    for segment in result.get("transcription", []):
        if _SOUND_TAG.match(segment.get("text", "").strip()):
            continue
        segment_offsets = segment.get("offsets", {})
        word_parts: list[str] = []
        word_start = 0.0
        word_end = 0.0

        for token in segment.get("tokens", []):
            token_text = token.get("text", "")
            if _SPECIAL_TOKEN.match(token_text.strip()):
                continue
            if not token_text.strip():
                text = "".join(word_parts).strip()
                if text:
                    words.append(Word(word_start, word_end, text))
                word_parts = []
                continue
            offsets = token.get("offsets") or segment_offsets
            start = offsets.get("from", segment_offsets.get("from", 0)) / 1000
            end = offsets.get("to", segment_offsets.get("to", 0)) / 1000
            if token_text.startswith(" ") or not word_parts:
                text = "".join(word_parts).strip()
                if text:
                    words.append(Word(word_start, word_end, text))
                word_parts = []
                word_start = start
            word_end = end
            word_parts.append(token_text)

        text = "".join(word_parts).strip()
        if text:
            words.append(Word(word_start, word_end, text))
    return words


def _pcm_samples(pcm: bytes) -> array:
    """The sound as signed 16-bit samples, dropping a trailing odd byte."""
    samples = array.array("h")
    samples.frombytes(pcm[: len(pcm) // 2 * 2])
    if sys.byteorder == "big":
        samples.byteswap()
    return samples


def _quiet_blocks(samples: array) -> list[bool]:
    """Whether each 0.1 second block holds nothing but silence."""
    quiet = []
    for first in range(0, len(samples), _BLOCK_SAMPLES):
        block = samples[first : first + _BLOCK_SAMPLES]
        quiet.append(min(block) >= -_QUIET_LIMIT and max(block) <= _QUIET_LIMIT)
    return quiet


def _silence_cuts(quiet: list[bool]) -> list[tuple[int, int]]:
    """Block ranges to remove: runs of 20 quiet blocks or more, minus the blocks kept."""
    total = len(quiet)
    cuts: list[tuple[int, int]] = []
    first = 0
    while first < total:
        if not quiet[first]:
            first += 1
            continue
        last = first
        while last < total and quiet[last]:
            last += 1
        if last - first >= _MIN_SILENCE_BLOCKS:
            kept_first = first if first == 0 else first + _KEEP_BLOCKS
            kept_last = last if last == total else last - _KEEP_BLOCKS
            if kept_last > kept_first:
                cuts.append((kept_first, kept_last))
        first = last
    return cuts


def _kept_parts(total: int, cuts: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The stretches of the recording that survive the cuts, in samples."""
    parts: list[tuple[int, int]] = []
    position = 0
    for first, last in cuts:
        start = min(first * _BLOCK_SAMPLES, total)
        end = min(last * _BLOCK_SAMPLES, total)
        if start > position:
            parts.append((position, start))
        position = max(position, end)
    if position < total:
        parts.append((position, total))
    return parts


def _kept_tail(start: int, end: int, quiet: list[bool]) -> int:
    """Samples of quiet kept at the end of a part, which the next part's words spill into."""
    last = (end - 1) // _BLOCK_SAMPLES
    first = start // _BLOCK_SAMPLES
    kept = 0
    while kept < _KEEP_BLOCKS and last >= first and quiet[last]:
        kept += 1
        last -= 1
    return kept * _BLOCK_SAMPLES


def _place_words(words: list[Word], parts: list[tuple[int, int]], quiet: list[bool]) -> list[Word]:
    """Give each word the place in the recording that it has in the shortened sound."""
    edges: list[int] = []
    offsets: list[int] = []
    shortened = 0
    tail = 0
    for index, (start, end) in enumerate(parts):
        edges.append(max(shortened - tail, edges[-1] if edges else 0))
        offsets.append(start - shortened)
        shortened += end - start
        tail = 0 if index + 1 == len(parts) else _kept_tail(start, end, quiet)
    edges.append(shortened)

    placed: list[Word] = []
    for word in words:
        middle = (word.start + word.end) / 2 * SAMPLE_RATE
        index = len(parts) - 1
        for position in range(len(parts)):
            if middle < edges[position + 1]:
                index = position
                break
        start, end = parts[index]
        offset = offsets[index]
        first = min(max(round(word.start * SAMPLE_RATE) + offset, start), end)
        last = min(max(round(word.end * SAMPLE_RATE) + offset, start), end)
        placed.append(Word(first / SAMPLE_RATE, last / SAMPLE_RATE, word.text, word.speaker))
    return placed


def _run_whisper(args: list[str], wav: bytes) -> tuple[dict | None, str]:
    result = subprocess.run(args, input=wav, capture_output=True, check=False)
    output = result.stdout.decode("utf-8", errors="replace")
    error = result.stderr.decode("utf-8", errors="replace")
    if result.returncode != 0:
        return None, error
    try:
        parsed = json.loads(output)
    except json.JSONDecodeError:
        return None, error
    if not isinstance(parsed, dict):
        return None, error
    return parsed, error


def recognise(audio: Audio, model: Path, language: str = "auto") -> list[Word]:
    """Recognise speech on the graphics card, falling back to the CPU with a warning."""
    whisper = shutil.which("whisper-cli")
    if whisper is None:
        raise TranscriberError("whisper-cli is not installed")
    if not model.is_file():
        raise TranscriberError(f"model file not found: {model.name}")

    samples = _pcm_samples(audio.pcm)
    quiet = _quiet_blocks(samples)
    cuts = _silence_cuts(quiet)
    pcm = audio.pcm
    parts: list[tuple[int, int]] = []
    if cuts:
        parts = _kept_parts(len(samples), cuts)
        pcm = b"".join(audio.pcm[start * 2 : end * 2] for start, end in parts)
        if not pcm:
            return []

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(pcm)
    wav = buffer.getvalue()

    args = [
        whisper,
        "-m",
        str(model),
        "-f",
        "-",
        "-of",
        "-",
        "-ojf",
        "-l",
        language,
    ]
    parsed, error = _run_whisper(args, wav)
    if parsed is None:
        if "unknown language" in error:
            raise TranscriberError(f"unknown language: {language}")
        print("warning: whisper-cli failed, retrying on CPU", file=sys.stderr)
        parsed, error = _run_whisper([*args, "-ng"], wav)
        if parsed is None:
            lines = error.strip().splitlines()
            last_line = lines[-1].strip() if lines else ""
            if not last_line:
                last_line = "no error output"
            raise TranscriberError(
                f"whisper-cli failed on CPU: {last_line} (model file {model.name} may be damaged)"
            )
    elif "no GPU found" in error:
        print(
            "warning: no GPU found, using the CPU; recognition will be slow",
            file=sys.stderr,
        )
    _warn_low_language_confidence(error)
    words = parse_result(parsed)
    if parts:
        return _place_words(words, parts, quiet)
    return words
