"""Speech recognition with whisper.cpp."""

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

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(audio.pcm)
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
    return parse_result(parsed)
