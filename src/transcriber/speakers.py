"""Work out who is speaking."""

import os
import sys
from collections.abc import Sequence
from dataclasses import replace

from .types import SAMPLE_RATE, Audio, TranscriberError, Turn, Word


def assign_speakers(words: Sequence[Word], turns: Sequence[Turn]) -> list[Word]:
    """Give each word the speaker whose turn overlaps it most, or the nearest turn."""
    if not turns:
        return [replace(word, speaker=None) for word in words]

    result = []
    for word in words:
        overlap: dict[str, float] = {}
        first_start: dict[str, float] = {}
        for turn in turns:
            amount = min(word.end, turn.end) - max(word.start, turn.start)
            if amount > 0:
                overlap[turn.speaker] = overlap.get(turn.speaker, 0.0) + amount
                if turn.speaker not in first_start or turn.start < first_start[turn.speaker]:
                    first_start[turn.speaker] = turn.start

        if overlap:
            speaker = min(overlap, key=lambda s: (-overlap[s], first_start[s]))
        else:

            def distance(turn: Turn, start: float = word.start, end: float = word.end) -> float:
                if turn.end <= start:
                    return start - turn.end
                if turn.start >= end:
                    return turn.start - end
                return 0.0

            speaker = min(turns, key=lambda t: (distance(t), t.start, t.speaker)).speaker

        result.append(replace(word, speaker=speaker))

    return result


def gpu_name() -> str | None:
    """Return "cuda" or "mps" if PyTorch can use that graphics card, otherwise None."""
    try:
        import torch
    except ImportError:
        return None
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return None


def run_pipeline(audio: Audio, device: str) -> list[Turn]:
    """Run pyannote on one device: "cuda", "mps" or "cpu"."""
    os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "0")
    import torch
    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1")
    pipeline = pipeline.to(torch.device(device))

    samples = torch.frombuffer(bytearray(audio.pcm), dtype=torch.int16)
    waveform = (samples.float() / 32768.0).unsqueeze(0)
    result = pipeline({"waveform": waveform, "sample_rate": SAMPLE_RATE})

    return [
        Turn(start=turn.start, end=turn.end, speaker=speaker)
        for turn, speaker in result.exclusive_speaker_diarization
    ]


def find_turns(audio: Audio) -> list[Turn]:
    """Find who spoke when, on the graphics card if possible and otherwise the CPU."""
    device = gpu_name()
    if device is None:
        return _run_cpu(audio)

    try:
        return run_pipeline(audio, device)
    except ImportError as error:
        raise TranscriberError(
            "speaker recognition needs PyTorch and pyannote.audio: pip install pyannote.audio"
        ) from error
    except Exception as error:  # noqa: BLE001
        print(
            f"Could not use the graphics card ({error}); falling back to the CPU.",
            file=sys.stderr,
        )

    return _run_cpu(audio)


def _run_cpu(audio: Audio) -> list[Turn]:
    try:
        return run_pipeline(audio, "cpu")
    except ImportError as error:
        raise TranscriberError(
            "speaker recognition needs PyTorch and pyannote.audio: pip install pyannote.audio"
        ) from error
    except Exception as error:
        raise TranscriberError(
            "Could not run the speaker model. Accept its conditions on Hugging Face and log in "
            f"with hf auth login: {error}"
        ) from error
