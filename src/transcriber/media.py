"""Read audio from local video and audio files."""

import shutil
import subprocess
from pathlib import Path

from .types import SAMPLE_RATE, Audio, TranscriberError


def load_file(path: Path) -> Audio:
    """Extract the sound from a file using ffmpeg."""
    if not path.is_file():
        raise TranscriberError(f"file not found: {path.name}")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise TranscriberError("ffmpeg is not installed")
    result = subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path.absolute()),
            "-af",
            "aresample=async=1:first_pts=0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "-",
        ],
        capture_output=True,
        check=False,
    )
    error = result.stderr.decode(errors="replace")
    if result.returncode != 0:
        if "does not contain any stream" in error or "matches no streams" in error:
            raise TranscriberError(f"file has no sound: {path.name}")
        raise TranscriberError(f"ffmpeg failed on {path.name}: {error.strip()}")
    if not result.stdout:
        raise TranscriberError(f"file has no sound: {path.name}")
    return Audio(result.stdout)
