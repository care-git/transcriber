"""The `transcribe` command."""

import argparse
import importlib.util
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from . import markdown, media, names, paragraphs, speakers, speech, youtube
from .types import TranscriberError, Transcript, Video


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="transcribe", description="Turn speech into a Markdown transcript with speakers."
    )
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("source", nargs="?", help="local video or audio file, or a YouTube link")
    what.add_argument("--check", action="store_true", help="show what is installed and missing")
    parser.add_argument("--title", help="title for the transcript")
    parser.add_argument("--names", help="speaker names in order of first speaking, comma separated")
    parser.add_argument("--model", type=Path, help="whisper.cpp model file")
    parser.add_argument(
        "--language",
        help="language code such as en; the language is guessed if it is left out",
    )
    parser.add_argument("-o", "--output", type=Path, help="Markdown file to write")
    parser.add_argument(
        "--auto-captions", action="store_true", help="accept YouTube's automatic captions"
    )
    parser.add_argument(
        "--keep-video", action="store_true", help="keep the .mp4 downloaded from YouTube"
    )
    return parser


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def check() -> None:
    """Print what is installed and what is missing."""
    tools = [
        ("ffmpeg", shutil.which("ffmpeg") is not None, "extracting sound from files"),
        ("whisper-cli", shutil.which("whisper-cli") is not None, "speech recognition"),
        ("deno", shutil.which("deno") is not None, "YouTube downloads"),
        ("yt-dlp", _has_module("yt_dlp"), "downloading YouTube videos"),
        ("pyannote.audio", _has_module("pyannote.audio"), "identifying speakers"),
    ]
    for name, found, purpose in tools:
        if found:
            print(f"{name}: found")
        else:
            print(f"{name}: missing ({purpose})")


def _safe_name(title: str) -> str:
    return re.sub(r'[<>:"/\\|?*]', "-", title)


_MAX_STEM_BYTES = 250


def _short_stem(name: str) -> str:
    if len(name.encode("utf-8")) <= _MAX_STEM_BYTES:
        return name
    kept: list[str] = []
    size = 0
    for char in name:
        width = len(char.encode("utf-8"))
        if size + width > _MAX_STEM_BYTES:
            break
        kept.append(char)
        size += width
    return "".join(kept).rstrip(" ")


def _check_output(output: Path | None) -> None:
    if output is None:
        return
    parent = output.parent
    if not parent.is_dir():
        raise TranscriberError(f"output folder does not exist or is not a folder: {parent}")
    if output.is_dir():
        raise TranscriberError(f"output is a folder: {output}")


def _process(
    args: argparse.Namespace,
    path: Path,
    video: Video | None,
    source: str,
    downloaded: bool,
) -> None:
    title = args.title or (video.title if video is not None else "") or path.stem

    if args.output is not None:
        output = args.output
    else:
        output = Path.cwd() / f"{_short_stem(_safe_name(title))}.md"
        if output.exists():
            raise TranscriberError(
                f"{output.name} already exists; use --output to choose another name"
            )

    if args.keep_video and downloaded:
        kept = output.with_suffix(".mp4")
        if kept.exists():
            raise TranscriberError(f"{kept.name} already exists; refusing to overwrite it")
        shutil.move(str(path), str(kept))
        path = kept

    audio = media.load_file(path)
    if video is not None and video.captions is not None:
        words = list(video.captions)
    else:
        model = args.model
        if model is None:
            environment = os.environ.get("TRANSCRIBER_MODEL")
            if environment:
                model = Path(environment)
        if model is None:
            raise TranscriberError("speech recognition needs --model or TRANSCRIBER_MODEL")
        language = (args.language or "").strip()
        if language:
            words = speech.recognise(audio, model, language=language)
        else:
            words = speech.recognise(audio, model)

    if not words:
        raise TranscriberError("no speech found")

    turns = speakers.find_turns(audio)
    words = speakers.assign_speakers(words, turns)

    if args.names is not None:
        speaker_names = args.names.split(",")
    elif sys.stdin.isatty():
        channel = video.channel if video is not None else ""
        description = video.description if video is not None else ""
        suggestions = names.suggest_names(title, channel, description)
        speaker_names = names.ask_names(words, suggestions)
    else:
        speaker_names = []
    words = names.name_speakers(words, speaker_names)

    built = paragraphs.build_paragraphs(words)
    transcript = Transcript(title=title, source=source, paragraphs=tuple(built))
    rendered = markdown.render(transcript)
    output.write_text(rendered, encoding="utf-8")
    print(output)


def run(args: argparse.Namespace) -> None:
    """Transcribe the source, or show the setup check."""
    if args.check:
        check()
        return
    _check_output(args.output)
    if not _has_module("pyannote.audio"):
        raise TranscriberError("speaker detection needs pyannote.audio; pip install pyannote.audio")
    if youtube.video_id(args.source) is not None:
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            video = youtube.fetch(args.source, folder, args.auto_captions)
            _process(args, video.path, video, args.source, downloaded=True)
    else:
        path = Path(args.source)
        _process(args, path, None, path.name, downloaded=False)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except TranscriberError as error:
        print(f"transcribe: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("transcribe: stopped", file=sys.stderr)
        return 130
    return 0
