"""Fetch videos and captions from YouTube. The only module that uses yt-dlp."""

import json
import re
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .types import TranscriberError, Video, Word

_ID = re.compile(r"[A-Za-z0-9_-]{11}")
_HOSTS = {"youtube.com", "youtube-nocookie.com", "youtu.be"}
_PREFIXES = ("www.", "m.", "music.", "")


def _valid_id(value: str | None) -> str | None:
    if value is not None and _ID.fullmatch(value):
        return value
    return None


def video_id(link: str) -> str | None:
    """Return the video ID, or None if this is not a YouTube video link."""
    try:
        if not isinstance(link, str):
            return None
        value = link.strip()
        if not value:
            return None
        parsed = urlsplit(value)
        if parsed.scheme:
            if parsed.scheme not in ("http", "https"):
                return None
        elif value.startswith("//"):
            parsed = urlsplit("https:" + value)
        else:
            parsed = urlsplit("https://" + value)
        host = parsed.hostname or ""
        domain = next(
            (host[len(prefix) :] for prefix in _PREFIXES if host.startswith(prefix)),
            None,
        )
        if domain not in _HOSTS:
            return None
        segments = [part for part in parsed.path.split("/") if part]
        if len(segments) == 1 and segments[0] == "watch":
            query = parse_qs(parsed.query)
            values = query.get("v")
            if not values or len(values) != 1:
                return None
            return _valid_id(values[0])
        if domain == "youtu.be":
            if len(segments) != 1:
                return None
            return _valid_id(segments[0])
        if len(segments) == 2 and segments[0] in ("shorts", "embed", "live"):
            return _valid_id(segments[1])
        return None
    except (TypeError, ValueError, AttributeError):
        return None


def _json3(track: object) -> dict | None:
    if not isinstance(track, list):
        return None
    for entry in track:
        if not isinstance(entry, dict) or entry.get("ext") != "json3":
            continue
        url = entry.get("url")
        if isinstance(url, str):
            try:
                query = parse_qs(urlsplit(url).query, keep_blank_values=True)
            except ValueError:
                continue
            if "tlang" in query:
                continue
        return entry
    return None


def _base(key: str) -> str:
    return key.split("-", 1)[0]


def _is_orig(key: object) -> bool:
    return isinstance(key, str) and key.endswith("-orig") and len(key) > len("-orig")


def pick_captions(info: dict, automatic: bool = False) -> dict | None:
    """Choose a caption track from yt-dlp's video details, or None if none is suitable."""
    if not isinstance(info, dict):
        return None
    written = info.get("subtitles")
    if not isinstance(written, dict):
        written = {}
    auto = info.get("automatic_captions")
    if not isinstance(auto, dict):
        auto = {}

    language = info.get("language")
    if not isinstance(language, str) or not language:
        language = None
    if language is None:
        for key in auto:
            if _is_orig(key):
                language = key[: -len("-orig")]
                break

    if language is not None:
        if language in written:
            chosen = _json3(written[language])
            if chosen is not None:
                return chosen
        for key, track in written.items():
            if isinstance(key, str) and key != language and _base(key) == _base(language):
                chosen = _json3(track)
                if chosen is not None:
                    return chosen
    else:
        candidates = []
        for track in written.values():
            chosen = _json3(track)
            if chosen is not None:
                candidates.append(chosen)
        if len(candidates) == 1:
            return candidates[0]

    if automatic and language is not None:
        base = _base(language)
        order = [f"{language}-orig"]
        order += [
            key
            for key in auto
            if _is_orig(key) and key != f"{language}-orig" and _base(key[:-5]) == base
        ]
        order.append(language)
        order += [
            key for key in auto if isinstance(key, str) and key != language and _base(key) == base
        ]
        for key in order:
            chosen = _json3(auto.get(key))
            if chosen is not None:
                return chosen
    return None


def _clean_caption_text(text: str) -> str:
    text = text.replace("\u200b", "").replace("\ufeff", "")
    text = re.sub(r"\[[^\]]*\]", "", text)
    return text.replace("♪", "").replace(">>", "")


def parse_captions(data: dict) -> list[Word]:
    """Convert a YouTube json3 caption file into timed words."""
    raw_events = data.get("events", []) if isinstance(data, dict) else []
    if not isinstance(raw_events, list):
        return []

    events = []
    seen: set[tuple[float, float, tuple[str, ...]]] = set()
    for event in raw_events:
        if not isinstance(event, dict):
            continue
        segs = event.get("segs")
        if not isinstance(segs, list) or event.get("aAppend"):
            continue
        start = float(event.get("tStartMs", 0)) / 1000
        duration = float(event.get("dDurationMs", 0)) / 1000

        timed_segments: list[tuple[float, list[str]]] = []
        for seg in segs:
            if not isinstance(seg, dict):
                continue
            text = seg.get("utf8", "")
            if not isinstance(text, str):
                continue
            parts = _clean_caption_text(text).split()
            if not parts:
                continue
            offset = float(seg.get("tOffsetMs", 0)) / 1000
            timed_segments.append((start + offset, parts))

        key = (start, duration, tuple(word for _, parts in timed_segments for word in parts))
        if key in seen:
            continue
        seen.add(key)
        events.append((start, start + duration, timed_segments))

    words: list[Word] = []
    for index, (event_start, event_end, timed_segments) in enumerate(events):
        if index + 1 < len(events):
            event_end = min(event_end, events[index + 1][0])

        merged_segments: list[tuple[float, list[str]]] = []
        for seg_start, parts in timed_segments:
            if merged_segments and merged_segments[-1][0] == seg_start:
                merged_segments[-1][1].extend(parts)
            else:
                merged_segments.append((seg_start, list(parts)))

        for seg_index, (seg_start, parts) in enumerate(merged_segments):
            if seg_index + 1 < len(merged_segments):
                seg_end = merged_segments[seg_index + 1][0]
            else:
                seg_end = event_end
            step = (seg_end - seg_start) / len(parts)
            for word_index, part in enumerate(parts):
                words.append(
                    Word(
                        start=seg_start + word_index * step,
                        end=seg_start + (word_index + 1) * step,
                        text=part,
                    )
                )
    return words


def _detail(info: object, key: str) -> str:
    value = info.get(key) if isinstance(info, dict) else None
    return value if isinstance(value, str) else ""


def fetch(link: str, folder: Path, automatic: bool = False) -> Video:
    """Download the video as an .mp4 into `folder`, with its details and captions."""
    try:
        import yt_dlp
    except ImportError as error:
        raise TranscriberError(
            "YouTube downloads need yt-dlp: pip install 'yt-dlp[default]'"
        ) from error

    options = {
        "outtmpl": str(folder / "%(id)s.%(ext)s"),
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "noprogress": True,
        "format": (
            "bestvideo[ext=mp4][height<=360]+bestaudio[ext=m4a]"
            "/best[ext=mp4][height<=360]"
            "/bestvideo[height<=360]+bestaudio"
            "/best"
        ),
    }

    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(link, download=False)
            live_status = info.get("live_status") if isinstance(info, dict) else None
            if live_status in ("is_live", "is_upcoming", "post_live"):
                raise TranscriberError(
                    "This YouTube video is live, upcoming or was live; "
                    "wait until it is available and try again"
                )

            captions: tuple[Word, ...] | None = None
            track = pick_captions(info, automatic)
            if track is not None:
                try:
                    data = ydl.urlopen(track["url"]).read()
                    words = parse_captions(json.loads(data))
                    if words:
                        captions = tuple(words)
                    else:
                        print(
                            "warning: YouTube captions had no words; using speech recognition",
                            file=sys.stderr,
                        )
                except Exception as error:  # noqa: BLE001
                    print(
                        f"warning: could not read YouTube captions ({error}); "
                        "using speech recognition",
                        file=sys.stderr,
                    )

            downloaded = ydl.extract_info(link, download=True)
            filepath = downloaded["requested_downloads"][0]["filepath"]
            return Video(
                link=link,
                title=_detail(downloaded, "title") or _detail(info, "title"),
                channel=_detail(downloaded, "channel") or _detail(info, "channel"),
                description=_detail(downloaded, "description") or _detail(info, "description"),
                path=Path(filepath),
                captions=captions,
            )
    except yt_dlp.utils.DownloadError as error:
        raise TranscriberError(f"YouTube download failed: {error}") from error
