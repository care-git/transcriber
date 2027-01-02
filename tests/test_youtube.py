import pytest

from transcriber.types import Video, Word
from transcriber.youtube import parse_captions, pick_captions, video_id

VIDEO_ID = "dQw4w9WgXcQ"


@pytest.mark.parametrize(
    "link",
    [
        f"https://www.youtube.com/watch?v={VIDEO_ID}",
        f"http://youtube.com/watch?v={VIDEO_ID}",
        f"https://m.youtube.com/watch?v={VIDEO_ID}",
        f"https://music.youtube.com/watch?v={VIDEO_ID}",
        f"https://youtube-nocookie.com/watch?v={VIDEO_ID}",
        f"https://www.youtube-nocookie.com/watch?v={VIDEO_ID}",
        f"https://youtube.com/watch?v={VIDEO_ID}&t=42",
        f"https://youtube.com/watch?t=42&v={VIDEO_ID}",
        f"https://youtu.be/{VIDEO_ID}",
        f"https://www.youtu.be/{VIDEO_ID}",
        f"https://youtube.com/shorts/{VIDEO_ID}",
        f"https://www.youtube.com/shorts/{VIDEO_ID}",
        f"https://www.youtube.com/embed/{VIDEO_ID}",
        f"https://www.youtube.com/live/{VIDEO_ID}",
        f"youtube.com/watch?v={VIDEO_ID}",
        f"www.youtube.com/watch?v={VIDEO_ID}",
        f"youtu.be/{VIDEO_ID}",
        f"youtube.com/shorts/{VIDEO_ID}",
        "https://youtu.be/abc-_123XYZ",
    ],
)
def test_video_links(link):
    assert video_id(link) == (VIDEO_ID if VIDEO_ID in link else "abc-_123XYZ")


@pytest.mark.parametrize(
    "link",
    [
        "",
        "   ",
        VIDEO_ID,
        "notyoutube.com/watch?v=dQw4w9WgXcQ",
        "https://youtube.com.example.org/watch?v=dQw4w9WgXcQ",
        "https://notyoutube.com/watch?v=dQw4w9WgXcQ",
        "https://www.youtube.com/playlist?list=PL1234567890",
        "https://www.youtube.com/channel/UC1234567890",
        "https://www.youtube.com/@someone",
        "https://www.youtube.com/watch?v=short",
        "https://www.youtube.com/watch?v=dQw4w9WgXcQextra",
        "https://www.youtube.com/watch?v=dQw4w9WgXc!",
        "https://www.youtube.com/watch",
        "https://www.youtube.com/watch?t=42",
        "https://www.youtube.com/shorts/dQw4w9WgXcQ/extra",
        "https://www.youtube.com/embed/",
        "https://youtu.be/",
        "https://youtu.be/dQw4w9WgXcQ/extra",
        "https://example.com/watch?v=dQw4w9WgXcQ",
        "ftp://youtube.com/watch?v=dQw4w9WgXcQ",
        "video.mp4",
        "youtube.com/watch?v=dQw4w9WgXcQ.mp4",
        "https://www.youtubee.com/watch?v=dQw4w9WgXcQ",
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ&v=abcdefghijk",
    ],
)
def test_not_video_links(link):
    assert video_id(link) is None


def test_never_raises():
    for value in [None, 123, "https://[invalid", "://", "youtube.com/watch?v=%%%"]:
        assert video_id(value) is None


def _track(ext="json3", url="https://example.test/captions"):
    return [{"ext": "vtt", "url": "https://example.test/vtt"}, {"ext": ext, "url": url}]


def test_pick_captions_exact_language():
    entry = _track()[1]
    info = {"language": "en", "subtitles": {"en": _track(), "en-GB": _track("json3", "x")}}
    assert pick_captions(info) == entry


def test_pick_captions_prefers_exact_over_base():
    exact = _track("json3", "https://example.test/exact")[1]
    info = {
        "language": "en",
        "subtitles": {
            "en-GB": _track("json3", "https://example.test/base"),
            "en": _track("json3", "https://example.test/exact"),
        },
    }
    assert pick_captions(info) == exact


def test_pick_captions_matches_base_before_dash():
    entry = _track("json3", "https://example.test/gb")[1]
    info = {
        "language": "en",
        "subtitles": {"fr": _track(), "en-GB": _track("json3", "https://example.test/gb")},
    }
    assert pick_captions(info) == entry


def test_pick_captions_language_from_orig_key():
    entry = _track("json3", "https://example.test/fr")[1]
    info = {
        "automatic_captions": {"fr-orig": _track(), "fr": _track()},
        "subtitles": {"fr": _track("json3", "https://example.test/fr")},
    }
    assert pick_captions(info) == entry


def test_pick_captions_skips_missing_json3_and_tlang():
    good = _track("json3", "https://example.test/good")[1]
    info = {
        "language": "en",
        "subtitles": {
            "en": [{"ext": "vtt", "url": "https://example.test/vtt"}],
            "en-GB": _track("json3", "https://example.test/a?tlang=fr"),
            "en-US": _track("json3", "https://example.test/good"),
        },
    }
    assert pick_captions(info) == good


def test_pick_captions_unknown_language_single_written():
    entry = _track("json3", "https://example.test/only")[1]
    info = {"subtitles": {"de": _track("json3", "https://example.test/only")}}
    assert pick_captions(info) == entry


def test_pick_captions_unknown_language_multiple_written():
    info = {"subtitles": {"de": _track(), "fr": _track()}}
    assert pick_captions(info) is None


def test_pick_captions_unknown_language_skips_bad_single():
    info = {"subtitles": {"de": _track("json3", "https://example.test/a?tlang=en")}}
    assert pick_captions(info) is None


def test_pick_captions_unknown_language_no_written():
    assert pick_captions({}) is None
    assert pick_captions({"subtitles": None, "automatic_captions": None}) is None


def test_pick_captions_automatic_opt_in():
    orig = _track("json3", "https://example.test/orig")[1]
    info = {
        "language": "en",
        "automatic_captions": {
            "en": _track("json3", "https://example.test/plain"),
            "en-orig": _track("json3", "https://example.test/orig"),
        },
    }
    assert pick_captions(info) is None
    assert pick_captions(info, automatic=True) == orig


def test_pick_captions_automatic_falls_back_to_language():
    plain = _track("json3", "https://example.test/plain")[1]
    info = {
        "language": "en",
        "automatic_captions": {"en": _track("json3", "https://example.test/plain")},
    }
    assert pick_captions(info, automatic=True) == plain


def test_pick_captions_written_beats_automatic():
    written = _track("json3", "https://example.test/written")[1]
    info = {
        "language": "en",
        "subtitles": {"en": _track("json3", "https://example.test/written")},
        "automatic_captions": {"en-orig": _track()},
    }
    assert pick_captions(info, automatic=True) == written


def test_pick_captions_automatic_skips_tlang_and_missing():
    info = {
        "language": "en",
        "automatic_captions": {
            "en-orig": _track("json3", "https://example.test/a?tlang=de"),
            "en": [{"ext": "vtt", "url": "https://example.test/vtt"}],
        },
    }
    assert pick_captions(info, automatic=True) is None


def test_pick_captions_automatic_region_matches_base_orig():
    orig = _track("json3", "https://example.test/orig")[1]
    info = {
        "language": "en-US",
        "automatic_captions": {
            "fr-orig": _track("json3", "https://example.test/fr"),
            "en-orig": _track("json3", "https://example.test/orig"),
            "en": _track("json3", "https://example.test/plain"),
        },
    }
    assert pick_captions(info, automatic=True) == orig


def test_pick_captions_automatic_region_matches_base_language():
    plain = _track("json3", "https://example.test/plain")[1]
    info = {
        "language": "en-US",
        "automatic_captions": {"en": _track("json3", "https://example.test/plain")},
    }
    assert pick_captions(info, automatic=True) == plain


def test_pick_captions_automatic_region_prefers_exact_language_over_base():
    exact = _track("json3", "https://example.test/exact")[1]
    info = {
        "language": "en-US",
        "automatic_captions": {
            "en-GB": _track("json3", "https://example.test/base"),
            "en-US": _track("json3", "https://example.test/exact"),
        },
    }
    assert pick_captions(info, automatic=True) == exact


def _event(start, duration, *segs, **extra):
    return {
        "tStartMs": start,
        "dDurationMs": duration,
        "segs": [seg if isinstance(seg, dict) else {"utf8": seg} for seg in segs],
        **extra,
    }


def test_parse_captions_issue_example():
    data = {
        "events": [
            _event(1000, 2000, "Hello there"),
            _event(4000, 3000, "so", {"utf8": " today", "tOffsetMs": 400}),
            _event(5000, 2000, "\n", aAppend=1),
        ]
    }
    assert parse_captions(data) == [
        Word(1.0, 2.0, "Hello"),
        Word(2.0, 3.0, "there"),
        Word(4.0, 4.4, "so"),
        Word(4.4, 7.0, "today"),
    ]


def test_parse_captions_line_break_segment_does_not_truncate_word():
    data = {
        "events": [
            _event(
                4000,
                3000,
                "so",
                {"utf8": " today", "tOffsetMs": 400},
                "\n",
            )
        ]
    }
    assert parse_captions(data) == [
        Word(4.0, 4.4, "so"),
        Word(4.4, 7.0, "today"),
    ]


def test_parse_captions_multiline_event_with_break_segments():
    data = {
        "events": [
            _event(
                6000,
                3000,
                "Oh ",
                {"utf8": "hi", "tOffsetMs": 150},
                "\n",
                {"utf8": "Mark", "tOffsetMs": 900},
                "\n",
            )
        ]
    }
    assert parse_captions(data) == [
        Word(6.0, 6.15, "Oh"),
        Word(6.15, 6.9, "hi"),
        Word(6.9, 9.0, "Mark"),
    ]


def test_parse_captions_skips_events_without_segs_and_aAppend():
    data = {
        "events": [
            {"tStartMs": 0, "dDurationMs": 1000},
            _event(1000, 1000, "hello", aAppend=1),
            _event(2000, 1000, "world"),
        ]
    }
    assert parse_captions(data) == [Word(2.0, 3.0, "world")]


def test_parse_captions_event_ends_at_next_kept_event():
    data = {
        "events": [
            _event(1000, 5000, "first"),
            _event(1500, 1000, "next", aAppend=1),
            _event(3000, 1000, "second"),
        ]
    }
    assert parse_captions(data) == [
        Word(1.0, 3.0, "first"),
        Word(3.0, 4.0, "second"),
    ]


def test_parse_captions_removes_sound_tags_and_symbols():
    data = {"events": [_event(0, 3000, "[Music]♪ hello >> there [door slams] (laughs)")]}
    assert parse_captions(data) == [
        Word(0.0, 1.0, "hello"),
        Word(1.0, 2.0, "there"),
        Word(2.0, 3.0, "(laughs)"),
    ]


def test_parse_captions_removes_tags_before_dividing_time():
    data = {"events": [_event(0, 2000, "[Music] hello world")]}
    assert parse_captions(data) == [
        Word(0.0, 1.0, "hello"),
        Word(1.0, 2.0, "world"),
    ]


def test_parse_captions_splits_on_newlines_and_repeated_spaces():
    data = {"events": [_event(0, 4000, "one\n  two   three")]}
    assert parse_captions(data) == [
        Word(0.0, 4 / 3, "one"),
        Word(4 / 3, 8 / 3, "two"),
        Word(8 / 3, 4.0, "three"),
    ]


def test_parse_captions_tag_only_segment_does_not_truncate_previous():
    data = {
        "events": [
            _event(
                0,
                2000,
                "hello",
                {"utf8": "[Music]", "tOffsetMs": 500},
                {"utf8": "world", "tOffsetMs": 1000},
            )
        ]
    }
    assert parse_captions(data) == [
        Word(0.0, 1.0, "hello"),
        Word(1.0, 2.0, "world"),
    ]


def test_parse_captions_no_events():
    assert parse_captions({}) == []
    assert parse_captions({"events": []}) == []


STYLED_EVENT = {
    "tStartMs": 1000,
    "dDurationMs": 2000,
    "segs": [
        {"utf8": "\u200b", "pPenId": 1},
        {"utf8": "\u200b \u200bHello there\u200b \u200b", "pPenId": 3},
    ],
}


def test_parse_captions_styled_captions_issue_example():
    styled = {
        "tStartMs": 1000,
        "dDurationMs": 2000,
        "segs": [
            {"utf8": "\u200b", "pPenId": 1},
            {"utf8": "\u200b \u200bHello there\u200b \u200b", "pPenId": 4},
        ],
    }
    data = {"events": [STYLED_EVENT, styled]}
    assert parse_captions(data) == [
        Word(1.0, 2.0, "Hello"),
        Word(2.0, 3.0, "there"),
    ]


def test_parse_captions_removes_zero_width_and_bom_but_keeps_zwnj_zwjoin():
    text = "\u200b\ufeff\u200cHello\u200d there\u200b\ufeff"
    data = {"events": [_event(0, 2000, text)]}
    assert parse_captions(data) == [
        Word(0.0, 1.0, "\u200cHello\u200d"),
        Word(1.0, 2.0, "there"),
    ]


def test_parse_captions_removes_zero_width_before_removing_sound_tags():
    data = {"events": [_event(0, 1000, "[\u200bMusic\u200b]\u200b hi")]}
    assert parse_captions(data) == [Word(0.0, 1.0, "hi")]


def test_parse_captions_skips_duplicate_events_not_only_adjacent():
    data = {
        "events": [
            _event(1000, 2000, "Hello there"),
            _event(5000, 1000, "later"),
            _event(1000, 2000, "Hello there"),
        ]
    }
    assert parse_captions(data) == [
        Word(1.0, 2.0, "Hello"),
        Word(2.0, 3.0, "there"),
        Word(5.0, 6.0, "later"),
    ]


def test_parse_captions_duplicate_check_happens_before_event_end_clamping():
    data = {
        "events": [
            _event(1000, 2000, "Hello there"),
            _event(1000, 2000, "Hello there"),
        ]
    }
    assert parse_captions(data) == [
        Word(1.0, 2.0, "Hello"),
        Word(2.0, 3.0, "there"),
    ]


def test_parse_captions_keeps_repeated_line_at_another_time():
    data = {
        "events": [
            _event(1000, 2000, "same words"),
            _event(9000, 2000, "same words"),
        ]
    }
    assert parse_captions(data) == [
        Word(1.0, 2.0, "same"),
        Word(2.0, 3.0, "words"),
        Word(9.0, 10.0, "same"),
        Word(10.0, 11.0, "words"),
    ]


def test_parse_captions_keeps_different_lines_starting_together():
    data = {"events": [_event(1000, 2000, "left"), _event(1000, 2000, "right")]}
    assert parse_captions(data) == [
        Word(1.0, 1.0, "left"),
        Word(1.0, 3.0, "right"),
    ]


def test_parse_captions_same_start_different_duration_not_duplicate():
    data = {
        "events": [
            _event(1000, 2000, "Hello there"),
            _event(1000, 4000, "Hello there"),
        ]
    }
    assert parse_captions(data) == [
        Word(1.0, 1.0, "Hello"),
        Word(1.0, 1.0, "there"),
        Word(1.0, 3.0, "Hello"),
        Word(3.0, 5.0, "there"),
    ]


def test_parse_captions_same_time_segments_share_time_equally():
    data = {"events": [_event(0, 2000, "One two", "three four")]}
    assert parse_captions(data) == [
        Word(0.0, 0.5, "One"),
        Word(0.5, 1.0, "two"),
        Word(1.0, 1.5, "three"),
        Word(1.5, 2.0, "four"),
    ]


def _fake_yt_dlp(
    monkeypatch,
    info=None,
    downloaded=None,
    caption_data=None,
    urlopen_error=None,
    download_error=None,
):
    import json
    import sys
    from types import SimpleNamespace

    log = {"options": None, "calls": [], "urls": []}

    class DownloadError(Exception):
        pass

    class Response:
        def read(self):
            if urlopen_error is not None:
                raise urlopen_error
            return json.dumps(caption_data or {}).encode()

    class YoutubeDL:
        def __init__(self, options):
            log["options"] = options

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, link, download):
            log["calls"].append((link, download))
            if download_error is not None:
                raise DownloadError(download_error)
            if download:
                if downloaded is not None:
                    return downloaded
                return {
                    **(info or {}),
                    "requested_downloads": [{"filepath": "/tmp/x.mp4"}],
                }
            return info or {}

        def urlopen(self, url):
            log["urls"].append(url)
            return Response()

    module = SimpleNamespace(
        YoutubeDL=YoutubeDL,
        utils=SimpleNamespace(DownloadError=DownloadError),
    )
    monkeypatch.setitem(sys.modules, "yt_dlp", module)
    return log


def test_fetch_downloads_video_with_details_and_captions(monkeypatch, tmp_path):
    from transcriber.youtube import fetch

    caption_url = "https://example.test/captions"
    info = {
        "title": "A talk",
        "channel": "Someone",
        "description": "About things",
        "subtitles": {"en": [{"ext": "json3", "url": caption_url}]},
        "language": "en",
    }
    downloaded = {
        **info,
        "requested_downloads": [{"filepath": str(tmp_path / "abc.mp4")}],
    }
    log = _fake_yt_dlp(
        monkeypatch,
        info=info,
        downloaded=downloaded,
        caption_data={
            "events": [
                {
                    "tStartMs": 0,
                    "dDurationMs": 1000,
                    "segs": [{"utf8": "hi"}],
                }
            ]
        },
    )

    video = fetch("https://youtu.be/abc", tmp_path, automatic=False)

    assert video == Video(
        link="https://youtu.be/abc",
        title="A talk",
        channel="Someone",
        description="About things",
        path=tmp_path / "abc.mp4",
        captions=(Word(0.0, 1.0, "hi"),),
    )
    assert log["options"]["outtmpl"] == str(tmp_path / "%(id)s.%(ext)s")
    assert log["options"]["merge_output_format"] == "mp4"
    assert log["options"]["noplaylist"] is True
    assert log["options"]["quiet"] is True
    assert log["options"]["noprogress"] is True
    assert "writeautomaticsub" not in log["options"]
    assert "writesubtitles" not in log["options"]
    assert "mp4" in log["options"]["format"]
    assert "height<=360" in log["options"]["format"]
    assert log["urls"] == [caption_url]
    assert log["calls"] == [
        ("https://youtu.be/abc", False),
        ("https://youtu.be/abc", True),
    ]


@pytest.mark.parametrize("status", ["is_live", "is_upcoming", "post_live"])
def test_fetch_refuses_live_videos_before_downloading(monkeypatch, tmp_path, status):
    from transcriber.types import TranscriberError
    from transcriber.youtube import fetch

    log = _fake_yt_dlp(monkeypatch, info={"live_status": status})
    with pytest.raises(TranscriberError, match="live"):
        fetch("https://youtu.be/abc", tmp_path)
    assert log["calls"] == [("https://youtu.be/abc", False)]


def test_fetch_warns_and_uses_no_captions_when_reading_fails(monkeypatch, tmp_path, capsys):
    from transcriber.youtube import fetch

    info = {
        "title": "T",
        "language": "en",
        "subtitles": {"en": [{"ext": "json3", "url": "https://example.test/c"}]},
    }
    _fake_yt_dlp(monkeypatch, info=info, urlopen_error=OSError("no network"))

    video = fetch("https://youtu.be/abc", tmp_path)

    assert video.captions is None
    assert capsys.readouterr().err


def test_fetch_warns_and_uses_no_captions_when_empty(monkeypatch, tmp_path, capsys):
    from transcriber.youtube import fetch

    info = {
        "title": "T",
        "language": "en",
        "subtitles": {"en": [{"ext": "json3", "url": "https://example.test/c"}]},
    }
    _fake_yt_dlp(monkeypatch, info=info, caption_data={"events": []})

    video = fetch("https://youtu.be/abc", tmp_path)

    assert video.captions is None
    assert capsys.readouterr().err


def test_fetch_missing_details_are_empty_strings(monkeypatch, tmp_path):
    from transcriber.youtube import fetch

    _fake_yt_dlp(monkeypatch, info={"title": None})

    video = fetch("https://youtu.be/abc", tmp_path)

    assert (video.title, video.channel, video.description) == ("", "", "")
    assert video.captions is None


def test_fetch_reports_download_errors(monkeypatch, tmp_path):
    from transcriber.types import TranscriberError
    from transcriber.youtube import fetch

    _fake_yt_dlp(monkeypatch, download_error="This video is private")

    with pytest.raises(TranscriberError, match="This video is private"):
        fetch("https://youtu.be/abc", tmp_path)


def test_fetch_requires_yt_dlp(monkeypatch, tmp_path):
    import sys

    from transcriber.types import TranscriberError
    from transcriber.youtube import fetch

    monkeypatch.setitem(sys.modules, "yt_dlp", None)
    with pytest.raises(TranscriberError, match="pip install"):
        fetch("https://youtu.be/abc", tmp_path)
