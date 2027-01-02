import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from transcriber import cli
from transcriber.cli import main
from transcriber.types import SAMPLE_RATE, Audio, TranscriberError, Turn, Video, Word


def test_check_all_found(monkeypatch, capsys):
    monkeypatch.setattr(cli.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: object())
    assert main(["--check"]) == 0
    assert capsys.readouterr().out == (
        "ffmpeg: found\nwhisper-cli: found\ndeno: found\nyt-dlp: found\npyannote.audio: found\n"
    )


def test_check_reports_missing(monkeypatch, capsys):
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: None)
    assert main(["--check"]) == 0
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert len(lines) == 5
    for name, line in zip(["ffmpeg", "whisper-cli", "deno", "yt-dlp", "pyannote.audio"], lines):
        assert line.startswith(f"{name}: missing (")
        assert line.endswith(")")


def test_check_missing_parent_module_is_missing(monkeypatch, capsys):
    monkeypatch.setattr(cli.shutil, "which", lambda name: f"/bin/{name}")

    def find_spec(name):
        if name == "pyannote.audio":
            raise ModuleNotFoundError("No module named 'pyannote'", name="pyannote")
        return object()

    monkeypatch.setattr(cli.importlib.util, "find_spec", find_spec)
    assert main(["--check"]) == 0
    out = capsys.readouterr().out
    assert "pyannote.audio: missing (identifying speakers)\n" in out
    assert "yt-dlp: found\n" in out


def test_check_only_asks_for_specs(monkeypatch, capsys):
    asked = []
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)

    def find_spec(name):
        asked.append(name)
        raise ModuleNotFoundError(name=name)

    monkeypatch.setattr(cli.importlib.util, "find_spec", find_spec)
    assert cli.check() is None
    assert asked == ["yt_dlp", "pyannote.audio"]


def _wire(monkeypatch, words=None, turns=None, pyannote=True):
    audio = Audio(b"\0\0" * SAMPLE_RATE)
    if words is None:
        words = [Word(0, 1, "hello", "A")]
    if turns is None:
        turns = [Turn(0, 1, "A")]
    log = {}

    def load_file(path):
        log["load"] = path
        return audio

    def recognise(audio_arg, model, **kwargs):
        log["recognise"] = (audio_arg, model)
        log["recognise_kwargs"] = kwargs
        return list(words)

    def find_turns(audio_arg):
        log["find_turns"] = audio_arg
        return list(turns)

    def assign_speakers(given_words, given_turns):
        log["assign_speakers"] = (list(given_words), list(given_turns))
        return [Word(word.start, word.end, word.text, word.speaker or "A") for word in given_words]

    monkeypatch.setattr(cli.media, "load_file", load_file)
    monkeypatch.setattr(cli.speech, "recognise", recognise)
    monkeypatch.setattr(cli.speakers, "find_turns", find_turns)
    monkeypatch.setattr(cli.speakers, "assign_speakers", assign_speakers)
    monkeypatch.setattr(cli.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    if pyannote:
        monkeypatch.setattr(cli, "_has_module", lambda name: True)
    return log, audio


def test_local_transcription_writes_markdown(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    log, audio = _wire(monkeypatch, words=[Word(0, 1, "hi", "A")])

    assert main(["folder/My: Talk?.mp4", "--model", "m.bin", "--names", "Anna, Ben"]) == 0

    output = tmp_path / "My- Talk-.md"
    assert output.read_text(encoding="utf-8") == (
        "# My: Talk?\n\nSource: My: Talk?.mp4\n\n**Anna** [0:00]\n\nhi\n"
    )
    assert capsys.readouterr().out.strip() == str(output)
    assert log["load"] == Path("folder/My: Talk?.mp4")
    assert log["recognise"] == (audio, Path("m.bin"))
    assert log["find_turns"] == audio
    assert log["assign_speakers"][0] == [Word(0, 1, "hi", "A")]


def test_title_and_environment_model(monkeypatch, tmp_path):
    monkeypatch.setenv("TRANSCRIBER_MODEL", "env-model.bin")
    log, _ = _wire(monkeypatch)
    output = tmp_path / "out.md"

    assert main(["talk.mp4", "--title", "Given", "-o", str(output)]) == 0

    assert log["recognise"][1] == Path("env-model.bin")
    assert output.read_text(encoding="utf-8").startswith("# Given\n\n")


def test_command_line_model_beats_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("TRANSCRIBER_MODEL", "env-model.bin")
    log, _ = _wire(monkeypatch)
    output = tmp_path / "out.md"

    assert main(["talk.mp4", "--model", "cli.bin", "-o", str(output)]) == 0

    assert log["recognise"][1] == Path("cli.bin")


def test_language_is_passed_to_recognise(monkeypatch, tmp_path):
    log, audio = _wire(monkeypatch)
    output = tmp_path / "out.md"

    assert main(["talk.mp4", "--model", "m.bin", "--language", "fr", "-o", str(output)]) == 0

    assert log["recognise"] == (audio, Path("m.bin"))
    assert log["recognise_kwargs"] == {"language": "fr"}


def test_language_omitted_calls_recognise_without_language(monkeypatch, tmp_path):
    log, audio = _wire(monkeypatch)
    output = tmp_path / "out.md"

    assert main(["talk.mp4", "--model", "m.bin", "-o", str(output)]) == 0

    assert log["recognise"] == (audio, Path("m.bin"))
    assert log["recognise_kwargs"] == {}


@pytest.mark.parametrize("value", ["", "   "])
def test_blank_language_calls_recognise_without_language(monkeypatch, tmp_path, value):
    log, _ = _wire(monkeypatch)
    output = tmp_path / "out.md"

    assert main(["talk.mp4", "--model", "m.bin", "--language", value, "-o", str(output)]) == 0

    assert log["recognise_kwargs"] == {}


def test_language_with_spaces_around_it_is_trimmed(monkeypatch, tmp_path):
    log, _ = _wire(monkeypatch)
    output = tmp_path / "out.md"

    assert main(["talk.mp4", "--model", "m.bin", "--language", " fr ", "-o", str(output)]) == 0

    assert log["recognise_kwargs"] == {"language": "fr"}


def test_language_help_says_code_and_guessing():
    text = " ".join(cli.build_parser().format_help().split())

    assert "--language" in text
    assert "language code such as en" in text
    assert "guessed" in text
    assert "left out" in text


def test_language_does_not_matter_for_youtube_captions(monkeypatch, tmp_path):
    monkeypatch.delenv("TRANSCRIBER_MODEL", raising=False)
    log, _ = _wire(monkeypatch)
    video = Video(
        link="https://youtu.be/dQw4w9WgXcQ",
        title="Talk",
        channel="",
        description="",
        path=Path("/nowhere/v.mp4"),
        captions=(Word(0, 1, "captioned"),),
    )
    monkeypatch.setattr(cli.youtube, "fetch", lambda link, folder, automatic: video)
    output = tmp_path / "out.md"

    assert main(["https://youtu.be/dQw4w9WgXcQ", "--language", "fr", "-o", str(output)]) == 0

    assert "recognise" not in log
    assert "captioned" in output.read_text(encoding="utf-8")


def test_missing_model_error(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("TRANSCRIBER_MODEL", raising=False)
    log, _ = _wire(monkeypatch)

    assert main(["talk.mp4", "-o", str(tmp_path / "out.md")]) == 1

    assert "--model" in capsys.readouterr().err
    assert "recognise" not in log


def test_existing_default_output_stops_before_recognition(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "talk.md").write_text("old", encoding="utf-8")
    log, _ = _wire(monkeypatch)
    args = cli.build_parser().parse_args(["talk.mp4", "--model", "m.bin"])

    with pytest.raises(TranscriberError, match="--output"):
        cli.run(args)

    assert "load" not in log
    assert "recognise" not in log


def test_explicit_output_may_overwrite(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "out.md"
    output.write_text("old", encoding="utf-8")
    _wire(monkeypatch)

    assert main(["talk.mp4", "--model", "m.bin", "--output", str(output)]) == 0

    assert output.read_text(encoding="utf-8").startswith("# talk\n\n")


def test_no_speech_error(monkeypatch, tmp_path):
    _wire(monkeypatch, words=[])
    args = cli.build_parser().parse_args(["talk.mp4", "--model", "m.bin"])

    with pytest.raises(TranscriberError, match="no speech"):
        cli.run(args)


def test_youtube_captions_work_without_model_and_clean_up(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TRANSCRIBER_MODEL", raising=False)
    log, _ = _wire(monkeypatch)
    video = Video(
        link="https://youtu.be/dQw4w9WgXcQ",
        title="Talk",
        channel="Chan",
        description="Desc",
        path=Path("/nowhere/v.mp4"),
        captions=(Word(0, 1, "captioned"),),
    )
    calls = []

    def fetch(link, folder, automatic):
        calls.append((link, folder, automatic))
        assert folder.is_dir()
        return video

    monkeypatch.setattr(cli.youtube, "fetch", fetch)

    assert main(["https://youtu.be/dQw4w9WgXcQ", "--auto-captions"]) == 0

    assert len(calls) == 1
    link, folder, automatic = calls[0]
    assert (link, automatic) == ("https://youtu.be/dQw4w9WgXcQ", True)
    assert isinstance(folder, Path)
    assert not folder.exists()
    assert "recognise" not in log
    output = tmp_path / "Talk.md"
    text = output.read_text(encoding="utf-8")
    assert "Source: https://youtu.be/dQw4w9WgXcQ" in text
    assert "captioned" in text
    assert capsys.readouterr().out.strip() == str(output)


def test_youtube_removes_temporary_folder_after_error(monkeypatch, tmp_path):
    monkeypatch.delenv("TRANSCRIBER_MODEL", raising=False)
    _wire(monkeypatch)
    folders = []

    def fetch(link, folder, automatic):
        folders.append(folder)
        return Video(
            link=link,
            title="Talk",
            channel="",
            description="",
            path=folder / "v.mp4",
            captions=None,
        )

    monkeypatch.setattr(cli.youtube, "fetch", fetch)
    args = cli.build_parser().parse_args(
        ["https://youtu.be/dQw4w9WgXcQ", "--model", "m.bin", "-o", str(tmp_path / "out.md")]
    )

    def fail(audio, model):
        raise TranscriberError("boom")

    monkeypatch.setattr(cli.speech, "recognise", fail)

    with pytest.raises(TranscriberError, match="boom"):
        cli.run(args)

    assert len(folders) == 1
    assert not folders[0].exists()


def test_keep_video_moves_downloaded_mp4(monkeypatch, tmp_path):
    log, _ = _wire(monkeypatch)
    folders = []

    def fetch(link, folder, automatic):
        folders.append(folder)
        video_path = folder / "abc.mp4"
        video_path.write_bytes(b"video")
        return Video(
            link=link,
            title="Talk",
            channel="",
            description="",
            path=video_path,
            captions=(Word(0, 1, "hi"),),
        )

    monkeypatch.setattr(cli.youtube, "fetch", fetch)
    output = tmp_path / "result.md"

    assert main(["https://youtu.be/dQw4w9WgXcQ", "--keep-video", "-o", str(output)]) == 0

    kept = tmp_path / "result.mp4"
    assert kept.read_bytes() == b"video"
    assert log["load"] == kept
    assert not folders[0].exists()


def test_keep_video_never_overwrites(monkeypatch, tmp_path):
    log, _ = _wire(monkeypatch)

    def fetch(link, folder, automatic):
        video_path = folder / "abc.mp4"
        video_path.write_bytes(b"new")
        return Video(
            link=link,
            title="Talk",
            channel="",
            description="",
            path=video_path,
            captions=(Word(0, 1, "hi"),),
        )

    monkeypatch.setattr(cli.youtube, "fetch", fetch)
    existing = tmp_path / "result.mp4"
    existing.write_bytes(b"old")
    args = cli.build_parser().parse_args(
        ["https://youtu.be/dQw4w9WgXcQ", "--keep-video", "-o", str(tmp_path / "result.md")]
    )

    with pytest.raises(TranscriberError, match="exists"):
        cli.run(args)

    assert existing.read_bytes() == b"old"
    assert "load" not in log


def test_keep_video_is_ignored_for_local_files(monkeypatch, tmp_path):
    log, _ = _wire(monkeypatch)
    output = tmp_path / "out.md"

    assert main(["talk.mp4", "--keep-video", "--model", "m.bin", "-o", str(output)]) == 0

    assert not (tmp_path / "out.mp4").exists()
    assert log["load"] == Path("talk.mp4")


def test_tty_names_use_suggestions_with_empty_local_details(monkeypatch, tmp_path):
    _wire(monkeypatch)
    monkeypatch.setattr(cli.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    seen = {}

    def suggest_names(title, channel, description):
        seen["suggest"] = (title, channel, description)
        return ["Someone"]

    def ask_names(words, suggestions):
        seen["ask"] = (list(words), list(suggestions))
        return ["Zed"]

    monkeypatch.setattr(cli.names, "suggest_names", suggest_names)
    monkeypatch.setattr(cli.names, "ask_names", ask_names)
    output = tmp_path / "out.md"

    assert main(["talk.mp4", "--model", "m.bin", "-o", str(output)]) == 0

    assert seen["suggest"] == ("talk", "", "")
    assert seen["ask"][0] == [Word(0, 1, "hello", "A")]
    assert seen["ask"][1] == ["Someone"]
    assert "**Zed**" in output.read_text(encoding="utf-8")


def test_output_folder_missing_stops_before_loading(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    log, _ = _wire(monkeypatch)
    missing = tmp_path / "no" / "such"
    args = cli.build_parser().parse_args(
        ["talk.mp4", "--model", "m.bin", "-o", str(missing / "out.md")]
    )

    with pytest.raises(TranscriberError, match=re.escape(str(missing))):
        cli.run(args)

    assert "load" not in log
    assert not (tmp_path / "no").exists()


def test_output_folder_path_is_a_file_stops_before_loading(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    log, _ = _wire(monkeypatch)
    blocker = tmp_path / "blocker"
    blocker.write_text("not a folder", encoding="utf-8")
    args = cli.build_parser().parse_args(
        ["talk.mp4", "--model", "m.bin", "-o", str(blocker / "out.md")]
    )

    with pytest.raises(TranscriberError, match=re.escape(str(blocker))):
        cli.run(args)

    assert "load" not in log


def test_output_is_a_folder_stops_before_loading(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    log, _ = _wire(monkeypatch)
    folder = tmp_path / "out.md"
    folder.mkdir()
    args = cli.build_parser().parse_args(["talk.mp4", "--model", "m.bin", "-o", str(folder)])

    with pytest.raises(TranscriberError, match=re.escape(str(folder))):
        cli.run(args)

    assert "load" not in log
    assert folder.is_dir()


def test_bad_output_stops_before_youtube_fetch(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _wire(monkeypatch)
    calls = []
    monkeypatch.setattr(cli.youtube, "fetch", lambda link, folder, automatic: calls.append(link))
    missing = tmp_path / "no"
    args = cli.build_parser().parse_args(
        ["https://youtu.be/dQw4w9WgXcQ", "--model", "m.bin", "-o", str(missing / "out.md")]
    )

    with pytest.raises(TranscriberError, match=re.escape(str(missing))):
        cli.run(args)

    assert calls == []


def test_explicit_output_is_not_shortened(monkeypatch, tmp_path):
    _wire(monkeypatch)
    output = tmp_path / ("a" * 251 + ".md")

    assert main(["talk.mp4", "--model", "m.bin", "-o", str(output)]) == 0

    assert output.read_text(encoding="utf-8").startswith("# talk\n\n")


def test_long_title_shortens_default_name(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    _wire(monkeypatch, words=[Word(0, 1, "hi", "A")])
    title = "안" * 100

    assert main(["talk.mp4", "--model", "m.bin", "--title", title]) == 0

    expected = tmp_path / ("안" * 83 + ".md")
    text = expected.read_text(encoding="utf-8")
    assert text.startswith(f"# {title}\n")
    assert capsys.readouterr().out.strip() == str(expected)


def test_stem_of_250_bytes_is_kept(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _wire(monkeypatch)

    assert main(["talk.mp4", "--model", "m.bin", "--title", "a" * 250]) == 0

    assert (tmp_path / ("a" * 250 + ".md")).exists()


def test_cut_drops_trailing_spaces(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _wire(monkeypatch)
    title = "a" * 247 + " 안"

    assert main(["talk.mp4", "--model", "m.bin", "--title", title]) == 0

    assert (tmp_path / ("a" * 247 + ".md")).exists()


def test_name_that_fits_is_unchanged(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _wire(monkeypatch)

    assert main(["talk.mp4", "--model", "m.bin", "--title", "a" * 249 + " "]) == 0

    assert (tmp_path / ("a" * 249 + " .md")).exists()


def test_existing_shortened_default_name_stops(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    log, _ = _wire(monkeypatch)
    (tmp_path / ("안" * 83 + ".md")).write_text("old", encoding="utf-8")
    args = cli.build_parser().parse_args(["talk.mp4", "--model", "m.bin", "--title", "안" * 100])

    with pytest.raises(TranscriberError, match="already exists"):
        cli.run(args)

    assert "load" not in log


def test_keep_video_uses_shortened_name(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    log, _ = _wire(monkeypatch)
    title = "안" * 100

    def fetch(link, folder, automatic):
        video_path = folder / "abc.mp4"
        video_path.write_bytes(b"video")
        return Video(
            link=link,
            title=title,
            channel="",
            description="",
            path=video_path,
            captions=(Word(0, 1, "hi"),),
        )

    monkeypatch.setattr(cli.youtube, "fetch", fetch)

    assert main(["https://youtu.be/dQw4w9WgXcQ", "--keep-video"]) == 0

    short = "안" * 83
    assert (tmp_path / (short + ".mp4")).read_bytes() == b"video"
    assert (tmp_path / (short + ".md")).exists()
    assert log["load"] == tmp_path / (short + ".mp4")


def test_tty_names_suggest_from_video_details(monkeypatch, tmp_path):
    _wire(monkeypatch)
    monkeypatch.setattr(cli.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    seen = {}

    def suggest_names(title, channel, description):
        seen["suggest"] = (title, channel, description)
        return []

    def ask_names(words, suggestions):
        seen["ask"] = list(suggestions)
        return []

    monkeypatch.setattr(cli.names, "suggest_names", suggest_names)
    monkeypatch.setattr(cli.names, "ask_names", ask_names)

    def fetch(link, folder, automatic):
        return Video(
            link=link,
            title="Talk",
            channel="Chan",
            description="Desc",
            path=folder / "v.mp4",
            captions=(Word(0, 1, "hi"),),
        )

    monkeypatch.setattr(cli.youtube, "fetch", fetch)
    output = tmp_path / "out.md"

    assert main(["https://youtu.be/dQw4w9WgXcQ", "-o", str(output)]) == 0

    assert seen == {"suggest": ("Talk", "Chan", "Desc"), "ask": []}


def test_missing_pyannote_stops_before_fetch_and_load(monkeypatch, tmp_path):
    monkeypatch.setattr(
        cli.importlib.util, "find_spec", lambda name: None if name == "pyannote.audio" else object()
    )
    log, _ = _wire(monkeypatch, pyannote=False)
    fetched = []
    monkeypatch.setattr(cli.youtube, "fetch", lambda link, folder, automatic: fetched.append(link))

    with pytest.raises(TranscriberError, match=re.escape("pip install pyannote.audio")):
        cli.run(
            cli.build_parser().parse_args(
                ["https://youtu.be/dQw4w9WgXcQ", "-o", str(tmp_path / "out.md")]
            )
        )

    assert fetched == []
    assert log == {}
    assert not (tmp_path / "out.md").exists()


def test_missing_pyannote_stops_local_file_before_load(monkeypatch, tmp_path):
    monkeypatch.setattr(
        cli.importlib.util, "find_spec", lambda name: None if name == "pyannote.audio" else object()
    )
    log, _ = _wire(monkeypatch, pyannote=False)

    assert main(["talk.mp4", "--model", "m.bin", "-o", str(tmp_path / "out.md")]) == 1

    assert log == {}
    assert not (tmp_path / "out.md").exists()


def test_missing_pyannote_message_how_to_install(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: None)
    args = cli.build_parser().parse_args(["talk.mp4", "-o", str(tmp_path / "out.md")])

    with pytest.raises(TranscriberError, match="pip install pyannote\\.audio"):
        cli.run(args)

    assert main(["talk.mp4", "-o", str(tmp_path / "out.md")]) == 1
    assert "pip install pyannote.audio" in capsys.readouterr().err


def test_check_works_without_pyannote(monkeypatch, capsys):
    monkeypatch.setattr(cli.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: None)

    assert main(["--check"]) == 0

    out = capsys.readouterr().out
    assert "pyannote.audio: missing" in out


def test_keyboard_interrupt_stops_cleanly(monkeypatch, tmp_path, capsys):
    _wire(monkeypatch)

    def load_file(path):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli.media, "load_file", load_file)
    output = tmp_path / "out.md"

    assert main(["talk.mp4", "--model", "m.bin", "-o", str(output)]) == 130

    err = capsys.readouterr().err
    assert err == "transcribe: stopped\n"
    assert "Traceback" not in err
    assert not output.exists()
