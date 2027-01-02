import array
import io
import json
import sys
import wave

import pytest

from transcriber.speech import parse_result, recognise
from transcriber.types import SAMPLE_RATE, Audio, TranscriberError, Word

_BLOCK_SAMPLES = 1600
_LOUD = 1000


def test_parse_result_from_issue_example():
    result = {
        "transcription": [
            {
                "text": " Hello there.",
                "offsets": {"from": 0, "to": 1200},
                "tokens": [
                    {"text": "[_BEG_]", "offsets": {"from": 0, "to": 0}},
                    {"text": " Hel", "offsets": {"from": 0, "to": 300}},
                    {"text": "lo", "offsets": {"from": 300, "to": 500}},
                    {"text": " there", "offsets": {"from": 500, "to": 1100}},
                    {"text": ".", "offsets": {"from": 1100, "to": 1200}},
                ],
            }
        ]
    }
    assert parse_result(result) == [Word(0.0, 0.5, "Hello"), Word(0.5, 1.2, "there.")]


def test_no_segments_gives_empty_list():
    assert parse_result({}) == []
    assert parse_result({"transcription": []}) == []


def test_special_tokens_are_dropped():
    result = {
        "transcription": [
            {
                "text": " Hi",
                "offsets": {"from": 0, "to": 500},
                "tokens": [
                    {"text": "[_BEG_]", "offsets": {"from": 0, "to": 0}},
                    {"text": " Hi", "offsets": {"from": 100, "to": 400}},
                    {"text": "[_TT_150]", "offsets": {"from": 400, "to": 400}},
                    {"text": "<|endoftext|>", "offsets": {"from": 400, "to": 400}},
                ],
            }
        ]
    }
    assert parse_result(result) == [Word(0.1, 0.4, "Hi")]


def test_sound_tag_segments_are_dropped():
    result = {
        "transcription": [
            {
                "text": "[BLANK_AUDIO]",
                "offsets": {"from": 0, "to": 1000},
                "tokens": [{"text": "[BLANK_AUDIO]", "offsets": {"from": 0, "to": 1000}}],
            },
            {
                "text": " (music) ",
                "offsets": {"from": 1000, "to": 2000},
                "tokens": [{"text": " (music)", "offsets": {"from": 1000, "to": 2000}}],
            },
            {
                "text": " Hello",
                "offsets": {"from": 2000, "to": 3000},
                "tokens": [{"text": " Hello", "offsets": {"from": 2000, "to": 3000}}],
            },
        ]
    }
    assert parse_result(result) == [Word(2.0, 3.0, "Hello")]


def test_token_without_offsets_uses_segment_offsets():
    result = {
        "transcription": [
            {
                "text": " Word",
                "offsets": {"from": 1000, "to": 2000},
                "tokens": [{"text": " Word"}],
            }
        ]
    }
    assert parse_result(result) == [Word(1.0, 2.0, "Word")]


def test_new_segment_always_begins_a_new_word():
    result = {
        "transcription": [
            {
                "text": " One",
                "offsets": {"from": 0, "to": 500},
                "tokens": [
                    {"text": " One", "offsets": {"from": 0, "to": 300}},
                    {"text": "s", "offsets": {"from": 300, "to": 500}},
                ],
            },
            {
                "text": "Two",
                "offsets": {"from": 500, "to": 1000},
                "tokens": [{"text": "Two", "offsets": {"from": 500, "to": 1000}}],
            },
        ]
    }
    assert parse_result(result) == [Word(0.0, 0.5, "Ones"), Word(0.5, 1.0, "Two")]


def test_empty_words_are_dropped():
    result = {
        "transcription": [
            {
                "text": "   ",
                "offsets": {"from": 0, "to": 1000},
                "tokens": [
                    {"text": " ", "offsets": {"from": 0, "to": 500}},
                    {"text": "[_BEG_]", "offsets": {"from": 500, "to": 500}},
                ],
            }
        ]
    }
    assert parse_result(result) == []


def test_space_only_token_ends_current_word():
    result = {
        "transcription": [
            {
                "text": " foo bar",
                "offsets": {"from": 0, "to": 1000},
                "tokens": [
                    {"text": " foo", "offsets": {"from": 0, "to": 400}},
                    {"text": " ", "offsets": {"from": 400, "to": 500}},
                    {"text": "bar", "offsets": {"from": 500, "to": 1000}},
                ],
            }
        ]
    }
    assert parse_result(result) == [Word(0.0, 0.4, "foo"), Word(0.5, 1.0, "bar")]


class Result:
    def __init__(self, stdout=b"", stderr=b"", returncode=0):
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode


def full_json(text=" Hi"):
    return json.dumps(
        {
            "transcription": [
                {
                    "text": text,
                    "offsets": {"from": 0, "to": 500},
                    "tokens": [
                        {"text": text, "offsets": {"from": 0, "to": 500}},
                    ],
                }
            ]
        }
    ).encode("utf-8")


def sound(*runs):
    """Build 16-bit mono sound out of (block count, sample value) runs."""
    samples = array.array("h")
    for count, value in runs:
        samples.extend([value] * (count * _BLOCK_SAMPLES))
    if sys.byteorder == "big":
        samples.byteswap()
    return samples.tobytes()


def json_words(*spans):
    """Whisper output placing one word per span of seconds."""
    result = {
        "transcription": [
            {
                "text": "",
                "offsets": {"from": 0, "to": 0},
                "tokens": [
                    {
                        "text": f" word{i}",
                        "offsets": {"from": round(start * 1000), "to": round(end * 1000)},
                    }
                    for i, (start, end) in enumerate(spans)
                ],
            }
        ]
    }
    return json.dumps(result).encode("utf-8")


def recognise_with(monkeypatch, tmp_path, pcm, stdout=None):
    """Run recognise against a fake whisper-cli, returning the words and the sound sent."""
    model = tmp_path / "model.bin"
    model.write_bytes(b"model")
    seen = {}

    def run(args, **kwargs):
        seen["kwargs"] = kwargs
        return Result(stdout=full_json() if stdout is None else stdout)

    monkeypatch.setattr("transcriber.speech.shutil.which", lambda name: "/bin/whisper-cli")
    monkeypatch.setattr("transcriber.speech.subprocess.run", run)
    words = recognise(Audio(pcm), model)
    with wave.open(io.BytesIO(seen["kwargs"]["input"]), "rb") as wav_file:
        sent = wav_file.readframes(wav_file.getnframes())
    return words, sent


def test_sends_complete_wav_and_parses_json(monkeypatch, tmp_path, capsys):
    model = tmp_path / "my model é.bin"
    model.write_bytes(b"model")
    pcm = b"\x01\x02" * 800
    seen = {}

    def run(args, **kwargs):
        seen["args"] = args
        seen["kwargs"] = kwargs
        return Result(stdout=full_json())

    monkeypatch.setattr("transcriber.speech.shutil.which", lambda name: "/bin/whisper-cli")
    monkeypatch.setattr("transcriber.speech.subprocess.run", run)
    result = recognise(Audio(pcm), model)

    assert result == [Word(0.0, 0.5, "Hi")]
    assert capsys.readouterr().err == ""
    args = seen["args"]
    assert isinstance(args, list)
    assert args == [
        "/bin/whisper-cli",
        "-m",
        str(model),
        "-f",
        "-",
        "-of",
        "-",
        "-ojf",
        "-l",
        "auto",
    ]
    assert "-np" not in args
    assert args[args.index("-m") + 1] == str(model)
    assert args[args.index("-f") + 1] == "-"
    assert args[args.index("-of") + 1] == "-"
    assert "-ng" not in args
    kwargs = seen["kwargs"]
    assert kwargs.get("capture_output") is True
    assert kwargs.get("check") is False
    assert not kwargs.get("shell", False)
    wav = kwargs["input"]
    assert wav.startswith(b"RIFF")
    with wave.open(io.BytesIO(wav), "rb") as wav_file:
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2
        assert wav_file.getframerate() == SAMPLE_RATE
        assert wav_file.getnframes() == len(pcm) // 2
        assert wav_file.readframes(wav_file.getnframes()) == pcm


@pytest.mark.parametrize("pcm", [b"", b"\x01\x02\x03"])
def test_empty_and_odd_length_pcm_are_written_as_wav(monkeypatch, tmp_path, pcm):
    model = tmp_path / "model.bin"
    model.write_bytes(b"model")
    seen = {}

    def run(args, **kwargs):
        seen["kwargs"] = kwargs
        return Result(stdout=full_json())

    monkeypatch.setattr("transcriber.speech.shutil.which", lambda name: "/bin/whisper-cli")
    monkeypatch.setattr("transcriber.speech.subprocess.run", run)
    recognise(Audio(pcm), model)

    with wave.open(io.BytesIO(seen["kwargs"]["input"]), "rb") as wav_file:
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2
        assert wav_file.getframerate() == SAMPLE_RATE
        complete_pcm = pcm[: len(pcm) // 2 * 2]
        assert wav_file.readframes(wav_file.getnframes()) == complete_pcm


def test_missing_whisper_cli_mentions_it(monkeypatch, tmp_path):
    model = tmp_path / "model.bin"
    model.write_bytes(b"model")
    monkeypatch.setattr("transcriber.speech.shutil.which", lambda name: None)
    monkeypatch.setattr(
        "transcriber.speech.subprocess.run", lambda args, **kwargs: pytest.fail("ran")
    )
    with pytest.raises(TranscriberError, match="whisper-cli"):
        recognise(Audio(b"\x00\x00"), model)


def test_missing_model_names_it_and_runs_nothing(monkeypatch, tmp_path):
    model = tmp_path / "missing model.bin"
    monkeypatch.setattr("transcriber.speech.shutil.which", lambda name: "/bin/whisper-cli")
    monkeypatch.setattr(
        "transcriber.speech.subprocess.run", lambda args, **kwargs: pytest.fail("ran")
    )
    with pytest.raises(TranscriberError, match="missing model.bin"):
        recognise(Audio(b"\x00\x00"), model)


def test_gpu_error_warns_and_retries_on_cpu(monkeypatch, tmp_path, capsys):
    model = tmp_path / "model.bin"
    model.write_bytes(b"model")
    pcm = b"\x01\x02" * 100
    calls = []
    responses = [
        Result(stderr=b"no gpu", returncode=1),
        Result(stdout=full_json(" Hello")),
    ]

    def run(args, **kwargs):
        calls.append((args, kwargs))
        return responses.pop(0)

    monkeypatch.setattr("transcriber.speech.shutil.which", lambda name: "/bin/whisper-cli")
    monkeypatch.setattr("transcriber.speech.subprocess.run", run)
    result = recognise(Audio(pcm), model)

    assert result == [Word(0.0, 0.5, "Hello")]
    assert "CPU" in capsys.readouterr().err
    assert len(calls) == 2
    first_args, first_kwargs = calls[0]
    second_args, second_kwargs = calls[1]
    assert "-ng" not in first_args
    assert second_args == [*first_args, "-ng"]
    assert first_args[first_args.index("-f") + 1] == "-"
    assert second_args[second_args.index("-f") + 1] == "-"
    assert first_args[first_args.index("-of") + 1] == "-"
    assert second_args[second_args.index("-of") + 1] == "-"
    with wave.open(io.BytesIO(first_kwargs["input"]), "rb") as wav_file:
        assert wav_file.readframes(wav_file.getnframes()) == pcm
    assert second_kwargs["input"] == first_kwargs["input"]


@pytest.mark.parametrize("stdout", [b"not json", b""])
def test_invalid_json_warns_and_retries_on_cpu(monkeypatch, tmp_path, capsys, stdout):
    model = tmp_path / "model.bin"
    model.write_bytes(b"model")
    calls = []
    responses = [Result(stdout=stdout), Result(stdout=full_json())]

    def run(args, **kwargs):
        calls.append(args)
        return responses.pop(0)

    monkeypatch.setattr("transcriber.speech.shutil.which", lambda name: "/bin/whisper-cli")
    monkeypatch.setattr("transcriber.speech.subprocess.run", run)
    result = recognise(Audio(b"\x00\x00"), model)

    assert result == [Word(0.0, 0.5, "Hi")]
    assert "CPU" in capsys.readouterr().err
    assert len(calls) == 2
    assert "-ng" not in calls[0]
    assert "-ng" in calls[1]


def test_both_runs_fail_with_last_cpu_error_line(monkeypatch, tmp_path, capsys):
    model = tmp_path / "model.bin"
    model.write_bytes(b"model")
    calls = []
    responses = [
        Result(stderr=b"gpu failed", returncode=1),
        Result(stderr=b"first line\nlast cpu error\n", returncode=1),
    ]

    def run(args, **kwargs):
        calls.append(args)
        return responses.pop(0)

    monkeypatch.setattr("transcriber.speech.shutil.which", lambda name: "/bin/whisper-cli")
    monkeypatch.setattr("transcriber.speech.subprocess.run", run)
    with pytest.raises(TranscriberError, match="last cpu error") as excinfo:
        recognise(Audio(b"\x00\x00"), model)

    assert "first line" not in str(excinfo.value)
    assert "CPU" in capsys.readouterr().err
    assert len(calls) == 2
    assert "-ng" in calls[1]


def test_invalid_json_on_cpu_run_raises(monkeypatch, tmp_path, capsys):
    model = tmp_path / "model.bin"
    model.write_bytes(b"model")
    responses = [
        Result(stderr=b"gpu failed", returncode=1),
        Result(stdout=b"still not json"),
    ]
    monkeypatch.setattr("transcriber.speech.shutil.which", lambda name: "/bin/whisper-cli")
    monkeypatch.setattr(
        "transcriber.speech.subprocess.run", lambda args, **kwargs: responses.pop(0)
    )
    with pytest.raises(TranscriberError):
        recognise(Audio(b"\x00\x00"), model)
    assert "CPU" in capsys.readouterr().err


def test_invalid_utf8_output_is_replaced(monkeypatch, tmp_path):
    model = tmp_path / "model.bin"
    model.write_bytes(b"model")
    stdout = b'{"transcription": [{"text": " \xff", "offsets": {"from": 0, "to": 500}, "tokens": [{"text": " \xff", "offsets": {"from": 0, "to": 500}}]}]}'
    monkeypatch.setattr("transcriber.speech.shutil.which", lambda name: "/bin/whisper-cli")
    monkeypatch.setattr(
        "transcriber.speech.subprocess.run", lambda args, **kwargs: Result(stdout=stdout)
    )
    assert recognise(Audio(b"\x00\x00"), model) == [Word(0.0, 0.5, "\ufffd")]


def test_invalid_utf8_error_output_is_replaced(monkeypatch, tmp_path):
    model = tmp_path / "model.bin"
    model.write_bytes(b"model")
    responses = [
        Result(stderr=b"no gpu", returncode=1),
        Result(stderr=b"bad \xff\n", returncode=1),
    ]
    monkeypatch.setattr("transcriber.speech.shutil.which", lambda name: "/bin/whisper-cli")
    monkeypatch.setattr(
        "transcriber.speech.subprocess.run", lambda args, **kwargs: responses.pop(0)
    )
    with pytest.raises(TranscriberError, match="bad \ufffd"):
        recognise(Audio(b"\x00\x00"), model)


def test_successful_run_without_gpu_warns_once_about_cpu(monkeypatch, tmp_path, capsys):
    model = tmp_path / "model.bin"
    model.write_bytes(b"model")
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        return Result(
            stdout=full_json(),
            stderr=b"whisper_full: no GPU found, falling back to CPU\nmany detail lines\n",
        )

    monkeypatch.setattr("transcriber.speech.shutil.which", lambda name: "/bin/whisper-cli")
    monkeypatch.setattr("transcriber.speech.subprocess.run", run)
    result = recognise(Audio(b"\x00\x00"), model)

    assert result == [Word(0.0, 0.5, "Hi")]
    assert len(calls) == 1
    assert "-np" not in calls[0]
    err = capsys.readouterr().err
    assert "CPU" in err
    assert err.count("CPU") == 1
    assert "detail lines" not in err


def test_successful_run_with_gpu_does_not_warn(monkeypatch, tmp_path, capsys):
    model = tmp_path / "model.bin"
    model.write_bytes(b"model")

    def run(args, **kwargs):
        return Result(stdout=full_json(), stderr=b"whisper detail line\n")

    monkeypatch.setattr("transcriber.speech.shutil.which", lambda name: "/bin/whisper-cli")
    monkeypatch.setattr("transcriber.speech.subprocess.run", run)
    result = recognise(Audio(b"\x00\x00"), model)

    assert result == [Word(0.0, 0.5, "Hi")]
    assert capsys.readouterr().err == ""


def test_failed_first_run_warns_once_even_if_second_run_lacks_gpu(monkeypatch, tmp_path, capsys):
    model = tmp_path / "model.bin"
    model.write_bytes(b"model")
    responses = [
        Result(stderr=b"no GPU found\n", returncode=1),
        Result(stdout=full_json(), stderr=b"no GPU found\nmore detail\n"),
    ]
    monkeypatch.setattr("transcriber.speech.shutil.which", lambda name: "/bin/whisper-cli")
    monkeypatch.setattr(
        "transcriber.speech.subprocess.run", lambda args, **kwargs: responses.pop(0)
    )
    result = recognise(Audio(b"\x00\x00"), model)

    assert result == [Word(0.0, 0.5, "Hi")]
    err = capsys.readouterr().err
    assert "CPU" in err
    assert err.count("CPU") == 1


def test_both_runs_fail_mentions_model_may_be_damaged(monkeypatch, tmp_path):
    model = tmp_path / "ggml-model.bin"
    model.write_bytes(b"model")
    responses = [
        Result(stderr=b"error: failed to initialize whisper context\n", returncode=1),
        Result(stderr=b"what():  map::at\n", returncode=1),
    ]
    monkeypatch.setattr("transcriber.speech.shutil.which", lambda name: "/bin/whisper-cli")
    monkeypatch.setattr(
        "transcriber.speech.subprocess.run", lambda args, **kwargs: responses.pop(0)
    )
    with pytest.raises(TranscriberError) as excinfo:
        recognise(Audio(b"\x00\x00"), model)

    message = str(excinfo.value)
    assert "map::at" in message
    assert "ggml-model.bin" in message
    assert "damaged" in message


def test_language_is_passed_to_dash_l(monkeypatch, tmp_path):
    model = tmp_path / "model.bin"
    model.write_bytes(b"model")
    seen = {}

    def run(args, **kwargs):
        seen["args"] = args
        return Result(stdout=full_json())

    monkeypatch.setattr("transcriber.speech.shutil.which", lambda name: "/bin/whisper-cli")
    monkeypatch.setattr("transcriber.speech.subprocess.run", run)
    recognise(Audio(b"\x00\x00"), model, language="fr")

    args = seen["args"]
    assert args[args.index("-l") + 1] == "fr"


def test_language_is_passed_to_dash_l_on_cpu_retry(monkeypatch, tmp_path):
    model = tmp_path / "model.bin"
    model.write_bytes(b"model")
    calls = []
    responses = [
        Result(stderr=b"no gpu", returncode=1),
        Result(stdout=full_json(" Hello")),
    ]

    def run(args, **kwargs):
        calls.append(args)
        return responses.pop(0)

    monkeypatch.setattr("transcriber.speech.shutil.which", lambda name: "/bin/whisper-cli")
    monkeypatch.setattr("transcriber.speech.subprocess.run", run)
    result = recognise(Audio(b"\x01\x02" * 100), model, language="de")

    assert result == [Word(0.0, 0.5, "Hello")]
    assert len(calls) == 2
    assert calls[0][calls[0].index("-l") + 1] == "de"
    assert calls[1][calls[1].index("-l") + 1] == "de"
    assert "-ng" in calls[1]


def test_given_language_has_no_guess_line_and_no_warning(monkeypatch, tmp_path, capsys):
    model = tmp_path / "model.bin"
    model.write_bytes(b"model")

    def run(args, **kwargs):
        assert args[args.index("-l") + 1] == "en"
        return Result(stdout=full_json(), stderr=b"whisper detail line\n")

    monkeypatch.setattr("transcriber.speech.shutil.which", lambda name: "/bin/whisper-cli")
    monkeypatch.setattr("transcriber.speech.subprocess.run", run)
    result = recognise(Audio(b"\x00\x00"), model, language="en")

    assert result == [Word(0.0, 0.5, "Hi")]
    assert capsys.readouterr().err == ""


def test_low_confidence_language_warns(monkeypatch, tmp_path, capsys):
    model = tmp_path / "model.bin"
    model.write_bytes(b"model")

    def run(args, **kwargs):
        return Result(
            stdout=full_json(),
            stderr=b"whisper_full_with_state: auto-detected language: zh (p = 0.244320)\n",
        )

    monkeypatch.setattr("transcriber.speech.shutil.which", lambda name: "/bin/whisper-cli")
    monkeypatch.setattr("transcriber.speech.subprocess.run", run)
    result = recognise(Audio(b"\x00\x00"), model)

    assert result == [Word(0.0, 0.5, "Hi")]
    err = capsys.readouterr().err
    assert "warning" in err
    assert "zh" in err
    assert "24%" in err
    assert "--language" in err


def test_confidence_at_threshold_does_not_warn(monkeypatch, tmp_path, capsys):
    model = tmp_path / "model.bin"
    model.write_bytes(b"model")

    def run(args, **kwargs):
        return Result(
            stdout=full_json(),
            stderr=b"whisper_full_with_state: auto-detected language: en (p = 0.800000)\n",
        )

    monkeypatch.setattr("transcriber.speech.shutil.which", lambda name: "/bin/whisper-cli")
    monkeypatch.setattr("transcriber.speech.subprocess.run", run)
    result = recognise(Audio(b"\x00\x00"), model)

    assert result == [Word(0.0, 0.5, "Hi")]
    assert capsys.readouterr().err == ""


def test_high_confidence_language_does_not_warn(monkeypatch, tmp_path, capsys):
    model = tmp_path / "model.bin"
    model.write_bytes(b"model")

    def run(args, **kwargs):
        return Result(
            stdout=full_json(),
            stderr=b"whisper_full_with_state: auto-detected language: en (p = 0.950000)\n",
        )

    monkeypatch.setattr("transcriber.speech.shutil.which", lambda name: "/bin/whisper-cli")
    monkeypatch.setattr("transcriber.speech.subprocess.run", run)
    result = recognise(Audio(b"\x00\x00"), model)

    assert result == [Word(0.0, 0.5, "Hi")]
    assert capsys.readouterr().err == ""


def test_cpu_and_language_warnings_together(monkeypatch, tmp_path, capsys):
    model = tmp_path / "model.bin"
    model.write_bytes(b"model")

    def run(args, **kwargs):
        return Result(
            stdout=full_json(),
            stderr=(
                b"whisper_full: no GPU found, falling back to CPU\n"
                b"whisper_full_with_state: auto-detected language: zh (p = 0.244320)\n"
            ),
        )

    monkeypatch.setattr("transcriber.speech.shutil.which", lambda name: "/bin/whisper-cli")
    monkeypatch.setattr("transcriber.speech.subprocess.run", run)
    result = recognise(Audio(b"\x00\x00"), model)

    assert result == [Word(0.0, 0.5, "Hi")]
    err = capsys.readouterr().err
    assert "CPU" in err
    assert "zh" in err
    assert "24%" in err
    assert "--language" in err


def test_unknown_language_raises_without_retry_or_cpu_warning(monkeypatch, tmp_path, capsys):
    model = tmp_path / "ggml-model.bin"
    model.write_bytes(b"model")
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        return Result(
            stdout=b"",
            stderr=b"error: unknown language 'xx'\nmany lines of help\nmore help\n",
        )

    monkeypatch.setattr("transcriber.speech.shutil.which", lambda name: "/bin/whisper-cli")
    monkeypatch.setattr("transcriber.speech.subprocess.run", run)
    with pytest.raises(TranscriberError) as excinfo:
        recognise(Audio(b"\x00\x00"), model, language="xx")

    message = str(excinfo.value)
    assert "unknown language" in message
    assert "xx" in message
    assert "ggml-model.bin" not in message
    assert "damaged" not in message
    assert len(calls) == 1
    err = capsys.readouterr().err
    assert "CPU" not in err
    assert "warning" not in err


def test_silence_shorter_than_two_seconds_is_left_alone(monkeypatch, tmp_path):
    pcm = sound((10, _LOUD), (19, 0), (10, _LOUD))
    stdout = json_words((1.0, 1.5), (90.0, 91.0))

    words, sent = recognise_with(monkeypatch, tmp_path, pcm, stdout)

    assert words == [Word(1.0, 1.5, "word0"), Word(90.0, 91.0, "word1")]
    assert sent == pcm


def test_long_silence_is_cut_out_and_words_are_moved_back(monkeypatch, tmp_path):
    pcm = sound((50, _LOUD), (100, 0), (50, _LOUD))
    stdout = json_words((1.0, 2.0), (5.1, 5.9))

    words, sent = recognise_with(monkeypatch, tmp_path, pcm, stdout)

    assert sent == pcm[: 84800 * 2] + pcm[235200 * 2 :]
    assert words == [Word(1.0, 2.0, "word0"), Word(14.7, 15.3, "word1")]


def test_silence_at_the_start_keeps_no_blocks_of_its_own(monkeypatch, tmp_path):
    pcm = sound((100, 0), (50, _LOUD))
    stdout = json_words((0.2, 0.8))

    words, sent = recognise_with(monkeypatch, tmp_path, pcm, stdout)

    assert sent == pcm[155200 * 2 :]
    assert words == [Word(9.9, 10.5, "word0")]


def test_silence_at_the_end_keeps_no_blocks_of_its_own(monkeypatch, tmp_path):
    pcm = sound((50, _LOUD), (100, 0))
    stdout = json_words((1.0, 1.5))

    words, sent = recognise_with(monkeypatch, tmp_path, pcm, stdout)

    assert sent == pcm[: 84800 * 2]
    assert words == [Word(1.0, 1.5, "word0")]


def test_whole_recording_silent_runs_nothing(monkeypatch, tmp_path):
    model = tmp_path / "model.bin"
    model.write_bytes(b"model")
    monkeypatch.setattr("transcriber.speech.shutil.which", lambda name: "/bin/whisper-cli")
    monkeypatch.setattr(
        "transcriber.speech.subprocess.run", lambda args, **kwargs: pytest.fail("ran")
    )

    assert recognise(Audio(sound((25, 0))), model) == []


def test_twenty_quiet_blocks_are_enough_to_cut(monkeypatch, tmp_path):
    pcm = sound((5, _LOUD), (20, 0), (5, _LOUD))
    stdout = json_words((0.6, 0.9))

    words, sent = recognise_with(monkeypatch, tmp_path, pcm, stdout)

    assert sent == pcm[: 12800 * 2] + pcm[35200 * 2 :]
    assert words == [Word(2.2, 2.3, "word0")]


def test_word_ending_in_the_quiet_blocks_of_a_part_goes_to_the_next_one(monkeypatch, tmp_path):
    pcm = sound((50, _LOUD), (100, 0), (50, _LOUD))
    stdout = json_words((4.85, 5.35))

    words, _ = recognise_with(monkeypatch, tmp_path, pcm, stdout)

    assert words == [Word(14.7, 14.75, "word0")]


def test_words_are_clamped_to_the_part_they_land_in(monkeypatch, tmp_path):
    pcm = sound((50, _LOUD), (100, 0), (50, _LOUD))
    stdout = json_words((5.2, 5.4), (99.0, 99.5))

    words, _ = recognise_with(monkeypatch, tmp_path, pcm, stdout)

    assert words == [Word(14.7, 14.8, "word0"), Word(20.0, 20.0, "word1")]


def test_odd_length_pcm_with_a_long_silence(monkeypatch, tmp_path):
    pcm = sound((50, _LOUD), (100, 0), (50, _LOUD)) + b"\x7f"
    stdout = json_words((5.1, 5.9))

    words, sent = recognise_with(monkeypatch, tmp_path, pcm, stdout)

    assert sent == pcm[: 84800 * 2] + pcm[235200 * 2 : 640000]
    assert words == [Word(14.7, 15.3, "word0")]
