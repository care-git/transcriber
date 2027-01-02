import importlib
import os
import struct
import sys
from types import ModuleType, SimpleNamespace

import pytest

from transcriber.speakers import assign_speakers, find_turns, gpu_name, run_pipeline
from transcriber.types import SAMPLE_RATE, Audio, TranscriberError, Turn, Word

METRICS = "PYANNOTE_METRICS_ENABLED"


@pytest.fixture(autouse=True)
def clean_metrics_env(monkeypatch):
    """Start each test without the variable and remove it again afterwards."""
    monkeypatch.delenv(METRICS, raising=False)
    yield
    os.environ.pop(METRICS, None)


def test_assigns_most_overlapping_speaker():
    words = [Word(0.0, 2.0, "hello")]
    turns = [
        Turn(0.0, 0.5, "A"),
        Turn(0.5, 2.0, "B"),
    ]
    assert assign_speakers(words, turns) == [Word(0.0, 2.0, "hello", "B")]


def test_overlap_is_summed_across_turns_for_same_speaker():
    words = [Word(0.0, 4.0, "hello")]
    turns = [
        Turn(0.0, 1.0, "A"),
        Turn(1.0, 2.0, "B"),
        Turn(3.0, 4.0, "A"),
    ]
    assert assign_speakers(words, turns) == [Word(0.0, 4.0, "hello", "A")]


def test_tie_uses_earliest_starting_overlapping_turn():
    words = [Word(1.0, 3.0, "hello")]
    turns = [
        Turn(2.0, 3.0, "B"),
        Turn(1.0, 2.0, "A"),
    ]
    assert assign_speakers(words, turns) == [Word(1.0, 3.0, "hello", "A")]


def test_no_overlap_uses_nearest_turn():
    words = [Word(5.0, 6.0, "hello"), Word(0.0, 1.0, "bye")]
    turns = [
        Turn(2.0, 3.0, "A"),
        Turn(7.0, 8.0, "B"),
    ]
    assert assign_speakers(words, turns) == [
        Word(5.0, 6.0, "hello", "B"),
        Word(0.0, 1.0, "bye", "A"),
    ]


def test_no_turns_leaves_speaker_none():
    words = [Word(0.0, 1.0, "hi", "X")]
    assert assign_speakers(words, []) == [Word(0.0, 1.0, "hi", None)]


def test_preserves_order_and_does_not_modify_input():
    words = [Word(0.0, 1.0, "a"), Word(1.0, 2.0, "b")]
    turns = [Turn(0.0, 2.0, "A")]
    result = assign_speakers(words, turns)
    assert [w.text for w in result] == ["a", "b"]
    assert result[0] == Word(0.0, 1.0, "a", "A")
    assert words[0].speaker is None


class FakeTensor:
    def __init__(self, values, shape=None):
        self.values = list(values)
        self.shape = shape if shape is not None else (len(self.values),)

    def float(self):
        return FakeTensor([float(value) for value in self.values], self.shape)

    def __truediv__(self, other):
        return FakeTensor([value / other for value in self.values], self.shape)

    def unsqueeze(self, dim):
        assert dim == 0
        return FakeTensor(self.values, (1, len(self.values)))


def fake_torch(cuda=False, mps=False, log=None):
    def frombuffer(buffer, dtype=None):
        assert dtype == "int16"
        values = [
            int.from_bytes(buffer[i : i + 2], "little", signed=True)
            for i in range(0, len(buffer), 2)
        ]
        return FakeTensor(values)

    def device(name):
        return ("device", name)

    return SimpleNamespace(
        int16="int16",
        cuda=SimpleNamespace(is_available=lambda: cuda),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
        device=device,
        frombuffer=frombuffer,
    )


def fake_pyannote(log, fail_on=None):
    class Segment:
        def __init__(self, start, end):
            self.start = start
            self.end = end

    class Pipeline:
        def __init__(self):
            self.device = None

        @classmethod
        def from_pretrained(cls, name):
            log.append(("from_pretrained", name))
            return cls()

        def to(self, device):
            self.device = device
            log.append(("to", device))
            return self

        def __call__(self, payload):
            log.append(("call", self.device, payload))
            if fail_on is not None and fail_on(self.device, payload):
                raise RuntimeError("model failed")
            result = SimpleNamespace(
                exclusive_speaker_diarization=[
                    (Segment(0.0, 1.0), "A"),
                    (Segment(1.5, 2.5), "B"),
                ]
            )
            return result

    return SimpleNamespace(Pipeline=Pipeline)


def test_gpu_name_prefers_cuda(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(cuda=True, mps=True))
    assert gpu_name() == "cuda"


def test_gpu_name_uses_mps_without_cuda(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(cuda=False, mps=True))
    assert gpu_name() == "mps"


def test_gpu_name_none_without_gpu(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch())
    assert gpu_name() is None


def test_gpu_name_none_without_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    assert gpu_name() is None


def test_run_pipeline_converts_audio_and_turns(monkeypatch):
    log = []
    monkeypatch.setitem(sys.modules, "torch", fake_torch())
    pyannote = SimpleNamespace(audio=fake_pyannote(log))
    monkeypatch.setitem(sys.modules, "pyannote.audio", pyannote.audio)
    pcm = struct.pack("<4h", 0, 16384, -16384, -32768)

    turns = run_pipeline(Audio(pcm), "cuda")

    assert turns == [Turn(0.0, 1.0, "A"), Turn(1.5, 2.5, "B")]
    assert log[0] == ("from_pretrained", "pyannote/speaker-diarization-community-1")
    assert log[1] == ("to", ("device", "cuda"))
    device, payload = log[2][1], log[2][2]
    assert device == ("device", "cuda")
    assert payload["sample_rate"] == SAMPLE_RATE
    waveform = payload["waveform"]
    assert waveform.shape == (1, 4)
    assert waveform.values == pytest.approx([0.0, 0.5, -0.5, -1.0])


def test_find_turns_uses_cpu_directly_without_gpu(monkeypatch, capsys):
    log = []
    monkeypatch.setitem(sys.modules, "torch", fake_torch())
    monkeypatch.setitem(
        sys.modules, "pyannote.audio", SimpleNamespace(Pipeline=fake_pyannote(log).Pipeline)
    )

    turns = find_turns(Audio(b"\0\0" * SAMPLE_RATE))

    assert turns == [Turn(0.0, 1.0, "A"), Turn(1.5, 2.5, "B")]
    assert [entry[1] for entry in log if entry[0] == "to"] == [("device", "cpu")]
    assert capsys.readouterr().err == ""


def test_find_turns_falls_back_to_cpu_with_warning(monkeypatch, capsys):
    log = []
    monkeypatch.setitem(sys.modules, "torch", fake_torch(cuda=True))
    fake = fake_pyannote(log, fail_on=lambda device, payload: device == ("device", "cuda"))
    monkeypatch.setitem(sys.modules, "pyannote.audio", SimpleNamespace(Pipeline=fake.Pipeline))

    turns = find_turns(Audio(b"\0\0" * SAMPLE_RATE))

    assert turns == [Turn(0.0, 1.0, "A"), Turn(1.5, 2.5, "B")]
    assert [entry[1] for entry in log if entry[0] == "to"] == [
        ("device", "cuda"),
        ("device", "cpu"),
    ]
    assert "CPU" in capsys.readouterr().err


def test_find_turns_missing_dependency_mentions_pip_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch())
    monkeypatch.setitem(sys.modules, "pyannote.audio", None)

    with pytest.raises(TranscriberError, match="pip install pyannote.audio"):
        find_turns(Audio(b"\0\0"))


def test_find_turns_gpu_import_error_mentions_pip_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(cuda=True))
    monkeypatch.setitem(sys.modules, "pyannote.audio", None)

    with pytest.raises(TranscriberError, match="pip install pyannote.audio"):
        find_turns(Audio(b"\0\0"))


def test_find_turns_cpu_failure_mentions_hugging_face(monkeypatch):
    log = []
    monkeypatch.setitem(sys.modules, "torch", fake_torch())
    fake = fake_pyannote(log, fail_on=lambda device, payload: True)
    monkeypatch.setitem(sys.modules, "pyannote.audio", SimpleNamespace(Pipeline=fake.Pipeline))

    with pytest.raises(TranscriberError, match="Hugging Face") as caught:
        find_turns(Audio(b"\0\0"))
    assert "model failed" in str(caught.value)
    assert "hf auth login" in str(caught.value)


def test_run_pipeline_disables_metrics_before_importing_pyannote(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch())
    seen = []

    class FakeModule(ModuleType):
        def __getattr__(self, name):
            if name == "Pipeline":
                seen.append(os.environ.get(METRICS))
                return fake_pyannote([]).Pipeline
            raise AttributeError(name)

    monkeypatch.setitem(sys.modules, "pyannote.audio", FakeModule("pyannote.audio"))

    run_pipeline(Audio(b"\0\0"), "cpu")

    assert seen == ["0"]
    assert os.environ[METRICS] == "0"


def test_run_pipeline_keeps_existing_metrics_setting(monkeypatch):
    monkeypatch.setenv(METRICS, "keep-me")
    log = []
    monkeypatch.setitem(sys.modules, "torch", fake_torch())
    monkeypatch.setitem(
        sys.modules, "pyannote.audio", SimpleNamespace(Pipeline=fake_pyannote(log).Pipeline)
    )

    run_pipeline(Audio(b"\0\0"), "cpu")

    assert os.environ[METRICS] == "keep-me"
    assert log[0] == ("from_pretrained", "pyannote/speaker-diarization-community-1")


def test_gpu_name_does_not_set_metrics(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(cuda=True))
    assert gpu_name() == "cuda"
    assert METRICS not in os.environ


def test_importing_speakers_does_not_set_metrics(monkeypatch):
    import transcriber.speakers

    importlib.reload(transcriber.speakers)
    assert METRICS not in os.environ
