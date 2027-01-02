from transcriber.names import ask_names, name_speakers, suggest_names
from transcriber.types import Word


def test_names_speakers_by_order_of_first_speaking():
    words = [
        Word(0, 1, "hi", "B"),
        Word(1, 2, "yo", "A"),
        Word(2, 3, "again", "B"),
    ]
    assert name_speakers(words, [" Anna ", "Ben"]) == [
        Word(0, 1, "hi", "Anna"),
        Word(1, 2, "yo", "Ben"),
        Word(2, 3, "again", "Anna"),
    ]


def test_missing_blank_and_extra_names():
    words = [
        Word(0, 1, "one", "X"),
        Word(1, 2, "two", "Y"),
        Word(2, 3, "three", "Z"),
        Word(3, 4, "four", "X"),
    ]
    assert name_speakers(words, ["  ", "Ben", "Cara", "Dan"]) == [
        Word(0, 1, "one", "Speaker 1"),
        Word(1, 2, "two", "Ben"),
        Word(2, 3, "three", "Cara"),
        Word(3, 4, "four", "Speaker 1"),
    ]

    assert name_speakers(words, ["Anna"]) == [
        Word(0, 1, "one", "Anna"),
        Word(1, 2, "two", "Speaker 2"),
        Word(2, 3, "three", "Speaker 3"),
        Word(3, 4, "four", "Anna"),
    ]


def test_words_without_speaker_keep_none_and_do_not_count():
    words = [
        Word(0, 1, "intro", None),
        Word(1, 2, "hi", "B"),
        Word(2, 3, "aside", None),
        Word(3, 4, "yo", "A"),
    ]
    assert name_speakers(words, ["Anna", "Ben"]) == [
        Word(0, 1, "intro", None),
        Word(1, 2, "hi", "Anna"),
        Word(2, 3, "aside", None),
        Word(3, 4, "yo", "Ben"),
    ]


def test_returns_new_words_and_leaves_input_unchanged():
    word = Word(0, 1, "hi", "A")
    result = name_speakers([word], ["Anna"])
    assert result == [Word(0, 1, "hi", "Anna")]
    assert result[0] is not word
    assert word.speaker == "A"


def test_suggests_names_from_title():
    assert suggest_names("Rust in 2026 with Anna Smith and Ben Jones", "", "") == [
        "Anna Smith",
        "Ben Jones",
    ]


def test_with_must_be_lower_case():
    assert suggest_names("Cooking With Fresh Herbs", "", "") == []


def test_cues_and_multiple_names():
    title = "Interview With Anna Smith, Ben Jones & Zoë O'Brien-Hall\nGuests: Cara Lee and Dan Fox"
    assert suggest_names(title, "", "") == [
        "Anna Smith",
        "Ben Jones",
        "Zoë O'Brien-Hall",
        "Cara Lee",
        "Dan Fox",
    ]


def test_cues_ignore_case_and_allow_punctuation():
    for cue in ("Guest.", "GUESTS:", "host", "Hosts:", "hosted by", "Ft.", "FEAT:", "featuring"):
        assert suggest_names(f"{cue} Anna Smith", "", "") == ["Anna Smith"], cue


def test_description_names_come_after_title_and_duplicates_are_removed():
    assert suggest_names(
        "A talk with Anna Smith",
        "",
        "Hosted by anna smith\nFeaturing Ben Jones and ANNA SMITH",
    ) == ["Anna Smith", "Ben Jones"]


def test_channel_is_last_and_must_be_exactly_two_word_name():
    assert suggest_names("", "Ben Jones", "") == ["Ben Jones"]
    assert suggest_names("with Anna Smith", "Anna Smith", "") == ["Anna Smith"]
    assert suggest_names("", "Anna Smith Talks", "with Cara Lee") == ["Cara Lee"]
    assert suggest_names("", "Anna", "") == []


def test_three_word_names_and_non_names():
    assert suggest_names("with Anna Marie Smith", "", "") == ["Anna Marie Smith"]
    assert suggest_names("with Anna", "", "") == []
    assert suggest_names("with Anna Smith Ben Jones", "", "") == []
    assert suggest_names("Anna Smith and Ben Jones", "", "") == []


def test_initials():
    assert suggest_names("A chat with Samuel L. Jackson", "", "") == ["Samuel L. Jackson"]
    assert suggest_names("Guest: J.K. Rowling", "", "") == ["J.K. Rowling"]
    assert suggest_names("Guest: J. K. Rowling", "", "") == ["J. K. Rowling"]
    assert suggest_names("with A. Smith and B. C. Jones", "", "") == [
        "A. Smith",
        "B. C. Jones",
    ]
    assert suggest_names("with J. Smith", "", "") == ["J. Smith"]
    assert suggest_names("with J.", "", "") == []
    assert suggest_names("with Anna J.", "", "") == []


def test_titles():
    assert suggest_names("with Dr. Jane Smith and Prof Lee", "", "") == [
        "Dr. Jane Smith",
        "Prof Lee",
    ]
    assert suggest_names("with Mr Smith and Mrs. Jones", "", "") == [
        "Mr Smith",
        "Mrs. Jones",
    ]
    assert suggest_names("with Ms. Cara Lee and Dr. J. Smith", "", "") == [
        "Ms. Cara Lee",
        "Dr. J. Smith",
    ]
    assert suggest_names("with Dr. Jane Smith Marie Jones", "", "") == []
    assert suggest_names("with Dr", "", "") == []


def test_name_directly_before_interview():
    assert suggest_names("Jack Reacher's creator (Lee Child Interview)", "", "") == ["Lee Child"]
    assert suggest_names("Anna Smith interview", "", "") == ["Anna Smith"]
    assert suggest_names("Anna Smith INTERVIEW", "", "") == ["Anna Smith"]
    assert suggest_names("Anna Smith interviews", "", "") == []
    assert suggest_names("Anna Smith, interview", "", "") == []


def test_interview_with_and_before_together():
    assert suggest_names("Lee Child interview with Anna Smith", "", "") == [
        "Lee Child",
        "Anna Smith",
    ]
    assert suggest_names("Interview with Anna Smith", "", "") == ["Anna Smith"]
    assert suggest_names("The Interview with Anna Smith", "", "") == ["Anna Smith"]


def test_name_before_interview_stop_words():
    for word in (
        "a",
        "an",
        "the",
        "big",
        "complete",
        "exclusive",
        "extended",
        "final",
        "first",
        "full",
        "job",
        "last",
        "live",
        "new",
        "news",
        "podcast",
        "radio",
        "rare",
        "tv",
        "video",
    ):
        title = f"The {word.title()} Interview"
        assert suggest_names(title, "", "") == [], title
    assert suggest_names("The Full Interview", "", "") == []
    assert suggest_names("The Big News Podcast Interview", "", "") == []


def test_name_before_interview_rejects_possessive_and_extra_words():
    assert suggest_names("Anna Smith's interview", "", "") == []
    assert suggest_names("Anna Smith’s interview", "", "") == []
    assert suggest_names("Anna Marie Smith Ben Jones interview", "", "") == []
    assert suggest_names("Anna interview", "", "") == []


def _inputs(monkeypatch, answers):
    given = iter(answers)
    calls = []

    def fake_input():
        calls.append(None)
        try:
            return next(given)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr("builtins.input", fake_input)
    return calls


def test_ask_names_prints_choices_and_quotes_opening(monkeypatch, capsys):
    words = [
        Word(4, 5, "Welcome", "A"),
        Word(5, 6, "back", "A"),
        Word(6, 7, "everyone", "B"),
    ]
    calls = _inputs(monkeypatch, ["1", "Ben"])
    assert ask_names(words, ["Anna Smith", "Ben Jones"]) == ["Anna Smith", "Ben"]
    assert len(calls) == 2
    assert capsys.readouterr().out == (
        "Names found: Anna Smith, Ben Jones\n"
        'Speaker 1, 0:04: "Welcome back"\n'
        "Name (1 = Anna Smith, 2 = Ben Jones, Enter to skip):\n"
        'Speaker 2, 0:06: "everyone"\n'
        "Name (1 = Anna Smith, 2 = Ben Jones, Enter to skip):\n"
    )


def test_ask_names_quotes_at_most_twelve_words(monkeypatch, capsys):
    words = [Word(index, index + 1, str(index + 1), "A") for index in range(14)]
    _inputs(monkeypatch, [""])
    assert ask_names(words, []) == [""]
    assert '"1 2 3 4 5 6 7 8 9 10 11 12..."' in capsys.readouterr().out


def test_ask_names_ignores_none_speakers_and_uses_mmss(monkeypatch, capsys):
    words = [
        Word(0, 1, "intro", None),
        Word(65, 66, "hello", "A"),
        Word(66, 67, "aside", None),
        Word(67, 68, "there", "A"),
    ]
    _inputs(monkeypatch, ["Anna"])
    assert ask_names(words, []) == ["Anna"]
    out = capsys.readouterr().out
    assert out.startswith('Speaker 1, 1:05: "hello there"\n')
    assert "Names found" not in out
    assert "Name (Enter to skip):\n" in out


def test_ask_names_quotes_first_stretch_of_four_words(monkeypatch, capsys):
    words = [
        Word(0, 1, "Mm", "A"),
        Word(1, 2, "yeah", "B"),
        Word(5, 6, "hello", "A"),
        Word(6, 7, "there", "A"),
        Word(7, 8, "my", "A"),
        Word(8, 9, "friend", "A"),
    ]
    _inputs(monkeypatch, ["Anna", "Ben"])
    assert ask_names(words, []) == ["Anna", "Ben"]
    out = capsys.readouterr().out
    assert 'Speaker 1, 0:05: "hello there my friend"' in out


def test_ask_names_prefers_first_stretch_of_four_over_longer_later(monkeypatch, capsys):
    words = [
        Word(0, 1, "hello", "A"),
        Word(1, 2, "there", "A"),
        Word(2, 3, "my", "A"),
        Word(3, 4, "friend", "A"),
        Word(4, 5, "ok", "B"),
        Word(6, 7, "and", "A"),
        Word(7, 8, "here", "A"),
        Word(8, 9, "is", "A"),
        Word(9, 10, "more", "A"),
        Word(10, 11, "text", "A"),
    ]
    _inputs(monkeypatch, ["Anna", "Ben"])
    assert ask_names(words, []) == ["Anna", "Ben"]
    out = capsys.readouterr().out
    assert 'Speaker 1, 0:00: "hello there my friend"' in out


def test_ask_names_quotes_longest_stretch_when_none_reach_four(monkeypatch, capsys):
    words = [
        Word(0, 1, "hi", "A"),
        Word(1, 2, "yo", "B"),
        Word(3, 4, "good", "A"),
        Word(4, 5, "morning", "A"),
        Word(5, 6, "friend", "A"),
        Word(6, 7, "ok", "B"),
        Word(8, 9, "yes", "A"),
    ]
    _inputs(monkeypatch, ["Anna", "Ben"])
    assert ask_names(words, []) == ["Anna", "Ben"]
    out = capsys.readouterr().out
    assert 'Speaker 1, 0:03: "good morning friend"' in out
    assert 'Speaker 2, 0:01: "yo"' in out


def test_ask_names_shows_hours_past_one_hour(monkeypatch, capsys):
    words = [
        Word(3723, 3724, "hello", "A"),
        Word(3724, 3725, "there", "A"),
        Word(3725, 3726, "everyone", "A"),
        Word(3726, 3727, "welcome", "A"),
    ]
    _inputs(monkeypatch, ["Anna"])
    assert ask_names(words, []) == ["Anna"]
    out = capsys.readouterr().out
    assert 'Speaker 1, 1:02:03: "hello there everyone welcome"' in out


def test_ask_names_blank_retries_number_and_trims(monkeypatch, capsys):
    words = [Word(0, 1, "hi", "A"), Word(1, 2, "yo", "B"), Word(2, 3, "hey", "C")]
    _inputs(monkeypatch, ["", "9", "2", "  Cara  "])
    assert ask_names(words, ["Anna", "Ben"]) == ["", "Ben", "Cara"]
    out = capsys.readouterr().out
    assert out.count("Name (1 = Anna, 2 = Ben, Enter to skip):") == 4


def test_ask_names_eof_gives_remaining_speakers_empty_names(monkeypatch, capsys):
    words = [Word(0, 1, "hi", "A"), Word(1, 2, "yo", "B"), Word(2, 3, "hey", "C")]
    calls = _inputs(monkeypatch, ["Anna"])
    assert ask_names(words, ["Anna"]) == ["Anna", "", ""]
    assert len(calls) == 2
    assert "Remaining names skipped." not in capsys.readouterr().out


def test_ask_names_keyboard_interrupt_keeps_given_names_and_skips_the_rest(monkeypatch, capsys):
    words = [Word(0, 1, "hi", "A"), Word(1, 2, "yo", "B"), Word(2, 3, "hey", "C")]
    calls = []

    def fake_input():
        calls.append(None)
        if len(calls) == 1:
            return "Anna"
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", fake_input)
    assert ask_names(words, ["Anna"]) == ["Anna", "", ""]
    out = capsys.readouterr().out
    assert out.endswith("Remaining names skipped.\n")
    assert len(calls) == 2


def test_ask_names_keyboard_interrupt_on_first_speaker(monkeypatch, capsys):
    words = [Word(0, 1, "hi", "A"), Word(1, 2, "yo", "B")]

    def fake_input():
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", fake_input)
    assert ask_names(words, []) == ["", ""]
    assert "Remaining names skipped." in capsys.readouterr().out


def test_ask_names_keyboard_interrupt_after_invalid_answer(monkeypatch, capsys):
    words = [Word(0, 1, "hi", "A"), Word(1, 2, "yo", "B")]
    calls = []

    def fake_input():
        calls.append(None)
        if len(calls) == 1:
            return "9"
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", fake_input)
    assert ask_names(words, ["Anna"]) == ["", ""]
    assert "Remaining names skipped." in capsys.readouterr().out
