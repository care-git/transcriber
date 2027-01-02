"""Give speakers their real names."""

import re
from collections.abc import Sequence
from dataclasses import replace

from .markdown import format_timestamp
from .types import Word

_WORD = re.compile(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*")
_AFTER_CUE = re.compile(r"\s*(?:[.:]\s*)?")
_MULTI_CUES = (("interview", "with"), ("hosted", "by"))
_ANY_CASE_CUES = frozenset({"guest", "guests", "host", "hosts", "ft", "feat", "featuring"})
_NOT_NAME_WORDS = frozenset(
    {
        "and",
        "with",
        "interview",
        "guest",
        "guests",
        "host",
        "hosts",
        "hosted",
        "ft",
        "feat",
        "featuring",
    }
)
_TITLES = frozenset({"Dr", "Mr", "Mrs", "Ms", "Prof"})
_BEFORE_INTERVIEW_STOP_WORDS = frozenset(
    {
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
    }
)
_PERIOD_GAP = re.compile(r"\.[ \t]*")


def name_speakers(words: Sequence[Word], names: Sequence[str]) -> list[Word]:
    """Replace speaker labels with names, or "Speaker N", by order of first speaking.

    An empty name means that speaker was skipped.
    """
    numbers: dict[str, int] = {}
    result: list[Word] = []
    for word in words:
        if word.speaker is None:
            result.append(replace(word))
            continue
        number = numbers.setdefault(word.speaker, len(numbers) + 1)
        name = names[number - 1].strip() if number <= len(names) else ""
        result.append(replace(word, speaker=name or f"Speaker {number}"))
    return result


def _is_capitalized(word: str) -> bool:
    return word[0].isupper()


def _is_name_word(word: str) -> bool:
    return _is_capitalized(word) and word.lower() not in _NOT_NAME_WORDS


def _cue_length(line: str, tokens: list[re.Match[str]], index: int) -> int:
    word = tokens[index].group()
    lowered = word.lower()
    for first, second in _MULTI_CUES:
        if (
            lowered == first
            and index + 1 < len(tokens)
            and tokens[index + 1].group().lower() == second
        ):
            gap = line[tokens[index].end() : tokens[index + 1].start()]
            if gap.isspace():
                return 2
    if word == "with" or lowered in _ANY_CASE_CUES:
        return 1
    return 0


def _name_item(line: str, tokens: list[re.Match[str]], index: int) -> tuple[str, bool, int] | None:
    """Return the word as written, whether it is an initial, and where it ends."""
    if index >= len(tokens):
        return None
    token = tokens[index]
    word = token.group()
    if not _is_name_word(word):
        return None
    end = token.end()
    if word in _TITLES:
        if line[end : end + 1] == ".":
            return word + ".", False, end + 1
        return word, False, end
    if len(word) == 1 and word.isupper() and line[end : end + 1] == ".":
        return word + ".", True, end + 1
    return word, False, end


def _parse_name(line: str, tokens: list[re.Match[str]], start: int) -> tuple[list[str], int] | None:
    first = _name_item(line, tokens, start)
    if first is None:
        return None
    words: list[str] = []
    parts: list[str] = []
    initials: list[bool] = []
    title = tokens[start].group() in _TITLES
    index = start
    previous_end: int | None = None
    previous_initial = False
    if title:
        text, _, title_end = first
        words.append(text)
        parts.append(text)
        initials.append(False)
        index = start + 1
        if index >= len(tokens):
            return None
        gap = line[title_end : tokens[index].start()]
        if not gap.isspace():
            return None
        previous_end = title_end
        previous_initial = False
    while index < len(tokens):
        item = _name_item(line, tokens, index)
        if item is None:
            break
        text, is_initial, end = item
        gap = ""
        if previous_end is not None:
            gap = line[previous_end : tokens[index].start()]
            if not gap.isspace() and not (previous_initial and gap == ""):
                break
        words.append(text)
        initials.append(is_initial)
        if previous_initial and gap == "" and parts:
            parts[-1] += text
        else:
            parts.append(text)
        previous_end = end
        previous_initial = is_initial
        index += 1
    if not words or initials[-1]:
        return None
    if title:
        if len(words) - 1 not in (1, 2, 3):
            return None
    elif len(words) not in (2, 3):
        return None
    return parts, index


def _joins_name_words(line: str, tokens: list[re.Match[str]], index: int) -> bool:
    previous = tokens[index - 1].group()
    gap = line[tokens[index - 1].end() : tokens[index].start()]
    if gap.isspace():
        return True
    is_initial = len(previous) == 1 and previous.isupper()
    return (is_initial or previous in _TITLES) and _PERIOD_GAP.fullmatch(gap) is not None


def _name_before_interview(line: str, tokens: list[re.Match[str]], index: int) -> str | None:
    if index == 0:
        return None
    gap = line[tokens[index - 1].end() : tokens[index].start()]
    if not gap.isspace() or not _is_name_word(tokens[index - 1].group()):
        return None
    start = index - 1
    while start > 0:
        if not _is_name_word(tokens[start - 1].group()):
            break
        if not _joins_name_words(line, tokens, start):
            break
        start -= 1
    row = tokens[start:index]
    if any(token.group().lower() in _BEFORE_INTERVIEW_STOP_WORDS for token in row):
        return None
    if row[-1].group().lower().endswith(("'s", "’s")):
        return None
    parsed = _parse_name(line, tokens, start)
    if parsed is None or parsed[1] != index:
        return None
    return " ".join(parsed[0])


def _after_and(line: str, tokens: list[re.Match[str]], and_index: int) -> int | None:
    following = and_index + 1
    if following >= len(tokens):
        return None
    gap = line[tokens[and_index].end() : tokens[following].start()]
    return following if gap.isspace() else None


def _next_after_separator(line: str, tokens: list[re.Match[str]], last_index: int) -> int | None:
    next_index = last_index + 1
    if next_index >= len(tokens):
        return None
    gap = line[tokens[last_index].end() : tokens[next_index].start()]
    if re.fullmatch(r"\s*[,&]\s*", gap) or (
        gap.isspace() and tokens[next_index].group().lower() == "and"
    ):
        if tokens[next_index].group().lower() == "and":
            return _after_and(line, tokens, next_index)
        return next_index
    return None


def _parse_name_list(line: str, tokens: list[re.Match[str]], start: int) -> tuple[list[str], int]:
    names: list[str] = []
    parsed = _parse_name(line, tokens, start)
    if parsed is None:
        return names, start
    words, next_index = parsed
    names.append(" ".join(words))
    last_index = next_index - 1
    while True:
        following = _next_after_separator(line, tokens, last_index)
        if following is None:
            break
        parsed = _parse_name(line, tokens, following)
        if parsed is None:
            break
        words, next_index = parsed
        names.append(" ".join(words))
        last_index = next_index - 1
    return names, last_index + 1


def _names_in_text(text: str) -> list[str]:
    names: list[str] = []
    for line in text.splitlines():
        tokens = list(_WORD.finditer(line))
        index = 0
        while index < len(tokens):
            if tokens[index].group().lower() == "interview":
                before = _name_before_interview(line, tokens, index)
                if before is not None:
                    names.append(before)
            cue_length = _cue_length(line, tokens, index)
            if not cue_length:
                index += 1
                continue
            after_cue = index + cue_length
            if after_cue < len(tokens):
                cue_end = tokens[after_cue - 1].end()
                gap = line[cue_end : tokens[after_cue].start()]
                if _AFTER_CUE.fullmatch(gap):
                    found, next_index = _parse_name_list(line, tokens, after_cue)
                    if found:
                        names.extend(found)
                        index = next_index
                        continue
            index += cue_length
    return names


def _channel_name(channel: str) -> str | None:
    tokens = list(_WORD.finditer(channel))
    if len(tokens) != 2:
        return None
    if not all(_is_capitalized(token.group()) for token in tokens):
        return None
    if channel[: tokens[0].start()].strip() or channel[tokens[1].end() :].strip():
        return None
    if not channel[tokens[0].end() : tokens[1].start()].isspace():
        return None
    return f"{tokens[0].group()} {tokens[1].group()}"


def suggest_names(title: str, channel: str, description: str) -> list[str]:
    """Find likely speaker names in a video's details, without guessing who is who."""
    names: list[str] = []
    seen: set[str] = set()
    for text in (title, description):
        for name in _names_in_text(text):
            key = name.casefold()
            if key not in seen:
                seen.add(key)
                names.append(name)
    channel_name = _channel_name(channel)
    if channel_name is not None and channel_name.casefold() not in seen:
        names.append(channel_name)
    return names


def _stretches(spoken: Sequence[Word], speaker: str) -> list[list[Word]]:
    """Maximal runs of one speaker's words; another speaker ends a stretch."""
    stretches: list[list[Word]] = []
    current: list[Word] = []
    for word in spoken:
        if word.speaker == speaker:
            current.append(word)
        elif current:
            stretches.append(current)
            current = []
    if current:
        stretches.append(current)
    return stretches


def _best_stretch(spoken: Sequence[Word], speaker: str) -> list[Word]:
    """First stretch of at least 4 words, else the longest, earliest of ties."""
    stretches = _stretches(spoken, speaker)
    for stretch in stretches:
        if len(stretch) >= 4:
            return stretch
    best = stretches[0]
    for stretch in stretches[1:]:
        if len(stretch) > len(best):
            best = stretch
    return best


def _quote(stretch: Sequence[Word]) -> str:
    quote = " ".join(word.text for word in stretch[:12])
    return quote + ("..." if len(stretch) > 12 else "")


def ask_names(words: Sequence[Word], suggestions: Sequence[str]) -> list[str]:
    """Quote each speaker and ask who they are. Skipped speakers get an empty name."""
    spoken = [word for word in words if word.speaker is not None]
    speakers: list[str] = []
    for word in spoken:
        if word.speaker not in speakers:
            speakers.append(word.speaker)

    if suggestions:
        print(f"Names found: {', '.join(suggestions)}")
        choices = ", ".join(f"{number} = {name}" for number, name in enumerate(suggestions, 1))
        prompt = f"Name ({choices}, Enter to skip):"
    else:
        prompt = "Name (Enter to skip):"

    names: list[str] = []
    for number, speaker in enumerate(speakers, 1):
        stretch = _best_stretch(spoken, speaker)
        print(f'Speaker {number}, {format_timestamp(stretch[0].start)}: "{_quote(stretch)}"')
        while True:
            print(prompt)
            try:
                answer = input()
            except EOFError:
                names.extend([""] * (len(speakers) - len(names)))
                return names
            except KeyboardInterrupt:
                print("Remaining names skipped.")
                names.extend([""] * (len(speakers) - len(names)))
                return names
            stripped = answer.strip()
            if not stripped:
                names.append("")
                break
            if re.fullmatch(r"\d+", stripped):
                choice = int(stripped)
                if 1 <= choice <= len(suggestions):
                    names.append(suggestions[choice - 1])
                    break
                continue
            names.append(stripped)
            break
    return names
