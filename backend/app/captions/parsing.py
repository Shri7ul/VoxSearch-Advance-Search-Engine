"""Robust caption parsing for real-world VTT/SRT exports (M5b).

Pure, offline, no network. All cleanup is deterministic and reported as
counts only (never transcript text). Existing well-formed VTT files produce
exactly the same segments as the original parser.
"""
from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from app.transcripts.contracts import TranscriptSegmentInput

MAX_CAPTION_BYTES = 4_000_000
MAX_INVALID_ORDER_RATIO = 0.20

_VTT_TIMESTAMP = re.compile(
    r"^\s*(?:(\d{2,}):)?([0-5]\d):([0-5]\d)[.,](\d{3})\s*-->\s*"
    r"(?:(\d{2,}):)?([0-5]\d):([0-5]\d)[.,](\d{3})"
)
_SHORT_TIMESTAMP = re.compile(
    r"^\s*([0-5]?\d):([0-5]\d)[.,](\d{3})\s*-->\s*"
    r"([0-5]?\d):([0-5]\d)[.,](\d{3})"
)
_TAG = re.compile(r"<[^>]+>")
_BLOCK_START = re.compile(r"^\s*(NOTE|STYLE|REGION)\b", re.IGNORECASE)
_SOUND_ONLY = re.compile(
    r"^(?:\[[^\]]+\]|♪[^♪]*♪|♫[^♫]*♫|\([^)]+\))+$"
)


class CaptionParseError(ValueError):
    """Hard failure: no cues, wildly inconsistent timing, or oversized file."""


@dataclass(frozen=True)
class ParseReport:
    """Structured, text-free counters describing cosmetic cleanup."""

    cues_seen: int = 0
    cues_kept: int = 0
    dropped_empty: int = 0
    dropped_sound_only: int = 0
    dropped_zero_length: int = 0
    dropped_duplicate_repeat: int = 0
    merged_rolling_lines: int = 0
    corrected_order: int = 0
    tags_stripped: int = 0
    entities_decoded: int = 0
    unicode_normalized: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "cues_seen": self.cues_seen,
            "cues_kept": self.cues_kept,
            "dropped_empty": self.dropped_empty,
            "dropped_sound_only": self.dropped_sound_only,
            "dropped_zero_length": self.dropped_zero_length,
            "dropped_duplicate_repeat": self.dropped_duplicate_repeat,
            "merged_rolling_lines": self.merged_rolling_lines,
            "corrected_order": self.corrected_order,
            "tags_stripped": self.tags_stripped,
            "entities_decoded": self.entities_decoded,
            "unicode_normalized": self.unicode_normalized,
        }


@dataclass(frozen=True)
class CaptionParseResult:
    segments: tuple[TranscriptSegmentInput, ...]
    report: ParseReport


def _timestamp(line: str) -> tuple[float, float] | None:
    match = _VTT_TIMESTAMP.match(line)
    if match:
        oh, m1, s1, ms1, eh, m2, s2, ms2 = match.groups()
        start = (
            (int(oh) * 3600 if oh else 0)
            + int(m1) * 60 + int(s1) + int(ms1) / 1000.0
        )
        end = (
            (int(eh) * 3600 if eh else 0)
            + int(m2) * 60 + int(s2) + int(ms2) / 1000.0
        )
        return start, end
    short = _SHORT_TIMESTAMP.match(line)
    if short:
        m1, s1, ms1, m2, s2, ms2 = short.groups()
        return (
            int(m1) * 60 + int(s1) + int(ms1) / 1000.0,
            int(m2) * 60 + int(s2) + int(ms2) / 1000.0,
        )
    return None


@dataclass
class _Counts:
    dropped_empty: int = 0
    dropped_sound_only: int = 0
    dropped_zero_length: int = 0
    dropped_duplicate_repeat: int = 0
    merged_rolling_lines: int = 0
    corrected_order: int = 0
    tags_stripped: int = 0
    entities_decoded: int = 0
    unicode_normalized: int = 0
    seen: int = 0
    invalid_order: int = 0


def _clean(raw: str, counts: _Counts) -> str:
    stripped, n = _TAG.subn("", raw)
    counts.tags_stripped += n
    decoded = html.unescape(stripped)
    if decoded != stripped:
        counts.entities_decoded += 1
    normalized = unicodedata.normalize("NFC", decoded)
    if normalized != decoded:
        counts.unicode_normalized += 1
    return " ".join(normalized.split())


def _rolling_merge(
    previous: TranscriptSegmentInput | None,
    text: str,
    start: float,
    end: float,
    counts: _Counts,
) -> tuple[str, float, bool]:
    """Remove repeated tail/prefix text; return (text, start, keep_new)."""
    if previous is None:
        return text, start, True
    prev_words = previous.text.split()
    cur_words = text.split()
    if not prev_words or not cur_words:
        return text, start, True
    if cur_words == prev_words:
        counts.dropped_duplicate_repeat += 1
        return "", start, False
    for size in range(min(len(prev_words), len(cur_words)), 1, -1):
        if prev_words[-size:] == cur_words[:size]:
            counts.merged_rolling_lines += 1
            return " ".join(cur_words[size:]), previous.start_time, True
    return text, start, True


def _finalize(
    segments: list[TranscriptSegmentInput], counts: _Counts
) -> CaptionParseResult:
    seen = counts.seen
    invalid_ratio = counts.invalid_order / seen if seen else 1.0
    if seen == 0 or not segments:
        raise CaptionParseError("no usable cues found")
    if invalid_ratio > MAX_INVALID_ORDER_RATIO:
        raise CaptionParseError("too many cues have start after end")
    return CaptionParseResult(
        segments=tuple(segments),
        report=ParseReport(
            cues_seen=seen,
            cues_kept=len(segments),
            dropped_empty=counts.dropped_empty,
            dropped_sound_only=counts.dropped_sound_only,
            dropped_zero_length=counts.dropped_zero_length,
            dropped_duplicate_repeat=counts.dropped_duplicate_repeat,
            merged_rolling_lines=counts.merged_rolling_lines,
            corrected_order=counts.corrected_order,
            tags_stripped=counts.tags_stripped,
            entities_decoded=counts.entities_decoded,
            unicode_normalized=counts.unicode_normalized,
        ),
    )


def _parse_lines(lines: list[str]) -> CaptionParseResult:
    counts = _Counts()
    segments: list[TranscriptSegmentInput] = []
    index = 0
    in_block = False
    while index < len(lines):
        line = lines[index]
        if _BLOCK_START.match(line):
            in_block = True
            index += 1
            continue
        if in_block:
            if not line.strip():
                in_block = False
            index += 1
            continue
        times = _timestamp(line)
        if times is None:
            index += 1
            continue
        start, end = times
        counts.seen += 1
        if end <= start:
            counts.invalid_order += 1
            counts.dropped_zero_length += 1
            index += 1
            continue
        raw_lines: list[str] = []
        index += 1
        while index < len(lines) and lines[index].strip() and _timestamp(lines[index]) is None:
            raw_lines.append(lines[index])
            index += 1
        text = _clean("\n".join(raw_lines), counts)
        if not text:
            counts.dropped_empty += 1
            continue
        if _SOUND_ONLY.fullmatch(text):
            counts.dropped_sound_only += 1
            continue
        previous = segments[-1] if segments else None
        text, start, keep_new = _rolling_merge(previous, text, start, end, counts)
        if not keep_new or not text:
            if previous is not None:
                segments[-1] = TranscriptSegmentInput(
                    start_time=previous.start_time,
                    end_time=max(previous.end_time, end),
                    text=previous.text,
                )
            continue
        if previous is not None and start < previous.start_time:
            start = previous.start_time
            counts.corrected_order += 1
        if end <= start:
            counts.dropped_zero_length += 1
            continue
        # Clamp backward overlap without inventing new boundaries.
        if previous is not None and start < previous.end_time and start > previous.start_time:
            segments[-1] = TranscriptSegmentInput(
                start_time=previous.start_time,
                end_time=start,
                text=previous.text,
            )
        segments.append(
            TranscriptSegmentInput(start_time=start, end_time=end, text=text)
        )
    return _finalize(segments, counts)


def parse_vtt_result(text: str) -> CaptionParseResult:
    return _parse_lines(text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").split("\n"))


def parse_srt_result(text: str) -> CaptionParseResult:
    return _parse_lines(text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").split("\n"))


def load_caption_file(path: str | Path) -> CaptionParseResult:
    """Load a caption file by extension AND content sniff."""
    caption_path = Path(path)
    if not caption_path.is_file():
        raise CaptionParseError("caption file not found")
    if caption_path.stat().st_size > MAX_CAPTION_BYTES:
        raise CaptionParseError("caption file exceeds size limit")
    text = caption_path.read_bytes().decode("utf-8-sig")
    head = "\n".join(text.splitlines()[:5]).upper()
    has_vtt = "WEBVTT" in head
    has_srt = bool(_SHORT_TIMESTAMP.search(head)) or bool(
        re.search(r"^\s*\d+\s*$", text.splitlines()[0] if text.splitlines() else "", re.MULTILINE)
    )
    suffix = caption_path.suffix.lower()
    if suffix == ".vtt" and (has_vtt or has_srt):
        return parse_vtt_result(text)
    if suffix == ".srt" and has_srt:
        return parse_srt_result(text)
    if has_vtt:
        return parse_vtt_result(text)
    if has_srt:
        return parse_srt_result(text)
    raise CaptionParseError("unsupported caption format")


__all__ = [
    "CaptionParseError",
    "CaptionParseResult",
    "MAX_CAPTION_BYTES",
    "ParseReport",
    "load_caption_file",
    "parse_srt_result",
    "parse_vtt_result",
]
