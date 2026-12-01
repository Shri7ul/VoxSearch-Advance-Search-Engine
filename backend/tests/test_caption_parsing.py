"""Offline tests for robust VTT/SRT caption parsing (M5b)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from app.captions import (
    CaptionParseError,
    load_caption_file,
    parse_srt_result,
    parse_vtt_result,
)
from app.youtube.transcript_adapter import parse_vtt

FIXTURES = Path(__file__).parent / "fixtures" / "captions"
DEMO = Path(__file__).parents[1] / "scripts" / "demo_data"
DEMO_HASHES = {
    "DEMOvid0001.vtt": ("e558d4c571070dc31c3da176931ae20000ed64e967106bb4db66f0a438002cbb", 53),
    "DEMOvid0002.vtt": ("c37294717b944c866c046aab7a2be75e1ffbaf0dadef7cf9998d4e01c083849b", 54),
    "DEMOvid0003.vtt": ("aa0ed80e6b39da9b797d6403f4c7e5482439cff47500fd4ecfc4de0b26e2b9f3", 59),
    "DEMOvid0004.vtt": ("abdd79679205dc34704dcc0eaf551cd5337c57b6529b7d596dd6a7e55b817312", 57),
    "DEMOvid0005.vtt": ("6a1b855fcc9fd2bba19a4ff8da7f2f84ba29d4db6f6aa13957149cffd8a4769b", 57),
    "DEMOvid0006.vtt": ("e9bf4f897c6561808c5cab644efbf8279bc38237a50670831e7e382260ab7069", 62),
    "DEMOvid0007.vtt": ("585d0fe9c74575261ca4f4f111c54242aed924b94b07a7dfc7206df6dbe3f9da", 27),
}


def test_demo_files_are_byte_for_byte_equivalent_to_old_parser():
    for name, (expected_hash, expected_count) in DEMO_HASHES.items():
        text = (DEMO / name).read_text(encoding="utf-8")
        old = parse_vtt(text)
        new = parse_vtt_result(text).segments
        digest = hashlib.sha256("\x00".join(seg.text for seg in new).encode()).hexdigest()
        assert len(new) == len(old) == expected_count
        assert digest == expected_hash
        assert [(round(s.start_time, 3), round(s.end_time, 3)) for s in new] == [
            (round(s.start_time, 3), round(s.end_time, 3)) for s in old
        ]


def test_rolling_captions_merge_and_drop_sound_markers():
    result = load_caption_file(FIXTURES / "auto_rolling.vtt")
    report = result.report
    assert report.merged_rolling_lines == 2
    assert report.dropped_sound_only == 1
    assert report.tags_stripped > 0
    assert all(not seg.text.startswith("We begin with a simple example today and") for seg in result.segments)
    assert "and add one detail" in " ".join(seg.text for seg in result.segments)


def test_studio_cue_settings_and_sound_markers():
    result = load_caption_file(FIXTURES / "studio_clean.vtt")
    assert result.report.cues_seen == 5
    assert result.report.cues_kept == 4
    assert result.report.dropped_sound_only == 1
    assert result.segments[0].start_time == 0.0


def test_bom_crlf_and_bengali_are_preserved():
    result = load_caption_file(FIXTURES / "bom_crlf.vtt")
    assert result.report.cues_kept == 2
    assert any("নিউরাল" in seg.text for seg in result.segments)


def test_metadata_blocks_are_ignored():
    result = load_caption_file(FIXTURES / "blocks.vtt")
    assert result.report.cues_seen == 2
    assert result.report.cues_kept == 2


def test_speaker_tags_entities_and_real_brackets():
    result = load_caption_file(FIXTURES / "speaker_entities.vtt")
    assert result.report.tags_stripped >= 4
    assert result.report.entities_decoded >= 2
    assert result.report.dropped_sound_only == 0
    assert "and then a real spoken clause follows" in result.segments[-1].text


def test_srt_with_bom_crlf_and_tags():
    result = load_caption_file(FIXTURES / "sample.srt")
    assert result.report.cues_seen == 3
    assert result.report.cues_kept == 2
    assert result.report.dropped_sound_only == 1
    assert result.report.tags_stripped > 0
    assert result.segments[0].start_time == pytest.approx(1.0)


def test_hard_failures():
    with pytest.raises(CaptionParseError):
        parse_vtt_result("WEBVTT\n\nNOT A CUE\n")
    with pytest.raises(CaptionParseError):
        parse_vtt_result(
            "WEBVTT\n\n" + "".join(
                f"00:00:0{i}.500 --> 00:00:0{i}.000\nbad\n\n" for i in range(5)
            )
        )


def test_loader_rejects_unknown_format(tmp_path):
    path = tmp_path / "captions.txt"
    path.write_text("plain text", encoding="utf-8")
    with pytest.raises(CaptionParseError):
        load_caption_file(path)
