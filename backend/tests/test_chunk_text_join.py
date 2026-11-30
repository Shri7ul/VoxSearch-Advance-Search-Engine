"""Offline regression tests for sentence/cue joining in chunk text."""
from __future__ import annotations

import uuid

from app.services.caption_indexing_service import (
    caption_transcript_to_aligned_sentences,
)
from app.transcripts.chunking import ChunkParentContext, chunk_sentences
from app.transcripts.contracts import (
    TranscriptInput,
    TranscriptSegmentInput,
    TranscriptSource,
)


def _parent() -> ChunkParentContext:
    return ChunkParentContext(
        video_id=uuid.uuid4(),
        transcript_asset_id=uuid.uuid4(),
        content_right_id=uuid.uuid4(),
    )


def _chunks(cues: list[tuple[float, float, str]]):
    parent = _parent()
    transcript = TranscriptInput(
        video_id=parent.video_id,
        content_right_id=parent.content_right_id,
        source_type=TranscriptSource.CREATOR_PROVIDED,
        language="en",
        segments=[TranscriptSegmentInput(start_time=s, end_time=e, text=t) for s, e, t in cues],
    )
    aligned = caption_transcript_to_aligned_sentences(transcript)
    return chunk_sentences(aligned, parent=parent)


def test_english_cue_boundary_gets_exactly_one_space():
    (chunk,) = _chunks(
        [
            (0.0, 4.0, "First cue sentence."),
            (4.5, 8.5, "Second cue sentence."),
        ]
    )
    assert chunk.text == "First cue sentence. Second cue sentence."
    assert "  " not in chunk.text
    assert chunk.text == chunk.text.strip()


def test_existing_boundary_whitespace_is_not_doubled():
    (chunk,) = _chunks(
        [
            (0.0, 4.0, "First cue sentence. "),
            (4.5, 8.5, " Second cue sentence."),
        ]
    )
    assert chunk.text == "First cue sentence. Second cue sentence."
    assert "  " not in chunk.text


def test_bengali_cue_boundary_is_unchanged_except_join_space():
    transcript = TranscriptInput(
        video_id=uuid.uuid4(),
        content_right_id=uuid.uuid4(),
        source_type=TranscriptSource.CREATOR_PROVIDED,
        language="bn",
        segments=[
            TranscriptSegmentInput(start_time=0.0, end_time=4.0, text="প্রথম বাক্য।"),
            TranscriptSegmentInput(start_time=4.5, end_time=8.5, text="দ্বিতীয় বাক্য।"),
        ],
    )
    aligned = caption_transcript_to_aligned_sentences(transcript)
    (chunk,) = chunk_sentences(aligned, parent=_parent())
    assert chunk.text == "প্রথম বাক্য। দ্বিতীয় বাক্য।"
    assert "  " not in chunk.text
    assert chunk.text == chunk.text.strip()
