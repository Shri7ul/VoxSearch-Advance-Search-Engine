"""Authorized caption acquisition -> transcript -> indexing bridge (Phase 1).

The Goal 38 adapter already returns a validated
:class:`~app.transcripts.contracts.TranscriptInput`. The Goal 42 automation
already consumes ``TranscriptInput`` PLUS sentence-level aligned objects. This
module is the missing, honest glue:

    YouTube caption adapter
      -> TranscriptInput (verbatim VTT cue text + cue windows)
      -> Goal 10 sentence segmentation
      -> Goal 12 AlignedSentence composition (SEGMENT_LEVEL, no fabricated words)
      -> Goal 42 IndexingAutomationService.run(...)

Timestamp policy
----------------
Caption cues are segment-level evidence. Sentences split out of one cue SHARE
that cue's window and are marked ``SEGMENT_LEVEL``; the code NEVER invents
word-level timings. The Goal 13 chunker therefore records
``coarse_timestamp_precision`` for these chunks, exactly as designed.

Failure policy
--------------
* Missing/inaccessible captions return a ``captions_unavailable`` outcome.
* Malformed captions, conversion failures, and domain indexing failures return
  a ``failed`` outcome with a closed reason label.
* Database/infrastructure exceptions are NOT swallowed; they propagate.
* ``indexed`` is returned ONLY after ``IndexingAutomationService.run`` returns a
  matching persisted count.
"""
from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from app.services.youtube_credentials import CredentialTokens
from app.transcripts.contracts import TranscriptInput
from app.transcripts.sentence_segmentation import (
    SentenceSegmentationInput,
    segment_sentences,
)
from app.transcripts.sentence_timestamps import (
    AlignedSentence,
    derive_aligned_sentences,
)
from app.workers.indexing import IndexingAutomationError, IndexingResult
from app.youtube.transcript_adapter import (
    CaptionUnavailableError,
    InvalidTranscriptResponseError,
    TranscriptAdapterError,
    YouTubeTranscriptAdapter,
)

INDEXED_STATUS = "indexed"
ALREADY_INDEXED_STATUS = "already_indexed"
CAPTIONS_UNAVAILABLE_STATUS = "captions_unavailable"
FAILED_STATUS = "failed"

REASON_NO_READY_TRACK = "no_ready_caption_track"
REASON_INVALID_CAPTION_CONTENT = "invalid_caption_content"
REASON_CAPTION_ACQUISITION_FAILED = "caption_acquisition_failed"
REASON_TRANSCRIPT_CONVERSION_FAILED = "transcript_conversion_failed"
REASON_INDEXING_FAILED = "indexing_failed"
REASON_EXISTING_INDEX = "existing_index"


class CaptionIndexingError(RuntimeError):
    """Base class for credential-free caption-to-indexing failures."""


class InvalidCaptionIndexingInputError(CaptionIndexingError, ValueError):
    """The caption transcript cannot be converted into aligned sentences."""


@dataclass(frozen=True)
class CaptionIndexingOutcome:
    """Honest, token-free outcome of one caption indexing attempt."""

    status: str
    youtube_video_id: str
    video_id: uuid.UUID
    asset_id: str | None = None
    chunk_count: int = 0
    persisted_count: int = 0
    reason: str | None = None

    @property
    def indexed(self) -> bool:
        return self.status == INDEXED_STATUS


@runtime_checkable
class TranscriptAdapterBoundary(Protocol):
    def fetch_transcript(
        self,
        *,
        youtube_video_id: str,
        video_id: uuid.UUID,
        content_right_id: uuid.UUID,
        language: str | None = None,
    ) -> TranscriptInput: ...


def caption_transcript_to_aligned_sentences(
    transcript: TranscriptInput,
) -> tuple[AlignedSentence, ...]:
    """Split caption cues into sentences WITHOUT fabricating exact timing.

    Every returned sentence is ``SEGMENT_LEVEL`` and carries no aligned words.
    Raises :class:`InvalidCaptionIndexingInputError` when nothing usable remains.
    """
    if not isinstance(transcript, TranscriptInput):
        raise InvalidCaptionIndexingInputError(
            "caption transcript must be a TranscriptInput"
        )
    aligned: list[AlignedSentence] = []
    for index, segment in enumerate(transcript.segments):
        sentences = segment_sentences(
            SentenceSegmentationInput(
                source_text=segment.text,
                source_segment_ref=f"{transcript.video_id}:{index}",
                start_seconds=segment.start_time,
                end_seconds=segment.end_time,
                language=transcript.language,
            )
        )
        aligned.extend(derive_aligned_sentences(sentences, (), ()))
    if not aligned:
        raise InvalidCaptionIndexingInputError(
            "caption transcript produced no sentences"
        )
    return tuple(aligned)


def build_transcript_adapter(
    tokens: CredentialTokens,
    *,
    transport: Any = None,
    timeout_seconds: float = 10.0,
) -> YouTubeTranscriptAdapter:
    """Build the real caption adapter from decrypted credential tokens."""
    return YouTubeTranscriptAdapter(
        access_token=tokens.access_token,
        granted_scopes=tokens.scopes,
        transport=transport,
        timeout_seconds=timeout_seconds,
    )


class CaptionIndexingService:
    """Run caption acquisition and the real indexing pipeline in order."""

    def __init__(
        self,
        *,
        adapter: TranscriptAdapterBoundary,
        indexing: Any,
        converter: Callable[
            [TranscriptInput], tuple[AlignedSentence, ...]
        ] = caption_transcript_to_aligned_sentences,
        already_indexed: Callable[[uuid.UUID], bool] | None = None,
    ) -> None:
        if not isinstance(adapter, TranscriptAdapterBoundary):
            raise InvalidCaptionIndexingInputError(
                "adapter must implement fetch_transcript"
            )
        if not callable(getattr(indexing, "run", None)):
            raise InvalidCaptionIndexingInputError(
                "indexing must expose a run(...) method"
            )
        if not callable(converter):
            raise InvalidCaptionIndexingInputError("converter must be callable")
        if already_indexed is not None and not callable(already_indexed):
            raise InvalidCaptionIndexingInputError(
                "already_indexed must be callable"
            )
        self._adapter = adapter
        self._indexing = indexing
        self._converter = converter
        self._already_indexed = already_indexed

    def index_video(
        self,
        *,
        youtube_video_id: str,
        video_id: uuid.UUID,
        content_right_id: uuid.UUID,
        language: str | None = None,
    ) -> CaptionIndexingOutcome:
        """Acquire captions, convert them, and run the indexing automation."""
        if not isinstance(video_id, uuid.UUID) or not isinstance(
            content_right_id, uuid.UUID
        ):
            raise InvalidCaptionIndexingInputError(
                "video_id and content_right_id must be UUIDs"
            )
        if self._already_indexed is not None and self._already_indexed(video_id):
            return CaptionIndexingOutcome(
                status=ALREADY_INDEXED_STATUS,
                youtube_video_id=youtube_video_id,
                video_id=video_id,
                reason=REASON_EXISTING_INDEX,
            )
        try:
            transcript = self._adapter.fetch_transcript(
                youtube_video_id=youtube_video_id,
                video_id=video_id,
                content_right_id=content_right_id,
                language=language,
            )
        except CaptionUnavailableError:
            return CaptionIndexingOutcome(
                status=CAPTIONS_UNAVAILABLE_STATUS,
                youtube_video_id=youtube_video_id,
                video_id=video_id,
                reason=REASON_NO_READY_TRACK,
            )
        except InvalidTranscriptResponseError:
            return CaptionIndexingOutcome(
                status=FAILED_STATUS,
                youtube_video_id=youtube_video_id,
                video_id=video_id,
                reason=REASON_INVALID_CAPTION_CONTENT,
            )
        except TranscriptAdapterError:
            return CaptionIndexingOutcome(
                status=FAILED_STATUS,
                youtube_video_id=youtube_video_id,
                video_id=video_id,
                reason=REASON_CAPTION_ACQUISITION_FAILED,
            )
        try:
            aligned = self._converter(transcript)
        except (InvalidCaptionIndexingInputError, ValueError):
            return CaptionIndexingOutcome(
                status=FAILED_STATUS,
                youtube_video_id=youtube_video_id,
                video_id=video_id,
                reason=REASON_TRANSCRIPT_CONVERSION_FAILED,
            )
        try:
            result = self._indexing.run(transcript, aligned)
        except IndexingAutomationError:
            return CaptionIndexingOutcome(
                status=FAILED_STATUS,
                youtube_video_id=youtube_video_id,
                video_id=video_id,
                reason=REASON_INDEXING_FAILED,
            )
        if not isinstance(result, IndexingResult):
            return CaptionIndexingOutcome(
                status=FAILED_STATUS,
                youtube_video_id=youtube_video_id,
                video_id=video_id,
                reason=REASON_INDEXING_FAILED,
            )
        if result.persisted_count != result.chunk_count:
            # The automation reported fewer persisted rows than chunks. Reporting
            # ``indexed`` here would be dishonest: the index is incomplete.
            return CaptionIndexingOutcome(
                status=FAILED_STATUS,
                youtube_video_id=youtube_video_id,
                video_id=video_id,
                asset_id=result.asset_id,
                chunk_count=result.chunk_count,
                persisted_count=result.persisted_count,
                reason=REASON_INDEXING_FAILED,
            )
        return CaptionIndexingOutcome(
            status=INDEXED_STATUS,
            youtube_video_id=youtube_video_id,
            video_id=video_id,
            asset_id=result.asset_id,
            chunk_count=result.chunk_count,
            persisted_count=result.persisted_count,
        )


__all__ = [
    "ALREADY_INDEXED_STATUS",
    "CAPTIONS_UNAVAILABLE_STATUS",
    "CaptionIndexingError",
    "CaptionIndexingOutcome",
    "CaptionIndexingService",
    "FAILED_STATUS",
    "INDEXED_STATUS",
    "InvalidCaptionIndexingInputError",
    "REASON_CAPTION_ACQUISITION_FAILED",
    "REASON_EXISTING_INDEX",
    "REASON_INDEXING_FAILED",
    "REASON_INVALID_CAPTION_CONTENT",
    "REASON_NO_READY_TRACK",
    "REASON_TRANSCRIPT_CONVERSION_FAILED",
    "TranscriptAdapterBoundary",
    "build_transcript_adapter",
    "caption_transcript_to_aligned_sentences",
]
