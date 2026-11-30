"""Phase 1 tests: caption acquisition -> aligned sentences -> indexing bridge.

The adapter and indexing automation are replaced with small fakes, but the
Goal 10 segmentation, Goal 12 alignment composition, and Phase 1 conversion are
the real implementations. This proves the wiring without inventing word-level
timings.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from app.services.caption_indexing_service import (
    ALREADY_INDEXED_STATUS,
    CAPTIONS_UNAVAILABLE_STATUS,
    FAILED_STATUS,
    INDEXED_STATUS,
    REASON_CAPTION_ACQUISITION_FAILED,
    REASON_EXISTING_INDEX,
    REASON_INDEXING_FAILED,
    REASON_INVALID_CAPTION_CONTENT,
    REASON_NO_READY_TRACK,
    REASON_TRANSCRIPT_CONVERSION_FAILED,
    CaptionIndexingService,
    InvalidCaptionIndexingInputError,
    build_transcript_adapter,
    caption_transcript_to_aligned_sentences,
)
from app.services.youtube_credentials import CredentialTokens
from app.transcripts.contracts import (
    TranscriptInput,
    TranscriptSegmentInput,
    TranscriptSource,
)
from app.transcripts.sentence_segmentation import TimestampPrecision
from app.workers.indexing import IndexingAutomationError, IndexingResult
from app.youtube.oauth import YOUTUBE_FORCE_SSL_SCOPE, YOUTUBE_OAUTH_SCOPES
from app.youtube.transcript_adapter import (
    CaptionUnavailableError,
    InvalidTranscriptResponseError,
    TranscriptAdapterError,
    YouTubeTranscriptAdapter,
)

VIDEO_ID = uuid.uuid4()
RIGHT_ID = uuid.uuid4()
YOUTUBE_VIDEO_ID = "dQw4w9WgXcQ"


def _transcript() -> TranscriptInput:
    return TranscriptInput(
        video_id=VIDEO_ID,
        content_right_id=RIGHT_ID,
        source_type=TranscriptSource.CREATOR_PROVIDED,
        language="en",
        segments=[
            TranscriptSegmentInput(
                start_time=0.0,
                end_time=5.0,
                text="Hello world. How are you?",
            ),
            TranscriptSegmentInput(
                start_time=5.0,
                end_time=9.0,
                text="This is a test.",
            ),
        ],
    )


class _Adapter:
    def __init__(self, transcript=None, error=None):
        self.transcript = transcript or _transcript()
        self.error = error
        self.calls: list[dict] = []

    def fetch_transcript(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.transcript


class _Indexing:
    def __init__(self, result=None, error=None):
        self.result = result or IndexingResult(
            asset_id=str(uuid.uuid4()),
            video_id=str(VIDEO_ID),
            chunk_count=3,
            persisted_count=3,
            model_id="test-model",
        )
        self.error = error
        self.calls: list[tuple] = []

    def run(self, transcript, aligned):
        self.calls.append((transcript, aligned))
        if self.error is not None:
            raise self.error
        return self.result


def _service(*, adapter=None, indexing=None, converter=None, already_indexed=None):
    return CaptionIndexingService(
        adapter=adapter or _Adapter(),
        indexing=indexing or _Indexing(),
        converter=converter or caption_transcript_to_aligned_sentences,
        already_indexed=already_indexed,
    )


# --- conversion ------------------------------------------------------------

def test_conversion_splits_cues_without_inventing_word_timing() -> None:
    aligned = caption_transcript_to_aligned_sentences(_transcript())
    assert len(aligned) == 3
    for item in aligned:
        assert item.precision is TimestampPrecision.SEGMENT_LEVEL
        assert item.exact_start_ms is None
        assert item.exact_end_ms is None
        assert item.word_count == 0


def test_conversion_requires_a_real_transcript() -> None:
    with pytest.raises(InvalidCaptionIndexingInputError):
        caption_transcript_to_aligned_sentences("not-a-transcript")  # type: ignore[arg-type]


def test_conversion_rejects_text_that_produces_no_sentences(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.services.caption_indexing_service.segment_sentences",
        lambda _input: [],
    )
    with pytest.raises(InvalidCaptionIndexingInputError):
        caption_transcript_to_aligned_sentences(_transcript())


# --- full pipeline ---------------------------------------------------------

def test_index_video_runs_the_real_converter_and_indexing() -> None:
    adapter = _Adapter()
    indexing = _Indexing()
    outcome = _service(adapter=adapter, indexing=indexing).index_video(
        youtube_video_id=YOUTUBE_VIDEO_ID,
        video_id=VIDEO_ID,
        content_right_id=RIGHT_ID,
        language="en",
    )
    assert outcome.status == INDEXED_STATUS
    assert outcome.indexed is True
    assert outcome.chunk_count == 3
    assert outcome.persisted_count == 3
    assert adapter.calls == [
        {
            "youtube_video_id": YOUTUBE_VIDEO_ID,
            "video_id": VIDEO_ID,
            "content_right_id": RIGHT_ID,
            "language": "en",
        }
    ]
    assert len(indexing.calls) == 1
    transcript, aligned = indexing.calls[0]
    assert transcript.video_id == VIDEO_ID
    assert len(aligned) == 3
    assert all(
        item.precision is TimestampPrecision.SEGMENT_LEVEL for item in aligned
    )
    assert all(item.exact_start_ms is None for item in aligned)


def test_already_indexed_short_circuits_acquisition() -> None:
    adapter = _Adapter()
    outcome = _service(
        adapter=adapter, already_indexed=lambda video_id: True
    ).index_video(
        youtube_video_id=YOUTUBE_VIDEO_ID,
        video_id=VIDEO_ID,
        content_right_id=RIGHT_ID,
    )
    assert outcome.status == ALREADY_INDEXED_STATUS
    assert outcome.reason == REASON_EXISTING_INDEX
    assert adapter.calls == []


def test_unavailable_captions_are_reported_honestly() -> None:
    outcome = _service(
        adapter=_Adapter(error=CaptionUnavailableError("none"))
    ).index_video(
        youtube_video_id=YOUTUBE_VIDEO_ID,
        video_id=VIDEO_ID,
        content_right_id=RIGHT_ID,
    )
    assert outcome.status == CAPTIONS_UNAVAILABLE_STATUS
    assert outcome.reason == REASON_NO_READY_TRACK
    assert outcome.indexed is False


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (InvalidTranscriptResponseError("bad"), REASON_INVALID_CAPTION_CONTENT),
        (TranscriptAdapterError("down"), REASON_CAPTION_ACQUISITION_FAILED),
    ],
)
def test_acquisition_failures_are_labelled(error, reason) -> None:
    outcome = _service(adapter=_Adapter(error=error)).index_video(
        youtube_video_id=YOUTUBE_VIDEO_ID,
        video_id=VIDEO_ID,
        content_right_id=RIGHT_ID,
    )
    assert outcome.status == FAILED_STATUS
    assert outcome.reason == reason


def test_conversion_failure_is_labelled() -> None:
    def _converter(_transcript):
        raise ValueError("bad conversion")

    outcome = _service(converter=_converter).index_video(
        youtube_video_id=YOUTUBE_VIDEO_ID,
        video_id=VIDEO_ID,
        content_right_id=RIGHT_ID,
    )
    assert outcome.status == FAILED_STATUS
    assert outcome.reason == REASON_TRANSCRIPT_CONVERSION_FAILED


def test_indexing_failure_is_labelled() -> None:
    outcome = _service(
        indexing=_Indexing(error=IndexingAutomationError("boom"))
    ).index_video(
        youtube_video_id=YOUTUBE_VIDEO_ID,
        video_id=VIDEO_ID,
        content_right_id=RIGHT_ID,
    )
    assert outcome.status == FAILED_STATUS
    assert outcome.reason == REASON_INDEXING_FAILED


def test_unexpected_indexing_return_is_not_reported_as_indexed() -> None:
    outcome = _service(
        indexing=SimpleNamespace(run=lambda transcript, aligned: object())
    ).index_video(
        youtube_video_id=YOUTUBE_VIDEO_ID,
        video_id=VIDEO_ID,
        content_right_id=RIGHT_ID,
    )
    assert outcome.status == FAILED_STATUS
    assert outcome.reason == REASON_INDEXING_FAILED


def test_partial_persistence_is_not_reported_as_indexed() -> None:
    result = IndexingResult(
        asset_id=str(uuid.uuid4()),
        video_id=str(VIDEO_ID),
        chunk_count=4,
        persisted_count=2,
        model_id="test-model",
    )
    outcome = _service(indexing=_Indexing(result=result)).index_video(
        youtube_video_id=YOUTUBE_VIDEO_ID,
        video_id=VIDEO_ID,
        content_right_id=RIGHT_ID,
    )
    assert outcome.status == FAILED_STATUS
    assert outcome.reason == REASON_INDEXING_FAILED
    assert outcome.chunk_count == 4
    assert outcome.persisted_count == 2


def test_video_and_right_ids_must_be_uuids() -> None:
    with pytest.raises(InvalidCaptionIndexingInputError):
        _service().index_video(
            youtube_video_id=YOUTUBE_VIDEO_ID,
            video_id="not-a-uuid",  # type: ignore[arg-type]
            content_right_id=RIGHT_ID,
        )


# --- construction ----------------------------------------------------------

def test_invalid_collaborators_are_rejected() -> None:
    with pytest.raises(InvalidCaptionIndexingInputError):
        CaptionIndexingService(adapter=object(), indexing=_Indexing())  # type: ignore[arg-type]
    with pytest.raises(InvalidCaptionIndexingInputError):
        CaptionIndexingService(adapter=_Adapter(), indexing=object())  # type: ignore[arg-type]
    with pytest.raises(InvalidCaptionIndexingInputError):
        CaptionIndexingService(
            adapter=_Adapter(), indexing=_Indexing(), converter="nope"  # type: ignore[arg-type]
        )


# --- token -> adapter ------------------------------------------------------

def _credential_tokens(scopes=YOUTUBE_OAUTH_SCOPES) -> CredentialTokens:
    return CredentialTokens(
        access_token=SecretStr("ya29.access"),
        refresh_token=None,
        scopes=tuple(scopes.split()) if isinstance(scopes, str) else scopes,
        access_token_expires_at=datetime.now(timezone.utc),
        youtube_channel_id="UCabcdefghijklmnopqrstuv",
        channel_id=uuid.uuid4(),
    )


def test_build_transcript_adapter_uses_decrypted_tokens() -> None:
    adapter = build_transcript_adapter(_credential_tokens())
    assert isinstance(adapter, YouTubeTranscriptAdapter)


def test_build_transcript_adapter_requires_the_caption_scope() -> None:
    tokens = _credential_tokens(scopes=("https://www.googleapis.com/auth/youtube.readonly",))
    with pytest.raises(TranscriptAdapterError):
        build_transcript_adapter(tokens)


def test_force_ssl_scope_constant_is_the_required_scope() -> None:
    assert YOUTUBE_FORCE_SSL_SCOPE in YOUTUBE_OAUTH_SCOPES.split()
