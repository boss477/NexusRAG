from pathlib import Path

import pytest

from app.ingestion import TranscriptSegment, WhisperTranscriber, load_media, window_segments
from app.ingestion.media import MediaError
from app.ingestion.ocr import OCRBlock
from app.schemas.documents import Modality

SEGMENTS = [
    TranscriptSegment(0.0, 20.0, "Welcome to the all-hands."),
    TranscriptSegment(20.0, 50.0, "Refunds above 500 USD now need the finance lead."),
    TranscriptSegment(70.0, 90.0, "Next, the Qdrant migration."),
]


class FakeTranscriber:
    name = "fake-whisper"

    def transcribe(self, path):
        return SEGMENTS


def test_window_segments_merges_within_time_and_size() -> None:
    windows = window_segments(SEGMENTS, window_seconds=60)
    assert [(w.start, w.end) for w in windows] == [(0.0, 50.0), (70.0, 90.0)]
    assert window_segments(SEGMENTS, window_seconds=60, max_chars=30)[0].end == 20.0
    with pytest.raises(ValueError):
        window_segments(SEGMENTS, window_seconds=0)


def test_audio_chunks_carry_timestamps(tmp_path: Path) -> None:
    audio = tmp_path / "allhands.mp3"
    audio.write_bytes(b"ID3 fake")
    document, chunks = load_media(audio, FakeTranscriber())
    assert document.modality is Modality.AUDIO
    assert [(c.citation.start_second, c.citation.end_second) for c in chunks] == [(0.0, 50.0), (70.0, 90.0)]
    assert chunks[0].metadata == {"block": "transcript", "transcriber": "fake-whisper"}


class FakeSampler:
    def sample(self, path, every_seconds):
        return [(0.0, "frame0"), (10.0, "frame1"), (20.0, "frame2")]


class FakeFrameOCR:
    name = "fake-ocr"

    def parse(self, images):
        assert images == ["frame0", "frame1", "frame2"]
        return [
            OCRBlock("Q3 refund volume up 4%", 2, "title"),
            OCRBlock("Q3 refund volume up 4%", 3, "title"),
            OCRBlock("| Region | Refunds |", 3, "table"),
        ]


def test_video_adds_deduplicated_frame_ocr_chunks(tmp_path: Path) -> None:
    video = tmp_path / "allhands.mp4"
    video.write_bytes(b"fake mp4")
    _, chunks = load_media(video, FakeTranscriber(), frame_sampler=FakeSampler(), frame_ocr=FakeFrameOCR())
    frames = [c for c in chunks if "frame_second" in c.metadata]
    assert [(c.text, c.citation.start_second) for c in frames] == [
        ("Q3 refund volume up 4%", 10.0), ("| Region | Refunds |", 20.0),
    ]
    assert all(c.modality is Modality.VIDEO for c in chunks)
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))


def test_media_validation_and_whisper_wrapper(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        load_media(tmp_path / "notes.txt", FakeTranscriber())
    with pytest.raises(FileNotFoundError):
        load_media(tmp_path / "missing.wav", FakeTranscriber())

    class Model:
        def transcribe(self, path, language=None):
            return {"segments": [{"start": 1, "end": 2.5, "text": " hello "}, {"start": 3, "end": 4, "text": " "}]}

    assert WhisperTranscriber(model=Model()).transcribe(Path("a.wav")) == [TranscriptSegment(1.0, 2.5, "hello")]

    class Broken:
        def transcribe(self, path, language=None):
            raise RuntimeError("ffmpeg missing")

    with pytest.raises(MediaError):
        WhisperTranscriber(model=Broken()).transcribe(Path("a.wav"))
