"""Audio and video ingestion: Whisper transcripts with timestamps, and OCR of sampled frames.

Transcript segments are merged into windows of about ``window_seconds`` and become chunks with
``start_second`` and ``end_second`` citations, so an answer can point at "00:12:30-00:13:30" in a
recording. For video, frames sampled every ``every_seconds`` can be sent through any OCR engine
(Day 22), which catches slides and on-screen text that the audio never says. Everything goes
through the same ``DocumentChunk`` contract as text, so indexing and retrieval need no changes.

Whisper (``openai-whisper``) and OpenCV are optional; tests inject fakes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from app.ingestion.loaders import _checksum
from app.ingestion.ocr import OCREngine, OCRError
from app.schemas.documents import CitationLocation, Document, DocumentChunk, Modality

AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}


class MediaError(RuntimeError):
    """Transcription or frame sampling failed or is not installed."""


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str


class Transcriber(Protocol):
    name: str

    def transcribe(self, path: Path) -> list[TranscriptSegment]: ...


class WhisperTranscriber:
    """Lazy ``openai-whisper`` wrapper; ``model.transcribe`` returns timestamped segments."""

    name = "whisper"

    def __init__(self, model_name: str = "small", *, model: Any = None, language: str | None = None) -> None:
        self.model_name = model_name
        self.language = language
        self._model = model

    def transcribe(self, path: Path) -> list[TranscriptSegment]:
        if self._model is None:
            try:
                import whisper
            except ImportError as exc:
                raise MediaError("Install the media extra to use Whisper") from exc
            self._model = whisper.load_model(self.model_name)
        try:
            result = self._model.transcribe(str(path), language=self.language)
        except Exception as exc:
            raise MediaError(f"Whisper failed: {exc}") from exc
        return [
            TranscriptSegment(float(s["start"]), float(s["end"]), str(s["text"]).strip())
            for s in result.get("segments", [])
            if str(s.get("text", "")).strip()
        ]


class FrameSampler(Protocol):
    def sample(self, path: Path, every_seconds: float) -> list[tuple[float, Any]]: ...


class OpenCVFrameSampler:
    """Grab one frame every ``every_seconds`` with OpenCV; frames are RGB arrays."""

    def sample(self, path: Path, every_seconds: float) -> list[tuple[float, Any]]:
        try:
            import cv2
        except ImportError as exc:
            raise MediaError("Install the media extra to sample video frames") from exc
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise MediaError(f"cannot open {path.name}")
        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, round(fps * every_seconds))
        frames, index = [], 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % step == 0:
                frames.append((index / fps, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            index += 1
        capture.release()
        return frames


def window_segments(
    segments: Sequence[TranscriptSegment], *, window_seconds: float = 60.0, max_chars: int = 1200
) -> list[TranscriptSegment]:
    """Merge consecutive segments until a window would pass the time or size limit."""
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")
    windows: list[TranscriptSegment] = []
    for seg in segments:
        if windows:
            last = windows[-1]
            merged = f"{last.text} {seg.text}"
            if seg.end - last.start <= window_seconds and len(merged) <= max_chars:
                windows[-1] = TranscriptSegment(last.start, seg.end, merged)
                continue
        windows.append(seg)
    return windows


def load_media(
    path: str | Path,
    transcriber: Transcriber,
    *,
    frame_sampler: FrameSampler | None = None,
    frame_ocr: OCREngine | None = None,
    every_seconds: float = 10.0,
    window_seconds: float = 60.0,
) -> tuple[Document, list[DocumentChunk]]:
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix not in AUDIO_EXTENSIONS | VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported media extension: {suffix or '<none>'}")
    if not file_path.is_file():
        raise FileNotFoundError(file_path)
    modality = Modality.AUDIO if suffix in AUDIO_EXTENSIONS else Modality.VIDEO
    document = Document(
        source=file_path.name, title=file_path.stem, modality=modality, checksum=_checksum(file_path)
    )
    chunks: list[DocumentChunk] = []
    for window in window_segments(transcriber.transcribe(file_path), window_seconds=window_seconds):
        chunks.append(
            DocumentChunk(
                document_id=document.document_id, text=window.text, source=document.source,
                modality=modality, ordinal=len(chunks),
                citation=CitationLocation(start_second=window.start, end_second=window.end),
                metadata={"block": "transcript", "transcriber": transcriber.name},
            )
        )
    if modality is Modality.VIDEO and frame_sampler is not None and frame_ocr is not None:
        frames = frame_sampler.sample(file_path, every_seconds)
        try:
            blocks = frame_ocr.parse([image for _, image in frames])
        except OCRError:
            blocks = []
        seen: set[str] = set()
        for block in blocks:
            if block.page > len(frames) or block.text in seen:
                continue  # a slide that stays on screen is indexed once, at its first frame
            seen.add(block.text)
            second = frames[block.page - 1][0]
            chunks.append(
                DocumentChunk(
                    document_id=document.document_id, text=block.text, source=document.source,
                    modality=modality, ordinal=len(chunks),
                    citation=CitationLocation(start_second=second, end_second=second, bbox=block.bbox),
                    metadata={"block": block.kind, "frame_second": f"{second:.1f}", "ocr": frame_ocr.name},
                )
            )
    return document, chunks
