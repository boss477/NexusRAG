"""Document ingestion adapters."""

from app.ingestion.hierarchy import ParentStore, contextualize, split_parent_child
from app.ingestion.loaders import load_document
from app.ingestion.media import (
    OpenCVFrameSampler,
    TranscriptSegment,
    WhisperTranscriber,
    load_media,
    window_segments,
)
from app.ingestion.ocr import (
    OCRBlock,
    OCRError,
    UnlimitedOCREngine,
    load_with_ocr,
    parse_ocr_markdown,
)

__all__ = [
    "OCRBlock",
    "OCRError",
    "OpenCVFrameSampler",
    "ParentStore",
    "TranscriptSegment",
    "UnlimitedOCREngine",
    "WhisperTranscriber",
    "contextualize",
    "load_document",
    "load_media",
    "load_with_ocr",
    "parse_ocr_markdown",
    "split_parent_child",
    "window_segments",
]
