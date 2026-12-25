"""OCR for scanned PDFs and images, with Unlimited-OCR as an optional GPU-backed engine.

Standard PDF text extraction stays the default. A page whose extracted text is shorter than
``min_text_chars`` is treated as scanned and sent to the OCR engine, and if OCR fails the
standard extraction is kept. OCR output is split into typed blocks (text, title, table,
formula) that become chunks with the page and, where the engine reports one, a bounding box.

Unlimited-OCR (``baidu/Unlimited-OCR-2`` on Hugging Face) is loaded through Transformers with
``trust_remote_code=True`` on a CUDA GPU. Its ``infer_multi`` call reads every page of a document
in one request and returns Markdown-like text with one ``<PAGE>`` marker per page. It reports no
bounding boxes, so blocks from it carry none; an engine that does can pass them through.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from pypdf import PdfReader

from app.ingestion.chunking import chunk_text
from app.ingestion.loaders import _checksum
from app.schemas.documents import CitationLocation, Document, DocumentChunk, Modality

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp"}
BLOCK_KINDS = ("text", "title", "table", "formula")


class OCRError(RuntimeError):
    """The OCR engine failed or is not installed."""


@dataclass(frozen=True)
class OCRBlock:
    text: str
    page: int
    kind: str = "text"
    bbox: tuple[float, float, float, float] | None = None

    def __post_init__(self) -> None:
        if self.kind not in BLOCK_KINDS:
            raise ValueError(f"kind must be one of {BLOCK_KINDS}")
        if self.page < 1:
            raise ValueError("page starts at 1")


def _kind(block: str) -> str:
    head = block.lstrip()
    if head.startswith("|") or head.lower().startswith("<table"):
        return "table"
    if head.startswith(("$$", "\\[")):
        return "formula"
    if head.startswith("#"):
        return "title"
    return "text"


def parse_ocr_markdown(text: str, *, first_page: int = 1) -> list[OCRBlock]:
    """Split OCR Markdown into typed blocks, one ``<PAGE>`` marker per page."""
    pages = text.split("<PAGE>")
    if pages and not pages[0].strip() and len(pages) > 1:
        pages = pages[1:]
    blocks = []
    for offset, page_text in enumerate(pages):
        for raw in re.split(r"\n\s*\n", page_text):
            if raw.strip():
                blocks.append(OCRBlock(raw.strip(), first_page + offset, _kind(raw)))
    return blocks


class OCREngine(Protocol):
    name: str

    def parse(self, images: Sequence[Any]) -> list[OCRBlock]:
        """OCR page images given in page order; pages are numbered from 1."""


class UnlimitedOCREngine:
    """Lazy wrapper around Unlimited-OCR's Transformers model."""

    name = "unlimited-ocr"

    def __init__(
        self,
        model_name: str = "baidu/Unlimited-OCR-2",
        *,
        output_path: str = "data/ocr",
        model: Any = None,
        tokenizer: Any = None,
    ) -> None:
        self.model_name = model_name
        self.output_path = output_path
        self._model, self._tokenizer = model, tokenizer

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise OCRError("Install the ocr extra to use Unlimited-OCR") from exc
        if not torch.cuda.is_available():
            raise OCRError("Unlimited-OCR needs a CUDA GPU")
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        self._model = (
            AutoModel.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                use_safetensors=True,
                torch_dtype=torch.bfloat16,
            )
            .eval()
            .cuda()
        )

    def parse(self, images: Sequence[Any]) -> list[OCRBlock]:
        if not images:
            return []
        self._load()
        try:
            text, _tokens = self._model.infer_multi(
                self._tokenizer,
                image_files=list(images),
                output_path=self.output_path,
                save_results=False,
            )
        except Exception as exc:
            raise OCRError(f"Unlimited-OCR failed: {exc}") from exc
        return parse_ocr_markdown(text)


def render_pdf_pages(path: Path, pages: Iterable[int], *, scale: float = 2.0) -> list[Any]:
    """Render 1-based PDF pages to PIL images with the optional ``pypdfium2`` package."""
    try:
        import pypdfium2
    except ImportError as exc:
        raise OCRError("Install the ocr extra to render scanned PDF pages") from exc
    pdf = pypdfium2.PdfDocument(str(path))
    return [pdf[page - 1].render(scale=scale).to_pil() for page in pages]


def _blocks_to_chunks(
    document: Document, blocks: Sequence[OCRBlock], engine: str, *, max_chars: int, start: int
) -> list[DocumentChunk]:
    chunks, ordinal = [], start
    for block in blocks:
        # Tables and formulas stay whole so a row or an equation is never cut in half.
        pieces = [block.text] if block.kind in {"table", "formula"} else chunk_text(
            block.text, max_chars=max_chars, overlap=0
        )
        for piece in pieces:
            chunks.append(
                DocumentChunk(
                    document_id=document.document_id,
                    text=piece,
                    source=document.source,
                    modality=document.modality,
                    ordinal=ordinal,
                    citation=CitationLocation(page=block.page, bbox=block.bbox),
                    metadata={"block": block.kind, "ocr": engine},
                )
            )
            ordinal += 1
    return chunks


def load_with_ocr(
    path: str | Path,
    engine: OCREngine,
    *,
    min_text_chars: int = 50,
    max_chars: int = 1200,
    renderer=render_pdf_pages,
) -> tuple[Document, list[DocumentChunk]]:
    """Load a PDF or image, OCR-ing pages with no usable text layer."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if not file_path.is_file():
        raise FileNotFoundError(file_path)
    if suffix not in IMAGE_EXTENSIONS | {".pdf"}:
        raise ValueError(f"OCR supports PDFs and images, not {suffix or '<none>'}")
    modality = Modality.PDF if suffix == ".pdf" else Modality.IMAGE
    document = Document(
        source=file_path.name, title=file_path.stem, modality=modality, checksum=_checksum(file_path)
    )
    if modality is Modality.IMAGE:
        blocks = engine.parse([str(file_path)])
        return document, _blocks_to_chunks(document, blocks, engine.name, max_chars=max_chars, start=0)

    extracted = [(page.extract_text() or "").strip() for page in PdfReader(str(file_path)).pages]
    scanned = [n for n, text in enumerate(extracted, start=1) if len(text) < min_text_chars]
    ocr_pages: dict[int, list[OCRBlock]] = {}
    if scanned:
        try:
            blocks = engine.parse(renderer(file_path, scanned))
            # The engine numbers the images it was given from 1; map back to PDF pages.
            for block in blocks:
                if block.page <= len(scanned):
                    page = scanned[block.page - 1]
                    ocr_pages.setdefault(page, []).append(
                        OCRBlock(block.text, page, block.kind, block.bbox)
                    )
        except OCRError:
            ocr_pages = {}
    chunks: list[DocumentChunk] = []
    for page, text in enumerate(extracted, start=1):
        if page in ocr_pages:
            chunks += _blocks_to_chunks(
                document, ocr_pages[page], engine.name, max_chars=max_chars, start=len(chunks)
            )
        elif text:
            for piece in chunk_text(text, max_chars=max_chars, overlap=0):
                chunks.append(
                    DocumentChunk(
                        document_id=document.document_id, text=piece, source=document.source,
                        modality=document.modality, ordinal=len(chunks),
                        citation=CitationLocation(page=page), metadata={"block": "text"},
                    )
                )
    return document, chunks
