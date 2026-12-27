"""ColPali-style visual page search.

Some pages are best searched as pictures: charts, scanned tables, slides and forms whose meaning
lives in the layout. A late-interaction model such as ColPali embeds each page image as many patch
vectors and each query as many token vectors. A page's score is MaxSim: for every query token,
take its best-matching patch, and add those maxima up. Pages are found directly from their
pixels, with no OCR step in between.

``ColPaliEmbedder`` loads a model through the optional ``colpali-engine`` package on first use.
``VisualPageIndex`` keeps page vectors in memory and returns page-level hits that cite the source
and page, ready for RRF fusion with text results. Tests use a fake embedder.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from uuid import NAMESPACE_URL, uuid5

from app.retrieval.semantic import SearchHit
from app.schemas.documents import CitationLocation, DocumentChunk, Modality

Vectors = list[list[float]]


class PageEmbedder(Protocol):
    name: str

    def embed_pages(self, images: Sequence[Any]) -> list[Vectors]: ...

    def embed_query(self, query: str) -> Vectors: ...


def maxsim(query: Vectors, page: Vectors) -> float:
    """Late-interaction score: sum over query vectors of the best dot product with a page vector."""
    if not query or not page:
        return 0.0
    return sum(max(sum(a * b for a, b in zip(q, p, strict=True)) for p in page) for q in query)


class ColPaliEmbedder:
    """Lazy wrapper around ``colpali_engine`` (``vidore/colpali-v1.3`` by default)."""

    name = "colpali"

    def __init__(self, model_name: str = "vidore/colpali-v1.3", *, device: str = "cuda:0") -> None:
        self.model_name = model_name
        self.device = device
        self._model = self._processor = None

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from colpali_engine.models import ColPali, ColPaliProcessor
        except ImportError as exc:
            raise RuntimeError("Install the visual extra to use ColPali") from exc
        self._model = ColPali.from_pretrained(
            self.model_name, torch_dtype=torch.bfloat16, device_map=self.device
        ).eval()
        self._processor = ColPaliProcessor.from_pretrained(self.model_name)

    def _run(self, batch: Any) -> list[Vectors]:
        import torch

        with torch.no_grad():
            output = self._model(**batch.to(self._model.device))
        return [row.float().cpu().tolist() for row in output]

    def embed_pages(self, images: Sequence[Any]) -> list[Vectors]:
        self._load()
        return self._run(self._processor.process_images(list(images)))

    def embed_query(self, query: str) -> Vectors:
        self._load()
        return self._run(self._processor.process_queries([query]))[0]


@dataclass(frozen=True)
class PageEntry:
    source: str
    page: int
    vectors: Vectors


class VisualPageIndex:
    def __init__(self, embedder: PageEmbedder) -> None:
        self.embedder = embedder
        self.pages: list[PageEntry] = []

    def add_pages(self, source: str, images: Sequence[Any], *, first_page: int = 1) -> int:
        vectors = self.embedder.embed_pages(images)
        if len(vectors) != len(images):
            raise RuntimeError("page embedder returned the wrong number of pages")
        self.pages = [p for p in self.pages if not (p.source == source and first_page <= p.page < first_page + len(images))]
        self.pages += [PageEntry(source, first_page + i, v) for i, v in enumerate(vectors)]
        return len(vectors)

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        if not query.strip() or k < 1:
            raise ValueError("query must be non-empty and k positive")
        q = self.embedder.embed_query(query)
        scored = sorted(((maxsim(q, p.vectors), p) for p in self.pages), key=lambda item: -item[0])[:k]
        return [self._hit(page, score) for score, page in scored if score > 0]

    def _hit(self, page: PageEntry, score: float) -> SearchHit:
        document_id = uuid5(NAMESPACE_URL, f"visual:{page.source}")
        chunk = DocumentChunk(
            chunk_id=uuid5(document_id, str(page.page)),
            document_id=document_id,
            text=f"Page {page.page} of {page.source} (matched visually)",
            source=page.source,
            modality=Modality.IMAGE,
            ordinal=page.page - 1,
            citation=CitationLocation(page=page.page),
            metadata={"visual": self.embedder.name},
        )
        return SearchHit(chunk, score)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps([[p.source, p.page, p.vectors] for p in self.pages]))

    def load(self, path: str | Path) -> None:
        self.pages = [PageEntry(s, int(n), v) for s, n, v in json.loads(Path(path).read_text())]
