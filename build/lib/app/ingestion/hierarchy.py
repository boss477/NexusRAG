"""Parent-child chunks and contextual chunk enrichment.

Parent-child: small child chunks are indexed because they match queries precisely, and each
records its parent. After retrieval, children are swapped for their larger parent so generation
sees enough context, with duplicate parents merged and the best child score kept.

Contextual enrichment: before indexing, each chunk gets a short header that situates it in its
document (title, page, and optionally a model-written sentence), so a chunk like "It rose 4%" is
still findable by "Q3 revenue". The original text is kept in metadata and is what gets cited.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

from app.ingestion.chunking import chunk_text
from app.retrieval.semantic import SearchHit
from app.schemas.documents import Document, DocumentChunk


def split_parent_child(
    parents: Sequence[DocumentChunk], *, child_chars: int = 300
) -> list[DocumentChunk]:
    """Cut each parent into children that point back to it through ``parent_id``."""
    if child_chars < 50:
        raise ValueError("child_chars must be at least 50")
    children = []
    for parent in parents:
        for text in chunk_text(parent.text, max_chars=child_chars, overlap=0):
            children.append(
                DocumentChunk(
                    document_id=parent.document_id,
                    text=text,
                    source=parent.source,
                    modality=parent.modality,
                    ordinal=len(children),
                    citation=parent.citation,
                    metadata={**parent.metadata, "parent_id": str(parent.chunk_id)},
                )
            )
    return children


class ParentStore:
    def __init__(self, parents: Iterable[DocumentChunk] = ()) -> None:
        self._parents = {str(p.chunk_id): p for p in parents}

    def add(self, parents: Iterable[DocumentChunk]) -> None:
        self._parents.update({str(p.chunk_id): p for p in parents})

    def get(self, parent_id: str) -> DocumentChunk | None:
        return self._parents.get(parent_id)

    def expand(self, hits: Sequence[SearchHit]) -> list[SearchHit]:
        """Replace children with parents, keep rank order and the best score per parent."""
        out: dict[str, SearchHit] = {}
        for hit in hits:
            parent = self.get(hit.chunk.metadata.get("parent_id", ""))
            chunk = parent or hit.chunk
            key = str(chunk.chunk_id)
            best = max(hit.score, out[key].score) if key in out else hit.score
            out[key] = SearchHit(chunk, best)  # dict order keeps the first (best-ranked) position
        return list(out.values())


def _header(document: Document, chunk: DocumentChunk) -> str:
    parts = [f"Document: {document.title or document.source}"]
    if chunk.citation.page is not None:
        parts.append(f"page {chunk.citation.page}")
    if chunk.metadata.get("section"):
        parts.append(f"section {chunk.metadata['section']}")
    return ", ".join(parts) + "."


CONTEXT_PROMPT = (
    "Here is a document excerpt and one chunk from it. Write one short sentence that situates the "
    "chunk within the document, to improve search. Reply with the sentence only.\n\n"
    "Document start:\n{document}\n\nChunk:\n{chunk}\n\nContext:"
)


def contextualize(
    document: Document,
    chunks: Sequence[DocumentChunk],
    *,
    complete: Callable[[str], str] | None = None,
    document_text: str = "",
    max_doc_chars: int = 4_000,
) -> list[DocumentChunk]:
    """Return chunks whose text starts with a context header; the original is kept in metadata."""
    enriched = []
    for chunk in chunks:
        context = _header(document, chunk)
        if complete is not None:
            try:
                sentence = (complete(CONTEXT_PROMPT.format(
                    document=document_text[:max_doc_chars], chunk=chunk.text
                )) or "").strip().splitlines()
            except Exception:  # noqa: BLE001 - enrichment is optional per chunk
                sentence = []
            if sentence and len(sentence[0]) <= 300:
                context = f"{context} {sentence[0].strip()}"
        enriched.append(
            chunk.model_copy(
                update={
                    "text": f"{context}\n\n{chunk.text}",
                    "metadata": {**chunk.metadata, "context": context, "original_text": chunk.text},
                }
            )
        )
    return enriched
