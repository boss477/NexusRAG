from uuid import uuid4

import pytest

from app.ingestion import ParentStore, contextualize, split_parent_child
from app.retrieval import SearchHit
from app.schemas.documents import CitationLocation, Document, DocumentChunk, Modality

DOC = Document(source="handbook.pdf", title="Employee handbook", modality=Modality.PDF)
PARENT_TEXT = (
    "Refunds above 500 USD need the finance lead. Smaller refunds are approved by a team lead. "
    "Every refund is logged in the ledger within two days. The ledger is audited each quarter. "
    "Audits are run by an external firm and the results go to the board."
)


def _parent(text=PARENT_TEXT, page=7):
    return DocumentChunk(document_id=DOC.document_id, text=text, source=DOC.source, modality=DOC.modality,
                         ordinal=0, citation=CitationLocation(page=page), metadata={"section": "Refunds"})


def test_children_point_to_parent_and_keep_citation() -> None:
    parent = _parent()
    children = split_parent_child([parent], child_chars=100)
    assert len(children) > 1
    assert {c.metadata["parent_id"] for c in children} == {str(parent.chunk_id)}
    assert all(c.citation.page == 7 and len(c.text) <= 100 for c in children)
    with pytest.raises(ValueError):
        split_parent_child([parent], child_chars=10)


def test_parent_store_expands_children_and_merges_duplicates() -> None:
    parent, other = _parent(), _parent("Unrelated parent about parking.", page=9)
    store = ParentStore([parent, other])
    children = split_parent_child([parent], child_chars=100)
    loose = DocumentChunk(document_id=uuid4(), text="no parent", source="x", modality=Modality.TEXT, ordinal=0)
    hits = [SearchHit(children[1], 0.9), SearchHit(loose, 0.8), SearchHit(children[0], 0.95)]
    expanded = store.expand(hits)
    assert [h.chunk.text for h in expanded] == [PARENT_TEXT, "no parent"]
    assert expanded[0].score == 0.95


def test_contextualize_prefixes_header_and_keeps_original() -> None:
    (chunk,) = contextualize(DOC, [_parent("It rose 4% in Q3.")])
    assert chunk.text == "Document: Employee handbook, page 7, section Refunds.\n\nIt rose 4% in Q3."
    assert chunk.metadata["original_text"] == "It rose 4% in Q3."
    (llm,) = contextualize(DOC, [_parent("It rose 4% in Q3.")], complete=lambda p: "Q3 refund volume.\nextra")
    assert llm.metadata["context"].endswith("section Refunds. Q3 refund volume.")

    def down(prompt):
        raise TimeoutError

    (safe,) = contextualize(DOC, [_parent("x y z")], complete=down)
    assert safe.metadata["context"] == "Document: Employee handbook, page 7, section Refunds."
