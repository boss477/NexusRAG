from uuid import uuid4

import pytest

from app.agents import (
    HyDEExpander,
    LLMDecomposer,
    MultiQueryRetriever,
    RuleBasedDecomposer,
    hyde_vector,
)
from app.embeddings import HashEmbeddingProvider
from app.retrieval import SearchHit
from app.schemas.documents import DocumentChunk, Modality


def test_rule_decomposer_splits_multi_questions_and_comparisons() -> None:
    d = RuleBasedDecomposer()
    assert d.decompose("Who approves refunds? When was the policy updated?") == [
        "Who approves refunds?", "When was the policy updated?",
    ]
    assert d.decompose("What is the refund limit and when does it reset") == [
        "What is the refund limit?", "when does it reset?",
    ]
    assert d.decompose("Compare Qdrant and FAISS") == ["What is Qdrant?", "What is FAISS?", "Compare Qdrant and FAISS"]
    assert d.decompose("Explain RRF") == ["Explain RRF?"]
    assert len(RuleBasedDecomposer(max_parts=2).decompose("a? b? c?")) == 2
    with pytest.raises(ValueError):
        d.decompose(" ")


def test_llm_decomposer_cleans_lines_and_falls_back() -> None:
    llm = LLMDecomposer(lambda p: "1. What is Qdrant?\n- What is FAISS?\n\n")
    assert llm.decompose("Compare Qdrant and FAISS") == ["What is Qdrant?", "What is FAISS?"]

    def down(prompt):
        raise TimeoutError

    assert LLMDecomposer(down).decompose("Explain RRF") == ["Explain RRF?"]


def test_hyde_expander_and_vector() -> None:
    assert HyDEExpander(lambda p: "  Qdrant listens on 6333.  ").expand("port?") == "Qdrant listens on 6333."

    def down(prompt):
        raise ConnectionError

    assert HyDEExpander(down).expand("q") is None
    emb = HashEmbeddingProvider(dimension=8)
    vector = hyde_vector(emb, "port?", "Qdrant listens on 6333.")
    assert sum(v * v for v in vector) == pytest.approx(1.0)
    assert hyde_vector(emb, "port?", None) == pytest.approx(emb.embed_query("port?"))


def _hit(text):
    chunk = DocumentChunk(document_id=uuid4(), text=text, source="s", modality=Modality.TEXT, ordinal=0)
    return SearchHit(chunk, 1.0)


def test_multi_query_retriever_fuses_sub_question_results() -> None:
    qdrant, faiss, both = _hit("Qdrant is a vector DB."), _hit("FAISS is a library."), _hit("Both index vectors.")
    index = {"What is Qdrant?": [qdrant, both], "What is FAISS?": [faiss, both],
             "Compare Qdrant and FAISS": [both], "hypothetical answer": [both]}
    seen = []

    def search(query, k):
        seen.append(query)
        return index.get(query, [])

    retriever = MultiQueryRetriever(search, hyde=HyDEExpander(lambda p: "hypothetical answer"))
    hits = retriever.retrieve("Compare Qdrant and FAISS", limit=3)
    assert seen == ["What is Qdrant?", "What is FAISS?", "Compare Qdrant and FAISS", "hypothetical answer"]
    assert hits[0].chunk.text == "Both index vectors." and {h.chunk.text for h in hits} == {
        "Qdrant is a vector DB.", "FAISS is a library.", "Both index vectors.",
    }
