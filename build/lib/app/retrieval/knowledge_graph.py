"""Knowledge-graph retrieval for questions that join facts across documents.

"Who manages the team that owns the billing service?" needs two passages that share no words
with each other beyond a team name: one says which team owns the service, the other who manages
that team. Keyword and vector search find the first and miss the second. The graph links them
through the shared entity.

Indexing extracts entities (capitalized names, kept with their original spelling) from every
sentence and adds an edge between entities that appear next to each other in a sentence,
labelled with the words between them ("owns", "is managed by") and pointing back to the sentence
and its chunk. Everything lives in SQLite, next to the keyword index.

At query time the entities named in the question are looked up. With two or more, the shortest
path between them (up to ``max_hops``) is the evidence; with one, its neighbourhood out to
``max_hops`` is. The chunks along the path come back in path order as ordinary search hits, each
labelled with the path it came from, so the rest of the graph (grading, generation, citations)
works unchanged.

Extraction is rule-based so it runs with no model. An LLM extractor can replace
:func:`extract_triples` behind the same function signature.
"""

from __future__ import annotations

import itertools
import re
import sqlite3
import threading
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from app.agents.correction import split_sentences
from app.retrieval.semantic import SearchHit
from app.schemas.documents import DocumentChunk

_WORD = re.compile(r"[A-Za-z0-9][\w-]*")
# Capitalized words that start sentences or questions but are not names.
_NOT_NAMES = frozenset(["a", "an", "and", "the", "this", "that", "these", "those", "it", "its", "each", "every", "all", "any", "some", "no", "our", "we", "you", "your", "they", "their", "who", "whom", "whose", "what", "which", "when", "where", "why", "how", "is", "are", "was", "were", "do", "does", "did", "can", "could", "should", "would", "will", "may", "might", "must", "if", "then", "on", "in", "at", "by", "for", "from", "to", "of", "with", "after", "before", "during", "new", "every", "january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "today", "yesterday", "tomorrow"])
_FILLER = frozenset({"the", "a", "an", "team", "group", "department", "who", "which", "that"})
_MAX_RELATION_WORDS = 6


@dataclass(frozen=True)
class Triple:
    subject: str
    relation: str
    object: str
    sentence: str


@dataclass(frozen=True)
class Edge:
    source: str
    target: str
    relation: str
    chunk_id: str
    sentence: str


def _key(name: str) -> str:
    return " ".join(name.lower().split())


def extract_entities(sentence: str) -> list[tuple[str, int, int]]:
    """Capitalized names with their character spans ("Bank of America" stays one name)."""
    tokens = [(m.group(0), m.start(), m.end()) for m in _WORD.finditer(sentence)]
    found: list[tuple[str, int, int]] = []
    current: list[tuple[str, int, int]] = []

    def close() -> None:
        while current and current[-1][0].lower() == "of":
            current.pop()
        if current:
            found.append((sentence[current[0][1]:current[-1][2]], current[0][1], current[-1][2]))
        current.clear()

    for word, start, end in tokens:
        if current and sentence[current[-1][2]:start].strip():
            close()  # punctuation between words ends a name
        lower = word.lower()
        capital = word[0].isupper() and lower not in _NOT_NAMES and lower.rstrip("s") not in _NOT_NAMES
        if capital or (word == "of" and current):
            current.append((word, start, end))
        else:
            close()
    close()
    return found


def _stems(text: str) -> set[str]:
    """Crude stems for matching relation words to a question: "manages" and "manager" share "manag"."""
    return {w[:5] for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 2 and w not in _NOT_NAMES}


def _relation(text: str) -> str:
    words = [w for w in re.findall(r"[a-z][a-z'-]*", text.lower()) if w not in _FILLER]
    if not words or len(words) > _MAX_RELATION_WORDS:
        return "related to"
    return " ".join(words)


def extract_triples(text: str) -> list[Triple]:
    """Link each pair of neighbouring entities in a sentence with the words between them."""
    triples = []
    for sentence in split_sentences(text):
        entities = extract_entities(sentence)
        previous: Triple | None = None
        for (left, _, left_end), (right, right_start, _) in itertools.pairwise(entities):
            if _key(left) == _key(right):
                continue
            relation = _relation(sentence[left_end:right_start])
            if relation in {"and", "or"} and previous is not None:
                # "X depends on A and B": B shares the relation, X -[depends on]- B
                triple = Triple(previous.subject, previous.relation, right, sentence)
            else:
                triple = Triple(left, relation, right, sentence)
            triples.append(triple)
            previous = triple
    return triples


class KnowledgeGraph:
    """Entities and relation edges in SQLite, each edge pointing back to its source chunk."""

    def __init__(self, connection: sqlite3.Connection | None = None, *,
                 extractor: Callable[[str], list[Triple]] = extract_triples) -> None:
        self.db = connection or sqlite3.connect(":memory:", check_same_thread=False)
        self.extractor = extractor
        self._lock = threading.RLock()
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS kg_entities (key TEXT PRIMARY KEY, name TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS kg_chunks (chunk_id TEXT PRIMARY KEY, body TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS kg_edges (
                source TEXT NOT NULL, target TEXT NOT NULL, relation TEXT NOT NULL,
                chunk_id TEXT NOT NULL, sentence TEXT NOT NULL,
                UNIQUE (source, target, relation, chunk_id)
            );
            CREATE INDEX IF NOT EXISTS kg_edges_source ON kg_edges (source);
            CREATE INDEX IF NOT EXISTS kg_edges_target ON kg_edges (target);
        """)

    def add(self, chunks: Iterable[DocumentChunk]) -> int:
        """Index chunks; returns the number of new edges."""
        added = 0
        with self._lock, self.db:
            for chunk in chunks:
                cid = str(chunk.chunk_id)
                self.db.execute("INSERT OR REPLACE INTO kg_chunks VALUES (?, ?)", (cid, chunk.model_dump_json()))
                self.db.execute("DELETE FROM kg_edges WHERE chunk_id = ?", (cid,))
                for t in self.extractor(chunk.text):
                    for name in (t.subject, t.object):
                        self.db.execute("INSERT OR IGNORE INTO kg_entities VALUES (?, ?)", (_key(name), name))
                    cursor = self.db.execute(
                        "INSERT OR IGNORE INTO kg_edges VALUES (?, ?, ?, ?, ?)",
                        (_key(t.subject), _key(t.object), t.relation, cid, t.sentence),
                    )
                    added += cursor.rowcount
        return added

    def entities(self) -> dict[str, str]:
        return dict(self.db.execute("SELECT key, name FROM kg_entities"))

    def find_entities(self, query: str) -> list[str]:
        """Known entities named in the query, in order, without overlaps.

        Names of two or more words match in any case ("billing service"). A one-word name must
        be capitalized in the query too, so "Is parking free?" does not match an entity
        "Parking" that only came from the start of a sentence.
        """
        text, found = query.lower(), []
        taken: list[range] = []
        for key, name in sorted(self.entities().items(), key=lambda kv: len(kv[0]), reverse=True):
            for match in re.finditer(r"(?<!\w)" + re.escape(key) + r"(?!\w)", text):
                if " " not in key and not query[match.start()].isupper():
                    continue
                span = range(match.start(), match.end())
                if not any(set(span) & set(t) for t in taken):
                    taken.append(span)
                    found.append((match.start(), key))
                    break
        return [key for _, key in sorted(found)]

    def _neighbours(self, key: str) -> list[tuple[str, Edge]]:
        rows = self.db.execute(
            "SELECT source, target, relation, chunk_id, sentence FROM kg_edges WHERE source = ? OR target = ?"
            " ORDER BY rowid", (key, key),
        ).fetchall()
        out = []
        for row in rows:
            edge = Edge(*row)
            out.append((edge.target if edge.source == key else edge.source, edge))
        return out

    def shortest_path(self, start: str, goal: str, max_hops: int = 3) -> list[Edge] | None:
        frontier, seen = deque([(start, [])]), {start}
        while frontier:
            node, path = frontier.popleft()
            if node == goal:
                return path
            if len(path) >= max_hops:
                continue
            for neighbour, edge in self._neighbours(node):
                if neighbour not in seen:
                    seen.add(neighbour)
                    frontier.append((neighbour, [*path, edge]))
        return None

    def neighbourhood(self, start: str, max_hops: int = 2) -> list[tuple[int, Edge]]:
        """Edges reachable from ``start``, with the hop at which each was reached."""
        frontier, seen_nodes, seen_edges, out = deque([(start, 0)]), {start}, set(), []
        while frontier:
            node, hop = frontier.popleft()
            if hop >= max_hops:
                continue
            for neighbour, edge in self._neighbours(node):
                ident = (edge.source, edge.target, edge.relation, edge.chunk_id)
                if ident not in seen_edges:
                    seen_edges.add(ident)
                    out.append((hop + 1, edge))
                if neighbour not in seen_nodes:
                    seen_nodes.add(neighbour)
                    frontier.append((neighbour, hop + 1))
        return out

    def evidence(self, query: str, max_hops: int = 3) -> list[tuple[int, Edge]]:
        """Edges that answer the query, with their hop distance, most useful first.

        Two or more named entities: the edges on the shortest path between them, in path order.
        One: its neighbourhood, with edges whose relation the question mentions ("manages",
        "owns") first, then by hop, so "who manages the team that owns X" follows owns, then
        manages, before unrelated neighbours.
        """
        named = self.find_entities(query)
        if len(named) >= 2:
            edges: list[tuple[int, Edge]] = []
            for a, b in itertools.pairwise(named):
                path = self.shortest_path(a, b, max_hops)
                if path:
                    edges.extend((i + 1, e) for i, e in enumerate(path))
            if edges:
                return edges
        if not named:
            return []
        stems = _stems(query)
        around = self.neighbourhood(named[0], min(max_hops, 2))
        ranked = sorted(enumerate(around), key=lambda item: (
            not (_stems(item[1][1].relation) & stems), item[1][0], item[0]))
        return [pair for _, pair in ranked]

    def _chunk(self, chunk_id: str) -> DocumentChunk | None:
        row = self.db.execute("SELECT body FROM kg_chunks WHERE chunk_id = ?", (chunk_id,)).fetchone()
        return DocumentChunk.model_validate_json(row[0]) if row else None

    def search(self, query: str, k: int = 5, max_hops: int = 3) -> list[SearchHit]:
        names = self.entities()
        hits: dict[str, SearchHit] = {}
        for hop, edge in self.evidence(query, max_hops):
            if edge.chunk_id in hits or len(hits) >= k:
                continue
            chunk = self._chunk(edge.chunk_id)
            if chunk is None:
                continue
            path = f"{names.get(edge.source, edge.source)} -[{edge.relation}]- {names.get(edge.target, edge.target)}"
            labelled = chunk.model_copy(update={"metadata": {**chunk.metadata, "graph_path": path,
                                                             "graph_hops": str(hop)}})
            hits[edge.chunk_id] = SearchHit(labelled, round(1.0 / (1 + hop), 4))
        return list(hits.values())


def make_graph_search(graph: KnowledgeGraph, fallback: Callable[[str, int], Sequence[SearchHit]] | None = None,
                      *, max_hops: int = 3, extra: int = 1) -> Callable[[str, int], list[SearchHit]]:
    """Graph evidence fused with ``fallback`` (usually keyword search) by Reciprocal Rank Fusion.

    When the question names known entities, the graph's passages and the fallback's are fused
    with RRF, so a passage both find ranks first. Only ``extra`` passages that the graph did not
    find are kept: more would compete with the path's passages during grading and generation.
    When the graph finds nothing, the fallback's results are returned as they are.
    """
    from app.retrieval.hybrid import rrf_fuse

    def search(query: str, k: int = 5) -> list[SearchHit]:
        hits = graph.search(query, k, max_hops)
        if fallback is None:
            return hits
        if not hits:
            return list(fallback(query, k))
        on_path = {str(h.chunk.chunk_id) for h in hits}
        # The graph list comes last so its labelled chunks (with graph_path) win on duplicates.
        fused = rrf_fuse([list(fallback(query, k)), hits], limit=k + len(hits))
        kept, outside = [], 0
        for hit in fused:
            if str(hit.chunk.chunk_id) in on_path:
                kept.append(hit)
            elif outside < extra:
                kept.append(hit)
                outside += 1
        return kept[:k]

    return search
