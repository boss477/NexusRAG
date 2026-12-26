"""Expose NexusRAG to coding agents over the Model Context Protocol.

Tools: ``search`` returns ranked passages with their citations, ``ask`` runs the full corrective
graph and returns a cited answer (or an abstention), and ``index_text`` adds a passage. The tool
functions are plain Python and are registered on the official ``mcp`` SDK's server: ``MCPServer``
in mcp 2.x, ``FastMCP`` in 1.x. Run it over stdio, for example from Claude Code:

    pip install -e ".[mcp]"
    python -m app.mcp_server
"""

from __future__ import annotations

from typing import Any
from uuid import NAMESPACE_URL, uuid5

from app.schemas.documents import DocumentChunk, Modality
from app.service import NexusService


def make_tools(service: NexusService) -> dict[str, Any]:
    def search(query: str, k: int = 5) -> list[dict[str, Any]]:
        """Search the indexed documents and return ranked passages with their sources."""
        k = max(1, min(int(k), 20))
        return [
            {"text": h.chunk.text, "source": h.chunk.source, "page": h.chunk.citation.page,
             "score": round(h.score, 4), "modality": h.chunk.modality.value}
            for h in service.search(query, k)
        ]

    def ask(question: str) -> dict[str, Any]:
        """Answer a question from the indexed documents, with citations, or abstain."""
        return service.ask(question).as_dict()

    def index_text(text: str, source: str) -> dict[str, Any]:
        """Add a passage of text to the index under a source name."""
        if not text.strip() or not source.strip():
            raise ValueError("text and source must be non-empty")
        document_id = uuid5(NAMESPACE_URL, f"mcp:{source}")
        chunk = DocumentChunk(
            chunk_id=uuid5(document_id, text), document_id=document_id, text=text.strip(),
            source=source.strip(), modality=Modality.TEXT, ordinal=0,
        )
        service.index([chunk])
        return {"indexed": 1, "source": source.strip()}

    return {"search": search, "ask": ask, "index_text": index_text}


def build_server(service: NexusService | None = None):
    try:
        from mcp.server.mcpserver import MCPServer as Server
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP as Server
        except ImportError as exc:
            raise RuntimeError("Install the mcp extra to run the NexusRAG MCP server") from exc
    server = Server(name="nexusrag", instructions="Search documents and get cited answers from NexusRAG.")
    for fn in make_tools(service or NexusService()).values():
        server.tool()(fn)
    return server


if __name__ == "__main__":  # pragma: no cover
    build_server().run()
