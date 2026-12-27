"""Agent memory: records, recall, duplicate detection and consolidation."""

from app.memory.consolidation import (
    ConsolidationReport,
    ConsolidationWorker,
    Consolidator,
    extractive_summary,
    owners_of,
)
from app.memory.dedup import (
    ChunkDeduplicator,
    CleanupPlan,
    DuplicateDetector,
    add_memory,
    cleanup_memories,
    group_duplicates,
    jaccard,
)
from app.memory.store import (
    MemoryHit,
    MemoryKind,
    MemoryRecord,
    MemoryStore,
    checksum,
    make_memory_search,
    memory_chunk,
    normalize,
)

__all__ = [
    "ChunkDeduplicator",
    "CleanupPlan",
    "ConsolidationReport",
    "ConsolidationWorker",
    "Consolidator",
    "DuplicateDetector",
    "MemoryHit",
    "MemoryKind",
    "MemoryRecord",
    "MemoryStore",
    "add_memory",
    "checksum",
    "cleanup_memories",
    "extractive_summary",
    "group_duplicates",
    "jaccard",
    "make_memory_search",
    "memory_chunk",
    "normalize",
    "owners_of",
]
