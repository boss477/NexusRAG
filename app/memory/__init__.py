"""Agent memory: records, recall, duplicate detection and consolidation."""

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
    "DuplicateDetector",
    "MemoryHit",
    "MemoryKind",
    "MemoryRecord",
    "MemoryStore",
    "add_memory",
    "checksum",
    "cleanup_memories",
    "group_duplicates",
    "jaccard",
    "make_memory_search",
    "memory_chunk",
    "normalize",
]
