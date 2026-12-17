"""Thin CLI wrapper delegating to ``mcp_guideline_server.builder``."""

from __future__ import annotations

from mcp_guideline_server.builder import (
    DEFAULT_DB_PATH,
    EMBEDDING_DIM,
    PROJECT_ROOT,
    SOURCE_DIR,
    build_guideline_database,
    compute_char_ngram_embedding,
    main,
)

__all__ = [
    "DEFAULT_DB_PATH",
    "EMBEDDING_DIM",
    "PROJECT_ROOT",
    "SOURCE_DIR",
    "build_guideline_database",
    "compute_char_ngram_embedding",
    "main",
]

if __name__ == "__main__":
    main()
