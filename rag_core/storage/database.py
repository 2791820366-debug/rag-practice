"""SQLite 连接与 schema。"""

from __future__ import annotations

import sqlite3
from pathlib import Path


SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    kb_id TEXT NOT NULL,
    visitor_id TEXT,
    title TEXT NOT NULL,
    active_root_query TEXT,
    pending_clarification INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ok',
    request_id TEXT,
    cache_key TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_conversation_time
    ON messages(conversation_id, created_at);

CREATE TABLE IF NOT EXISTS message_sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    source_number INTEGER NOT NULL,
    chunk_id TEXT NOT NULL,
    document_id TEXT,
    document_title TEXT,
    content_type TEXT,
    pages_json TEXT NOT NULL,
    page_start INTEGER,
    page_end INTEGER,
    section_paths_json TEXT NOT NULL,
    score REAL,
    distance REAL,
    fused_score REAL,
    dense_similarity REAL,
    lexical_score REAL,
    retrieval_score_type TEXT,
    dense_channel_rank INTEGER,
    lexical_channel_rank INTEGER,
    expanded_channel_rank INTEGER,
    raw_channel_rank INTEGER,
    fusion_method TEXT,
    retrieval_channels_json TEXT,
    matched_keywords_json TEXT,
    matched_rare_terms_json TEXT,
    cited INTEGER NOT NULL DEFAULT 0,
    truncated INTEGER NOT NULL DEFAULT 0,
    UNIQUE(message_id, source_number)
);

CREATE TABLE IF NOT EXISTS retrieval_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL UNIQUE,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    user_message_id TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    assistant_message_id TEXT REFERENCES messages(id) ON DELETE SET NULL,
    route_action TEXT NOT NULL,
    standalone_query TEXT,
    retrieval_mode TEXT,
    query_type TEXT,
    retrieval_confidence TEXT,
    confidence_reason TEXT,
    weight_profile TEXT,
    dense_weight REAL,
    lexical_weight REAL,
    expanded_weight REAL,
    raw_weight REAL,
    router_reason TEXT,
    router_fallback INTEGER NOT NULL DEFAULT 0,
    trusted_force INTEGER NOT NULL DEFAULT 0,
    negative_feedback INTEGER NOT NULL DEFAULT 0,
    cache_hit INTEGER NOT NULL DEFAULT 0,
    cache_key TEXT,
    top_k INTEGER,
    expanded INTEGER NOT NULL DEFAULT 0,
    attempts INTEGER NOT NULL DEFAULT 0,
    result_status TEXT NOT NULL,
    query_tokens INTEGER NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    elapsed_ms INTEGER NOT NULL DEFAULT 0,
    search_queries_json TEXT,
    lexical_keywords_json TEXT,
    raw_bm25_query TEXT,
    retrieval_channels_json TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_conversation_time
    ON retrieval_runs(conversation_id, created_at);

CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    rating INTEGER NOT NULL CHECK(rating IN (-1, 1)),
    reason TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS answer_cache (
    cache_key TEXT PRIMARY KEY,
    question_normalized TEXT NOT NULL,
    answer TEXT NOT NULL,
    sources_json TEXT NOT NULL,
    warnings_json TEXT NOT NULL,
    kb_id TEXT NOT NULL,
    corpus_fingerprint TEXT NOT NULL,
    answer_prompt_hash TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    llm_model TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    hit_count INTEGER NOT NULL DEFAULT 0,
    invalidated INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS knowledge_bases (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    chroma_collection TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    embedding_dimension INTEGER NOT NULL,
    generation INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS kb_documents (
    id TEXT PRIMARY KEY,
    kb_id TEXT NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    source_filename TEXT,
    active_revision_id TEXT,
    status TEXT NOT NULL DEFAULT 'active',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_kb_documents_kb_status
    ON kb_documents(kb_id, status);

CREATE TABLE IF NOT EXISTS kb_document_revisions (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES kb_documents(id) ON DELETE CASCADE,
    kb_id TEXT NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
    revision_no INTEGER NOT NULL,
    sha256 TEXT,
    status TEXT NOT NULL,
    source_path TEXT,
    mineru_output_dir TEXT,
    processed_dir TEXT,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    created_at TEXT NOT NULL,
    activated_at TEXT,
    UNIQUE(document_id, revision_no)
);

CREATE TABLE IF NOT EXISTS kb_ingestion_jobs (
    id TEXT PRIMARY KEY,
    kb_id TEXT NOT NULL,
    document_id TEXT NOT NULL,
    revision_id TEXT NOT NULL,
    operation TEXT NOT NULL,
    status TEXT NOT NULL,
    stage TEXT NOT NULL,
    error TEXT,
    title TEXT,
    filename TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_kb_jobs_created
    ON kb_ingestion_jobs(created_at);

CREATE TABLE IF NOT EXISTS kb_chunks (
    chunk_id TEXT PRIMARY KEY,
    kb_id TEXT NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
    document_id TEXT NOT NULL REFERENCES kb_documents(id) ON DELETE CASCADE,
    revision_id TEXT NOT NULL REFERENCES kb_document_revisions(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    chunk_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_kb_chunks_revision
    ON kb_chunks(revision_id, ordinal);
CREATE INDEX IF NOT EXISTS idx_kb_chunks_document
    ON kb_chunks(document_id);
"""

MIGRATIONS = {
    "conversations": {
        "visitor_id": "TEXT",
        "active_root_query": "TEXT",
        "pending_clarification": "INTEGER NOT NULL DEFAULT 0",
    },
    "message_sources": {
        "fused_score": "REAL",
        "dense_similarity": "REAL",
        "lexical_score": "REAL",
        "retrieval_score_type": "TEXT",
        "dense_channel_rank": "INTEGER",
        "lexical_channel_rank": "INTEGER",
        "expanded_channel_rank": "INTEGER",
        "raw_channel_rank": "INTEGER",
        "fusion_method": "TEXT",
        "retrieval_channels_json": "TEXT",
        "matched_keywords_json": "TEXT",
        "matched_rare_terms_json": "TEXT",
    },
    "retrieval_runs": {
        "query_type": "TEXT",
        "retrieval_confidence": "TEXT",
        "confidence_reason": "TEXT",
        "weight_profile": "TEXT",
        "dense_weight": "REAL",
        "lexical_weight": "REAL",
        "expanded_weight": "REAL",
        "raw_weight": "REAL",
        "search_queries_json": "TEXT",
        "lexical_keywords_json": "TEXT",
        "raw_bm25_query": "TEXT",
        "retrieval_channels_json": "TEXT",
    },
    "kb_ingestion_jobs": {
        "title": "TEXT",
        "filename": "TEXT",
    },
}


class Database:
    def __init__(self, path: Path):
        self.path = path

    def connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(
            str(self.path), timeout=30, isolation_level=None
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def initialize(self) -> None:
        connection = self.connect()
        try:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(SCHEMA)
            for table, columns in MIGRATIONS.items():
                existing = {
                    row[1]
                    for row in connection.execute(f"PRAGMA table_info({table})")
                }
                for column, definition in columns.items():
                    if column not in existing:
                        connection.execute(
                            f"ALTER TABLE {table} ADD COLUMN {column} {definition}"
                        )
            connection.execute(
                """CREATE INDEX IF NOT EXISTS idx_conversations_visitor_updated
                   ON conversations(visitor_id, updated_at)"""
            )
        finally:
            connection.close()
