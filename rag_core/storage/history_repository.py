"""会话、消息、引用、路由/检索运行和反馈的读写。"""

from __future__ import annotations

import json
import uuid
from contextlib import closing
from datetime import datetime, timezone
from typing import Any

from .database import Database


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class HistoryRepository:
    def __init__(self, database: Database):
        self.database = database

    def create_conversation(
        self,
        kb_id: str,
        title: str,
        *,
        visitor_id: str | None = None,
    ) -> str:
        conversation_id = str(uuid.uuid4())
        now = utc_now()
        clean_title = " ".join(title.strip().split())[:80] or "新对话"
        with closing(self.database.connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """INSERT INTO conversations
                   (id,kb_id,visitor_id,title,created_at,updated_at)
                   VALUES(?,?,?,?,?,?)""",
                (conversation_id, kb_id, visitor_id, clean_title, now, now),
            )
            conn.execute("COMMIT")
        return conversation_id

    def get_conversation(
        self,
        conversation_id: str,
        *,
        visitor_id: str | None = None,
    ) -> dict[str, Any] | None:
        sql = "SELECT * FROM conversations WHERE id=?"
        params: list[Any] = [conversation_id]
        if visitor_id is not None:
            sql += " AND visitor_id=?"
            params.append(visitor_id)
        with closing(self.database.connect()) as conn:
            row = conn.execute(sql, params).fetchone()
        return dict(row) if row else None

    def delete_conversation(
        self,
        conversation_id: str,
        *,
        visitor_id: str | None = None,
    ) -> bool:
        sql = "DELETE FROM conversations WHERE id=?"
        params: list[Any] = [conversation_id]
        if visitor_id is not None:
            sql += " AND visitor_id=?"
            params.append(visitor_id)
        with closing(self.database.connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.execute(sql, params)
            conn.execute("COMMIT")
            return bool(cursor.rowcount)

    def delete_all_conversations(self, *, visitor_id: str | None = None) -> int:
        sql = "DELETE FROM conversations"
        params: tuple[Any, ...] = ()
        if visitor_id is not None:
            sql += " WHERE visitor_id=?"
            params = (visitor_id,)
        with closing(self.database.connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.execute(sql, params)
            conn.execute("COMMIT")
            return int(cursor.rowcount)

    def rename_conversation(
        self,
        conversation_id: str,
        title: str,
        *,
        visitor_id: str | None = None,
    ) -> bool:
        clean_title = " ".join(title.strip().split())[:80]
        if not clean_title:
            raise ValueError("会话标题不能为空")
        sql = "UPDATE conversations SET title=?,updated_at=? WHERE id=?"
        params: list[Any] = [clean_title, utc_now(), conversation_id]
        if visitor_id is not None:
            sql += " AND visitor_id=?"
            params.append(visitor_id)
        with closing(self.database.connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.execute(sql, params)
            conn.execute("COMMIT")
            return bool(cursor.rowcount)

    def delete_expired_demo_conversations(self, cutoff_iso: str) -> int:
        """仅清理带访客标识的会话，不影响本地管理员自己的历史。"""
        with closing(self.database.connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.execute(
                """DELETE FROM conversations
                   WHERE visitor_id IS NOT NULL AND updated_at < ?""",
                (cutoff_iso,),
            )
            conn.execute("COMMIT")
            return int(cursor.rowcount)

    def update_topic_state(
        self,
        conversation_id: str,
        *,
        active_root_query: str | None,
        pending_clarification: bool,
    ) -> None:
        with closing(self.database.connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """UPDATE conversations
                   SET active_root_query=?, pending_clarification=?, updated_at=?
                   WHERE id=?""",
                (
                    active_root_query,
                    1 if pending_clarification else 0,
                    utc_now(),
                    conversation_id,
                ),
            )
            conn.execute("COMMIT")

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        status: str,
        *,
        request_id: str | None = None,
        cache_key: str | None = None,
        message_id: str | None = None,
    ) -> str:
        if role not in {"user", "assistant"}:
            raise ValueError("role 必须是 user/assistant")
        identifier = message_id or str(uuid.uuid4())
        now = utc_now()
        with closing(self.database.connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """INSERT INTO messages
                   (id,conversation_id,role,content,status,request_id,cache_key,created_at)
                   VALUES(?,?,?,?,?,?,?,?)""",
                (
                    identifier,
                    conversation_id,
                    role,
                    content,
                    status,
                    request_id,
                    cache_key,
                    now,
                ),
            )
            conn.execute(
                "UPDATE conversations SET updated_at=? WHERE id=?",
                (now, conversation_id),
            )
            conn.execute("COMMIT")
        return identifier

    def replace_message_sources(
        self, message_id: str, sources: list[dict[str, Any]]
    ) -> None:
        with closing(self.database.connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "DELETE FROM message_sources WHERE message_id=?", (message_id,)
            )
            for source in sources:
                conn.execute(
                    """INSERT INTO message_sources
                       (message_id,source_number,chunk_id,document_id,document_title,
                        content_type,pages_json,page_start,page_end,section_paths_json,
                        score,distance,fused_score,dense_similarity,lexical_score,
                        retrieval_score_type,dense_channel_rank,lexical_channel_rank,
                        expanded_channel_rank,raw_channel_rank,
                        fusion_method,retrieval_channels_json,
                        matched_keywords_json,matched_rare_terms_json,cited,truncated)
                       VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        message_id,
                        int(source.get("source_number") or 0),
                        str(source.get("chunk_id") or ""),
                        source.get("document_id"),
                        source.get("document_title"),
                        source.get("content_type"),
                        json.dumps(source.get("pages") or [], ensure_ascii=False),
                        source.get("page_start"),
                        source.get("page_end"),
                        json.dumps(
                            source.get("section_paths") or [], ensure_ascii=False
                        ),
                        source.get("score"),
                        source.get("distance"),
                        source.get("fused_score", source.get("score")),
                        source.get("dense_similarity"),
                        source.get("lexical_score"),
                        source.get("retrieval_score_type"),
                        source.get("dense_channel_rank"),
                        source.get("lexical_channel_rank"),
                        source.get("expanded_channel_rank"),
                        source.get("raw_channel_rank"),
                        source.get("fusion_method"),
                        json.dumps(
                            source.get("retrieval_channels") or [],
                            ensure_ascii=False,
                        ),
                        json.dumps(
                            source.get("matched_keywords") or [],
                            ensure_ascii=False,
                        ),
                        json.dumps(
                            source.get("matched_rare_terms") or [],
                            ensure_ascii=False,
                        ),
                        1 if source.get("cited") else 0,
                        1 if source.get("truncated") else 0,
                    ),
                )
            conn.execute("COMMIT")

    def add_retrieval_run(self, record: dict[str, Any]) -> int:
        columns = [
            "request_id",
            "conversation_id",
            "user_message_id",
            "assistant_message_id",
            "route_action",
            "standalone_query",
            "retrieval_mode",
            "query_type",
            "retrieval_confidence",
            "confidence_reason",
            "weight_profile",
            "dense_weight",
            "lexical_weight",
            "expanded_weight",
            "raw_weight",
            "router_reason",
            "router_fallback",
            "trusted_force",
            "negative_feedback",
            "cache_hit",
            "cache_key",
            "top_k",
            "expanded",
            "attempts",
            "result_status",
            "query_tokens",
            "prompt_tokens",
            "completion_tokens",
            "elapsed_ms",
            "search_queries_json",
            "lexical_keywords_json",
            "raw_bm25_query",
            "retrieval_channels_json",
            "created_at",
        ]
        values = [record.get(column) for column in columns]
        placeholders = ",".join("?" for _ in columns)
        with closing(self.database.connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.execute(
                f"INSERT INTO retrieval_runs({','.join(columns)}) VALUES({placeholders})",
                values,
            )
            conn.execute("COMMIT")
            return int(cursor.lastrowid)

    def get_recent_messages(
        self, conversation_id: str, max_turns: int
    ) -> list[dict[str, Any]]:
        # 一轮通常是 user + assistant，多取一些以容纳澄清、缓存和失败记录。
        limit = max_turns * 4
        with closing(self.database.connect()) as conn:
            rows = conn.execute(
                """SELECT id, role, content, status, created_at, cache_key
                   FROM messages
                   WHERE conversation_id=? AND status NOT IN ('error')
                   ORDER BY created_at DESC, rowid DESC
                   LIMIT ?""",
                (conversation_id, limit),
            ).fetchall()
        messages = [dict(row) for row in rows]
        messages.reverse()
        return messages

    def get_message(self, message_id: str) -> dict[str, Any] | None:
        with closing(self.database.connect()) as conn:
            row = conn.execute(
                "SELECT * FROM messages WHERE id=?", (message_id,)
            ).fetchone()
        return dict(row) if row else None

    def record_feedback(
        self,
        message_id: str,
        rating: int,
        reason: str | None = None,
        *,
        visitor_id: str | None = None,
    ) -> None:
        if rating not in {-1, 1}:
            raise ValueError("rating 只能是 -1 或 1")
        if visitor_id is None and self.get_message(message_id) is None:
            raise ValueError(f"message_id 不存在：{message_id}")
        if visitor_id is not None:
            with closing(self.database.connect()) as conn:
                owned = conn.execute(
                    """SELECT m.id
                       FROM messages m
                       JOIN conversations c ON c.id=m.conversation_id
                       WHERE m.id=? AND c.visitor_id=?""",
                    (message_id, visitor_id),
                ).fetchone()
            if owned is None:
                raise ValueError(f"message_id 不存在：{message_id}")
        now = utc_now()
        with closing(self.database.connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "INSERT INTO feedback(message_id,rating,reason,created_at) VALUES(?,?,?,?)",
                (message_id, rating, reason, now),
            )
            if rating == -1:
                row = conn.execute(
                    "SELECT cache_key FROM messages WHERE id=?", (message_id,)
                ).fetchone()
                if row and row["cache_key"]:
                    conn.execute(
                        "UPDATE answer_cache SET invalidated=1 WHERE cache_key=?",
                        (row["cache_key"],),
                    )
            conn.execute("COMMIT")

    def list_feedback(self, message_id: str) -> list[dict[str, Any]]:
        with closing(self.database.connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM feedback WHERE message_id=? ORDER BY id",
                (message_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def list_retrieval_runs(self, conversation_id: str) -> list[dict[str, Any]]:
        with closing(self.database.connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM retrieval_runs WHERE conversation_id=? ORDER BY id",
                (conversation_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def list_conversations(
        self,
        limit: int = 50,
        *,
        visitor_id: str | None = None,
    ) -> list[dict[str, Any]]:
        where = ""
        params: list[Any] = []
        if visitor_id is not None:
            where = "WHERE c.visitor_id=?"
            params.append(visitor_id)
        params.append(limit)
        with closing(self.database.connect()) as conn:
            rows = conn.execute(
                f"""SELECT c.id,c.title,c.kb_id,c.created_at,c.updated_at,
                          COUNT(m.id) AS message_count
                   FROM conversations c
                   LEFT JOIN messages m ON m.conversation_id=c.id
                   {where}
                   GROUP BY c.id
                   ORDER BY c.updated_at DESC, c.rowid DESC
                   LIMIT ?""",
                params,
            ).fetchall()
        return [dict(row) for row in rows]

    def get_conversation_messages(
        self, conversation_id: str
    ) -> list[dict[str, Any]]:
        with closing(self.database.connect()) as conn:
            message_rows = conn.execute(
                """SELECT id,conversation_id,role,content,status,request_id,
                          cache_key,created_at
                   FROM messages
                   WHERE conversation_id=?
                   ORDER BY rowid""",
                (conversation_id,),
            ).fetchall()
            messages = [dict(row) for row in message_rows]
            if not messages:
                return []
            ids = [message["id"] for message in messages if message["role"] == "assistant"]
            sources_by_message: dict[str, list[dict[str, Any]]] = {
                message_id: [] for message_id in ids
            }
            if ids:
                placeholders = ",".join("?" for _ in ids)
                source_rows = conn.execute(
                    f"""SELECT * FROM message_sources
                        WHERE message_id IN ({placeholders})
                        ORDER BY message_id, source_number""",
                    ids,
                ).fetchall()
                for row in source_rows:
                    item = dict(row)
                    sources_by_message[item["message_id"]].append(
                        {
                            "source_number": item["source_number"],
                            "marker": f"[来源{item['source_number']}]",
                            "chunk_id": item["chunk_id"],
                            "document_id": item["document_id"],
                            "document_title": item["document_title"],
                            "content_type": item["content_type"],
                            "pages": json.loads(item["pages_json"]),
                            "page_start": item["page_start"],
                            "page_end": item["page_end"],
                            "section_paths": json.loads(item["section_paths_json"]),
                            "score": item["score"],
                            "distance": item["distance"],
                            "fused_score": item.get("fused_score"),
                            "dense_similarity": item.get("dense_similarity"),
                            "lexical_score": item.get("lexical_score"),
                            "retrieval_score_type": item.get("retrieval_score_type"),
                            "dense_channel_rank": item.get("dense_channel_rank"),
                            "lexical_channel_rank": item.get("lexical_channel_rank"),
                            "expanded_channel_rank": item.get("expanded_channel_rank"),
                            "raw_channel_rank": item.get("raw_channel_rank"),
                            "fusion_method": item.get("fusion_method"),
                            "retrieval_channels": json.loads(
                                item.get("retrieval_channels_json") or "[]"
                            ),
                            "matched_keywords": json.loads(
                                item.get("matched_keywords_json") or "[]"
                            ),
                            "matched_rare_terms": json.loads(
                                item.get("matched_rare_terms_json") or "[]"
                            ),
                            "cited": bool(item["cited"]),
                            "truncated": bool(item["truncated"]),
                        }
                    )
        for message in messages:
            if message["role"] == "assistant":
                message["sources"] = sources_by_message.get(message["id"], [])
        return messages
