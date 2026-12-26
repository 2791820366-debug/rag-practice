"""完全重复问题的回答缓存。"""

from __future__ import annotations

import json
from contextlib import closing
from datetime import datetime, timedelta, timezone
from typing import Any

from .database import Database


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime) -> str:
    return value.isoformat(timespec="seconds")


class CacheRepository:
    def __init__(self, database: Database):
        self.database = database

    def get(self, cache_key: str) -> dict[str, Any] | None:
        now = _iso(_utc_now())
        with closing(self.database.connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM answer_cache WHERE cache_key=?", (cache_key,)
            ).fetchone()
            if row is None or row["invalidated"] or row["expires_at"] <= now:
                if row is not None and not row["invalidated"] and row["expires_at"] <= now:
                    conn.execute(
                        "UPDATE answer_cache SET invalidated=1 WHERE cache_key=?",
                        (cache_key,),
                    )
                conn.execute("COMMIT")
                return None
            conn.execute(
                "UPDATE answer_cache SET hit_count=hit_count+1 WHERE cache_key=?",
                (cache_key,),
            )
            conn.execute("COMMIT")
            result = dict(row)
        result["sources"] = json.loads(result.pop("sources_json"))
        result["warnings"] = json.loads(result.pop("warnings_json"))
        return result

    def put(
        self,
        *,
        cache_key: str,
        question_normalized: str,
        answer: str,
        sources: list[dict[str, Any]],
        warnings: list[str],
        kb_id: str,
        corpus_fingerprint: str,
        answer_prompt_hash: str,
        embedding_model: str,
        llm_model: str,
        ttl_hours: int,
    ) -> None:
        now = _utc_now()
        with closing(self.database.connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """INSERT INTO answer_cache
                   (cache_key,question_normalized,answer,sources_json,warnings_json,
                    kb_id,corpus_fingerprint,answer_prompt_hash,embedding_model,llm_model,
                    created_at,expires_at,hit_count,invalidated)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,0,0)
                   ON CONFLICT(cache_key) DO UPDATE SET
                    answer=excluded.answer,
                    sources_json=excluded.sources_json,
                    warnings_json=excluded.warnings_json,
                    created_at=excluded.created_at,
                    expires_at=excluded.expires_at,
                    invalidated=0""",
                (
                    cache_key,
                    question_normalized,
                    answer,
                    json.dumps(sources, ensure_ascii=False),
                    json.dumps(warnings, ensure_ascii=False),
                    kb_id,
                    corpus_fingerprint,
                    answer_prompt_hash,
                    embedding_model,
                    llm_model,
                    _iso(now),
                    _iso(now + timedelta(hours=ttl_hours)),
                ),
            )
            conn.execute("COMMIT")
