#!/usr/bin/env python3
"""读取 chunks.jsonl，调用百炼 Embedding API，并写入 Chroma 持久化索引。

默认配置：
- 模型：text-embedding-v4
- 维度：1024
- 相似度：cosine
- 批大小：10（该模型官方单次最多 10 条）
- 输入：chunks.jsonl 中每条记录的 embedding_text

脚本是幂等的：已写入且 input_hash、模型、维度未变化的 Chunk 会跳过；
新增或变化的 Chunk 会 upsert；当前 chunks.jsonl 中已不存在的旧 ID 会删除。

示例：
    python build_vector_index.py --dry-run
    python build_vector_index.py
    python build_vector_index.py --rebuild
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from storage_layout import stage_dir as layout_stage_dir


SCRIPT_DIR = Path(__file__).resolve().parent
ENV_PATH = SCRIPT_DIR / ".env"
RETRYABLE_HTTP_STATUS = {408, 425, 429, 500, 502, 503, 504}
V4_DIMENSIONS = {64, 128, 256, 512, 768, 1024, 1536, 2048}

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_env_file(path: Path) -> None:
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"{path.name} 第 {line_number} 行缺少 '='")
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise ValueError(f"{path.name} 第 {line_number} 行变量名不合法")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


def env_path(name: str, default: str) -> Path:
    raw = os.getenv(name, default).strip()
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = SCRIPT_DIR / path
    return path.resolve()


def env_int(name: str, default: int, minimum: int, maximum: int | None = None) -> int:
    raw = os.getenv(name, "")
    if not raw.strip():
        value = default
    else:
        try:
            value = int(raw)
        except ValueError as exc:
            raise ValueError(f"{name} 必须是整数") from exc
    if value < minimum:
        raise ValueError(f"{name} 不能小于 {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} 不能大于 {maximum}")
    return value


@dataclass(frozen=True)
class Config:
    rag_output_dir: Path
    chunks_path: Path
    manifest_path: Path
    report_path: Path
    chroma_dir: Path
    collection_name: str
    api_key: str
    base_url: str
    model: str
    dimension: int
    batch_size: int
    max_retries: int
    timeout_seconds: int

    @classmethod
    def load(cls) -> "Config":
        if ENV_PATH.exists():
            load_env_file(ENV_PATH)
        output_dir = layout_stage_dir("processed")
        raw_chunks = os.getenv("CHUNKS_JSONL_PATH", "").strip()
        raw_manifest = os.getenv("EMBEDDING_MANIFEST_PATH", "").strip()
        raw_report = os.getenv("EMBEDDING_REPORT_PATH", "").strip()
        model = os.getenv("EMBEDDING_MODEL", "text-embedding-v4").strip()
        dimension = env_int("EMBEDDING_DIMENSION", 1024, 1)
        if model == "text-embedding-v4" and dimension not in V4_DIMENSIONS:
            raise ValueError(
                "text-embedding-v4 的 EMBEDDING_DIMENSION 必须是 "
                + "/".join(map(str, sorted(V4_DIMENSIONS)))
            )
        batch_size = env_int("EMBEDDING_BATCH_SIZE", 10, 1, 10)
        collection = os.getenv(
            "CHROMA_COLLECTION", "kb_quickbi_whitepaper_v1_v4_1024"
        ).strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{1,510}[A-Za-z0-9]", collection):
            raise ValueError("CHROMA_COLLECTION 长度或字符不符合 Chroma 命名要求")
        return cls(
            rag_output_dir=output_dir,
            chunks_path=(
                env_path("CHUNKS_JSONL_PATH", raw_chunks)
                if raw_chunks
                else output_dir / "chunks.jsonl"
            ),
            manifest_path=(
                env_path("EMBEDDING_MANIFEST_PATH", raw_manifest)
                if raw_manifest
                else output_dir / "diagnostics" / "legacy_embedding" / "embedding_manifest.jsonl"
            ),
            report_path=(
                env_path("EMBEDDING_REPORT_PATH", raw_report)
                if raw_report
                else output_dir / "diagnostics" / "legacy_embedding" / "embedding_report.json"
            ),
            chroma_dir=env_path(
                "CHROMA_PERSIST_DIR", "data/index/chroma"
            ),
            collection_name=collection,
            api_key=os.getenv("DASHSCOPE_API_KEY", "").strip(),
            base_url=os.getenv(
                "DASHSCOPE_BASE_URL",
                "https://dashscope.aliyuncs.com/compatible-mode/v1",
            ).rstrip("/"),
            model=model,
            dimension=dimension,
            batch_size=batch_size,
            max_retries=env_int("EMBEDDING_MAX_RETRIES", 4, 1, 10),
            timeout_seconds=env_int("EMBEDDING_TIMEOUT_SECONDS", 120, 10, 600),
        )


@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: str
    content_type: str
    page_start: int
    page_end: int
    corpus_version: int
    chunk_hash: str
    document_id: str
    embedding_text: str
    input_hash: str
    input_chars: int


def load_chunks(path: Path) -> list[ChunkRecord]:
    if not path.is_file():
        raise FileNotFoundError(
            f"chunks.jsonl 不存在：{path}。请先运行 python build_chunks.py"
        )
    records: list[ChunkRecord] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                chunk_id = str(raw["chunk_id"])
                text = raw["embedding_text"]
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("embedding_text 为空")
                if chunk_id in seen:
                    raise ValueError(f"chunk_id 重复：{chunk_id}")
                seen.add(chunk_id)
                records.append(
                    ChunkRecord(
                        chunk_id=chunk_id,
                        content_type=str(raw["content_type"]),
                        page_start=int(raw["page_start"]),
                        page_end=int(raw["page_end"]),
                        corpus_version=int(raw.get("corpus_version", 1)),
                        chunk_hash=str(raw.get("chunk_hash") or sha256_text(text)),
                        document_id=str(raw["document_id"]),
                        embedding_text=text,
                        input_hash=sha256_text(text),
                        input_chars=len(text),
                    )
                )
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(f"{path.name} 第 {line_number} 行不合法：{exc}") from exc
    if not records:
        raise ValueError("chunks.jsonl 中没有记录")
    return records


def parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return min(max(float(value), 0.5), 60.0)
    except ValueError:
        return None


def retry_delay(attempt: int, retry_after: float | None) -> float:
    if retry_after is not None:
        return retry_after
    return min(1.5 * (2 ** (attempt - 1)) + random.random(), 20.0)


def request_embeddings(
    cfg: Config, texts: list[str]
) -> tuple[list[list[float]], int]:
    if not cfg.api_key:
        raise RuntimeError(f"请在 {ENV_PATH} 中填写 DASHSCOPE_API_KEY")
    url = f"{cfg.base_url}/embeddings"
    headers = {
        "Authorization": f"Bearer {cfg.api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": cfg.model,
        "input": texts,
        "dimensions": cfg.dimension,
        "encoding_format": "float",
    }
    last_error = "未知错误"
    for attempt in range(1, cfg.max_retries + 1):
        retry_after: float | None = None
        try:
            response = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=(15, cfg.timeout_seconds),
            )
        except requests.RequestException as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        else:
            if response.status_code == 200:
                try:
                    result = response.json()
                    items = sorted(result["data"], key=lambda item: item["index"])
                    if len(items) != len(texts):
                        raise ValueError(
                            f"返回向量数 {len(items)} != 输入数 {len(texts)}"
                        )
                    vectors: list[list[float]] = []
                    for expected_index, item in enumerate(items):
                        if int(item["index"]) != expected_index:
                            raise ValueError("返回 index 不连续")
                        vector = item["embedding"]
                        if not isinstance(vector, list) or len(vector) != cfg.dimension:
                            actual = len(vector) if isinstance(vector, list) else "非数组"
                            raise ValueError(
                                f"向量维度异常：期望 {cfg.dimension}，实际 {actual}"
                            )
                        vectors.append([float(value) for value in vector])
                    usage = result.get("usage") or {}
                    return vectors, int(usage.get("total_tokens") or 0)
                except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                    last_error = f"响应解析失败：{exc}"
            elif response.status_code in RETRYABLE_HTTP_STATUS:
                detail = response.text[:500].replace("\n", " ")
                last_error = f"HTTP {response.status_code}: {detail}"
                retry_after = parse_retry_after(response.headers.get("Retry-After"))
            else:
                detail = response.text[:800].replace("\n", " ")
                raise RuntimeError(
                    f"Embedding API 返回 HTTP {response.status_code}: {detail}"
                )
        if attempt < cfg.max_retries:
            time.sleep(retry_delay(attempt, retry_after))
    raise RuntimeError(f"Embedding API 失败（重试 {cfg.max_retries} 次）：{last_error}")


def open_collection(cfg: Config, rebuild: bool) -> Any:
    try:
        import chromadb
    except ImportError as exc:
        raise RuntimeError("缺少 chromadb，请运行 pip install -r requirements.txt") from exc

    cfg.chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(cfg.chroma_dir))
    expected = {
        "embedding_model": cfg.model,
        "embedding_dimension": cfg.dimension,
        "distance": "cosine",
    }
    if rebuild:
        try:
            client.delete_collection(cfg.collection_name)
            print(f"已删除旧 collection：{cfg.collection_name}")
        except Exception:
            pass
    collection = client.get_or_create_collection(
        name=cfg.collection_name,
        metadata={**expected, "hnsw:space": "cosine"},
        embedding_function=None,
    )
    metadata = collection.metadata or {}
    mismatches = []
    for key, value in expected.items():
        existing = metadata.get(key)
        if key == "embedding_dimension" and existing is not None:
            try:
                existing = int(existing)
            except (TypeError, ValueError):
                pass
        if existing != value:
            mismatches.append(f"{key}: 现有={existing!r}，期望={value!r}")
    if mismatches:
        raise RuntimeError(
            "Chroma collection 配置不匹配，请更换 CHROMA_COLLECTION 或使用 --rebuild："
            + "；".join(mismatches)
        )
    return collection


def vector_metadata(cfg: Config, chunk: ChunkRecord) -> dict[str, Any]:
    return {
        "document_id": chunk.document_id,
        "corpus_version": chunk.corpus_version,
        "content_type": chunk.content_type,
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
        "chunk_hash": chunk.chunk_hash,
        "embedding_input_hash": chunk.input_hash,
        "embedding_model": cfg.model,
        "embedding_dimension": cfg.dimension,
    }


def existing_records(
    collection: Any,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    result = collection.get(include=["metadatas"])
    ids = result.get("ids") or []
    metadatas = result.get("metadatas") or []
    mapping: dict[str, dict[str, Any]] = {}
    for index, item_id in enumerate(ids):
        metadata = metadatas[index] if index < len(metadatas) else None
        mapping[str(item_id)] = metadata if isinstance(metadata, dict) else {}
    return mapping, [str(item) for item in ids]


def is_current(cfg: Config, metadata: dict[str, Any], chunk: ChunkRecord) -> bool:
    try:
        same_dimension = int(metadata.get("embedding_dimension")) == cfg.dimension
    except (TypeError, ValueError):
        same_dimension = False
    return (
        metadata.get("embedding_input_hash") == chunk.input_hash
        and metadata.get("embedding_model") == cfg.model
        and same_dimension
    )


def write_jsonl_atomic(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="只比较现有索引，不调用 API、不写索引")
    parser.add_argument("--rebuild", action="store_true", help="删除当前 collection 后完整重建")
    args = parser.parse_args()
    started = time.monotonic()
    try:
        cfg = Config.load()
        chunks = load_chunks(cfg.chunks_path)
        collection = open_collection(cfg, rebuild=args.rebuild)
        existing, existing_ids = existing_records(collection)
        current_ids = {chunk.chunk_id for chunk in chunks}
        stale_ids = sorted(set(existing_ids) - current_ids)
        pending = [
            chunk
            for chunk in chunks
            if chunk.chunk_id not in existing
            or not is_current(cfg, existing[chunk.chunk_id], chunk)
        ]
        unchanged = len(chunks) - len(pending)
        print(
            f"Chunk 总数 {len(chunks)}：已是最新 {unchanged}，"
            f"需要向量化 {len(pending)}，待删除旧 ID {len(stale_ids)}"
        )
        if args.dry_run:
            print(
                f"DRY RUN：collection={cfg.collection_name}，模型={cfg.model}，"
                f"维度={cfg.dimension}，批大小={cfg.batch_size}；未调用 API"
            )
            return 0
        if pending and not cfg.api_key:
            raise RuntimeError(f"请在 {ENV_PATH} 中填写 DASHSCOPE_API_KEY")

        api_batches = 0
        total_tokens = 0
        indexed_ids: set[str] = set()
        for start in range(0, len(pending), cfg.batch_size):
            batch = pending[start : start + cfg.batch_size]
            vectors, tokens = request_embeddings(
                cfg, [chunk.embedding_text for chunk in batch]
            )
            collection.upsert(
                ids=[chunk.chunk_id for chunk in batch],
                embeddings=vectors,
                metadatas=[vector_metadata(cfg, chunk) for chunk in batch],
            )
            indexed_ids.update(chunk.chunk_id for chunk in batch)
            api_batches += 1
            total_tokens += tokens
            print(
                f"向量化进度 {min(start + cfg.batch_size, len(pending))}/{len(pending)}"
                f"；本批 {len(batch)} 条，累计 tokens={total_tokens}"
            )

        if stale_ids:
            collection.delete(ids=stale_ids)
            print(f"已删除过期向量 {len(stale_ids)} 条")
        final_count = collection.count()
        if final_count != len(chunks):
            raise RuntimeError(
                f"索引数量不一致：Chroma={final_count}，chunks.jsonl={len(chunks)}"
            )

        now = utc_now()
        manifest = [
            {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "content_type": chunk.content_type,
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
                "chunk_hash": chunk.chunk_hash,
                "embedding_input_hash": chunk.input_hash,
                "embedding_input_chars": chunk.input_chars,
                "embedding_model": cfg.model,
                "embedding_dimension": cfg.dimension,
                "collection": cfg.collection_name,
                "status": "indexed" if chunk.chunk_id in indexed_ids else "unchanged",
                "updated_at": now if chunk.chunk_id in indexed_ids else None,
            }
            for chunk in chunks
        ]
        write_jsonl_atomic(cfg.manifest_path, manifest)
        elapsed = round(time.monotonic() - started, 2)
        report = {
            "generated_at": now,
            "chunks_file": str(cfg.chunks_path),
            "manifest_file": str(cfg.manifest_path),
            "chroma_dir": str(cfg.chroma_dir),
            "collection": cfg.collection_name,
            "embedding": {
                "provider": "alibaba_model_studio",
                "model": cfg.model,
                "dimension": cfg.dimension,
                "distance": "cosine",
                "batch_size": cfg.batch_size,
                "base_url": cfg.base_url,
            },
            "run": {
                "chunks_total": len(chunks),
                "unchanged": unchanged,
                "indexed": len(indexed_ids),
                "api_batches": api_batches,
                "api_tokens": total_tokens,
                "stale_ids_deleted": len(stale_ids),
                "collection_count": final_count,
                "elapsed_seconds": elapsed,
            },
        }
        cfg.report_path.parent.mkdir(parents=True, exist_ok=True)
        cfg.report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(
            f"完成：collection 共 {final_count} 条向量；API {api_batches} 批，"
            f"tokens={total_tokens}；耗时 {elapsed} 秒"
        )
        print(f"Chroma：{cfg.chroma_dir}")
        print(f"清单：{cfg.manifest_path}")
        print(f"报告：{cfg.report_path}")
        return 0
    except Exception as exc:
        print(f"运行失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
