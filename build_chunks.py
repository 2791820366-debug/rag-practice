#!/usr/bin/env python3
"""把 MinerU Content List V2 标准化并切分为可检索的 RAG Chunks。

特点：
- 外层页数组下标作为 page_idx，展示页码为 page_idx + 1；
- 用标题栈补充 document_title / section_path，不把标题单独做成 Chunk；
- 直接读取增强 V2 中 image/chart 块的 content.vlm_description；
- 正文按同页、同章节连续聚合到目标字符数，默认不跨页、不做块间重叠；
- 过长正文/视觉描述按句子边界拆分，表格按行拆分并在子块重复表头；
- page_header、page_number、page_footer 保留在 normalized_blocks，但不参与检索；
- 不修改 MinerU 原始 JSON，不把任何正文或密钥打印到终端。

输出：
    <RAG_DATA_ROOT>/processed/<DOCUMENT_ID>/v<N>/chunks.jsonl
    --diagnostics 时额外输出：
        diagnostics/normalized_blocks.jsonl
        diagnostics/preprocess_report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from storage_layout import stage_dir as layout_stage_dir


SCRIPT_DIR = Path(__file__).resolve().parent
ENV_PATH = SCRIPT_DIR / ".env"

TEXT_TYPES = {"paragraph"}
VISUAL_TYPES = {"image", "chart"}
NON_RETRIEVAL_TYPES = {"title", "page_header", "page_number", "page_footer"}
DESCRIPTION_FIELD = "vlm_description"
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


def env_int(name: str, default: int, minimum: int) -> int:
    raw = os.getenv(name, "")
    if not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} 必须是整数") from exc
    if value < minimum:
        raise ValueError(f"{name} 不能小于 {minimum}")
    return value


@dataclass(frozen=True)
class Config:
    mineru_output_dir: Path
    v2_json_path: Path | None
    rag_output_dir: Path
    document_id: str
    document_title_override: str
    corpus_version: int
    target_chars: int
    min_chars: int
    max_chars: int
    overlap_chars: int

    @classmethod
    def load(cls) -> "Config":
        if ENV_PATH.exists():
            load_env_file(ENV_PATH)
        mineru_override = os.getenv("RAG_MINERU_OUTPUT_DIR", "").strip()
        output_dir = (
            env_path("RAG_MINERU_OUTPUT_DIR", mineru_override)
            if mineru_override
            else layout_stage_dir("mineru")
        )
        processed_override = os.getenv("RAG_PROCESSED_OUTPUT_DIR", "").strip()
        processed_dir = (
            env_path("RAG_PROCESSED_OUTPUT_DIR", processed_override)
            if processed_override
            else layout_stage_dir("processed")
        )
        raw_v2 = os.getenv("MINERU_V2_JSON_PATH", "").strip()
        v2_path = env_path("MINERU_V2_JSON_PATH", raw_v2) if raw_v2 else None
        document_id = os.getenv(
            "DOCUMENT_ID", "quickbi_whitepaper"
        ).strip()
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", document_id):
            raise ValueError("DOCUMENT_ID 只能包含字母、数字、下划线、点和短横线")
        target = env_int("CHUNK_TARGET_CHARS", 500, 80)
        minimum = env_int("CHUNK_MIN_CHARS", 400, 1)
        maximum = env_int("CHUNK_MAX_CHARS", 600, 100)
        overlap = env_int("CHUNK_OVERLAP_CHARS", 0, 0)
        if not minimum <= target <= maximum:
            raise ValueError("必须满足 CHUNK_MIN_CHARS <= CHUNK_TARGET_CHARS <= CHUNK_MAX_CHARS")
        if overlap >= maximum:
            raise ValueError("CHUNK_OVERLAP_CHARS 必须小于 CHUNK_MAX_CHARS")
        return cls(
            mineru_output_dir=output_dir,
            v2_json_path=v2_path,
            rag_output_dir=processed_dir,
            document_id=document_id,
            document_title_override=os.getenv(
                "DOCUMENT_TITLE", ""
            ).strip(),
            corpus_version=env_int("CORPUS_VERSION", 1, 1),
            target_chars=target,
            min_chars=minimum,
            max_chars=maximum,
            overlap_chars=overlap,
        )


def locate_v2_json(cfg: Config, override: Path | None) -> Path:
    if override is not None:
        path = override.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"V2 JSON 不存在：{path}")
        return path
    if cfg.v2_json_path is not None:
        if not cfg.v2_json_path.is_file():
            raise FileNotFoundError(f"V2 JSON 不存在：{cfg.v2_json_path}")
        return cfg.v2_json_path
    extracted = cfg.mineru_output_dir / "extracted"
    enriched = sorted(extracted.rglob("*_content_list_v2.enriched.json"))
    if len(enriched) == 1:
        return enriched[0]
    if len(enriched) > 1:
        raise RuntimeError(
            f"找到 {len(enriched)} 个增强 V2，请在 .env 设置 MINERU_V2_JSON_PATH"
        )
    raw = [
        path
        for path in sorted(extracted.rglob("*_content_list_v2.json"))
        if not path.name.endswith(".enriched.json")
    ]
    if raw:
        raise FileNotFoundError(
            "发现原始 Content List V2，但没有增强版本；请先运行 "
            "python enrich_content_list_v2.py --reuse-existing"
        )
    if len(enriched) != 1:
        raise RuntimeError(
            f"应自动发现 1 个 *_content_list_v2.enriched.json，实际找到 {len(enriched)} 个；"
            "请在 .env 设置 MINERU_V2_JSON_PATH"
        )
    return enriched[0]


# ---------------------------------------------------------------------------
# 内容提取与表格解析
# ---------------------------------------------------------------------------


def span_text(span: dict[str, Any]) -> str:
    span_type = str(span.get("type") or "")
    value = span.get("content")
    if value is None:
        value = span.get("text")
    if not isinstance(value, str):
        return ""
    if span_type.startswith("equation"):
        latex = value.strip()
        if latex and not (latex.startswith("$") and latex.endswith("$")):
            return f"${latex}$"
        return latex
    return value


def join_spans(spans: Any) -> str:
    if isinstance(spans, str):
        return spans.strip()
    if not isinstance(spans, list):
        return ""
    return "".join(span_text(item) for item in spans if isinstance(item, dict)).strip()


def text_fragments(value: Any) -> list[str]:
    fragments: list[str] = []

    def visit(item: Any) -> None:
        if isinstance(item, str):
            cleaned = item.strip()
            if cleaned:
                fragments.append(cleaned)
        elif isinstance(item, list):
            for child in item:
                visit(child)
        elif isinstance(item, dict):
            for key in ("text", "content"):
                if key in item:
                    visit(item[key])
                    break

    visit(value)
    return fragments


def extract_list_text(content: Any) -> str:
    if not isinstance(content, dict):
        return ""
    items = content.get("list_items")
    if not isinstance(items, list):
        return join_spans(content.get("content"))
    lines: list[str] = []
    ordered = str(content.get("attribute") or "").lower() == "ordered"
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            continue
        body_value = item.get("item_content")
        if isinstance(body_value, list):
            body = join_spans(body_value)
        else:
            body = text_fragments(body_value)[0] if text_fragments(body_value) else ""
        if body:
            prefix = f"{index}. " if ordered else "- "
            lines.append(prefix + body)
    return "\n".join(lines)


@dataclass
class HtmlCell:
    text_parts: list[str] = field(default_factory=list)
    colspan: int = 1
    rowspan: int = 1
    is_header: bool = False

    @property
    def text(self) -> str:
        value = "".join(self.text_parts).replace("\xa0", " ")
        return " ".join(value.split())


class TableHtmlParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[HtmlCell]] = []
        self._row: list[HtmlCell] | None = None
        self._cell: HtmlCell | None = None
        self._all_text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag == "tr":
            self._row = []
        elif tag in {"td", "th"} and self._row is not None:
            attributes = {key.lower(): value for key, value in attrs}
            self._cell = HtmlCell(
                colspan=self._int_attr(attributes.get("colspan")),
                rowspan=self._int_attr(attributes.get("rowspan")),
                is_header=tag == "th",
            )
        elif tag == "br" and self._cell is not None:
            self._cell.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        self._all_text.append(data)
        if self._cell is not None:
            self._cell.text_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in {"td", "th"} and self._cell is not None and self._row is not None:
            self._row.append(self._cell)
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if self._row:
                self.rows.append(self._row)
            self._row = None

    @staticmethod
    def _int_attr(value: str | None) -> int:
        try:
            return max(int(value or "1"), 1)
        except ValueError:
            return 1

    @property
    def fallback_text(self) -> str:
        return " ".join("".join(self._all_text).replace("\xa0", " ").split())


def table_row_text(row: list[HtmlCell]) -> str:
    return " | ".join(cell.text for cell in row).strip()


def parse_table(content: dict[str, Any]) -> tuple[list[str], list[str], list[HtmlCell]]:
    html = content.get("html")
    parser = TableHtmlParser()
    if isinstance(html, str) and html:
        parser.feed(html)
        parser.close()
    rows = [table_row_text(row) for row in parser.rows]
    rows = [row for row in rows if row]
    if not rows and parser.fallback_text:
        rows = [parser.fallback_text]
    first_row = parser.rows[0] if parser.rows else []
    captions = text_fragments(content.get("table_caption"))
    footnotes = text_fragments(content.get("table_footnote"))
    return rows, captions + footnotes, first_row


# ---------------------------------------------------------------------------
# 标准化
# ---------------------------------------------------------------------------


def source_ref(block: dict[str, Any]) -> dict[str, Any]:
    return {
        "block_id": block["block_id"],
        "block_idx": block["block_idx"],
        "block_type": block["type"],
        "page_idx": block["page_idx"],
        "page_no": block["page_no"],
        "bbox": block.get("bbox"),
        "section_path": block.get("section_path") or [],
    }


def make_embedding_text(
    document_title: str, section_paths: list[list[str]], text: str
) -> str:
    context = [document_title]
    if len(section_paths) == 1:
        context.append(" > ".join(section_paths[0]))
    elif section_paths:
        context.append(
            "相关章节：" + "；".join(" > ".join(path) for path in section_paths)
        )
    return "\n".join(part for part in context if part) + "\n\n" + text


def detect_document_title(pages: list[Any]) -> str:
    for page in pages:
        if not isinstance(page, list):
            continue
        for raw in page:
            if not isinstance(raw, dict) or raw.get("type") != "title":
                continue
            content = raw.get("content")
            if not isinstance(content, dict):
                continue
            title = join_spans(content.get("title_content"))
            if title:
                return title
    return ""


def normalize_blocks(
    cfg: Config,
    json_path: Path,
    pages: list[Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    detected_title = detect_document_title(pages)
    document_title = cfg.document_title_override or detected_title or cfg.document_id
    heading_stack: list[tuple[int, str, bool]] = []
    normalized: list[dict[str, Any]] = []
    stats = Counter()
    vlm_present = Counter()
    vlm_missing = Counter()
    first_level1_seen = False

    for page_idx, raw_page in enumerate(pages):
        if not isinstance(raw_page, list):
            raise ValueError(f"第 {page_idx} 页不是 Block 数组")
        page_no = page_idx + 1
        for block_idx, raw in enumerate(raw_page):
            if not isinstance(raw, dict):
                continue
            block_type = str(raw.get("type") or "unknown")
            content = raw.get("content")
            if not isinstance(content, dict):
                content = {}
            stats[block_type] += 1
            block_id = f"{cfg.document_id}:p{page_no:04d}:b{block_idx:04d}"
            text = ""
            captions: list[str] = []
            footnotes: list[str] = []
            image_path: str | None = None
            retrieval_eligible = False
            section_path: list[str] = []
            heading_level: int | None = None
            is_document_title = False

            if block_type == "title":
                text = join_spans(content.get("title_content"))
                try:
                    level = max(int(content.get("level", 1)), 1)
                except (TypeError, ValueError):
                    level = 1
                heading_level = level
                if text:
                    is_doc_title = level == 1 and not first_level1_seen
                    is_document_title = is_doc_title
                    while heading_stack and heading_stack[-1][0] >= level:
                        heading_stack.pop()
                    heading_stack.append((level, text, is_doc_title))
                    if is_doc_title:
                        first_level1_seen = True
                section_path = [
                    title
                    for _, title, is_doc_title in heading_stack
                    if not is_doc_title
                ]
            else:
                section_path = [
                    title
                    for _, title, is_doc_title in heading_stack
                    if not is_doc_title
                ]

            if block_type == "paragraph":
                text = join_spans(content.get("paragraph_content"))
                retrieval_eligible = bool(text)
            elif block_type == "list":
                text = extract_list_text(content)
                retrieval_eligible = bool(text)
            elif block_type in NON_RETRIEVAL_TYPES and block_type != "title":
                text = join_spans(content.get(f"{block_type}_content"))
            elif block_type in VISUAL_TYPES:
                source = content.get("image_source")
                if isinstance(source, dict) and isinstance(source.get("path"), str):
                    image_path = source["path"].replace("\\", "/")
                caption_key = (
                    "image_caption" if block_type == "image" else "chart_caption"
                )
                footnote_key = (
                    "image_footnote" if block_type == "image" else "chart_footnote"
                )
                captions = text_fragments(content.get(caption_key))
                footnotes = text_fragments(content.get(footnote_key))
                vlm_value = content.get(DESCRIPTION_FIELD)
                vlm_description = (
                    vlm_value.strip() if isinstance(vlm_value, str) else ""
                )
                if vlm_description:
                    vlm_present[block_type] += 1
                else:
                    vlm_missing[block_type] += 1
                native = content.get("content")
                native_text = native.strip() if isinstance(native, str) else ""
                body_parts: list[str] = []
                if captions:
                    body_parts.append("图题：" + "；".join(captions))
                if vlm_description:
                    body_parts.append(vlm_description)
                elif native_text:
                    body_parts.append(native_text)
                elif footnotes:
                    body_parts.append("图注：" + "；".join(footnotes))
                text = "\n\n".join(body_parts).strip()
                retrieval_eligible = bool(text)
            elif block_type == "table":
                source = content.get("image_source")
                if isinstance(source, dict) and isinstance(source.get("path"), str):
                    image_path = source["path"].replace("\\", "/")
                rows, notes, first_row = parse_table(content)
                table_text = "\n".join(rows)
                if notes:
                    table_text += "\n\n" + "\n".join(notes)
                text = table_text.strip()
                captions = text_fragments(content.get("table_caption"))
                footnotes = text_fragments(content.get("table_footnote"))
                retrieval_eligible = bool(text)

            normalized_block: dict[str, Any] = {
                "block_id": block_id,
                "document_id": cfg.document_id,
                "document_title": document_title,
                "page_idx": page_idx,
                "page_no": page_no,
                "block_idx": block_idx,
                "type": block_type,
                "bbox": raw.get("bbox"),
                "section_path": section_path,
                "text": text,
                "captions": captions,
                "footnotes": footnotes,
                "image_path": image_path,
                "retrieval_eligible": retrieval_eligible,
            }
            if block_type in VISUAL_TYPES:
                normalized_block["has_vlm_description"] = bool(
                    isinstance(content.get(DESCRIPTION_FIELD), str)
                    and content.get(DESCRIPTION_FIELD, "").strip()
                )
            if block_type == "title":
                normalized_block["heading_level"] = heading_level or 1
                normalized_block["is_document_title"] = is_document_title
            if block_type == "table":
                rows, _, first_row = parse_table(content)
                normalized_block["table_rows"] = rows
                normalized_block["table_header_like"] = (
                    any(cell.is_header for cell in first_row)
                    or content.get("table_type") == "simple_table"
                )
            normalized.append(normalized_block)

    meta = {
        "document_title": document_title,
        "title_source": (
            "env_override"
            if cfg.document_title_override
            else "detected"
            if detected_title
            else "document_id_fallback"
        ),
        "raw_block_counts": dict(sorted(stats.items())),
        "vlm_present_by_type": dict(sorted(vlm_present.items())),
        "vlm_missing_by_type": dict(sorted(vlm_missing.items())),
    }
    return normalized, meta


# ---------------------------------------------------------------------------
# 切分
# ---------------------------------------------------------------------------


SENTENCE_UNIT_RE = re.compile(
    r".+?(?:[。！？!?；;]+[”’\"'）】)》]*|\n+|$)", re.DOTALL
)


def split_sentence_units(text: str) -> list[str]:
    units = [unit for unit in SENTENCE_UNIT_RE.findall(text) if unit]
    if not units:
        return [text] if text else []
    # 正则的最后分支可能产生空或重复覆盖；若拼回不相等则保守退回整段。
    if "".join(units) != text:
        return [text]
    return units


def split_oversized_text(
    text: str, max_chars: int, overlap_chars: int = 0
) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    units: list[str] = []
    for unit in split_sentence_units(text):
        if len(unit) <= max_chars:
            units.append(unit)
            continue
        step = max(max_chars - overlap_chars, 1)
        cursor = 0
        while cursor < len(unit):
            piece = unit[cursor : cursor + step]
            if piece.strip():
                units.append(piece)
            if cursor + step >= len(unit):
                break
            cursor += step

    parts: list[str] = []
    current = ""
    for unit in units:
        if current and len(current) + len(unit) > max_chars:
            parts.append(current.strip())
            if overlap_chars:
                current = current[-overlap_chars:] + unit
                while len(current) > max_chars:
                    current = current[1:]
            else:
                current = unit
        else:
            current += unit
    if current.strip():
        parts.append(current.strip())
    return [part for part in parts if part]


def make_chunk(
    cfg: Config,
    ordinal: int,
    document_title: str,
    content_type: str,
    text: str,
    blocks: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    pages = [block["page_no"] for block in blocks]
    section_paths: list[list[str]] = []
    for block in blocks:
        path = block.get("section_path") or []
        if path and path not in section_paths:
            section_paths.append(path)
    section_path: list[str] = []
    if section_paths:
        section_path = list(section_paths[0])
        for other in section_paths[1:]:
            common: list[str] = []
            for left, right in zip(section_path, other):
                if left != right:
                    break
                common.append(left)
            section_path = common
    image_refs = sorted(
        {
            block["image_path"]
            for block in blocks
            if isinstance(block.get("image_path"), str)
        }
    )
    chunk_id = (
        f"{cfg.document_id}_v{cfg.corpus_version}_{ordinal:05d}"
    )
    result: dict[str, Any] = {
        "chunk_id": chunk_id,
        "document_id": cfg.document_id,
        "document_title": document_title,
        "corpus_version": cfg.corpus_version,
        "ordinal": ordinal,
        "content_type": content_type,
        "section_path": section_path,
        "section_paths": section_paths,
        "page_start": min(pages) if pages else None,
        "page_end": max(pages) if pages else None,
        "pages": sorted(set(pages)),
        "text": text,
        "char_count": len(text),
        "embedding_text": make_embedding_text(document_title, section_paths, text),
        "image_refs": image_refs,
        "source_refs": [source_ref(block) for block in blocks],
        "chunk_hash": sha256_text(text),
        "chunker_version": "structure-aware-v1",
    }
    if extra:
        result.update(extra)
    return result


def build_text_chunks(
    cfg: Config,
    normalized: list[dict[str, Any]],
    document_title: str,
    chunks: list[dict[str, Any]],
) -> None:
    pending: list[dict[str, Any]] = []
    pending_text = ""
    pending_headings: list[dict[str, Any]] = []
    active_page: int | None = None

    def flush() -> None:
        nonlocal pending, pending_text, pending_headings
        if pending and pending_text.strip():
            chunks.append(
                make_chunk(
                    cfg,
                    len(chunks),
                    document_title,
                    "text",
                    pending_text.strip(),
                    pending,
                )
            )
        pending, pending_text, pending_headings = [], "", []

    for block in normalized:
        page_no = block["page_no"]
        if active_page is not None and page_no != active_page:
            flush()
            pending_headings = []
        active_page = page_no

        if block["type"] == "title":
            if not block.get("is_document_title") and block["text"].strip():
                level = int(block.get("heading_level") or 1)
                if (
                    pending_headings
                    and level <= int(pending_headings[-1].get("heading_level") or 1)
                ):
                    pending_headings = [block]
                else:
                    pending_headings.append(block)
            continue

        if not block["retrieval_eligible"]:
            continue
        if block["type"] not in TEXT_TYPES:
            flush()
            continue

        text = block["text"].strip()
        if not text:
            continue

        heading_parts = [
            "#" * int(heading.get("heading_level") or 1)
            + " "
            + heading["text"].strip()
            for heading in pending_headings
            if heading["text"].strip()
        ]
        piece = text
        if heading_parts:
            piece = "\n\n".join(heading_parts + [text])
        new_sources = pending_headings + [block]

        if len(piece) > cfg.max_chars:
            flush()
            parts = split_oversized_text(
                piece, cfg.max_chars, cfg.overlap_chars
            )
            for part_index, part in enumerate(parts, start=1):
                chunks.append(
                    make_chunk(
                        cfg,
                        len(chunks),
                        document_title,
                        "text",
                        part,
                        new_sources,
                        {
                            "split_from_block": True,
                            "part_index": part_index,
                            "part_count": len(parts),
                        },
                    )
                )
            pending_headings = []
            continue

        if pending and len(pending_text) + 2 + len(piece) <= cfg.max_chars:
            pending.extend(new_sources)
            pending_text += "\n\n" + piece
            pending_headings = []
        else:
            flush()
            pending = new_sources
            pending_text = piece
            pending_headings = []
    flush()


def build_visual_chunks(
    cfg: Config,
    normalized: list[dict[str, Any]],
    document_title: str,
    chunks: list[dict[str, Any]],
) -> None:
    for block in normalized:
        if block["type"] not in VISUAL_TYPES or not block["retrieval_eligible"]:
            continue
        parts = split_oversized_text(
            block["text"], cfg.max_chars, cfg.overlap_chars
        )
        for part_index, part in enumerate(parts, start=1):
            extra: dict[str, Any] = {
                "part_index": part_index,
                "part_count": len(parts),
            }
            if block.get("image_path"):
                extra["image_path"] = block["image_path"]
            chunks.append(
                make_chunk(
                    cfg,
                    len(chunks),
                    document_title,
                    block["type"],
                    part,
                    [block],
                    extra,
                )
            )


def split_table_rows(
    rows: list[str],
    first_row_is_header: bool,
    max_chars: int,
) -> list[str]:
    full = "\n".join(rows)
    if len(full) <= max_chars:
        return [full] if full else []
    header: list[str] = []
    body = rows
    if first_row_is_header and rows:
        header = [rows[0]]
        body = rows[1:]
    parts: list[str] = []
    current: list[str] = header.copy()
    current_len = len("\n".join(current))

    def flush() -> None:
        nonlocal current, current_len
        if current and not (header and current == header):
            parts.append("\n".join(current))
        current = header.copy()
        current_len = len("\n".join(current))

    for row in body:
        row_parts = (
            [row]
            if len(row) + len("\n".join(header)) + 1 <= max_chars
            else split_oversized_text(row, max(max_chars - len("\n".join(header)) - 1, 1))
        )
        for row_part in row_parts:
            candidate_len = current_len + (1 if current else 0) + len(row_part)
            if current_len and candidate_len > max_chars:
                flush()
            if current:
                current.append(row_part)
                current_len += 1 + len(row_part)
            else:
                current = [row_part]
                current_len = len(row_part)
    flush()
    return parts


def build_table_chunks(
    cfg: Config,
    normalized: list[dict[str, Any]],
    document_title: str,
    chunks: list[dict[str, Any]],
) -> None:
    for block in normalized:
        if block["type"] != "table" or not block["retrieval_eligible"]:
            continue
        rows = block.get("table_rows") or []
        parts = split_table_rows(
            rows, bool(block.get("table_header_like")), cfg.max_chars
        )
        for part_index, part in enumerate(parts, start=1):
            extra: dict[str, Any] = {
                "part_index": part_index,
                "part_count": len(parts),
            }
            if block.get("image_path"):
                extra["image_path"] = block["image_path"]
            chunks.append(
                make_chunk(
                    cfg,
                    len(chunks),
                    document_title,
                    "table",
                    part,
                    [block],
                    extra,
                )
            )


# ---------------------------------------------------------------------------
# 输出与报告
# ---------------------------------------------------------------------------


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def length_summary(values: list[int]) -> dict[str, Any]:
    if not values:
        return {"count": 0}
    ordered = sorted(values)

    def quantile(fraction: float) -> int:
        return ordered[min(len(ordered) - 1, int(fraction * (len(ordered) - 1)))]

    return {
        "count": len(values),
        "min": ordered[0],
        "median": int(statistics.median(ordered)),
        "p90": quantile(0.90),
        "p95": quantile(0.95),
        "max": ordered[-1],
    }


def build_report(
    cfg: Config,
    json_path: Path,
    meta: dict[str, Any],
    blocks: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    by_type: dict[str, list[int]] = defaultdict(list)
    unique_visual_sources: set[str] = set()
    for chunk in chunks:
        by_type[chunk["content_type"]].append(chunk["char_count"])
        if chunk["content_type"] in VISUAL_TYPES:
            unique_visual_sources.update(
                ref["block_id"] for ref in chunk["source_refs"]
                if ref["block_type"] in VISUAL_TYPES
            )
    all_lengths = [chunk["char_count"] for chunk in chunks]
    return {
        "generated_at": utc_now(),
        "input_v2_json": str(json_path),
        "document_id": cfg.document_id,
        "corpus_version": cfg.corpus_version,
        "document_title_source": meta["title_source"],
        "mineru": {
            "pages": len(json.loads(json_path.read_text(encoding="utf-8"))),
            "raw_block_counts": meta["raw_block_counts"],
            "normalized_blocks": len(blocks),
            "retrieval_eligible_blocks": sum(
                bool(block["retrieval_eligible"]) for block in blocks
            ),
        },
        "vision_descriptions": {
            "source": "content_list_v2",
            "field": f"content.{DESCRIPTION_FIELD}",
            "present_by_type": meta["vlm_present_by_type"],
            "missing_by_type": meta["vlm_missing_by_type"],
        },
        "chunking": {
            "target_chars": cfg.target_chars,
            "min_chars": cfg.min_chars,
            "max_chars": cfg.max_chars,
            "overlap_chars_within_oversized_block": cfg.overlap_chars,
            "cross_page_grouping": False,
            "cross_section_grouping": True,
            "cross_section_scope": "同一页内允许跨相邻小节；标题作为结构文本写入 Chunk",
            "page_number_in_embedding_text": False,
            "lengths": length_summary(all_lengths),
            "lengths_by_content_type": {
                kind: length_summary(values)
                for kind, values in sorted(by_type.items())
            },
            "below_min_count": sum(
                cfg.min_chars > value for value in all_lengths
            ),
            "above_max_count": sum(
                value > cfg.max_chars for value in all_lengths
            ),
        },
        "outputs": {
            "normalized_blocks": "normalized_blocks.jsonl",
            "chunks": "chunks.jsonl",
            "chunk_counts_by_type": dict(
                sorted(Counter(c["content_type"] for c in chunks).items())
            ),
            "chunk_count": len(chunks),
            "unique_visual_source_blocks": len(unique_visual_sources),
            "chunks_with_pages": sum(bool(c["pages"]) for c in chunks),
            "chunks_with_embedding_text": sum(
                bool(c["embedding_text"].strip()) for c in chunks
            ),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="额外输出 normalized_blocks.jsonl 与 preprocess_report.json 供排查",
    )
    args = parser.parse_args()
    try:
        cfg = Config.load()
        if args.output_dir is not None:
            cfg = Config(
                **{
                    **cfg.__dict__,
                    "rag_output_dir": args.output_dir.expanduser().resolve(),
                }
            )
        json_path = locate_v2_json(cfg, args.json_path)
        with json_path.open("r", encoding="utf-8-sig") as handle:
            pages = json.load(handle)
        if not isinstance(pages, list) or not all(
            isinstance(page, list) for page in pages
        ):
            raise ValueError("该脚本要求顶层为“页面数组的数组”的 Content List V2 JSON")
        blocks, meta = normalize_blocks(cfg, json_path, pages)
        document_title = meta["document_title"]
        chunks: list[dict[str, Any]] = []
        build_text_chunks(cfg, blocks, document_title, chunks)
        build_visual_chunks(cfg, blocks, document_title, chunks)
        build_table_chunks(cfg, blocks, document_title, chunks)

        # 按页、块、类型稳定排序，而非按构建函数的调用顺序。
        def chunk_order(chunk: dict[str, Any]) -> tuple[Any, ...]:
            ref = chunk["source_refs"][0]
            return (
                ref["page_idx"],
                ref["block_idx"],
                0 if chunk["content_type"] == "text" else 1,
                chunk.get("part_index", 1),
            )

        # 文本 Chunk 可能由多个 block 组成，以第一块作为稳定位置。
        chunks.sort(key=chunk_order)
        for ordinal, chunk in enumerate(chunks):
            chunk["ordinal"] = ordinal
            chunk["chunk_id"] = (
                f"{cfg.document_id}_v{cfg.corpus_version}_{ordinal:05d}"
            )

        cfg.rag_output_dir.mkdir(parents=True, exist_ok=True)
        chunks_path = cfg.rag_output_dir / "chunks.jsonl"
        write_jsonl(chunks_path, chunks)
        report = build_report(
            cfg,
            json_path,
            meta,
            blocks,
            chunks,
        )
        if args.diagnostics:
            diagnostics_dir = cfg.rag_output_dir / "diagnostics"
            diagnostics_dir.mkdir(parents=True, exist_ok=True)
            blocks_path = diagnostics_dir / "normalized_blocks.jsonl"
            report_path = diagnostics_dir / "preprocess_report.json"
            write_jsonl(blocks_path, blocks)
            report_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
                newline="\n",
            )
        print(f"标准化完成：{len(blocks)} 个 Blocks")
        print(
            f"切分完成：{len(chunks)} 个 Chunks；"
            f"字符数 {report['chunking']['lengths']}"
        )
        print(
            f"低于目标下限 {report['chunking']['below_min_count']} 个；"
            f"超过上限 {report['chunking']['above_max_count']} 个"
        )
        print(f"输出目录：{cfg.rag_output_dir}")
        if args.diagnostics:
            print(f"诊断报告：{report_path}")
        return 0
    except Exception as exc:
        print(f"运行失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
