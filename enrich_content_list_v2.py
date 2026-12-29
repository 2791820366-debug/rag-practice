#!/usr/bin/env python3
"""MinerU 解析 + DeepSeek 图片/图表语义描述 → 增强 Content List V2。

最终机器数据只有一条路线：
    原始 PDF
    → MinerU
    → *_content_list_v2.json
    → 本脚本调用 DeepSeek 或复用缓存
    → *_content_list_v2.enriched.json
    → build_chunks.py

描述写在 image/chart 块的 content.vlm_description 字段中；原始 MinerU JSON
不会被覆盖，也不会生成或依赖增强 Markdown。

示例：
    python enrich_content_list_v2.py --reuse-existing --dry-run
    python enrich_content_list_v2.py --reuse-existing
    python enrich_content_list_v2.py
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import mimetypes
import os
import random
import re
import sys
import threading
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import requests

from storage_layout import raw_pdf_path, stage_dir as layout_stage_dir


SCRIPT_DIR = Path(__file__).resolve().parent
ENV_PATH = SCRIPT_DIR / ".env"
RETRYABLE_HTTP_STATUS = {408, 425, 429, 500, 502, 503, 504}
VISUAL_TYPES = {"image", "chart"}
SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".gif", ".webp"}
MAX_INLINE_IMAGE_BYTES = 32 * 1024 * 1024
DESCRIPTION_FIELD = "vlm_description"

DEFAULT_IMAGE_PROMPT = """你是严谨的文档图像理解助手。请用中文写一段适合作为 RAG 检索文本的图片描述。
要求：
1. 说明图片类型与核心主题；
2. 提取图中清晰可辨的关键文字、对象、指标、坐标、流程关系、对比或变化趋势；
3. 对理解文档有用的信息优先，忽略纯装饰元素；
4. 只陈述图中能够直接观察到或从标注中明确读出的内容，禁止猜测看不清的文字、数字或因果关系；
5. 无法确认的信息明确写“无法辨认”或“不确定”；
6. 直接输出描述正文，不要输出“好的”、Markdown 标题或分析过程。"""

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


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


def env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "")
    if not raw.strip():
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} 必须是 true/false")


def env_int(name: str, default: int, minimum: int) -> int:
    raw = os.getenv(name, "")
    try:
        value = default if not raw.strip() else int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} 必须是整数") from exc
    if value < minimum:
        raise ValueError(f"{name} 不能小于 {minimum}")
    return value


def env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "")
    try:
        return default if not raw.strip() else float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} 必须是数字") from exc


def env_path(name: str, default: str) -> Path:
    raw = os.getenv(name, default).strip()
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = SCRIPT_DIR / path
    return path.resolve()


@dataclass(frozen=True)
class Config:
    pdf_path: Path
    output_dir: Path
    cache_dir: Path
    mineru_base_url: str
    mineru_token: str
    mineru_model: str
    enable_formula: bool
    enable_table: bool
    is_ocr: bool
    language: str
    data_id: str
    poll_interval: int
    max_wait: int
    vlm_api_key: str
    vlm_base_url: str
    vlm_model: str
    vlm_detail: str
    vlm_thinking: str
    vlm_max_tokens: int
    vlm_temperature: float
    vlm_concurrency: int
    vlm_max_retries: int
    vlm_prompt: str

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
        raw_cache = os.getenv("VLM_CACHE_DIR", "").strip()
        model = os.getenv("DEEPSEEK_VISION_MODEL", "deepseek-flash").strip()
        detail = os.getenv("DEEPSEEK_IMAGE_DETAIL", "original").strip().lower()
        if detail not in {"low", "original", "high", "auto"}:
            raise ValueError("DEEPSEEK_IMAGE_DETAIL 只能是 low/original/high/auto")
        thinking = os.getenv("DEEPSEEK_THINKING", "disabled").strip().lower()
        if thinking not in {"enabled", "disabled"}:
            raise ValueError("DEEPSEEK_THINKING 只能是 enabled/disabled")
        return cls(
            pdf_path=raw_pdf_path(),
            output_dir=output_dir,
            cache_dir=(
                env_path("VLM_CACHE_DIR", raw_cache)
                if raw_cache
                else output_dir / "vlm_cache" / re.sub(r"[^A-Za-z0-9_.-]+", "_", model)
            ),
            mineru_base_url=os.getenv(
                "MINERU_BASE_URL", "https://mineru.net/api/v4"
            ).rstrip("/"),
            mineru_token=os.getenv("MINERU_API_TOKEN", "").strip(),
            mineru_model=os.getenv("MINERU_MODEL_VERSION", "vlm").strip(),
            enable_formula=env_bool("MINERU_ENABLE_FORMULA", True),
            enable_table=env_bool("MINERU_ENABLE_TABLE", True),
            is_ocr=env_bool("MINERU_IS_OCR", False),
            language=os.getenv("MINERU_LANGUAGE", "ch").strip(),
            data_id=os.getenv("MINERU_DATA_ID", "quickbi_whitepaper").strip(),
            poll_interval=env_int("MINERU_POLL_INTERVAL", 5, 1),
            max_wait=env_int("MINERU_MAX_WAIT", 1800, 30),
            vlm_api_key=os.getenv("DEEPSEEK_API_KEY", "").strip(),
            vlm_base_url=os.getenv(
                "DEEPSEEK_BASE_URL", "https://api.deepseek.com"
            ).rstrip("/"),
            vlm_model=model,
            vlm_detail=detail,
            vlm_thinking=thinking,
            vlm_max_tokens=env_int("DEEPSEEK_MAX_TOKENS", 800, 64),
            vlm_temperature=env_float("DEEPSEEK_TEMPERATURE", 0.2),
            vlm_concurrency=env_int("DEEPSEEK_CONCURRENCY", 3, 1),
            vlm_max_retries=env_int("DEEPSEEK_MAX_RETRIES", 4, 1),
            vlm_prompt=(
                os.getenv("DEEPSEEK_IMAGE_PROMPT", "").strip()
                or DEFAULT_IMAGE_PROMPT
            ),
        )


def backoff_seconds(attempt: int, retry_after: str | None = None) -> float:
    if retry_after:
        try:
            return min(max(float(retry_after), 0.5), 45.0)
        except ValueError:
            pass
    return min(1.5 * (2 ** (attempt - 1)) + random.random(), 15.0)


# ---------------------------------------------------------------------------
# MinerU：仅保留完整解析入口；已有结果时使用 --reuse-existing
# ---------------------------------------------------------------------------


def mineru_upload(cfg: Config) -> str:
    if not cfg.mineru_token:
        raise RuntimeError(f"请在 {ENV_PATH} 中填写 MINERU_API_TOKEN")
    if not cfg.pdf_path.is_file():
        raise FileNotFoundError(f"PDF 不存在：{cfg.pdf_path}")
    options: dict[str, Any] = {"name": cfg.pdf_path.name, "data_id": cfg.data_id}
    if cfg.is_ocr:
        options["is_ocr"] = True
    payload = {
        "files": [options],
        "model_version": cfg.mineru_model,
        "enable_formula": cfg.enable_formula,
        "enable_table": cfg.enable_table,
        "language": cfg.language,
    }
    response = requests.post(
        f"{cfg.mineru_base_url}/file-urls/batch",
        headers={
            "Authorization": f"Bearer {cfg.mineru_token}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=(10, 60),
    )
    try:
        result = response.json()
    except requests.JSONDecodeError:
        result = None
    if response.status_code != 200 or not isinstance(result, dict) or result.get("code") != 0:
        message = result.get("msg") if isinstance(result, dict) else response.text[:500]
        raise RuntimeError(f"申请 MinerU 上传链接失败：HTTP {response.status_code} {message}")
    batch_id = str(result["data"]["batch_id"])
    upload_url = result["data"]["file_urls"][0]
    with cfg.pdf_path.open("rb") as handle:
        requests.put(upload_url, data=handle, timeout=(10, 600)).raise_for_status()
    print(f"MinerU 已上传，batch_id={batch_id}")
    return batch_id


def mineru_poll(cfg: Config, batch_id: str) -> dict[str, Any]:
    deadline = time.monotonic() + cfg.max_wait
    last_state = ""
    url = f"{cfg.mineru_base_url}/extract-results/batch/{batch_id}"
    while time.monotonic() < deadline:
        try:
            response = requests.get(
                url,
                headers={"Authorization": f"Bearer {cfg.mineru_token}"},
                timeout=(10, 60),
            )
            response.raise_for_status()
            result = response.json()
        except (requests.RequestException, ValueError):
            time.sleep(cfg.poll_interval)
            continue
        if result.get("code") != 0:
            raise RuntimeError(f"MinerU 查询失败：{result.get('msg')}")
        data = result.get("data") or {}
        items = data.get("extract_result") or []
        item = items[0] if items else data
        state = str(item.get("state") or "pending")
        if state != last_state:
            print(f"MinerU 状态：{state}")
            last_state = state
        if state == "done":
            return item
        if state in {"failed", "error"}:
            raise RuntimeError(f"MinerU 解析失败：{item.get('err_msg') or item}")
        time.sleep(cfg.poll_interval)
    raise TimeoutError(f"MinerU batch {batch_id} 超过 {cfg.max_wait} 秒")


def safe_extract_zip(zip_path: Path, target: Path) -> None:
    root = target.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            destination = (root / member.filename).resolve()
            if not destination.is_relative_to(root):
                raise ValueError(f"ZIP 包含不安全路径：{member.filename}")
        archive.extractall(root)


def mineru_download(cfg: Config, url: str) -> Path:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cfg.output_dir / "result.zip"
    with requests.get(url, stream=True, timeout=(10, 300)) as response:
        response.raise_for_status()
        with zip_path.open("wb") as handle:
            for chunk in response.iter_content(1024 * 1024):
                if chunk:
                    handle.write(chunk)
    extracted = cfg.output_dir / "extracted"
    safe_extract_zip(zip_path, extracted)
    return extracted


# ---------------------------------------------------------------------------
# V2 图片块、DeepSeek 请求与缓存
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VisualBlock:
    page_idx: int
    block_idx: int
    block_type: str
    image_path: Path
    declared_path: str
    captions: tuple[str, ...]
    footnotes: tuple[str, ...]

    @property
    def key(self) -> tuple[int, int]:
        return self.page_idx, self.block_idx


def text_fragments(value: Any) -> list[str]:
    result: list[str] = []
    if isinstance(value, str):
        if value.strip():
            result.append(value.strip())
    elif isinstance(value, list):
        for item in value:
            result.extend(text_fragments(item))
    elif isinstance(value, dict):
        for key in ("text", "content"):
            if key in value:
                result.extend(text_fragments(value[key]))
                break
    return result


def find_visual_blocks(data: Any, source_json: Path) -> tuple[list[VisualBlock], list[str]]:
    if not isinstance(data, list) or not all(isinstance(page, list) for page in data):
        raise ValueError("需要顶层为 list[list[dict]] 的 Content List V2")
    root = source_json.parent.resolve()
    blocks: list[VisualBlock] = []
    errors: list[str] = []
    for page_idx, page in enumerate(data):
        for block_idx, block in enumerate(page):
            if not isinstance(block, dict) or block.get("type") not in VISUAL_TYPES:
                continue
            content = block.get("content")
            if not isinstance(content, dict):
                continue
            source = content.get("image_source")
            declared = source.get("path") if isinstance(source, dict) else None
            if not isinstance(declared, str) or not declared.strip():
                errors.append(f"p{page_idx + 1}/b{block_idx}: 缺少 image_source.path")
                continue
            normalized = declared.strip().replace("\\", "/")
            candidate = (root / normalized).resolve()
            if not candidate.is_relative_to(root) or not candidate.is_file():
                errors.append(f"p{page_idx + 1}/b{block_idx}: 图片不存在 {declared}")
                continue
            if block["type"] == "image":
                captions = text_fragments(content.get("image_caption"))
                footnotes = text_fragments(content.get("image_footnote"))
            else:
                captions = text_fragments(content.get("chart_caption"))
                footnotes = text_fragments(content.get("chart_footnote"))
            blocks.append(
                VisualBlock(
                    page_idx=page_idx,
                    block_idx=block_idx,
                    block_type=str(block["type"]),
                    image_path=candidate,
                    declared_path=normalized,
                    captions=tuple(captions),
                    footnotes=tuple(footnotes),
                )
            )
    return blocks, errors


def build_prompt(cfg: Config, block: VisualBlock) -> str:
    prompt = cfg.vlm_prompt
    context: list[str] = []
    if block.captions:
        context.append("原文档图题：" + "；".join(block.captions))
    if block.footnotes:
        context.append("原文档图注/来源：" + "；".join(block.footnotes))
    if context:
        prompt += (
            "\n\n以下仅是文档提供的辅助上下文，若与图片本身冲突，以图片为准：\n"
            + "\n".join(context)
        )
    return prompt


@dataclass(frozen=True)
class VisionTask:
    block: VisualBlock
    sha256: str
    cache_key: str
    prompt: str


def cache_file(cfg: Config, key: str) -> Path:
    return cfg.cache_dir / key[:2] / f"{key}.json"


def make_cache_key(cfg: Config, image_hash: str, prompt: str) -> str:
    material = {
        "image_sha256": image_hash,
        "model": cfg.vlm_model,
        "detail": cfg.vlm_detail,
        "thinking": cfg.vlm_thinking,
        "max_tokens": cfg.vlm_max_tokens,
        "prompt": prompt,
    }
    encoded = json.dumps(
        material, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def read_cache(cfg: Config, key: str) -> str | None:
    path = cache_file(cfg, key)
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        value = record.get("description")
        return value.strip() if isinstance(value, str) and value.strip() else None
    except (OSError, json.JSONDecodeError):
        return None


def load_hash_cache(cfg: Config) -> dict[str, str]:
    """兼容旧 V1 上下文生成的缓存：同一图片内容可直接复用其描述。"""
    selected: dict[str, tuple[str, str]] = {}
    if not cfg.cache_dir.is_dir():
        return {}
    for path in cfg.cache_dir.rglob("*.json"):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        description = record.get("description")
        image_hash = record.get("image_sha256")
        if not isinstance(description, str) or not description.strip():
            continue
        if not isinstance(image_hash, str) or len(image_hash) != 64:
            continue
        created_at = str(record.get("created_at") or "")
        previous = selected.get(image_hash)
        if previous is None or created_at > previous[1]:
            selected[image_hash] = (description.strip(), created_at)
    return {image_hash: value[0] for image_hash, value in selected.items()}


def write_cache(cfg: Config, task: VisionTask, description: str) -> None:
    path = cache_file(cfg, task.cache_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(
        f"{path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    )
    record = {
        "description": description,
        "model": cfg.vlm_model,
        "detail": cfg.vlm_detail,
        "image_sha256": task.sha256,
        "cache_key": task.cache_key,
        "created_at": utc_now(),
    }
    temp.write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    os.replace(temp, path)


def prepare_tasks(
    cfg: Config, blocks: list[VisualBlock]
) -> tuple[dict[tuple[int, int], str], dict[str, VisionTask], list[str]]:
    block_to_key: dict[tuple[int, int], str] = {}
    tasks: dict[str, VisionTask] = {}
    errors: list[str] = []
    for block in blocks:
        try:
            data = block.image_path.read_bytes()
        except OSError as exc:
            errors.append(f"{block.declared_path}: 读取失败 {exc}")
            continue
        if not data or len(data) > MAX_INLINE_IMAGE_BYTES:
            errors.append(f"{block.declared_path}: 空文件或超过 32 MiB 内联限制")
            continue
        if block.image_path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
            errors.append(f"{block.declared_path}: 不支持的图片格式")
            continue
        image_hash = hashlib.sha256(data).hexdigest()
        prompt = build_prompt(cfg, block)
        key = make_cache_key(cfg, image_hash, prompt)
        block_to_key[block.key] = key
        tasks.setdefault(
            key, VisionTask(block=block, sha256=image_hash, cache_key=key, prompt=prompt)
        )
    return block_to_key, tasks, errors


def image_mime(path: Path) -> str:
    mime, _ = mimetypes.guess_type(path.name)
    if mime not in {"image/jpeg", "image/png", "image/gif", "image/webp"}:
        raise RuntimeError(f"无法识别图片类型：{path.name}")
    return mime


def request_description(cfg: Config, task: VisionTask) -> str:
    if not cfg.vlm_api_key:
        raise RuntimeError(f"请在 {ENV_PATH} 中填写 DEEPSEEK_API_KEY")
    image_bytes = task.block.image_path.read_bytes()
    if hashlib.sha256(image_bytes).hexdigest() != task.sha256:
        raise RuntimeError("图片在请求前发生变化")
    data_url = (
        f"data:{image_mime(task.block.image_path)};base64,"
        + base64.b64encode(image_bytes).decode("ascii")
    )
    payload = {
        "model": cfg.vlm_model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": task.prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": data_url, "detail": cfg.vlm_detail},
                    },
                ],
            }
        ],
        "max_tokens": cfg.vlm_max_tokens,
        "temperature": cfg.vlm_temperature,
        "thinking": {"type": cfg.vlm_thinking},
    }
    headers = {
        "Authorization": f"Bearer {cfg.vlm_api_key}",
        "Content-Type": "application/json",
    }
    last_error = "未知错误"
    for attempt in range(1, cfg.vlm_max_retries + 1):
        retry_after: str | None = None
        try:
            response = requests.post(
                f"{cfg.vlm_base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=(15, 180),
            )
        except requests.RequestException as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        else:
            if response.status_code == 200:
                try:
                    choice = response.json()["choices"][0]
                    content = choice["message"].get("content")
                    if not isinstance(content, str) or not content.strip():
                        raise ValueError(f"空回答，finish_reason={choice.get('finish_reason')}")
                    value = re.sub(r"\n{3,}", "\n\n", content.replace("\r\n", "\n")).strip()
                    if value:
                        return value
                except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
                    last_error = f"响应解析失败：{exc}"
            elif response.status_code in RETRYABLE_HTTP_STATUS:
                last_error = f"HTTP {response.status_code}: {response.text[:500]}"
                retry_after = response.headers.get("Retry-After")
            else:
                raise RuntimeError(
                    f"DeepSeek API HTTP {response.status_code}: {response.text[:800]}"
                )
        if attempt < cfg.vlm_max_retries:
            time.sleep(backoff_seconds(attempt, retry_after))
    raise RuntimeError(f"图片描述失败（重试 {cfg.vlm_max_retries} 次）：{last_error}")


def run_tasks(
    cfg: Config,
    tasks: dict[str, VisionTask],
    limit: int = 0,
) -> tuple[dict[str, str], dict[str, str], int, int]:
    results: dict[str, str] = {}
    errors: dict[str, str] = {}
    pending: list[VisionTask] = []
    cached = 0
    hash_cache = load_hash_cache(cfg)
    for key, task in tasks.items():
        saved = read_cache(cfg, key)
        if saved is None:
            saved = hash_cache.get(task.sha256)
        if saved is not None:
            results[key] = saved
            cached += 1
        elif not limit or len(pending) < limit:
            pending.append(task)
    print(
        f"视觉任务 {len(tasks)}：缓存命中 {cached}，需要调用模型 {len(pending)}"
    )
    if not pending:
        return results, errors, 0, cached
    if not cfg.vlm_api_key:
        raise RuntimeError(f"请在 {ENV_PATH} 中填写 DEEPSEEK_API_KEY")
    success = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=cfg.vlm_concurrency) as pool:
        futures = {pool.submit(request_description, cfg, task): task for task in pending}
        for completed, future in enumerate(concurrent.futures.as_completed(futures), 1):
            task = futures[future]
            try:
                value = future.result()
                write_cache(cfg, task, value)
                results[task.cache_key] = value
                success += 1
            except Exception as exc:
                errors[task.cache_key] = f"{task.block.declared_path}: {exc}"
            if completed % 5 == 0 or completed == len(pending):
                print(f"视觉进度 {completed}/{len(pending)}；成功 {success}，失败 {len(errors)}")
    return results, errors, success, cached


def write_enriched_v2(
    data: list[list[dict[str, Any]]],
    blocks: list[VisualBlock],
    block_to_key: dict[tuple[int, int], str],
    results: dict[str, str],
) -> int:
    written = 0
    for block in blocks:
        key = block_to_key.get(block.key)
        description = results.get(key) if key else None
        if description:
            content = data[block.page_idx][block.block_idx]["content"]
            content[DESCRIPTION_FIELD] = description
            written += 1
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-existing", action="store_true")
    parser.add_argument("--source-json", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit 不能小于 0")
    try:
        cfg = Config.load()
        if args.reuse_existing:
            extracted = cfg.output_dir / "extracted"
        else:
            batch_id = mineru_upload(cfg)
            item = mineru_poll(cfg, batch_id)
            zip_url = item.get("full_zip_url")
            if not zip_url:
                raise RuntimeError("MinerU 结果缺少 full_zip_url")
            extracted = mineru_download(cfg, zip_url)
        source = (
            args.source_json.expanduser().resolve()
            if args.source_json
            else None
        )
        if source is None:
            candidates = [
                path
                for path in sorted(extracted.rglob("*_content_list_v2.json"))
                if not path.name.endswith(".enriched.json")
            ]
            if len(candidates) != 1:
                raise RuntimeError(
                    f"应发现 1 个 *_content_list_v2.json，实际 {len(candidates)} 个；"
                    "可用 --source-json 指定"
                )
            source = candidates[0]
        if not source.is_file():
            raise FileNotFoundError(f"V2 JSON 不存在：{source}")
        data = json.loads(source.read_text(encoding="utf-8-sig"))
        blocks, scan_errors = find_visual_blocks(data, source)
        block_to_key, tasks, prepare_errors = prepare_tasks(cfg, blocks)
        all_errors = scan_errors + prepare_errors
        hash_cache = load_hash_cache(cfg)
        exact_cached = sum(1 for key in tasks if read_cache(cfg, key) is not None)
        cached = sum(
            1
            for key, task in tasks.items()
            if read_cache(cfg, key) is not None or task.sha256 in hash_cache
        )
        print(
            f"V2：{len(data)} 页，image/chart 块 {len(blocks)}，"
            f"唯一视觉任务 {len(tasks)}，缓存命中 {cached}"
            f"（精确 {exact_cached}，同图哈希回退 {cached - exact_cached}）"
        )
        if args.dry_run:
            print(f"DRY RUN：最多调用 DeepSeek {len(tasks) - cached} 次；未写文件、未调用 API")
            for error in all_errors:
                print(f"  - {error}")
            return 1 if all_errors else 0
        results, api_errors, success, cached = run_tasks(cfg, tasks, args.limit)
        if args.limit and success + cached < len(tasks) and args.limit > 0:
            print("提示：--limit 会生成部分增强文件，正式使用请去掉 --limit")
        written = write_enriched_v2(data, blocks, block_to_key, results)
        output = source.with_name(source.stem + ".enriched.json")
        temp = output.with_name(output.name + ".tmp")
        temp.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        os.replace(temp, output)
        error_count = len(all_errors) + len(api_errors)
        report = {
            "generated_at": utc_now(),
            "source_v2": str(source),
            "enriched_v2": str(output),
            "description_field": f"content.{DESCRIPTION_FIELD}",
            "pages": len(data),
            "visual_blocks": len(blocks),
            "unique_vision_tasks": len(tasks),
            "descriptions_attached": written,
            "cache_hits": cached,
            "exact_cache_key_hits": exact_cached,
            "same_image_hash_fallback_hits": cached - exact_cached,
            "api_success": success,
            "error_count": error_count,
        }
        report_path = cfg.output_dir / "vlm_enrich_report.json"
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(f"已写回增强 V2：{output}")
        print(f"已附加描述 {written}/{len(blocks)}；API 新成功 {success}；错误 {error_count}")
        print(f"报告：{report_path}")
        if error_count:
            for key, error in api_errors.items():
                print(f"  - {error}")
            return 1
        if args.limit and written < len(blocks):
            return 1
        return 0
    except Exception as exc:
        print(f"运行失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
