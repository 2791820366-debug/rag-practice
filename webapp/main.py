"""FastAPI 入口：API + 原生单页聊天界面。"""

from __future__ import annotations

import json
import threading
import time
import traceback
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from rag_core.knowledge.store import KnowledgeBaseStore
from rag_core.service import RagService
from rag_core.storage.database import Database

from .demo import (
    VISITOR_COOKIE_NAME,
    COOKIE_MAX_AGE_SECONDS,
    get_demo_rate_limiter,
    get_demo_settings,
    resolve_client_ip,
    verify_or_create_visitor,
)
from .kb_upload import KnowledgeUploadManager, UploadError
from .schemas import ChatRequest, FeedbackRequest, RenameConversationRequest


ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"
SERVICE_LOCK = threading.RLock()
DEMO_CLEANUP_LOCK = threading.Lock()
LAST_DEMO_CLEANUP = 0.0

app = FastAPI(
    title="文档问答助手",
    description="本地持久知识库 RAG：文档上传入库、语义路由、多轮追问、可追溯引用与反馈重查",
    version="0.2.0",
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def disable_frontend_cache(request: Request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


@app.middleware("http")
async def attach_demo_visitor(request: Request, call_next):
    settings = get_demo_settings()
    new_cookie: str | None = None
    if settings.read_only:
        visitor_id, new_cookie = verify_or_create_visitor(
            request.cookies.get(VISITOR_COOKIE_NAME),
            settings.cookie_secret,
        )
        request.state.visitor_id = visitor_id
        request.state.client_ip = resolve_client_ip(request, settings)
    else:
        request.state.visitor_id = None
        request.state.client_ip = None
    response = await call_next(request)
    if new_cookie:
        response.set_cookie(
            key=VISITOR_COOKIE_NAME,
            value=new_cookie,
            max_age=COOKIE_MAX_AGE_SECONDS,
            httponly=True,
            secure=settings.cookie_secure,
            samesite="lax",
            path="/",
        )
    return response


@lru_cache(maxsize=1)
def get_service() -> RagService:
    return RagService()


@lru_cache(maxsize=1)
def get_upload_manager() -> KnowledgeUploadManager:
    return KnowledgeUploadManager()


def get_optional_upload_manager() -> KnowledgeUploadManager | None:
    if get_demo_settings().read_only:
        return None
    return get_upload_manager()


def _request_visitor_id(request: Request) -> str | None:
    return getattr(request.state, "visitor_id", None)


def _demo_error_detail(default: str, error: Exception | None = None) -> str:
    if get_demo_settings().read_only:
        return "服务暂时不可用，请稍后重试"
    return f"{default}：{error}" if error is not None else default


def _read_only_snapshot(
    service: RagService,
    settings: object,
) -> dict:
    store = getattr(service.backend, "store", None)
    if store is None:
        store = KnowledgeBaseStore(
            Database(service.core.db_path), service.core.kb_id
        )
    try:
        kb = store.get_kb()
    except RuntimeError:
        kb = None
    documents = [
        item
        for item in store.list_documents()
        if item.get("status") != "deleted"
    ]
    try:
        active_chunks = len(store.get_active_chunks())
    except Exception:
        active_chunks = 0
    limits = dict(settings.public_limits())  # type: ignore[attr-defined]
    limits.update(
        {
            "max_upload_mb": 0,
            "max_pending_jobs": 0,
        }
    )
    return {
        "kb": kb,
        "documents": documents,
        "jobs": [],
        "active_chunks": active_chunks,
        "mode": "read_only",
        "limits": limits,
    }


def _maybe_cleanup_demo_history(
    service: RagService,
    settings: object,
) -> None:
    if not getattr(settings, "read_only", False):
        return
    global LAST_DEMO_CLEANUP
    now = time.monotonic()
    with DEMO_CLEANUP_LOCK:
        if now - LAST_DEMO_CLEANUP < 600:
            return
        LAST_DEMO_CLEANUP = now
    ttl_hours = int(getattr(settings, "history_ttl_hours", 24))
    cutoff = (
        datetime.now(timezone.utc) - timedelta(hours=ttl_hours)
    ).isoformat(timespec="seconds")
    try:
        service.history.delete_expired_demo_conversations(cutoff)
    except Exception:
        traceback.print_exc()


def require_same_origin(request: Request) -> None:
    """阻止跨站网页借本机浏览器调用无认证的知识库写接口。"""
    fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
    if fetch_site and fetch_site not in {"same-origin", "none"}:
        raise HTTPException(status_code=403, detail="拒绝跨站知识库写请求")
    request_host = (request.headers.get("host") or "").strip().lower()
    source = request.headers.get("origin") or request.headers.get("referer")
    if source:
        parsed = urlsplit(source)
        if (
            not request_host
            or parsed.scheme not in {"http", "https"}
            or parsed.netloc.lower() != request_host
        ):
            raise HTTPException(status_code=403, detail="拒绝跨站知识库写请求")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/v1/health")
def health(service: RagService = Depends(get_service)) -> dict:
    settings = get_demo_settings()
    with SERVICE_LOCK:
        try:
            collection_count = service.backend.collection.count()
            conversations = service.history.list_conversations(limit=1)
            db_ok = isinstance(conversations, list)
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=_demo_error_detail("服务未就绪", exc),
            ) from exc
    return {
        "status": "ok",
        "kb_id": service.kb_id,
        "embedding_model": service.rag.embedding_model,
        "embedding_dimension": service.rag.embedding_dimension,
        "llm_model": service.rag.llm_model,
        "router_model": service.core.router_model,
        "collection_count": collection_count,
        "sqlite_ok": db_ok,
        "expanded_top_k": service.core.expanded_top_k,
        "cache_ttl_hours": service.core.cache_ttl_hours,
        "demo_mode": settings.read_only,
        "read_only": settings.read_only,
        "demo_limits": settings.public_limits(),
    }


@app.get("/api/v1/kb")
def knowledge_base_state(
    service: RagService = Depends(get_service),
    manager: KnowledgeUploadManager | None = Depends(get_optional_upload_manager),
) -> dict:
    settings = get_demo_settings()
    if settings.read_only:
        return _read_only_snapshot(service, settings)
    if manager is None:
        manager = get_upload_manager()
    return manager.snapshot()


@app.post("/api/v1/kb/documents", status_code=202)
async def upload_knowledge_document(
    file: UploadFile = File(...),
    title: str = Form(default=""),
    document_id: str = Form(default=""),
    manager: KnowledgeUploadManager | None = Depends(get_optional_upload_manager),
    _: None = Depends(require_same_origin),
) -> dict:
    if get_demo_settings().read_only:
        raise HTTPException(status_code=403, detail="公开 Demo 为只读模式，不开放文档上传")
    if manager is None:
        manager = get_upload_manager()
    try:
        return await manager.submit(
            file,
            title=title,
            document_id=document_id,
        )
    except UploadError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"上传文件保存失败：{exc}") from exc


@app.get("/api/v1/kb/jobs/{job_id}")
def knowledge_ingestion_job(
    job_id: str,
    manager: KnowledgeUploadManager | None = Depends(get_optional_upload_manager),
) -> dict:
    if get_demo_settings().read_only:
        raise HTTPException(status_code=403, detail="公开 Demo 不提供入库任务接口")
    if manager is None:
        manager = get_upload_manager()
    job = manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="入库任务不存在")
    return {"job": job}


@app.delete("/api/v1/kb/documents/{document_id}")
def delete_knowledge_document(
    document_id: str,
    service: RagService = Depends(get_service),
    manager: KnowledgeUploadManager | None = Depends(get_optional_upload_manager),
    _: None = Depends(require_same_origin),
) -> dict:
    del service
    if get_demo_settings().read_only:
        raise HTTPException(status_code=403, detail="公开 Demo 为只读模式，不开放文档删除")
    if manager is None:
        manager = get_upload_manager()
    try:
        with SERVICE_LOCK:
            return manager.delete_document(document_id)
    except UploadError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"删除文档失败：{exc}") from exc


@app.post("/api/v1/chat")
def chat(
    payload: ChatRequest,
    request: Request,
    service: RagService = Depends(get_service),
) -> dict:
    settings = get_demo_settings()
    visitor_id = _request_visitor_id(request)
    demo_mode = settings.read_only and visitor_id is not None
    force_retrieve = payload.force_retrieve
    negative_feedback = payload.negative_feedback
    top_k = payload.top_k
    if demo_mode:
        question = payload.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="问题不能为空")
        if len(question) > settings.max_question_chars:
            raise HTTPException(
                status_code=400,
                detail=f"Demo 问题不能超过 {settings.max_question_chars} 个字符",
            )
        decision = get_demo_rate_limiter().consume(
            visitor_id,
            str(getattr(request.state, "client_ip", "unknown")),
        )
        if not decision.allowed:
            raise HTTPException(
                status_code=429,
                detail=decision.detail,
                headers={"Retry-After": str(decision.retry_after)},
            )
        force_retrieve = False
        negative_feedback = False
        top_k = min(top_k or settings.max_top_k, settings.max_top_k)
    try:
        with SERVICE_LOCK:
            if demo_mode:
                _maybe_cleanup_demo_history(service, settings)
            return service.ask(
                payload.question,
                conversation_id=payload.conversation_id,
                force_retrieve=force_retrieve,
                negative_feedback=negative_feedback,
                top_k=top_k,
                visitor_id=visitor_id,
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(
            status_code=502,
            detail=_demo_error_detail("问答失败", exc),
        ) from exc


@app.get("/api/v1/conversations")
def conversations(
    request: Request,
    limit: int = 50,
    service: RagService = Depends(get_service),
) -> dict:
    limit = max(1, min(limit, 200))
    visitor_id = _request_visitor_id(request)
    return {
        "items": service.history.list_conversations(
            limit=limit, visitor_id=visitor_id
        )
    }


@app.delete("/api/v1/conversations")
def delete_all_conversations(
    request: Request,
    service: RagService = Depends(get_service),
) -> dict:
    visitor_id = _request_visitor_id(request)
    with SERVICE_LOCK:
        deleted = service.history.delete_all_conversations(visitor_id=visitor_id)
    return {"ok": True, "deleted": deleted}


@app.delete("/api/v1/conversations/{conversation_id}")
def delete_conversation(
    conversation_id: str,
    request: Request,
    service: RagService = Depends(get_service),
) -> dict:
    visitor_id = _request_visitor_id(request)
    with SERVICE_LOCK:
        deleted = service.history.delete_conversation(
            conversation_id, visitor_id=visitor_id
        )
    if not deleted:
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"ok": True, "conversation_id": conversation_id, "deleted": 1}


@app.patch("/api/v1/conversations/{conversation_id}")
def rename_conversation(
    conversation_id: str,
    payload: RenameConversationRequest,
    request: Request,
    service: RagService = Depends(get_service),
) -> dict:
    visitor_id = _request_visitor_id(request)
    try:
        with SERVICE_LOCK:
            renamed = service.history.rename_conversation(
                conversation_id, payload.title, visitor_id=visitor_id
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not renamed:
        raise HTTPException(status_code=404, detail="会话不存在")
    return {
        "ok": True,
        "conversation_id": conversation_id,
        "title": " ".join(payload.title.strip().split())[:80],
    }


@app.get("/api/v1/conversations/{conversation_id}/messages")
def conversation_messages(
    conversation_id: str,
    request: Request,
    service: RagService = Depends(get_service),
) -> dict:
    visitor_id = _request_visitor_id(request)
    conversation = service.history.get_conversation(
        conversation_id, visitor_id=visitor_id
    )
    if conversation is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    messages = service.history.get_conversation_messages(conversation_id)
    runs = service.get_retrieval_runs(conversation_id)
    latest_run_by_assistant = {
        run["assistant_message_id"]: run
        for run in runs
        if run.get("assistant_message_id")
    }
    for message in messages:
        if message["role"] == "assistant":
            run = latest_run_by_assistant.get(message["id"])
            if run:
                search_queries = json.loads(
                    run.get("search_queries_json") or "[]"
                )
                lexical_keywords = json.loads(
                    run.get("lexical_keywords_json") or "[]"
                )
                expanded_query = " ".join(lexical_keywords).strip()
                if not expanded_query and search_queries:
                    expanded_query = search_queries[0]
                raw_query = run.get("raw_bm25_query") or ""
                message["route"] = {
                    "action": run["route_action"],
                    "standalone_query": run["standalone_query"],
                    "retrieval_mode": run["retrieval_mode"],
                    "reason": run["router_reason"],
                    "router_fallback": bool(run["router_fallback"]),
                    "expanded": bool(run["expanded"]),
                    "search_queries": search_queries,
                    "lexical_keywords": lexical_keywords,
                    "lexical_queries": [
                        item for item in (expanded_query, raw_query) if item
                    ],
                    "raw_bm25_query": run.get("raw_bm25_query"),
                    "query_type": run.get("query_type"),
                    "retrieval_confidence": run.get("retrieval_confidence"),
                    "confidence_reason": run.get("confidence_reason"),
                    "weight_profile": run.get("weight_profile"),
                    "dense_weight": run.get("dense_weight"),
                    "lexical_weight": run.get("lexical_weight"),
                    "expanded_weight": run.get("expanded_weight"),
                    "raw_weight": run.get("raw_weight"),
                }
                message["cache_hit"] = bool(run["cache_hit"])
                message["elapsed_seconds"] = round((run["elapsed_ms"] or 0) / 1000, 2)
    return {"conversation": conversation, "messages": messages}


@app.post("/api/v1/feedback")
def feedback(
    payload: FeedbackRequest,
    request: Request,
    service: RagService = Depends(get_service),
) -> dict:
    visitor_id = _request_visitor_id(request)
    if visitor_id is not None:
        raise HTTPException(status_code=403, detail="公开 Demo 暂不开放反馈功能")
    try:
        with SERVICE_LOCK:
            service.record_feedback(
                payload.message_id,
                1 if payload.rating == "good" else -1,
                payload.reason,
                visitor_id=visitor_id,
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=_demo_error_detail("反馈保存失败", exc),
        ) from exc
    return {
        "ok": True,
        "message_id": payload.message_id,
        "rating": payload.rating,
        "cache_invalidated": payload.rating == "bad",
        "retry_next": payload.rating == "bad",
    }
