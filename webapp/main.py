"""FastAPI 入口：API + 原生单页聊天界面。"""

from __future__ import annotations

import json
import threading
import traceback
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from rag_core.service import RagService

from .kb_upload import KnowledgeUploadManager, UploadError
from .schemas import ChatRequest, FeedbackRequest, RenameConversationRequest


ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"
SERVICE_LOCK = threading.RLock()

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


@lru_cache(maxsize=1)
def get_service() -> RagService:
    return RagService()


@lru_cache(maxsize=1)
def get_upload_manager() -> KnowledgeUploadManager:
    return KnowledgeUploadManager()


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
    with SERVICE_LOCK:
        try:
            collection_count = service.backend.collection.count()
            conversations = service.history.list_conversations(limit=1)
            db_ok = isinstance(conversations, list)
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"服务未就绪：{exc}") from exc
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
    }


@app.get("/api/v1/kb")
def knowledge_base_state(
    service: RagService = Depends(get_service),
    manager: KnowledgeUploadManager = Depends(get_upload_manager),
) -> dict:
    del service  # 依赖初始化确保空数据库也已登记当前知识库。
    return manager.snapshot()


@app.post("/api/v1/kb/documents", status_code=202)
async def upload_knowledge_document(
    file: UploadFile = File(...),
    title: str = Form(default=""),
    document_id: str = Form(default=""),
    manager: KnowledgeUploadManager = Depends(get_upload_manager),
    _: None = Depends(require_same_origin),
) -> dict:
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
    manager: KnowledgeUploadManager = Depends(get_upload_manager),
) -> dict:
    job = manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="入库任务不存在")
    return {"job": job}


@app.delete("/api/v1/kb/documents/{document_id}")
def delete_knowledge_document(
    document_id: str,
    service: RagService = Depends(get_service),
    manager: KnowledgeUploadManager = Depends(get_upload_manager),
    _: None = Depends(require_same_origin),
) -> dict:
    del service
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
    request: ChatRequest,
    service: RagService = Depends(get_service),
) -> dict:
    try:
        with SERVICE_LOCK:
            return service.ask(
                request.question,
                conversation_id=request.conversation_id,
                force_retrieve=request.force_retrieve,
                negative_feedback=request.negative_feedback,
                top_k=request.top_k,
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=502, detail=f"问答失败：{exc}") from exc


@app.get("/api/v1/conversations")
def conversations(
    limit: int = 50,
    service: RagService = Depends(get_service),
) -> dict:
    limit = max(1, min(limit, 200))
    return {"items": service.history.list_conversations(limit=limit)}


@app.delete("/api/v1/conversations")
def delete_all_conversations(
    service: RagService = Depends(get_service),
) -> dict:
    with SERVICE_LOCK:
        deleted = service.history.delete_all_conversations()
    return {"ok": True, "deleted": deleted}


@app.delete("/api/v1/conversations/{conversation_id}")
def delete_conversation(
    conversation_id: str,
    service: RagService = Depends(get_service),
) -> dict:
    with SERVICE_LOCK:
        deleted = service.history.delete_conversation(conversation_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"ok": True, "conversation_id": conversation_id, "deleted": 1}


@app.patch("/api/v1/conversations/{conversation_id}")
def rename_conversation(
    conversation_id: str,
    request: RenameConversationRequest,
    service: RagService = Depends(get_service),
) -> dict:
    try:
        with SERVICE_LOCK:
            renamed = service.history.rename_conversation(
                conversation_id, request.title
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not renamed:
        raise HTTPException(status_code=404, detail="会话不存在")
    return {
        "ok": True,
        "conversation_id": conversation_id,
        "title": " ".join(request.title.strip().split())[:80],
    }


@app.get("/api/v1/conversations/{conversation_id}/messages")
def conversation_messages(
    conversation_id: str,
    service: RagService = Depends(get_service),
) -> dict:
    conversation = service.history.get_conversation(conversation_id)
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
    request: FeedbackRequest,
    service: RagService = Depends(get_service),
) -> dict:
    try:
        with SERVICE_LOCK:
            service.record_feedback(
                request.message_id,
                1 if request.rating == "good" else -1,
                request.reason,
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"反馈保存失败：{exc}") from exc
    return {
        "ok": True,
        "message_id": request.message_id,
        "rating": request.rating,
        "cache_invalidated": request.rating == "bad",
        "retry_next": request.rating == "bad",
    }
