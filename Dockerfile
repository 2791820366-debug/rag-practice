FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

WORKDIR /app

RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid app --create-home --shell /usr/sbin/nologin app

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY rag_core ./rag_core
COPY webapp ./webapp
COPY query_rag.py build_chunks.py build_vector_index.py enrich_content_list_v2.py ./

RUN mkdir -p /data/raw /data/mineru /data/processed /data/logs /data/tmp/uploads \
    /data/index/chroma /data/rag_output /data/mineru_output \
    && chown -R app:app /app /data

USER app

ENV HISTORY_DB_PATH=/data/app.db \
    RAG_DATA_ROOT=/data \
    CHROMA_PERSIST_DIR=/data/index/chroma \
    RAG_OUTPUT_DIR=/data/rag_output \
    MINERU_OUTPUT_DIR=/data/mineru_output \
    DEMO_READ_ONLY=true \
    DEMO_COOKIE_SECURE=true

EXPOSE 8000

CMD ["sh", "-c", "exec python -m uvicorn webapp.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
