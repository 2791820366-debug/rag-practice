"""多文档知识库目录、版本与入库服务。"""

from .store import KnowledgeBaseStore
from .ingestor import DocumentIngestor

__all__ = ["DocumentIngestor", "KnowledgeBaseStore"]
