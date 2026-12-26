"""在线 RAG 核心：路由、历史持久化、缓存与问答编排。"""

from .config import CoreConfig
from .service import RagService

__all__ = ["CoreConfig", "RagService"]
