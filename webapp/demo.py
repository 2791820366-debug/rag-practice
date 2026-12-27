"""公开只读 Demo 的配置、匿名访客签名 Cookie 与内存限流。"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache

from fastapi import Request

from query_rag import ENV_PATH, load_env_file


VISITOR_COOKIE_NAME = "rag_demo_visitor"
VISITOR_PATTERN = re.compile(r"[0-9a-f]{32}")
COOKIE_MAX_AGE_SECONDS = 7 * 24 * 60 * 60


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(
    name: str,
    default: int,
    *,
    minimum: int,
    maximum: int,
) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} 必须是整数") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} 必须在 {minimum} 到 {maximum} 之间")
    return value


@dataclass(frozen=True)
class DemoSettings:
    read_only: bool
    cookie_secret: str
    cookie_secure: bool
    trust_proxy_headers: bool
    rate_per_minute: int
    visitor_daily_limit: int
    ip_per_minute: int
    ip_daily_limit: int
    global_daily_limit: int
    max_question_chars: int
    max_top_k: int
    history_ttl_hours: int

    @classmethod
    def load(cls) -> "DemoSettings":
        if ENV_PATH.exists():
            load_env_file(ENV_PATH)
        mode = os.getenv("DEMO_MODE", "").strip().lower()
        read_only = _env_bool(
            "DEMO_READ_ONLY",
            mode in {"read_only", "public", "public_read_only"},
        )
        return cls(
            read_only=read_only,
            cookie_secret=(
                os.getenv("DEMO_COOKIE_SECRET", "").strip()
                or secrets.token_urlsafe(48)
            ),
            cookie_secure=_env_bool("DEMO_COOKIE_SECURE", True),
            trust_proxy_headers=_env_bool("DEMO_TRUST_PROXY_HEADERS", True),
            rate_per_minute=_env_int(
                "DEMO_RATE_PER_MINUTE", 6, minimum=1, maximum=120
            ),
            visitor_daily_limit=_env_int(
                "DEMO_VISITOR_DAILY_LIMIT", 30, minimum=1, maximum=10000
            ),
            ip_per_minute=_env_int(
                "DEMO_IP_PER_MINUTE", 12, minimum=1, maximum=300
            ),
            ip_daily_limit=_env_int(
                "DEMO_IP_DAILY_LIMIT", 80, minimum=1, maximum=50000
            ),
            global_daily_limit=_env_int(
                "DEMO_GLOBAL_DAILY_LIMIT", 200, minimum=1, maximum=1000000
            ),
            max_question_chars=_env_int(
                "DEMO_MAX_QUESTION_CHARS", 500, minimum=20, maximum=4000
            ),
            max_top_k=_env_int(
                "DEMO_MAX_TOP_K", 10, minimum=1, maximum=30
            ),
            history_ttl_hours=_env_int(
                "DEMO_HISTORY_TTL_HOURS", 24, minimum=1, maximum=720
            ),
        )

    def public_limits(self) -> dict[str, int | bool]:
        return {
            "read_only": self.read_only,
            "rate_per_minute": self.rate_per_minute,
            "visitor_daily_limit": self.visitor_daily_limit,
            "global_daily_limit": self.global_daily_limit,
            "max_question_chars": self.max_question_chars,
            "max_top_k": self.max_top_k,
            "history_ttl_hours": self.history_ttl_hours,
        }


@lru_cache(maxsize=1)
def get_demo_settings() -> DemoSettings:
    return DemoSettings.load()


def _sign_visitor(visitor_id: str, secret: str) -> str:
    signature = hmac.new(
        secret.encode("utf-8"),
        visitor_id.encode("ascii"),
        hashlib.sha256,
    ).hexdigest()
    return f"{visitor_id}.{signature}"


def verify_or_create_visitor(
    cookie_value: str | None,
    secret: str,
) -> tuple[str, str | None]:
    if cookie_value and "." in cookie_value:
        visitor_id, supplied = cookie_value.split(".", 1)
        expected = _sign_visitor(visitor_id, secret).split(".", 1)[1]
        if (
            VISITOR_PATTERN.fullmatch(visitor_id)
            and hmac.compare_digest(supplied, expected)
        ):
            return visitor_id, None
    visitor_id = secrets.token_hex(16)
    return visitor_id, _sign_visitor(visitor_id, secret)


def resolve_client_ip(request: Request, settings: DemoSettings) -> str:
    if settings.trust_proxy_headers:
        for header in ("cf-connecting-ip", "x-real-ip"):
            value = (request.headers.get(header) or "").strip()
            if value:
                return value[:100]
        forwarded = (request.headers.get("x-forwarded-for") or "").strip()
        if forwarded:
            return forwarded.split(",", 1)[0].strip()[:100]
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    detail: str = ""
    retry_after: int = 1


class DemoRateLimiter:
    """单进程内存限流；平台请保持一个 Uvicorn worker。"""

    def __init__(self, settings: DemoSettings):
        self.settings = settings
        self._lock = threading.Lock()
        self._day = ""
        self._global_count = 0
        self._visitor_daily: dict[str, int] = {}
        self._ip_daily: dict[str, int] = {}
        self._visitor_minute: dict[str, deque[float]] = {}
        self._ip_minute: dict[str, deque[float]] = {}

    @staticmethod
    def _seconds_until_utc_midnight(now: float) -> int:
        current = datetime.fromtimestamp(now, tz=timezone.utc)
        tomorrow = datetime(
            current.year,
            current.month,
            current.day,
            tzinfo=timezone.utc,
        ).timestamp() + 86400
        return max(1, int(tomorrow - now))

    @staticmethod
    def _prune_minute(window: deque[float], now: float) -> None:
        threshold = now - 60.0
        while window and window[0] <= threshold:
            window.popleft()

    def consume(self, visitor_id: str, client_ip: str) -> RateLimitDecision:
        now = time.time()
        day = datetime.fromtimestamp(now, tz=timezone.utc).date().isoformat()
        with self._lock:
            if day != self._day:
                self._day = day
                self._global_count = 0
                self._visitor_daily.clear()
                self._ip_daily.clear()
                self._visitor_minute.clear()
                self._ip_minute.clear()

            visitor_window = self._visitor_minute.get(visitor_id, deque())
            ip_window = self._ip_minute.get(client_ip, deque())
            self._prune_minute(visitor_window, now)
            self._prune_minute(ip_window, now)

            minute_retry = 60
            if len(visitor_window) >= self.settings.rate_per_minute:
                minute_retry = max(1, int(visitor_window[0] + 60 - now))
                return RateLimitDecision(
                    False, "提问过于频繁，请稍后再试", minute_retry
                )
            if len(ip_window) >= self.settings.ip_per_minute:
                minute_retry = max(1, int(ip_window[0] + 60 - now))
                return RateLimitDecision(
                    False, "当前网络提问过于频繁，请稍后再试", minute_retry
                )

            daily_retry = self._seconds_until_utc_midnight(now)
            if self._global_count >= self.settings.global_daily_limit:
                return RateLimitDecision(
                    False, "Demo 今日体验额度已用完，请明天再来", daily_retry
                )
            if self._ip_daily.get(client_ip, 0) >= self.settings.ip_daily_limit:
                return RateLimitDecision(
                    False, "当前网络今日体验额度已用完，请明天再来", daily_retry
                )
            if (
                self._visitor_daily.get(visitor_id, 0)
                >= self.settings.visitor_daily_limit
            ):
                return RateLimitDecision(
                    False, "你的今日体验次数已用完，请明天再来", daily_retry
                )

            self._visitor_minute.setdefault(visitor_id, visitor_window).append(now)
            self._ip_minute.setdefault(client_ip, ip_window).append(now)
            self._global_count += 1
            self._visitor_daily[visitor_id] = (
                self._visitor_daily.get(visitor_id, 0) + 1
            )
            self._ip_daily[client_ip] = self._ip_daily.get(client_ip, 0) + 1
            return RateLimitDecision(True)


@lru_cache(maxsize=1)
def get_demo_rate_limiter() -> DemoRateLimiter:
    return DemoRateLimiter(get_demo_settings())

