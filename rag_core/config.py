"""rag_core 配置；复用项目根目录的 .env。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from query_rag import ENV_PATH, SCRIPT_DIR, env_int, env_path, load_env_file


def _env_str(name: str, default: str) -> str:
    import os

    return os.getenv(name, default).strip()


@dataclass(frozen=True)
class CoreConfig:
    db_path: Path
    kb_id: str
    kb_data_dir: Path
    history_max_turns: int
    history_message_max_chars: int
    max_question_chars: int
    expanded_top_k: int
    cache_ttl_hours: int
    answer_prompt_version: str
    router_model: str
    router_max_tokens: int
    router_temperature: float
    router_thinking: str
    router_reasoning_effort: str
    router_max_retries: int
    router_timeout: int
    hybrid_dense_candidates: int
    hybrid_lexical_candidates: int
    hybrid_rrf_k: int
    hybrid_balanced_dense_weight: float
    hybrid_balanced_expanded_weight: float
    hybrid_balanced_raw_weight: float
    hybrid_lexical_focus_dense_weight: float
    hybrid_lexical_focus_expanded_weight: float
    hybrid_lexical_focus_raw_weight: float
    clarification_low_confidence_max_chars: int
    hybrid_rare_term_df_ratio: float
    hybrid_rare_term_weight: float
    hybrid_exact_keyword_weight: float

    @classmethod
    def load(cls) -> "CoreConfig":
        if not ENV_PATH.exists():
            raise FileNotFoundError(f"缺少配置文件：{ENV_PATH}")
        load_env_file(ENV_PATH)
        thinking = _env_str("ROUTER_THINKING", "disabled").lower()
        if thinking not in {"enabled", "disabled"}:
            raise ValueError("ROUTER_THINKING 只能是 enabled/disabled")
        reasoning_effort = _env_str(
            "ROUTER_REASONING_EFFORT",
            "high" if thinking == "enabled" else "none",
        ).lower()
        if reasoning_effort not in {"none", "low", "high", "max"}:
            raise ValueError("ROUTER_REASONING_EFFORT 只能是 none/low/high/max")
        if thinking == "disabled" and reasoning_effort != "none":
            raise ValueError(
                "ROUTER_THINKING=disabled 时 ROUTER_REASONING_EFFORT 必须为 none"
            )
        # 复用 query_rag.env_float，但该函数从 os.environ 读取。
        from query_rag import env_float

        balanced_dense = env_float("HYBRID_BALANCED_DENSE_WEIGHT", 0.50, 0.0, 1.0)
        balanced_expanded = env_float("HYBRID_BALANCED_EXPANDED_WEIGHT", 0.25, 0.0, 1.0)
        balanced_raw = env_float("HYBRID_BALANCED_RAW_WEIGHT", 0.25, 0.0, 1.0)
        lexical_dense = env_float("HYBRID_LEXICAL_FOCUS_DENSE_WEIGHT", 0.25, 0.0, 1.0)
        lexical_expanded = env_float("HYBRID_LEXICAL_FOCUS_EXPANDED_WEIGHT", 0.15, 0.0, 1.0)
        lexical_raw = env_float("HYBRID_LEXICAL_FOCUS_RAW_WEIGHT", 0.60, 0.0, 1.0)
        if abs(balanced_dense + balanced_expanded + balanced_raw - 1.0) > 1e-6:
            raise ValueError("balanced 三通道权重之和必须为 1.0")
        if abs(lexical_dense + lexical_expanded + lexical_raw - 1.0) > 1e-6:
            raise ValueError("lexical_focus 三通道权重之和必须为 1.0")
        return cls(
            db_path=env_path("HISTORY_DB_PATH", "data/app.db"),
            kb_id=_env_str("KB_ID", "quickbi_help"),
            kb_data_dir=env_path("KB_DATA_DIR", "data/kb"),
            history_max_turns=env_int("HISTORY_MAX_TURNS", 4, 1, 20),
            history_message_max_chars=env_int(
                "HISTORY_MESSAGE_MAX_CHARS", 800, 100, 10000
            ),
            max_question_chars=env_int("MAX_QUESTION_CHARS", 4000, 10, 50000),
            expanded_top_k=env_int("EXPANDED_TOP_K", 20, 1, 50),
            cache_ttl_hours=env_int("ANSWER_CACHE_TTL_HOURS", 24, 1, 720),
            answer_prompt_version=_env_str(
                "ANSWER_PROMPT_VERSION", "rag-answer-v1"
            ),
            router_model=_env_str("ROUTER_MODEL", "deepseek-flash"),
            router_max_tokens=env_int("ROUTER_MAX_TOKENS", 600, 128, 4096),
            router_temperature=env_float(
                "ROUTER_TEMPERATURE", 0.0, 0.0, 1.0
            ),
            router_thinking=thinking,
            router_reasoning_effort=reasoning_effort,
            router_max_retries=env_int("ROUTER_MAX_RETRIES", 4, 1, 10),
            router_timeout=env_int("ROUTER_TIMEOUT_SECONDS", 120, 10, 600),
            hybrid_dense_candidates=env_int(
                "HYBRID_DENSE_CANDIDATES", 50, 1, 437
            ),
            hybrid_lexical_candidates=env_int(
                "HYBRID_LEXICAL_CANDIDATES", 50, 1, 437
            ),
            hybrid_rrf_k=env_int("HYBRID_RRF_K", 60, 1, 1000),
            hybrid_balanced_dense_weight=balanced_dense,
            hybrid_balanced_expanded_weight=balanced_expanded,
            hybrid_balanced_raw_weight=balanced_raw,
            hybrid_lexical_focus_dense_weight=lexical_dense,
            hybrid_lexical_focus_expanded_weight=lexical_expanded,
            hybrid_lexical_focus_raw_weight=lexical_raw,
            clarification_low_confidence_max_chars=env_int(
                "CLARIFICATION_LOW_CONFIDENCE_MAX_CHARS", 24, 1, 200
            ),
            hybrid_rare_term_df_ratio=env_float(
                "HYBRID_RARE_TERM_DF_RATIO", 0.02, 0.001, 0.5
            ),
            hybrid_rare_term_weight=env_float(
                "HYBRID_RARE_TERM_WEIGHT", 1.0, 0.0, 10.0
            ),
            hybrid_exact_keyword_weight=env_float(
                "HYBRID_EXACT_KEYWORD_WEIGHT", 0.35, 0.0, 10.0
            ),
        )
