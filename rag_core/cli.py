"""在线 RAG 核心的命令行测试入口（不依赖 FastAPI）。"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .service import RagService


def print_result(result: dict[str, Any]) -> None:
    route = result["route"]
    cache = "命中" if result.get("cache_hit") else "未命中"
    print(
        f"[路由] action={route['action']} mode={route['retrieval_mode']} "
        f"cache={cache} fallback={route['router_fallback']}"
    )
    retrieval_queries = route.get("search_queries") or []
    if retrieval_queries:
        print(f"[检索查询] {' | '.join(retrieval_queries)}")
    print(result["answer"])
    cited = result.get("cited_sources") or []
    if cited:
        print("\n参考来源：")
        for source in cited:
            pages = "、".join(map(str, source.get("pages") or []))
            print(
                f"{source.get('marker', '[来源?]')} "
                f"{source.get('document_title') or source.get('document_id')}，"
                f"第 {pages or '?'} 页，{source.get('chunk_id')}"
            )
    for warning in result.get("warnings") or []:
        print(f"警告：{warning}", file=sys.stderr)
    print(
        f"[会话] {result['conversation_id']}  "
        f"[回答消息] {result['assistant_message_id']}  "
        f"[耗时] {result['elapsed_seconds']}s"
    )


def interactive(service: RagService, args: argparse.Namespace) -> int:
    conversation_id = args.conversation_id
    force_retrieve = False
    next_negative_feedback = False
    last_assistant_id: str | None = None
    print("交互模式：/new 新会话；/force 切换强制检索；/bad 标记上一回答错误并触发下轮重查；/exit 退出")
    while True:
        try:
            text = input("你：").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not text:
            continue
        if text == "/exit":
            return 0
        if text == "/new":
            conversation_id = None
            next_negative_feedback = False
            last_assistant_id = None
            print("已开始新会话")
            continue
        if text == "/force":
            force_retrieve = not force_retrieve
            print(f"强制检索：{'开' if force_retrieve else '关'}")
            continue
        if text == "/bad":
            if last_assistant_id:
                service.record_feedback(last_assistant_id, -1, "interactive user feedback")
                next_negative_feedback = True
                print("已将上一回答标记为错误；下一轮将绕过缓存并扩大检索范围")
            else:
                print("当前会话还没有可反馈的助手回答")
            continue
        try:
            result = service.ask(
                text,
                conversation_id=conversation_id,
                force_retrieve=force_retrieve,
                negative_feedback=next_negative_feedback,
                top_k=args.top_k,
            )
            conversation_id = result["conversation_id"]
            last_assistant_id = result["assistant_message_id"]
            next_negative_feedback = False
            if args.json_output:
                print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                print_result(result)
        except Exception as exc:
            print(f"错误：{exc}", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="*")
    parser.add_argument("--conversation-id")
    parser.add_argument("--force-retrieve", action="store_true")
    parser.add_argument("--negative-feedback", action="store_true")
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--json", action="store_true", dest="json_output")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--feedback-message-id")
    parser.add_argument("--rating", choices=["good", "bad"])
    parser.add_argument("--feedback-reason")
    args = parser.parse_args()
    try:
        service = RagService()
        if args.feedback_message_id:
            if not args.rating:
                parser.error("反馈模式需要 --rating good|bad")
            service.record_feedback(
                args.feedback_message_id,
                1 if args.rating == "good" else -1,
                args.feedback_reason,
            )
            print("反馈已记录")
            return 0
        if args.interactive:
            return interactive(service, args)
        question = " ".join(args.question).strip()
        if not question:
            question = input("请输入问题：").strip()
        result = service.ask(
            question,
            conversation_id=args.conversation_id,
            force_retrieve=args.force_retrieve,
            negative_feedback=args.negative_feedback,
            top_k=args.top_k,
        )
        if args.json_output:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print_result(result)
        return 0
    except Exception as exc:
        print(f"运行失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
