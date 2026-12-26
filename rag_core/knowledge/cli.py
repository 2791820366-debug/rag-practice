"""多文档知识库命令行入口。"""

from __future__ import annotations

import argparse
import json

from .ingestor import DocumentIngestor


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="解析并入库新文档或更新已有文档")
    ingest.add_argument("file")
    ingest.add_argument("--document-id", help="更新时传已有 ID；新文档可省略")
    ingest.add_argument("--title")
    ingest.add_argument("--force", action="store_true", help="相同内容也强制重新构建")

    delete = sub.add_parser("delete", help="删除文档的 active revision")
    delete.add_argument("document_id")
    sub.add_parser("list", help="列出知识库文档")
    sub.add_parser("status", help="查看知识库 generation 与文档状态")
    args = parser.parse_args()

    ingestor = DocumentIngestor()
    if args.command == "ingest":
        result = ingestor.ingest(
            args.file,
            document_id=args.document_id,
            title=args.title,
            force=args.force,
        )
    elif args.command == "delete":
        result = ingestor.delete(args.document_id)
    elif args.command == "list":
        result = {
            "kb": ingestor.store.get_kb(),
            "documents": ingestor.store.list_documents(),
        }
    else:
        result = {
            "kb": ingestor.store.get_kb(),
            "active_chunks": len(ingestor.store.get_active_chunks()),
            "documents": ingestor.store.list_documents(),
        }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
