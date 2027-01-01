# 文档问答助手 · Agentic RAG

一个面向中文文档的 RAG 工作台：网页上传 PDF 后，后台完成解析、视觉增强、结构感知切块与向量化；问答阶段通过三通道混合检索、语义路由、引用追溯、多轮改写、缓存和反馈重查给出有依据的回答。

![文档问答助手界面](docs/assets/interface-home.png)

项目采用 **自带 API Key、本地保存数据** 的开源方式。仓库只包含源码、测试和配置示例，不包含作者的真实知识库、对话数据库、评测语料或任何密钥。

> [!WARNING]
> 当前版本面向**单用户、单管理员、本地自托管**。它没有账号系统和公网级上传防护，请保持绑定 `127.0.0.1`，不要在未经鉴权和加固的情况下直接暴露到公网。

## 功能概览

- **网页持久知识库上传**：上传 PDF、填写标题、后台排队解析，并查看处理阶段、失败原因与已生效文档。
- **多文档与版本管理**：同一知识库可容纳多份文档；更新文档时保留 `document_id`、创建新 revision，全部成功后再原子切换，失败会清理本次 staging 向量。
- **可追溯回答**：回答附带文档、物理页码、章节路径和 Chunk ID；网页展示路由决策、三通道权重与排名。
- **多轮对话**：Router 支持直接回应、澄清、独立检索、历史改写检索与可信 feedback 触发的扩大重查。
- **缓存与反馈**：完全重复的独立问题可命中答案缓存；点踩会使缓存失效并在下一轮扩大检索范围。
- **会话管理**：历史会话持久化，支持重命名、单条删除和清空。

## 数据与安全边界

### 会留在本机的内容

- `data/app.db`：会话、消息、引用、反馈、缓存、知识库目录、任务和 Chunk 元数据。
- `data/index/chroma/`：Chroma 向量集合。
- `data/raw/<document_id>/vN/`：每个文档版本对应的原始 PDF。
- `data/mineru/<document_id>/vN/`：MinerU/VLM 解析结果、图片与视觉缓存。
- `data/processed/<document_id>/vN/chunks.jsonl`：正式切块产物；默认不再生成冗余的诊断文件，需要时可用 `build_chunks.py --diagnostics` 追加。
- `data/logs/<document_id>/vN/`：该版本的解析与切块日志。
- `data/tmp/uploads/`：网页上传时的临时落盘目录，任务结束后对应文件自动清理。
- `.env`：三位供应商的 API Key 与本地运行配置。

这些路径都已写入 `.gitignore`。`eval/` 也默认忽略，因为本地评测题和运行结果可能包含白皮书原文或模型输出。

### 开源仓库不包含的内容

- 不包含 `.env` 或任何真实 API Key；
- 不包含 Quick BI 白皮书 PDF、切块、图片描述、Chroma 索引或 SQLite 对话；
- 不包含私有 golden 题库和评测运行结果。

其他使用者克隆后，需要填写**自己的** `MINERU_API_TOKEN`、`DEEPSEEK_API_KEY` 和 `DASHSCOPE_API_KEY`，并上传自己有权限使用的文档。

## 快速开始

### 1. 环境要求

- 推荐 Python 3.11
- 可访问 MinerU、DashScope 和 DeepSeek API 的网络
- 三个供应商各自的 API Key

### 2. 安装依赖

Windows PowerShell：

```powershell
git clone <your-repository-url> rag-practice
cd rag-practice
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS / Linux 激活虚拟环境时改用 `source .venv/bin/activate`。

### 3. 配置本地环境

```powershell
Copy-Item .env.example .env
```

编辑 `.env`，至少填写：

```dotenv
MINERU_API_TOKEN=...
DEEPSEEK_API_KEY=...
DASHSCOPE_API_KEY=...
```

首次建库前请确定 `KB_ID` 和 `CHROMA_COLLECTION`，之后不要随意改动，否则会与已有 SQLite / Chroma 元数据不一致。`KB_UPLOAD_MAX_MB` 控制网页上传单文件上限，默认 50 MB。

### 4. 启动网页

```powershell
python -m uvicorn webapp.main:app --host 127.0.0.1 --port 8000
```

打开 <http://127.0.0.1:8000>。空环境可以直接启动：点击左侧 **知识库文档**，上传一份 PDF 并填写标题，等待任务从“排队中”依次经过“MinerU 解析与 VLM 图像理解 → 结构感知切块 → 生成 Embedding 向量 → 已生效”，随后回到聊天页提问。

样例无需使用 Quick BI 白皮书，任何你有权处理的中文文字型 PDF 都可以用于首次验证。

## 网页上传流程

```text
浏览器选择 PDF
    ↓ multipart 上传，校验扩展名、大小和 PDF 文件头
data/tmp/uploads/<临时目录>/
    ↓ 登记 kb_ingestion_jobs（queued）
进程内单 worker 串行处理
    ↓
MinerU + VLM → 标准化切块 → 写入 staging → Embedding → Chroma upsert
    ↓ 全部成功后
新增文档：将本次 revision 设为 active → generation + 1（没有旧向量）
更新同一 document_id：切换为新 active revision → generation + 1 → 删除被替换的旧 revision 向量
    ↓ 两种分支都会
清理本次上传临时文件
    ↓
下一次问答自动重载 active Chunks、重建 BM25 并更新语料指纹
```

当前实现的行为：

- 新增一份文档时不存在“旧向量删除”步骤；只有用相同 `document_id` 上传新版本时，旧 active revision 才有需要在下线后清理的向量。
- 更新采用 staging：新版本向量全部写入成功并切换 active 之后，才删除旧 revision 的向量；中途失败不会删除当前可用版本。
- 网页入口只允许 `.pdf`；后端离线入库器虽列出 Office/图片扩展名，但尚未真实跑通，因此不作为网页支持范围。
- 单个上传默认上限 50 MB；最多同时排队或处理 5 个任务。
- 后台 worker 在 Web 进程内串行执行，重启服务时仍处于 `queued` 的网页任务会标记为失败，需要重新上传。
- 对知识库写接口增加了同源校验，降低其他网页借本机浏览器跨站提交上传/删除请求的风险。
- 删除文档会使它立即下线并删除向量，但不会自动物理删除 `data/raw`、`data/mineru`、`data/processed` 下的归档文件和日志。
- 请使用单进程 Uvicorn；不要让多个 Web worker 同时消费这套本地任务队列。

## 命令行入库

网页和 CLI 共用同一个 `DocumentIngestor` 与文件锁。CLI 入库期间 Web 服务可继续运行，完成后同样自动提升 generation。

新增文档：

```powershell
python -m rag_core.knowledge.cli ingest "D:\docs\new.pdf" --title "新文档标题"
```

不传 `--document-id` 时会自动生成 `doc_xxxxxxxxxxxx`；若相同 SHA256 已是 active 文档则返回 `skipped`。

更新同一逻辑文档：

```powershell
python -m rag_core.knowledge.cli ingest "D:\docs\new-v2.pdf" `
  --document-id doc_xxxxxxxxxxxx `
  --title "新文档标题"
```

查看与删除：

```powershell
python -m rag_core.knowledge.cli list
python -m rag_core.knowledge.cli status
python -m rag_core.knowledge.cli delete doc_xxxxxxxxxxxx
```

## 主要 API

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/v1/health` | 服务、向量集合与模型状态 |
| `POST` | `/api/v1/chat` | 问答；返回路由、引用、检索轨迹与缓存状态 |
| `GET` | `/api/v1/kb` | 知识库文档、最近任务、Chunk 数与上传限制 |
| `POST` | `/api/v1/kb/documents` | `multipart/form-data` 上传 PDF，字段 `file`、可选 `title`、可选 `document_id`（更新已有文档） |
| `GET` | `/api/v1/kb/jobs/{job_id}` | 查询单个入库任务状态 |
| `DELETE` | `/api/v1/kb/documents/{document_id}` | 下线文档并删除 active 向量 |
| `GET` | `/api/v1/conversations` | 会话列表 |
| `GET` | `/api/v1/conversations/{id}/messages` | 历史消息、引用与检索详情 |
| `PATCH` | `/api/v1/conversations/{id}` | 重命名会话 |
| `DELETE` | `/api/v1/conversations/{id}` | 删除单个会话 |
| `DELETE` | `/api/v1/conversations` | 清空全部会话 |
| `POST` | `/api/v1/feedback` | 点赞/点踩；点踩会失效对应缓存 |

FastAPI 自动文档位于 <http://127.0.0.1:8000/docs>。

## 检索与回答设计

- Router 与最终回答使用 DeepSeek Flash；Router 直接结合当前问题和对话历史生成 3 条检索查询与关键词，不再经过独立的 `standalone_query` 中间层。
- Dense 通道将 3 条检索查询分别向量化后在通道内做 RRF，再与 Expanded BM25、Raw BM25 两个独立精确通道融合。
- BM25 将中文字符与完整英文/数字词统一为单位序列，再生成 2/3 项组合；`开放API` 会保留 `开放`、`API` 以及 `开放|API` 等跨语言整体词项。
- 最终回答接收用户当前原问题、必要的近期历史与检索上下文；历史只用于理解指代，事实依据仍必须来自检索证据并附 `[来源N]`。
- `general + high` 使用 `balanced`：Dense `0.50` / Expanded `0.25` / Raw `0.25`。
- `precise_fact` 或 `low` 使用 `lexical_focus`：Dense `0.25` / Expanded `0.15` / Raw `0.60`。
- Raw BM25 使用原始主题问题做确定性中文 bigram/trigram 词法检索；追问线程保留根问题，独立新问题会重置主题。
- 是否检索由 Router 的结构化动作及可信的 `force_retrieve` / `negative_feedback` 决定，不扫描问题文本中的“检索/不要检索”等词。

## 项目结构

```text
rag-practice/
├─ rag_core/
│  ├─ routing/            # Router 与确定性策略
│  ├─ retrieval/          # BM25 与三通道加权 RRF
│  ├─ providers/          # 在线 Embedding / Chroma / LLM 适配
│  ├─ knowledge/          # 多文档目录、入库器、版本与 CLI
│  ├─ storage/            # SQLite schema、会话、缓存
│  ├─ config.py
│  └─ service.py
├─ webapp/
│  ├─ main.py             # FastAPI 路由与同源校验
│  ├─ kb_upload.py        # 上传校验、持久任务队列、worker
│  └─ static/             # 原生 HTML / CSS / JS 单页界面
├─ enrich_content_list_v2.py  # MinerU + VLM 增强
├─ build_chunks.py            # 标准化与结构感知切块
├─ build_vector_index.py      # Embedding 与 Chroma 构建助手
├─ query_rag.py               # 旧基线与共享底层 HTTP 能力
├─ storage_layout.py          # raw/mineru/processed 版本化目录解析
├─ tests/                     # 无外网、无真实 Key 的自动化测试
├─ requirements.txt
└─ .env.example
```

## 测试

```powershell
python -m unittest discover -s tests -v
```

测试全部使用 mock 的 MinerU、VLM、Embedding 与内存 Chroma 替身，不读取 `.env`、不访问外网、不调用付费 API。覆盖多轮路由策略、三通道检索、缓存/反馈、会话管理与知识库版本切换，以及网页上传的排队、成功、重复跳过、更新、校验拒绝、跨站拒绝与删除。

## 已知限制

- 当前不是多用户或公网服务：没有账号、RBAC、租户、按文档 ACL、分布式队列、病毒扫描或公网防护。
- 网页上传仅验证 PDF；扫描件 OCR、超长文档、复杂表格效果取决于 MinerU/VLM 配置与文档质量。
- 后台任务队列存在进程内，Web 重启会丢失未开始的排队任务。
- 所有 active 文档共享同一 collection 与 BM25；暂不支持多个知识库管理界面。
- 上传文档会发送给 MinerU、DeepSeek 和 DashScope 处理，请自行确认文档内容、供应商条款与数据合规要求。

## License

本项目采用 [MIT License](LICENSE)，Copyright (c) 2026 Jixuan。
