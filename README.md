# 文档问答助手 · Agentic RAG

一个面向中文文档的 RAG 工作台：支持**本地管理版**与**公开只读 Demo 版**。网页上传 PDF 后，后台完成解析、视觉增强、结构感知切块与向量化；问答阶段通过三通道混合检索、语义路由、引用追溯、多轮改写、缓存和反馈重查给出有依据的回答。

项目采用 **自带 API Key、本地保存数据** 的开源方式。仓库只包含源码、测试和配置示例，不包含作者的真实知识库、对话数据库、评测语料或任何密钥。

> [!WARNING]
> 默认本地模式面向**单用户、单管理员**，没有账号系统和公网级上传防护，请绑定 `127.0.0.1`。若要通过公网分享体验，请启用 `DEMO_READ_ONLY=true` 的公开只读 Demo 模式；它面向低流量演示，不等同于完整的多租户生产系统。

## 功能概览

- **网页持久知识库上传**：上传 PDF、填写标题、后台排队解析，并查看处理阶段、失败原因与已生效文档。
- **多文档与版本管理**：同一知识库可容纳多份文档；更新文档时保留 `document_id`、创建新 revision，全部成功后再原子切换，失败会清理本次 staging 向量。
- **可追溯回答**：回答附带文档、物理页码、章节路径和 Chunk ID；网页展示路由决策、三通道权重与排名。
- **多轮对话**：Router 支持直接回应、澄清、独立检索、历史改写检索与可信 feedback 触发的扩大重查。
- **缓存与反馈**：完全重复的独立问题可命中答案缓存；点踩会使缓存失效并在下一轮扩大检索范围。
- **会话管理**：历史会话持久化，支持重命名、单条删除和清空。
- **公开只读体验**：访客匿名提问、查看自己的会话；知识库上传、更新、删除被禁用并置灰，问答、反馈与检索控制可用，并带请求频率与每日费用上限。

## 数据与安全边界

### 会留在本机的内容

- `data/app.db`：会话、消息、引用、反馈、缓存、知识库目录、任务和 Chunk 元数据。
- `data/index/chroma/`：Chroma 向量集合。
- `data/kb/`：通过入库流程归档的源文件、解析结果、切块结果和日志。
- `data/kb_uploads/`：网页上传时的临时落盘目录，任务结束后对应文件自动清理。
- `.env`：三位供应商的 API Key 与本地运行配置。

这些路径都已写入 `.gitignore`。`eval/` 也默认忽略，因为本地评测题和运行结果可能包含白皮书原文或模型输出。

公开 Demo 应使用完全独立的环境变量、`KB_ID`、Chroma collection 和 `/data` 持久磁盘，不能挂载你的本地 `data/`，也不要将 Quick BI 白皮书放入公开 Demo。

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

## 公开只读 Demo 与容器部署

设置 `DEMO_READ_ONLY=true` 后，服务进入公开只读模式：

- 后端拒绝知识库上传、更新、删除和任务查询接口；前端保留“知识库文档”等入口，但把上传、更新、删除控件禁用并置灰；
- 每个浏览器获得签名的 HttpOnly 匿名访客 Cookie，只能列出、读取、重命名和删除自己的会话；
- 保留强制重查、点踩使缓存失效和下一轮扩大检索能力；检索 Top-K 上限为 20，超过上限的 API 参数会被收敛到 20；
- 按访客、客户端 IP 和全局三级限制每分钟/每日提问次数，默认上限：访客 6 次/分钟、12 次/天；单 IP 12 次/分钟、30 次/天；全站 100 次/天，达到上限返回 HTTP 429；
- Demo 会话默认 24 小时无活动后清理，上游异常只向访客返回通用提示；
- 仍保留缓存命中和引用展示，适合低流量作品演示。

公开 Demo 中访客触发的 Router、Embedding 和最终回答都会使用**站点部署者配置的 API Key**；维护者预置 Demo 知识库时的 MinerU、VLM 和 Embedding 也使用部署者的 Key。因此访客每次提问、强制重查和反馈重查消耗的是站点所有者的供应商额度。访客不需要填写自己的 Key；设置每日全局上限就是为了给这笔费用封顶。

配置模板见 [`deploy/demo.env.example`](deploy/demo.env.example)。必须由平台 Secret 提供三个供应商 Key 和随机 `DEMO_COOKIE_SECRET`，不要提交填写后的 `.env.demo`。

### 本地验证容器

```powershell
Copy-Item deploy\demo.env.example .env.demo
# 编辑 .env.demo，填写三个 API Key 和随机 DEMO_COOKIE_SECRET
docker build -t rag-demo .
docker volume create rag_demo_data
```

先把一份有权公开的 PDF 放到 `demo_seed\demo.pdf`，用同一个持久卷完成首次入库：

```powershell
docker run --rm -v rag_demo_data:/data -v "${PWD}\demo_seed:/seed:ro" `
  --env-file .env.demo rag-demo `
  python -m rag_core.knowledge.cli ingest /seed/demo.pdf --title "Demo 示例文档"
```

启动只读 Demo：

```powershell
docker run --rm -p 8000:8000 -v rag_demo_data:/data `
  --env-file .env.demo rag-demo
```

### 部署到托管容器平台

1. 在支持 Docker、持久磁盘和 Secret 环境变量的平台创建服务，并关联本 GitHub 仓库。
2. 将持久磁盘挂载到 `/data`，按 `deploy/demo.env.example` 配置平台环境变量；`DEMO_COOKIE_SECURE=true`，副本数和 Uvicorn worker 都保持为 1。
3. 用平台的一次性命令/控制台执行上面的 `rag_core.knowledge.cli ingest` 命令，向 `/data` 写入公开 Demo 文档；或者暂时设 `DEMO_READ_ONLY=false`、不公开地址，从网页上传文档后再改回 `true` 并重新部署。
4. 健康检查使用 `/api/v1/health`，服务监听平台注入的 `PORT`。部署完成后把平台生成的 HTTPS 地址放到本 README 顶部。

### 国内云服务器 / 轻量应用服务器

如果境外托管平台支付不便，可使用阿里云轻量应用服务器、腾讯云轻量服务器等国内厂商产品。建议先选**中国香港或新加坡区域**，这样不必为公网域名办理中国大陆 ICP 备案；系统选 Ubuntu 22.04/24.04，内存至少 2 GB（Docker 构建时更稳）。

安全组/防火墙只需放行 SSH，以及 TCP `80`、`443`（如需 HTTP/3 可再放行 UDP `443`）。仓库自带 `docker-compose.yml` 与 `deploy/Caddyfile`：Caddy 会自动申请 HTTPS 证书并反向代理到 FastAPI。

在服务器上安装 Git、Docker Engine 和 Compose 插件后：

```bash
sudo mkdir -p /opt/rag-demo
sudo chown "$USER":"$USER" /opt/rag-demo
git clone https://github.com/2791820366-debug/rag-practice.git /opt/rag-demo
cd /opt/rag-demo
cp deploy/demo.env.example .env.demo
nano .env.demo
```

在 `.env.demo` 中填写三个供应商 Key、随机 `DEMO_COOKIE_SECRET`，并把 `DEMO_DOMAIN` 设置成解析到服务器公网 IP 的主机名。没有自定义域名时，可使用 `公网IP.sslip.io`（例如 `47.242.1.2.sslip.io`），Caddy 会为该域名自动申请证书：

```bash
docker compose --env-file .env.demo up -d --build
docker compose --env-file .env.demo ps
docker compose --env-file .env.demo logs -f app
```

首次启动后可把公开 Demo PDF 复制进容器并预置知识库：

```bash
docker compose --env-file .env.demo cp ./demo_seed/demo.pdf app:/tmp/demo.pdf
docker compose --env-file .env.demo exec app \
  python -m rag_core.knowledge.cli ingest /tmp/demo.pdf --title "Demo 示例文档"
```

浏览器打开 `https://<DEMO_DOMAIN>` 即可。Compose 已固定 `DEMO_READ_ONLY=true`、`DEMO_COOKIE_SECURE=true` 和 `/data` 持久卷；重启服务器后数据仍在 `rag_demo_data` 卷中。若使用中国大陆区域，需要购买域名并按规定完成 ICP 备案，香港/新加坡区域则不涉及该步骤。

限流计数和匿名 Cookie 签名密钥位于单进程内存中：重启会重置计数；需要更强防滥用时，应在平台边缘再加 WAF/CDN 限流。

## 网页上传流程

> 以下流程用于**本地管理员模式**，以及维护者在部署前为 Demo 持久盘预置文档。启用 `DEMO_READ_ONLY=true` 后，公网访客不能触发上传、更新或删除；网页会保留管理入口，但相关控件禁用并置灰。

```text
浏览器选择 PDF
    ↓ multipart 上传，校验扩展名、大小和 PDF 文件头
data/kb_uploads/<kb_id>/<临时目录>/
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
- 删除文档会使它立即下线并删除向量，但不会自动物理删除 `data/kb/` 下的归档源文件、解析文件和日志。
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

在公开只读 Demo 中，`POST /api/v1/kb/documents`、知识库任务/删除接口返回 403；问答、反馈、强制重查以及 Top-K 选择正常可用。会话 API 只返回当前匿名访客自己的记录，反馈也只能作用于该访客自己的回答。

## 检索与回答设计

- Router 与最终回答使用 DeepSeek Flash；Router 严格输出结构化 JSON，结构错误会带着反馈修复，仍失败则安全回退普通检索。
- Dense 通道将 3 条检索改写分别向量化后在通道内做 RRF，再与 Expanded BM25、Raw BM25 两个独立精确通道融合。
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
│  ├─ demo.py             # 只读 Demo 设置、访客 Cookie、内存限流
│  ├─ kb_upload.py        # 上传校验、持久任务队列、worker
│  └─ static/             # 原生 HTML / CSS / JS 单页界面
├─ deploy/demo.env.example    # 公开 Demo 环境变量模板
├─ deploy/Caddyfile           # 国内云服务器自动 HTTPS 反向代理
├─ docker-compose.yml         # FastAPI + Caddy + 持久卷
├─ Dockerfile
├─ .dockerignore
├─ enrich_content_list_v2.py  # MinerU + VLM 增强
├─ build_chunks.py            # 标准化与结构感知切块
├─ build_vector_index.py      # Embedding 与 Chroma 构建助手
├─ query_rag.py               # 旧基线与共享底层 HTTP 能力
├─ tests/                     # 无外网、无真实 Key 的自动化测试
├─ requirements.txt
└─ .env.example
```

## 测试

```powershell
python -m unittest discover -s tests -v
```

测试全部使用 mock 的 MinerU、VLM、Embedding 与内存 Chroma 替身，不读取 `.env`、不访问外网、不调用付费 API。覆盖多轮路由策略、三通道检索、缓存/反馈、会话管理、知识库版本切换、网页上传闭环，以及公开 Demo 的只读拒绝、匿名访客会话隔离、越权访问拒绝和访客/全局额度限制。

## 已知限制

- 公开 Demo 是低流量匿名体验，不是完整多租户生产系统：没有账号、RBAC、租户、按文档 ACL、分布式队列或病毒扫描；限流为单进程内存计数，不计入多副本部署。
- 网页上传仅验证 PDF；扫描件 OCR、超长文档、复杂表格效果取决于 MinerU/VLM 配置与文档质量。
- 后台任务队列存在进程内，Web 重启会丢失未开始的排队任务。
- 所有 active 文档共享同一 collection 与 BM25；暂不支持多个知识库管理界面。
- 上传文档会发送给 MinerU、DeepSeek 和 DashScope 处理，请自行确认文档内容、供应商条款与数据合规要求。

## License

本项目采用 [MIT License](LICENSE)，Copyright (c) 2026 Jixuan。
