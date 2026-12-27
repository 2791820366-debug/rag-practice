const state = {
  conversationId: null,
  conversations: [],
  busy: false,
  negativeFeedbackPending: false,
  kbOpen: false,
  kbLoading: false,
  kbUploading: false,
  kbData: { documents: [], jobs: [], limits: {} },
  kbSelectedFile: null,
  kbUpdateDocumentId: null,
  kbPollTimer: null,
  kbLastActiveChunks: null,
  demoMode: false,
  demoLimits: {},
};

const els = {
  sidebar: document.getElementById("sidebar"),
  sidebarToggle: document.getElementById("sidebar-toggle"),
  newChat: document.getElementById("new-chat-btn"),
  conversationList: document.getElementById("conversation-list"),
  clearConversations: document.getElementById("clear-conversations"),
  healthDot: document.getElementById("health-dot"),
  healthText: document.getElementById("health-text"),
  modelBadge: document.getElementById("model-badge"),
  serviceSummary: document.getElementById("service-summary"),
  scroller: document.getElementById("chat-scroller"),
  emptyState: document.getElementById("empty-state"),
  messages: document.getElementById("messages"),
  input: document.getElementById("question-input"),
  send: document.getElementById("send-button"),
  forceRetrieve: document.getElementById("force-retrieve"),
  topK: document.getElementById("top-k-select"),
  retryBanner: document.getElementById("retry-banner"),
  cancelRetry: document.getElementById("cancel-retry-btn"),
  toastStack: document.getElementById("toast-stack"),
  kbOpen: document.getElementById("kb-open-btn"),
  kbCount: document.getElementById("kb-count"),
  kbEntryLabel: document.getElementById("kb-entry-label"),
  kbModal: document.getElementById("kb-modal"),
  kbClose: document.getElementById("kb-close-btn"),
  kbModalEyebrow: document.getElementById("kb-modal-eyebrow"),
  kbModalTitle: document.getElementById("kb-modal-title"),
  kbModalDescription: document.getElementById("kb-modal-description"),
  kbReadonlyBanner: document.getElementById("kb-readonly-banner"),
  kbUploadSection: document.getElementById("kb-upload-section"),
  kbJobsSection: document.getElementById("kb-jobs-section"),
  kbDropzone: document.getElementById("kb-dropzone"),
  kbFileInput: document.getElementById("kb-file-input"),
  kbFileName: document.getElementById("kb-file-name"),
  kbFileMeta: document.getElementById("kb-file-meta"),
  kbDocTitle: document.getElementById("kb-doc-title"),
  kbUpload: document.getElementById("kb-upload-btn"),
  kbMaxSize: document.getElementById("kb-max-size"),
  kbUpdateBanner: document.getElementById("kb-update-banner"),
  kbUpdateText: document.getElementById("kb-update-text"),
  kbCancelUpdate: document.getElementById("kb-cancel-update"),
  kbJobCount: document.getElementById("kb-job-count"),
  kbJobList: document.getElementById("kb-job-list"),
  kbDocCount: document.getElementById("kb-doc-count"),
  kbDocSummary: document.getElementById("kb-doc-summary"),
  kbDocList: document.getElementById("kb-doc-list"),
};

const routeLabels = {
  direct_answer: ["直接回应", "cyan"],
  clarify: ["请求澄清", "amber"],
  retrieve: ["正常检索", ""],
  rewrite_and_retrieve: ["历史改写后检索", ""],
  retry_retrieve: ["扩大范围重查", "amber"],
};

const statusLabels = {
  cached: ["缓存命中", "green"],
  direct: ["直接回应", "cyan"],
  clarification: ["请求澄清", "amber"],
  refused: ["证据不足", "red"],
  answered: ["已回答", ""],
};

const typeLabels = {
  text: "正文",
  table: "表格",
  image: "图片描述",
  chart: "图表描述",
};

const kbStatusLabels = {
  queued: ["排队中", "amber"],
  running: ["处理中", ""],
  succeeded: ["已生效", "green"],
  failed: ["处理失败", "red"],
  skipped: ["已跳过", "amber"],
  active: ["已生效", "green"],
  indexing: ["首次入库中", "amber"],
};

const kbStageLabels = {
  queued: "等待前一个入库任务完成",
  created: "准备解析文档",
  mineru_and_vlm: "MinerU 解析与 VLM 图像理解",
  chunking: "结构感知切块",
  embedding: "生成 Embedding 向量",
  active: "已切换为 active，可被问答检索",
  failed: "处理失败",
  skipped: "相同内容已存在，未重复入库",
};

const shade = document.createElement("div");
shade.className = "sidebar-shade";
document.body.appendChild(shade);

function element(tag, className = "", text = null) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== null) node.textContent = text;
  return node;
}

async function api(path, options = {}) {
  const { headers: providedHeaders = {}, ...fetchOptions } = options;
  const headers = new Headers(providedHeaders);
  const isFormData = typeof FormData !== "undefined" && fetchOptions.body instanceof FormData;
  if (fetchOptions.body !== undefined && !isFormData && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const response = await fetch(path, {
    ...fetchOptions,
    headers,
  });
  let data = null;
  try {
    data = await response.json();
  } catch (_) {
    data = null;
  }
  if (!response.ok) {
    const detail = data?.detail;
    if (Array.isArray(detail)) {
      throw new Error(detail.map((item) => item.msg || JSON.stringify(item)).join("；"));
    }
    throw new Error(detail || `请求失败：HTTP ${response.status}`);
  }
  return data;
}

function toast(message, type = "") {
  const item = element("div", `toast ${type}`, message);
  els.toastStack.appendChild(item);
  setTimeout(() => {
    item.style.opacity = "0";
    item.style.transform = "translateY(5px)";
    item.style.transition = ".2s";
    setTimeout(() => item.remove(), 220);
  }, 3600);
}

function scrollToBottom(behavior = "smooth") {
  requestAnimationFrame(() => {
    els.scroller.scrollTo({ top: els.scroller.scrollHeight, behavior });
  });
}

function formatTime(value) {
  if (!value) return "";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit" });
}

function sectionsText(source) {
  const paths = source.section_paths || [];
  const rendered = [];
  for (const path of paths) {
    const text = Array.isArray(path) ? path.join(" › ") : String(path || "");
    if (text && !rendered.includes(text)) rendered.push(text);
  }
  if (!rendered.length && Array.isArray(source.section_path)) {
    rendered.push(source.section_path.join(" › "));
  }
  return rendered.join("；") || "未标注章节";
}

function pagesText(source) {
  const pages = source.pages || [];
  if (!pages.length) return "页码未知";
  return `第 ${pages.join("、")} 页`;
}

function appendAnswerText(container, answer) {
  const regex = /\[来源(\d+)\]/g;
  let cursor = 0;
  let match;
  while ((match = regex.exec(answer)) !== null) {
    if (match.index > cursor) {
      container.appendChild(document.createTextNode(answer.slice(cursor, match.index)));
    }
    container.appendChild(element("span", "citation-chip", `[来源${match[1]}]`));
    cursor = regex.lastIndex;
  }
  if (cursor < answer.length) {
    container.appendChild(document.createTextNode(answer.slice(cursor)));
  }
}

function renderSources(sources) {
  const cited = sources.filter((source) => source.cited);
  const visible = cited.length ? cited : [];
  if (!visible.length) return null;
  const section = element("div", "source-section");
  section.appendChild(element("div", "source-title", `参考来源 · ${visible.length}`));
  const grid = element("div", "source-grid");
  for (const source of visible) {
    const details = element("details", "source-card");
    const summary = element("summary");
    summary.appendChild(element("span", "source-number", `来源${source.source_number}`));
    const main = element("span", "source-main");
    main.appendChild(element(
      "span",
      "source-doc",
      source.document_title || source.document_id || "未知文档",
    ));
    main.appendChild(element(
      "span",
      "source-loc",
      `${pagesText(source)} · ${sectionsText(source)} · ${typeLabels[source.content_type] || source.content_type || "正文"}`,
    ));
    summary.appendChild(main);
    const score = Number(source.score);
    const hybridScore = source.retrieval_score_type === "weighted_rrf";
    if (Number.isFinite(score)) {
      summary.appendChild(element(
        "span",
        "source-score",
        hybridScore ? `融合 ${score.toFixed(4)}` : `${(score * 100).toFixed(1)}%`,
      ));
    }
    details.appendChild(summary);
    const detail = element("div", "source-detail");
    detail.appendChild(document.createTextNode("Chunk ID："));
    detail.appendChild(element("code", "", source.chunk_id || "未知"));
    if (Number.isFinite(Number(source.distance))) {
      detail.appendChild(document.createTextNode(` · cosine distance ${Number(source.distance).toFixed(4)}`));
    }
    if (Number.isFinite(Number(source.dense_similarity))) {
      detail.appendChild(document.createTextNode(` · dense ${Number(source.dense_similarity).toFixed(4)}`));
    }
    if (Number.isFinite(Number(source.lexical_score)) && Number(source.lexical_score) > 0) {
      detail.appendChild(document.createTextNode(` · BM25 ${Number(source.lexical_score).toFixed(4)}`));
    }
    if ((source.retrieval_channels || []).length) {
      const labels = source.retrieval_channels.map((item) => ({
        dense: "Dense 向量",
        bm25_expanded: "Expanded BM25",
        bm25_raw: "Raw BM25",
        lexical: "关键词",
      }[item] || item));
      detail.appendChild(document.createTextNode(` · 召回通道 ${labels.join(" + ")}`));
    }
    if (Number.isFinite(Number(source.dense_channel_rank))) {
      detail.appendChild(document.createTextNode(` · Dense 通道第 ${source.dense_channel_rank} 名`));
    }
    if (Number.isFinite(Number(source.lexical_channel_rank))) {
      detail.appendChild(document.createTextNode(` · BM25 通道第 ${source.lexical_channel_rank} 名`));
    }
    if (Number.isFinite(Number(source.expanded_channel_rank))) {
      detail.appendChild(document.createTextNode(` · Expanded BM25 第 ${source.expanded_channel_rank} 名`));
    }
    if (Number.isFinite(Number(source.raw_channel_rank))) {
      detail.appendChild(document.createTextNode(` · Raw BM25 第 ${source.raw_channel_rank} 名`));
    }
    if ((source.matched_keywords || []).length) {
      detail.appendChild(document.createTextNode(` · 命中关键词 ${source.matched_keywords.join("、")}`));
    }
    if ((source.matched_rare_terms || []).length) {
      detail.appendChild(document.createTextNode(` · 罕见词增益 ${source.matched_rare_terms.join("、")}`));
    }
    if (source.truncated) detail.appendChild(document.createTextNode(" · 上下文已截断"));
    details.appendChild(detail);
    grid.appendChild(details);
  }
  section.appendChild(grid);
  return section;
}

function makeMetaBadge(route, message) {
  const meta = element("div", "message-meta");
  if (route?.action) {
    const [label, color] = routeLabels[route.action] || [route.action, ""];
    meta.appendChild(element("span", `route-badge ${color}`, label));
  } else {
    const [label, color] = statusLabels[message.status] || [message.status || "已回答", ""];
    meta.appendChild(element("span", `route-badge ${color}`, label));
  }
  if (message.cache_hit || message.status === "cached") {
    meta.appendChild(element("span", "route-badge green", "缓存命中"));
  }
  if (route?.query_type) {
    const typeLabel = route.query_type === "precise_fact" ? "精确事实型" : "普通型";
    meta.appendChild(element("span", "route-badge cyan", typeLabel));
  }
  if (route?.retrieval_confidence) {
    const label = route.retrieval_confidence === "high" ? "有把握" : "把握不高";
    const profileLabel = route.weight_profile === "lexical_focus" ? "关键词侧重" : "向量均衡";
    const weights = `${Number(route.dense_weight).toFixed(2)} / ${Number(route.expanded_weight).toFixed(2)} / ${Number(route.raw_weight).toFixed(2)}`;
    meta.appendChild(element(
      "span",
      `route-badge ${route.retrieval_confidence === "high" ? "green" : "amber"}`,
      `${label} · ${profileLabel} · D/E/R ${weights}`,
    ));
  }
  if (route?.expanded) meta.appendChild(element("span", "route-badge amber", "扩大检索"));
  if (route?.router_fallback) meta.appendChild(element("span", "route-badge red", "路由回退"));
  if (message.elapsed_seconds !== undefined && message.elapsed_seconds !== null) {
    meta.appendChild(element("span", "meta-text", `${message.elapsed_seconds}s`));
  }
  if (message.created_at) {
    meta.appendChild(element("span", "meta-text", formatTime(message.created_at)));
  }
  return meta;
}

function addFeedbackRow(card, message) {
  const messageId = message.id || message.assistant_message_id;
  if (!messageId || message.role === "user") return;
  const row = element("div", "feedback-row");
  const good = element("button", "feedback-btn good", "有帮助");
  const bad = element("button", "feedback-btn bad", "答错了 / 没解决");
  good.type = "button";
  bad.type = "button";
  good.dataset.rating = "good";
  bad.dataset.rating = "bad";
  const note = element("span", "feedback-note");
  if (state.demoMode) {
    good.disabled = true;
    bad.disabled = true;
    note.textContent = "公开 Demo 暂不开放反馈";
  }
  row.append(good, bad, note);
  card.appendChild(row);

  async function submit(rating) {
    good.disabled = true;
    bad.disabled = true;
    try {
      await api("/api/v1/feedback", {
        method: "POST",
        body: JSON.stringify({
          message_id: messageId,
          rating,
          reason: rating === "bad" ? "用户在网页点击：答错了或没解决" : "用户在网页点赞",
        }),
      });
      (rating === "good" ? good : bad).classList.add("selected");
      if (rating === "bad") {
        state.negativeFeedbackPending = true;
        els.retryBanner.hidden = false;
        note.textContent = "已失效缓存；下一条提问将扩大检索范围重查";
        toast("反馈已记录。下一条问题将绕过缓存并扩大检索范围。", "success");
      } else {
        note.textContent = "感谢反馈";
      }
    } catch (error) {
      good.disabled = false;
      bad.disabled = false;
      toast(`反馈保存失败：${error.message}`, "error");
    }
  }
  good.addEventListener("click", () => submit("good"));
  bad.addEventListener("click", () => submit("bad"));
}

function createAssistantRow(message) {
  const row = element("div", "message-row assistant");
  row.appendChild(element("div", "avatar", "AI"));
  const main = element("div", "message-main");
  const card = element("div", "assistant-card");
  const route = message.route || null;
  card.appendChild(makeMetaBadge(route, message));
  if (message.is_clarification || message.status === "clarification") {
    card.appendChild(element("div", "rewrite-box", "问题指代不够明确，助手先向你确认，不调用检索。"));
  }
  const retrieval = message.retrieval || {};
  const vectorQueries = retrieval.search_queries || route?.search_queries || [];
  if (vectorQueries.length) {
    const vectorBox = element("div", "rewrite-box");
    vectorBox.appendChild(element("strong", "", `向量查询（${vectorQueries.length}）`));
    vectorQueries.forEach((query, index) => {
      vectorBox.appendChild(element("div", "", `${index + 1}. ${query}`));
    });
    card.appendChild(vectorBox);
  }
  let exactQueries = retrieval.lexical_queries || route?.lexical_queries || [];
  if (!exactQueries.length) {
    const expanded = (route?.lexical_keywords || []).join(" ").trim();
    const raw = route?.raw_bm25_query || "";
    exactQueries = [expanded, raw].filter(Boolean);
  }
  if (exactQueries.length) {
    const exactBox = element("div", "rewrite-box");
    exactBox.appendChild(element("strong", "", `精确查询（BM25，${exactQueries.length}）`));
    exactQueries.forEach((query, index) => {
      exactBox.appendChild(element(
        "div",
        "",
        `${index === 0 ? "Expanded" : "Raw"}：${query}`,
      ));
    });
    card.appendChild(exactBox);
  }
  const answer = element("div", "answer-content");
  appendAnswerText(answer, message.answer ?? message.content ?? "");
  card.appendChild(answer);
  const warnings = message.warnings || [];
  if (warnings.length) {
    const warning = element("div", "warning-list");
    for (const text of warnings) warning.appendChild(element("div", "", `提示：${text}`));
    card.appendChild(warning);
  }
  const sources = message.sources || message.cited_sources || [];
  const sourceSection = renderSources(sources);
  if (sourceSection) card.appendChild(sourceSection);
  addFeedbackRow(card, message);
  main.appendChild(card);
  row.appendChild(main);
  return row;
}

function appendUserMessage(content) {
  els.emptyState.hidden = true;
  const row = element("div", "message-row user");
  const main = element("div", "message-main");
  main.appendChild(element("div", "user-bubble", content));
  row.appendChild(main);
  els.messages.appendChild(row);
  scrollToBottom();
}

function appendAssistantMessage(message) {
  els.emptyState.hidden = true;
  els.messages.appendChild(createAssistantRow(message));
  scrollToBottom();
}

function appendError(message) {
  els.emptyState.hidden = true;
  const row = element("div", "message-row assistant");
  row.appendChild(element("div", "avatar", "!"));
  const main = element("div", "message-main");
  const card = element("div", "assistant-card");
  card.appendChild(element("div", "route-badge red", "请求失败"));
  card.appendChild(element("div", "answer-content", message));
  main.appendChild(card);
  row.appendChild(main);
  els.messages.appendChild(row);
  scrollToBottom();
}

function showTyping() {
  const row = element("div", "message-row assistant");
  row.id = "typing-row";
  row.appendChild(element("div", "avatar", "AI"));
  const main = element("div", "message-main");
  const card = element("div", "assistant-card");
  const typing = element("div", "typing-card");
  const dots = element("span", "typing-dots");
  dots.append(element("i"), element("i"), element("i"));
  typing.append(dots, element("span", "", "正在理解问题、路由并检索证据…"));
  card.appendChild(typing);
  main.appendChild(card);
  row.appendChild(main);
  els.messages.appendChild(row);
  scrollToBottom();
}

function removeTyping() {
  document.getElementById("typing-row")?.remove();
}

function resetChat() {
  state.conversationId = null;
  state.negativeFeedbackPending = false;
  els.messages.replaceChildren();
  els.emptyState.hidden = false;
  els.retryBanner.hidden = true;
  renderConversations();
  els.input.focus();
}

let activeConversationMenu = null;

function closeConversationMenu() {
  if (!activeConversationMenu) return;
  activeConversationMenu.anchor?.classList.remove("open");
  activeConversationMenu.element.remove();
  activeConversationMenu = null;
}

function renderConversations() {
  closeConversationMenu();
  els.conversationList.replaceChildren();
  els.clearConversations.disabled = !state.conversations.length;
  if (!state.conversations.length) {
    els.conversationList.appendChild(element("div", "conversation-empty", "还没有历史会话。发送第一个问题后会自动保存。"));
    return;
  }
  for (const conversation of state.conversations) {
    const row = element("div", "conversation-row");
    if (conversation.id === state.conversationId) row.classList.add("active");
    const button = element("button", "conversation-item");
    button.type = "button";
    button.appendChild(element("span", "chat-glyph", "◌"));
    button.appendChild(element("span", "conversation-title", conversation.title || "新对话"));
    button.title = conversation.title || "新对话";
    button.addEventListener("click", () => loadConversation(conversation.id));
    row.appendChild(button);
    const moreButton = element("button", "conversation-more-btn", "⋯");
    moreButton.type = "button";
    moreButton.title = "会话操作";
    moreButton.setAttribute("aria-label", "会话操作");
    moreButton.addEventListener("click", (event) => {
      event.stopPropagation();
      event.preventDefault();
      if (activeConversationMenu?.anchor === moreButton) {
        closeConversationMenu();
      } else {
        openConversationMenu(conversation, moreButton, row);
      }
    });
    row.appendChild(moreButton);
    els.conversationList.appendChild(row);
  }
}

function openConversationMenu(conversation, anchor, row) {
  closeConversationMenu();
  anchor.classList.add("open");
  const menu = element("div", "conversation-menu");
  menu.setAttribute("role", "menu");
  const rename = element("button");
  rename.type = "button";
  rename.innerHTML = '<svg viewBox="0 0 24 24"><path d="m4 20 4.2-1 10.6-10.6-3.2-3.2L5 15.8zM14 6.8l3.2 3.2"/></svg><span>重命名</span>';
  rename.addEventListener("click", (event) => {
    event.stopPropagation();
    closeConversationMenu();
    beginRenameConversation(conversation, row);
  });
  const remove = element("button", "danger");
  remove.type = "button";
  remove.innerHTML = '<svg viewBox="0 0 24 24"><path d="M4 7h16M9 7V4h6v3M7 7l1 13h8l1-13M10 11v5M14 11v5"/></svg><span>删除</span>';
  remove.addEventListener("click", (event) => {
    event.stopPropagation();
    closeConversationMenu();
    deleteConversation(conversation.id);
  });
  menu.append(rename, remove);
  document.body.appendChild(menu);
  const rect = anchor.getBoundingClientRect();
  const menuRect = menu.getBoundingClientRect();
  menu.style.left = `${Math.min(window.innerWidth - menuRect.width - 8, rect.right + 6)}px`;
  menu.style.top = `${Math.min(window.innerHeight - menuRect.height - 8, rect.bottom + 3)}px`;
  activeConversationMenu = { element: menu, anchor };
}

function beginRenameConversation(conversation, row) {
  const input = element("input", "conversation-rename-input");
  input.type = "text";
  input.maxLength = 80;
  input.value = conversation.title || "";
  row.replaceChildren(input);
  input.focus();
  input.select();
  let finished = false;
  async function save() {
    if (finished) return;
    finished = true;
    const title = input.value.trim();
    if (!title || title === conversation.title) {
      renderConversations();
      return;
    }
    try {
      const result = await api(`/api/v1/conversations/${encodeURIComponent(conversation.id)}`, {
        method: "PATCH",
        body: JSON.stringify({ title }),
      });
      conversation.title = result.title;
      renderConversations();
      toast("会话已重命名", "success");
    } catch (error) {
      renderConversations();
      toast(`重命名失败：${error.message}`, "error");
    }
  }
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      save();
    } else if (event.key === "Escape") {
      finished = true;
      renderConversations();
    }
  });
  input.addEventListener("blur", save);
}

async function deleteConversation(conversationId) {
  if (!window.confirm("确定删除这个历史会话吗？对话消息、引用和反馈都会删除。")) return;
  try {
    await api(`/api/v1/conversations/${encodeURIComponent(conversationId)}`, {
      method: "DELETE",
    });
    state.conversations = state.conversations.filter((item) => item.id !== conversationId);
    if (state.conversationId === conversationId) {
      resetChat();
    } else {
      renderConversations();
    }
    await loadConversations();
    toast("历史会话已删除", "success");
  } catch (error) {
    toast(`删除失败：${error.message}`, "error");
  }
}

async function clearAllConversations() {
  if (!state.conversations.length) return;
  if (!window.confirm(`确定清空全部 ${state.conversations.length} 个历史会话吗？此操作不可恢复。`)) return;
  els.clearConversations.disabled = true;
  try {
    const result = await api("/api/v1/conversations", { method: "DELETE" });
    state.conversations = [];
    resetChat();
    toast(`已删除 ${result.deleted} 个历史会话`, "success");
  } catch (error) {
    els.clearConversations.disabled = false;
    toast(`清空失败：${error.message}`, "error");
  }
}

async function loadConversations() {
  try {
    const data = await api("/api/v1/conversations");
    state.conversations = data.items || [];
    renderConversations();
  } catch (error) {
    toast(`会话列表加载失败：${error.message}`, "error");
  }
}

async function loadConversation(conversationId) {
  if (state.busy) return;
  try {
    const data = await api(`/api/v1/conversations/${encodeURIComponent(conversationId)}/messages`);
    state.conversationId = conversationId;
    state.negativeFeedbackPending = false;
    els.retryBanner.hidden = true;
    els.messages.replaceChildren();
    els.emptyState.hidden = true;
    for (const item of data.messages || []) {
      if (item.role === "user") {
        const row = element("div", "message-row user");
        const main = element("div", "message-main");
        main.appendChild(element("div", "user-bubble", item.content));
        row.appendChild(main);
        els.messages.appendChild(row);
      } else {
        els.messages.appendChild(createAssistantRow({
          ...item,
          answer: item.content,
          route: item.route || null,
          cache_hit: item.cache_hit || item.status === "cached",
          is_clarification: item.status === "clarification",
        }));
      }
    }
    renderConversations();
    scrollToBottom("auto");
    closeSidebar();
  } catch (error) {
    toast(`历史会话加载失败：${error.message}`, "error");
  }
}

async function sendMessage(forcedText = null) {
  if (state.busy) return;
  const question = (forcedText ?? els.input.value).trim();
  if (!question) {
    els.input.focus();
    return;
  }
  const includeNegativeFeedback = state.negativeFeedbackPending;
  state.busy = true;
  els.send.disabled = true;
  els.input.value = "";
  autoResize();
  appendUserMessage(question);
  showTyping();
  try {
    const result = await api("/api/v1/chat", {
      method: "POST",
      body: JSON.stringify({
        question,
        conversation_id: state.conversationId,
        top_k: Number(els.topK.value),
        force_retrieve: els.forceRetrieve.checked,
        negative_feedback: includeNegativeFeedback,
      }),
    });
    removeTyping();
    state.conversationId = result.conversation_id;
    state.negativeFeedbackPending = false;
    els.retryBanner.hidden = true;
    appendAssistantMessage({ ...result, role: "assistant" });
    loadConversations();
  } catch (error) {
    removeTyping();
    appendError(`请求失败：${error.message}`);
    toast(error.message, "error");
  } finally {
    state.busy = false;
    els.send.disabled = false;
    els.input.focus();
  }
}

function autoResize() {
  els.input.style.height = "auto";
  els.input.style.height = `${Math.min(els.input.scrollHeight, 150)}px`;
}

function openSidebar() {
  els.sidebar.classList.add("open");
  shade.classList.add("show");
}

function closeSidebar() {
  els.sidebar.classList.remove("open");
  shade.classList.remove("show");
}

async function loadHealth() {
  try {
    const health = await api("/api/v1/health");
    state.demoMode = Boolean(health.demo_mode || health.read_only);
    state.demoLimits = health.demo_limits || {};
    document.body.classList.toggle("demo-mode", state.demoMode);
    els.forceRetrieve.disabled = state.demoMode;
    els.topK.disabled = state.demoMode;
    els.retryBanner.hidden = true;
    els.clearConversations.textContent = state.demoMode ? "清空我的记录" : "清空全部";
    if (state.demoMode) {
      const maxChars = Number(state.demoLimits.max_question_chars || 500);
      const perMinute = Number(state.demoLimits.rate_per_minute || 6);
      els.forceRetrieve.checked = false;
      els.topK.value = "10";
      els.input.maxLength = maxChars;
      els.input.placeholder = `输入问题，Enter 发送（公开 Demo 单次最多 ${maxChars} 字）`;
      els.healthText.textContent = `公开 Demo 就绪 · ${health.collection_count} 个 Chunk`;
      els.serviceSummary.textContent = `公开只读体验 · 每分钟最多 ${perMinute} 次提问 · 仅保存当前浏览器会话`;
    } else {
      els.input.placeholder = "输入问题，Enter 发送，Shift + Enter 换行";
      els.healthText.textContent = `知识库就绪 · ${health.collection_count} 个 Chunk`;
      els.serviceSummary.textContent = `${health.router_model} 路由 · ${health.llm_model} 回答 · 证据不足会拒答`;
    }
    els.healthDot.className = "status-dot ok";
    els.modelBadge.textContent = `${health.embedding_model} · ${health.embedding_dimension}d`;
  } catch (error) {
    els.healthDot.className = "status-dot error";
    els.healthText.textContent = "服务未就绪";
    els.serviceSummary.textContent = error.message;
  }
}

function formatDateTime(value) {
  if (!value) return "时间未知";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString("zh-CN", {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  });
}

function formatFileSize(bytes) {
  if (!Number.isFinite(bytes)) return "";
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / 1024 / 1024).toFixed(bytes < 10 * 1024 * 1024 ? 1 : 0)} MB`;
}

function kbBadge(status) {
  const [label, tone] = kbStatusLabels[status] || [status || "未知", ""];
  return element("span", `kb-badge ${tone}`.trim(), label);
}

function updateKbUploadButton() {
  const readOnly = Boolean(state.demoMode || state.kbData.read_only || state.kbData.limits?.read_only);
  els.kbUpload.disabled = readOnly || !state.kbSelectedFile || state.kbUploading;
}

function resetKbFileSelection() {
  state.kbSelectedFile = null;
  els.kbFileInput.value = "";
  els.kbDropzone.classList.remove("has-file", "dragging");
  els.kbFileName.textContent = "点击选择，或把 PDF 拖到这里";
  els.kbFileMeta.textContent = "当前仅开放 PDF；上传后由后台任务串行处理";
  updateKbUploadButton();
}

function setKbFile(file) {
  const readOnly = Boolean(state.demoMode || state.kbData.read_only || state.kbData.limits?.read_only);
  if (!file || state.kbUploading || readOnly) return;
  if (!file.name.toLowerCase().endsWith(".pdf")) {
    toast("网页上传当前只支持 PDF 文件", "error");
    resetKbFileSelection();
    return;
  }
  const maxMb = Number(state.kbData?.limits?.max_upload_mb || 50);
  if (file.size > maxMb * 1024 * 1024) {
    toast(`文件超过上限 ${maxMb} MB`, "error");
    resetKbFileSelection();
    return;
  }
  state.kbSelectedFile = file;
  els.kbDropzone.classList.add("has-file");
  els.kbFileName.textContent = file.name;
  els.kbFileMeta.textContent = `${formatFileSize(file.size)} · PDF 文档 · 等待上传`;
  updateKbUploadButton();
}

function leaveKbUpdateMode(clearTitle = true) {
  state.kbUpdateDocumentId = null;
  els.kbUpdateBanner.hidden = true;
  els.kbUpdateText.textContent = "";
  if (clearTitle) els.kbDocTitle.value = "";
  resetKbFileSelection();
}

function beginKbUpdate(document) {
  const readOnly = Boolean(state.demoMode || state.kbData.read_only || state.kbData.limits?.read_only);
  if (state.kbUploading || readOnly) return;
  leaveKbUpdateMode(false);
  state.kbUpdateDocumentId = document.id;
  els.kbUpdateBanner.hidden = false;
  els.kbUpdateText.textContent = `正在为「${document.title}」上传新版本 · ${document.id}`;
  els.kbDocTitle.value = document.title || "";
  els.kbDropzone.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function renderKbJobs(jobs) {
  const items = Array.isArray(jobs) ? jobs : [];
  els.kbJobCount.textContent = String(items.length);
  els.kbJobList.replaceChildren();
  if (!items.length) {
    els.kbJobList.appendChild(element(
      "div",
      "kb-empty",
      state.kbData.read_only
        ? "公开只读 Demo 不开放入库任务操作。"
        : "暂无入库任务。选择一份 PDF 后，这里会显示解析、切块和向量化进度。",
    ));
    return;
  }
  const docsById = new Map((state.kbData.documents || []).map((item) => [item.id, item]));
  for (const job of items) {
    const card = element("article", `kb-job-card ${job.status || ""}`.trim());
    const head = element("div", "kb-job-head");
    const titleWrap = element("div", "kb-job-title-wrap");
    const title = job.title || job.filename || docsById.get(job.document_id)?.title || "未命名文档";
    titleWrap.appendChild(element("strong", "kb-job-title", title));
    const fileText = job.filename || "未知文件";
    titleWrap.appendChild(element("span", "kb-job-file", `${job.operation === "update" ? "更新版本" : "新增文档"} · ${fileText}`));
    head.append(titleWrap, kbBadge(job.status));
    card.appendChild(head);

    const stageText = kbStageLabels[job.stage] || job.stage || "等待处理";
    const statusLine = element("div", "kb-job-stage");
    if (job.status === "queued" || job.status === "running") {
      const pulse = element("span", "kb-stage-pulse");
      statusLine.appendChild(pulse);
    }
    statusLine.appendChild(element("span", "", stageText));
    card.appendChild(statusLine);

    if (job.error) {
      const error = element("div", "kb-job-error", job.error);
      error.title = job.error;
      card.appendChild(error);
    } else if (job.status === "succeeded" && job.document_id) {
      const doc = docsById.get(job.document_id);
      const detail = doc
        ? `文档 ${job.document_id} · 第 ${doc.revision_no || "?"} 版 · ${doc.chunk_count || 0} 个 Chunk`
        : `文档 ${job.document_id}`;
      card.appendChild(element("div", "kb-job-detail", detail));
    }

    const foot = element("div", "kb-job-foot");
    foot.appendChild(element("span", "", `任务 ${String(job.id || "").slice(0, 8)}`));
    foot.appendChild(element("span", "", formatDateTime(job.updated_at || job.created_at)));
    card.appendChild(foot);
    els.kbJobList.appendChild(card);
  }
}

async function deleteKbDocument(document) {
  if (!window.confirm(`确定从知识库删除「${document.title}」吗？\n\n文档会立即下线并被检索忽略，向量也会删除；磁盘上的归档源文件与日志不会自动清理。`)) {
    return;
  }
  try {
    await api(`/api/v1/kb/documents/${encodeURIComponent(document.id)}`, {
      method: "DELETE",
    });
    toast(`已删除文档「${document.title}」`, "success");
    await loadKbState(true);
    await loadHealth();
    scheduleKbPoll();
  } catch (error) {
    toast(`删除失败：${error.message}`, "error");
  }
}

function renderKbDocuments(documents, jobs) {
  const items = Array.isArray(documents) ? documents : [];
  const jobItems = Array.isArray(jobs) ? jobs : [];
  const readOnly = Boolean(state.demoMode || state.kbData.limits?.read_only);
  const activeDocs = items.filter((item) => item.status === "active");
  els.kbCount.textContent = String(activeDocs.length);
  els.kbDocCount.textContent = String(items.length);
  els.kbDocSummary.textContent = `${activeDocs.length} 份已生效文档 · ${state.kbData.active_chunks || 0} 个 active Chunk`;
  els.kbDocList.replaceChildren();
  if (!items.length) {
    els.kbDocList.appendChild(element(
      "div",
      "kb-empty",
      readOnly
        ? "公开 Demo 的知识库尚未准备内容，请联系站点管理员。"
        : "知识库现在还是空的。上传第一份 PDF，解析完成后即可在左侧新建会话提问。",
    ));
    return;
  }
  const anyJobBusy = jobItems.some((job) => job.status === "queued" || job.status === "running");
  for (const document of items) {
    const card = element("article", "kb-doc-card");
    const main = element("div", "kb-doc-main");
    const titleLine = element("div", "kb-doc-title-line");
    titleLine.appendChild(element("strong", "kb-doc-title", document.title || document.id));
    titleLine.appendChild(kbBadge(document.status));
    main.appendChild(titleLine);
    const chunks = document.chunk_count ?? 0;
    const revision = document.revision_no ? `第 ${document.revision_no} 版` : "等待首次入库";
    main.appendChild(element("div", "kb-doc-meta", `${document.id} · ${revision} · ${chunks} 个 Chunk · 更新于 ${formatDateTime(document.updated_at)}`));
    card.appendChild(main);

    const actions = element("div", "kb-doc-actions");
    const docBusy = jobItems.some(
      (job) => job.document_id === document.id && (job.status === "queued" || job.status === "running"),
    );
    const update = element("button", "kb-doc-action", "更新版本");
    update.type = "button";
    update.disabled = readOnly || state.kbUploading || docBusy;
    if (readOnly) update.title = "公开 Demo 为只读模式，不能更新文档";
    else if (docBusy) update.title = "该文档正在入库";
    update.addEventListener("click", () => beginKbUpdate(document));
    const remove = element("button", "kb-doc-action danger", "删除");
    remove.type = "button";
    remove.disabled = readOnly || state.kbUploading || anyJobBusy;
    if (readOnly) remove.title = "公开 Demo 为只读模式，不能删除文档";
    else if (anyJobBusy) remove.title = "请等待当前入库任务完成后再删除";
    remove.addEventListener("click", () => deleteKbDocument(document));
    actions.append(update, remove);
    card.appendChild(actions);
    els.kbDocList.appendChild(card);
  }
}

function renderKbState(data) {
  state.kbData = {
    kb: data.kb || null,
    documents: Array.isArray(data.documents) ? data.documents : [],
    jobs: Array.isArray(data.jobs) ? data.jobs : [],
    active_chunks: Number(data.active_chunks || 0),
    limits: data.limits || {},
  };
  const maxMb = Number(state.kbData.limits.max_upload_mb || 50);
  const readOnly = Boolean(state.demoMode || data.mode === "read_only" || state.kbData.limits.read_only);
  state.kbData.read_only = readOnly;
  els.kbReadonlyBanner.hidden = !readOnly;
  els.kbUploadSection.hidden = false;
  els.kbJobsSection.hidden = false;
  els.kbEntryLabel.textContent = "知识库文档";
  els.kbModalEyebrow.textContent = readOnly ? "PUBLIC READ-ONLY DEMO" : "PERSISTENT KNOWLEDGE BASE";
  els.kbModalTitle.textContent = "持久知识库";
  els.kbModalDescription.textContent = readOnly
    ? "这是公开只读体验版。管理控件仍然展示，但上传、更新、删除、反馈和强制重查均已禁用并置灰。"
    : "上传的文档会在后台解析、切块并写入共享知识库，生效后所有会话都可检索引用。";
  els.kbDropzone.classList.toggle("readonly", readOnly);
  els.kbDropzone.setAttribute("aria-disabled", readOnly ? "true" : "false");
  els.kbFileInput.disabled = readOnly;
  els.kbDocTitle.disabled = readOnly;
  if (readOnly) {
    els.kbDropzone.classList.remove("dragging", "has-file");
    els.kbFileName.textContent = "公开 Demo：文档上传已禁用";
    els.kbFileMeta.textContent = "当前为只读体验模式，不能选择或拖入文件";
  } else if (!state.kbSelectedFile) {
    resetKbFileSelection();
  }
  els.kbUpload.textContent = readOnly ? "只读模式 · 已禁用" : "解析并入库";
  els.kbMaxSize.textContent = String(maxMb);
  updateKbUploadButton();
  renderKbJobs(state.kbData.jobs);
  renderKbDocuments(state.kbData.documents, state.kbData.jobs);
}

async function loadKbState(silent = false) {
  if (state.kbLoading) return;
  state.kbLoading = true;
  try {
    const data = await api("/api/v1/kb");
    const previousChunks = state.kbLastActiveChunks;
    renderKbState(data);
    state.kbLastActiveChunks = state.kbData.active_chunks;
    if (previousChunks !== null && previousChunks !== state.kbLastActiveChunks) {
      loadHealth();
    }
  } catch (error) {
    if (!silent) toast(`知识库状态加载失败：${error.message}`, "error");
  } finally {
    state.kbLoading = false;
  }
}

function scheduleKbPoll() {
  clearTimeout(state.kbPollTimer);
  state.kbPollTimer = null;
  if (!state.kbOpen) return;
  const active = state.kbData.jobs.some((job) => job.status === "queued" || job.status === "running");
  state.kbPollTimer = setTimeout(async () => {
    if (!state.kbOpen) return;
    await loadKbState(true);
    scheduleKbPoll();
  }, active ? 1500 : 5000);
}

async function openKbModal() {
  state.kbOpen = true;
  els.kbModal.hidden = false;
  document.body.classList.add("modal-open");
  closeSidebar();
  await loadKbState(true);
  scheduleKbPoll();
  els.kbClose.focus();
}

function closeKbModal() {
  state.kbOpen = false;
  els.kbModal.hidden = true;
  document.body.classList.remove("modal-open");
  clearTimeout(state.kbPollTimer);
  state.kbPollTimer = null;
  closeConversationMenu();
}

async function submitKbUpload() {
  const readOnly = Boolean(state.demoMode || state.kbData.read_only || state.kbData.limits?.read_only);
  if (readOnly || state.kbUploading || !state.kbSelectedFile) return;
  state.kbUploading = true;
  updateKbUploadButton();
  els.kbUpload.textContent = "正在上传…";
  els.kbFileInput.disabled = true;
  els.kbDocTitle.disabled = true;
  els.kbFileMeta.textContent = `${formatFileSize(state.kbSelectedFile.size)} · PDF 文档 · 正在安全上传到本机`;
  try {
    const form = new FormData();
    form.append("file", state.kbSelectedFile, state.kbSelectedFile.name);
    form.append("title", els.kbDocTitle.value.trim());
    if (state.kbUpdateDocumentId) {
      form.append("document_id", state.kbUpdateDocumentId);
    }
    const result = await api("/api/v1/kb/documents", {
      method: "POST",
      body: form,
    });
    toast(result.message || "已加入解析队列", "success");
    leaveKbUpdateMode(false);
    els.kbDocTitle.value = "";
    await loadKbState(true);
  } catch (error) {
    toast(`提交失败：${error.message}`, "error");
    if (state.kbSelectedFile) {
      els.kbFileMeta.textContent = `${formatFileSize(state.kbSelectedFile.size)} · PDF 文档 · 等待重新提交`;
    }
  } finally {
    state.kbUploading = false;
    const finalReadOnly = Boolean(state.demoMode || state.kbData.read_only || state.kbData.limits?.read_only);
    els.kbUpload.textContent = finalReadOnly ? "只读模式 · 已禁用" : "解析并入库";
    els.kbFileInput.disabled = finalReadOnly;
    els.kbDocTitle.disabled = finalReadOnly;
    updateKbUploadButton();
    renderKbDocuments(state.kbData.documents, state.kbData.jobs);
    scheduleKbPoll();
  }
}

els.send.addEventListener("click", () => sendMessage());
els.input.addEventListener("input", autoResize);
els.input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    sendMessage();
  }
});
els.newChat.addEventListener("click", () => {
  resetChat();
  closeSidebar();
});
els.clearConversations.addEventListener("click", clearAllConversations);
document.addEventListener("click", (event) => {
  if (
    activeConversationMenu
    && !activeConversationMenu.element.contains(event.target)
    && !event.target.closest?.(".conversation-more-btn")
  ) {
    closeConversationMenu();
  }
});
window.addEventListener("resize", closeConversationMenu);
els.conversationList.addEventListener("scroll", closeConversationMenu);
window.addEventListener("resize", closeSidebar);
window.addEventListener("scroll", closeConversationMenu, true);
els.cancelRetry.addEventListener("click", () => {
  state.negativeFeedbackPending = false;
  els.retryBanner.hidden = true;
});
els.sidebarToggle.addEventListener("click", openSidebar);
shade.addEventListener("click", closeSidebar);
els.kbOpen.addEventListener("click", openKbModal);
els.kbClose.addEventListener("click", closeKbModal);
els.kbModal.addEventListener("click", (event) => {
  if (event.target === els.kbModal) closeKbModal();
});
els.kbFileInput.addEventListener("change", () => {
  setKbFile(els.kbFileInput.files?.[0] || null);
});
for (const eventName of ["dragenter", "dragover"]) {
  els.kbDropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    event.stopPropagation();
    if (!state.kbUploading) els.kbDropzone.classList.add("dragging");
  });
}
for (const eventName of ["dragleave", "dragend"]) {
  els.kbDropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    els.kbDropzone.classList.remove("dragging");
  });
}
els.kbDropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  event.stopPropagation();
  els.kbDropzone.classList.remove("dragging");
  setKbFile(event.dataTransfer?.files?.[0] || null);
});
els.kbUpload.addEventListener("click", submitKbUpload);
els.kbCancelUpdate.addEventListener("click", () => leaveKbUpdateMode(true));
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && state.kbOpen) closeKbModal();
});
document.querySelectorAll(".suggestion-card").forEach((button) => {
  button.addEventListener("click", () => {
    els.input.value = button.dataset.question || "";
    autoResize();
    sendMessage();
  });
});

renderConversations();
loadHealth();
loadConversations();
loadKbState(true);
els.input.focus();
