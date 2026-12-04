"""error_taxonomy.py —— 统一的故障分类与问答结果四态。

为什么需要这个模块？
--------------------
旧代码里“没有结果”只有一种表现：空列表。但业务上这至少对应四件完全不同的事：

1. Qdrant 连不上 / Embedding 模型加载失败 / 精排报错  → **系统故障**，应该报错并提示排查
2. 检索正常执行，但确实没有相关片段                      → **检索无结果**，可建议换文件或换问法
3. 检索到了证据，但证据不足以支撑问题                    → **证据不足**，必须明确列出缺什么
4. 证据没问题，但本地大模型调用失败 / 输出为空            → **生成失败**，证据仍可人工阅读

如果把它们统一压成“无证据”，用户会误以为是资料里没有这条信息 —— 这正是 PRD
NFR-REL-02 明确禁止的行为（“禁止将导入异常、预测失败、上下文拼接异常静默转换成‘无证据’”）。

本模块做两件事：
- 定义 `SystemFault`：带 component / code / 可读文案 / 排查建议的结构化异常
- 定义 `QaOutcome` 四态与 `classify_exception()`：把任意底层异常映射成上面的分类

设计原则
--------
- 只做分类与文案，不做重试、不吞异常。调用方要么把 `SystemFault` 显式展示给用户，
  要么在明确记录后降级 —— 但绝不能当作“没有证据”。
- 文案里包含 `component`（哪个组件坏了）和 `remedy`（该怎么查），
  因为用户看到的应该是“Qdrant 连接失败，请检查 127.0.0.1:7333 是否启动”，
  而不是一句“检索失败”。
"""

from __future__ import annotations

from dataclasses import dataclass, field


# ==========================================================
# 一、组件常量
# ==========================================================
#
# 这些值会出现在日志、界面与验收报告里，保持英文短标识便于检索与统计。

COMPONENT_QDRANT = "qdrant"
COMPONENT_EMBEDDING = "embedding"
COMPONENT_RERANKER = "reranker"
COMPONENT_LLM = "llm"
COMPONENT_PARSER = "parser"
COMPONENT_INDEXER = "indexer"
COMPONENT_SCOPE = "scope"

COMPONENT_LABELS = {
    COMPONENT_QDRANT: "向量库（Qdrant）",
    COMPONENT_EMBEDDING: "向量模型（BGE Embedding）",
    COMPONENT_RERANKER: "精排模型（Cross-Encoder）",
    COMPONENT_LLM: "本地大模型（Ollama）",
    COMPONENT_PARSER: "文档解析器",
    COMPONENT_INDEXER: "索引写入",
    COMPONENT_SCOPE: "检索范围校验",
}


# ==========================================================
# 二、问答结果四态
# ==========================================================

OUTCOME_OK = "ok"                        # 正常回答
OUTCOME_FAULT = "fault"                  # 系统故障（组件异常）
OUTCOME_NO_HIT = "no_hit"                # 检索无结果
OUTCOME_INSUFFICIENT = "insufficient"    # 证据不足
OUTCOME_GENERATION_FAILED = "generation_failed"  # 生成失败

OUTCOME_LABELS = {
    OUTCOME_OK: "已生成回答",
    OUTCOME_FAULT: "系统故障",
    OUTCOME_NO_HIT: "检索无结果",
    OUTCOME_INSUFFICIENT: "证据不足",
    OUTCOME_GENERATION_FAILED: "生成失败（证据可人工阅读）",
}

# 每种状态下给用户的下一步建议。空字符串表示无需额外建议。
OUTCOME_HINTS = {
    OUTCOME_OK: "",
    OUTCOME_FAULT: "这是系统问题，不是资料问题。请按下方提示排查后重试。",
    OUTCOME_NO_HIT: "未检索到相关片段。可尝试更换关键词、扩大文件范围，或改用「深度检索」。",
    OUTCOME_INSUFFICIENT: "已找到部分证据但不足以回答。请查看“证据缺口”，必要时查阅原文。",
    OUTCOME_GENERATION_FAILED: "模型未能给出回答，下面列出的证据仍然有效，可直接人工阅读。",
}


# ==========================================================
# 三、结构化故障
# ==========================================================

@dataclass
class SystemFault(Exception):
    """一个可展示给用户的系统故障。

    字段
    ----
    component : 出问题的组件（见 COMPONENT_*）
    code      : 机器可读的短代码，例如 qdrant_unreachable
    message   : 面向用户的中文说明（一句话）
    detail    : 原始异常文本，供调试页与日志使用
    remedy    : 排查建议
    context   : 附加上下文（文件、页码、批次号等）

    注意：继承 Exception 是为了能在现有 try/except 链路里直接抛出，
    但调用方**不应**用裸 `except Exception` 把它转成空结果。
    """

    component: str
    code: str
    message: str
    detail: str = ""
    remedy: str = ""
    context: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        # dataclass + Exception 的组合需要手动初始化 args，
        # 否则 str(fault) 会是空字符串，日志里看不到原因。
        super().__init__(self.message)

    @property
    def component_label(self) -> str:
        return COMPONENT_LABELS.get(self.component, self.component)

    def as_dict(self) -> dict:
        return {
            "component": self.component,
            "component_label": self.component_label,
            "code": self.code,
            "message": self.message,
            "detail": self.detail,
            "remedy": self.remedy,
            "context": dict(self.context),
        }

    def render(self) -> str:
        """给界面/报告用的多行文案。"""

        lines = [f"**{self.component_label}异常**：{self.message}"]

        if self.remedy:
            lines.append(f"排查建议：{self.remedy}")

        if self.detail:
            lines.append(f"原始错误：`{self.detail}`")

        return "\n\n".join(lines)


# ==========================================================
# 四、异常 → 故障映射
# ==========================================================
#
# 用“异常类名 + 模块名 + 文本关键字”三重判断，而不是 import 所有底层库：
# 这样本模块可以离线单测，也不会因为在没有安装 qdrant_client 的机器上 import 失败。

_QDRANT_HINTS = (
    "qdrant", "connection refused", "connectionerror", "failed to connect",
    "unexpected status code", "timed out", "max retries",
)

_EMBEDDING_HINTS = (
    "sentence-transformers", "sentence_transformers", "torch", "tokenizer",
    "huggingface", "hf_hub", "no such file or directory: 'model", "cuda", "mps",
)

_RERANKER_HINTS = (
    "rerank", "crossencoder", "cross-encoder",
)

_LLM_HINTS = (
    # 只放模型服务特有的标志；"connection refused" 这类通用错误交给组件参数或 Qdrant 兜底，
    # 否则 "Connection refused to qdrant" 会被误判成 Ollama 故障（曾真实踩到）。
    "ollama", "11434", "model not found", "api/chat", "pull model",
)

_PARSER_HINTS = (
    "pymupdf", "fitz", "docx", "pdf", "encrypted", "cannot open",
    "file is not a zip file", "badzipfile",
)


def _haystack(exc: BaseException) -> str:
    """把异常的类型名与消息拼成用于匹配的小写字符串。"""

    return f"{type(exc).__name__} {exc}".lower()


def classify_exception(
    exc: BaseException,
    component: str | None = None,
) -> SystemFault:
    """把任意异常映射为 `SystemFault`。

    参数
    ----
    exc       : 原始异常（可以是 SystemFault 本身，直接原样返回）
    component : 已知的组件；不传则按异常特征推断

    返回
    ----
    SystemFault，调用方可直接 `.render()` 展示
    """

    if isinstance(exc, SystemFault):
        return exc

    text = _haystack(exc)

    detail = f"{type(exc).__name__}: {exc}"

    # ---------- 1. 已有明确组件：直接按组件给出文案 ----------
    if component:
        return _fault_for_component(component, detail, text)

    # ---------- 2. 按关键字推断组件 ----------
    if any(hint in text for hint in _RERANKER_HINTS):
        return _fault_for_component(COMPONENT_RERANKER, detail, text)

    if any(hint in text for hint in _LLM_HINTS):
        return _fault_for_component(COMPONENT_LLM, detail, text)

    if any(hint in text for hint in _EMBEDDING_HINTS):
        return _fault_for_component(COMPONENT_EMBEDDING, detail, text)

    if any(hint in text for hint in _QDRANT_HINTS):
        return _fault_for_component(COMPONENT_QDRANT, detail, text)

    if any(hint in text for hint in _PARSER_HINTS):
        return _fault_for_component(COMPONENT_PARSER, detail, text)

    # ---------- 3. 推断不出来：如实标注“未知组件”，但仍然是故障 ----------
    return SystemFault(
        component="unknown",
        code="unclassified_fault",
        message="检索链路出现未分类异常，结果不可信。",
        detail=detail,
        remedy="请查看「调试与评估」页的异常详情，或检查服务日志。",
    )


def _fault_for_component(component: str, detail: str, text: str) -> SystemFault:
    """按组件生成标准故障对象（文案集中在这里，避免各处措辞不一致）。"""

    if component == COMPONENT_QDRANT:
        unreachable = any(
            hint in text for hint in
            ("connection", "refused", "timed out", "max retries", "failed to connect")
        )
        if unreachable:
            return SystemFault(
                component=component,
                code="qdrant_unreachable",
                message="无法连接向量库，检索未执行。",
                detail=detail,
                remedy=(
                    "确认 Qdrant 已启动（默认 http://127.0.0.1:7333），"
                    "并检查 Collection 是否存在。可用 `curl http://127.0.0.1:7333/collections` 验证。"
                ),
            )
        return SystemFault(
            component=component,
            code="qdrant_error",
            message="向量库返回异常，检索结果不可信。",
            detail=detail,
            remedy="检查 Collection 名称与索引状态；必要时重建索引。",
        )

    if component == COMPONENT_EMBEDDING:
        return SystemFault(
            component=component,
            code="embedding_error",
            message="向量模型不可用，无法进行语义检索。",
            detail=detail,
            remedy=(
                "确认本地已缓存 BGE 模型（BAAI/bge-small-zh-v1.5），"
                "或临时设置 `HF_HUB_OFFLINE=0` 允许下载。"
            ),
        )

    if component == COMPONENT_RERANKER:
        return SystemFault(
            component=component,
            code="reranker_error",
            message="精排模型报错，排序结果不可信（不能当作已评分）。",
            detail=detail,
            remedy="检查 Cross-Encoder 模型是否可用；短时间内可改用“事实查询”模式并人工核对排序。",
        )

    if component == COMPONENT_LLM:
        return SystemFault(
            component=component,
            code="llm_error",
            message="本地大模型调用失败，未生成回答（证据仍有效）。",
            detail=detail,
            remedy=(
                "确认 Ollama 正在运行（默认 http://127.0.0.1:11434）且已 `ollama pull qwen3:8b`；"
                "也可先使用「文档搜索」页直接查看原文。"
            ),
        )

    if component == COMPONENT_PARSER:
        return SystemFault(
            component=component,
            code="parse_error",
            message="文档解析失败，该文件未进入索引。",
            detail=detail,
            remedy="确认文件未加密、非纯图片扫描件；扫描件需先做 OCR。",
        )

    if component == COMPONENT_INDEXER:
        return SystemFault(
            component=component,
            code="index_error",
            message="索引写入失败，文档状态已标记为失败。",
            detail=detail,
            remedy="可对单个文档重试索引；若持续失败请查看「调试与评估」页的错误详情。",
        )

    if component == COMPONENT_SCOPE:
        return SystemFault(
            component=component,
            code="scope_violation",
            message="请求的检索范围超出当前知识库授权范围，已拒绝。",
            detail=detail,
            remedy="请切换到对应知识库后重试；系统不会跨库检索。",
        )

    return SystemFault(
        component=component,
        code="unknown_component",
        message="出现未分类异常。",
        detail=detail,
        remedy="查看日志与调试页。",
    )


# ==========================================================
# 五、范围校验（KB-002 / RET-005 / NFR-SEC-04）
# ==========================================================

def assert_scope(
    requested_kb: str,
    document_kbs: dict[str, str],
) -> None:
    """服务端强制校验“请求的文档是否属于当前知识库”。

    为什么不能只靠前端过滤？
    ------------------------
    前端的下拉框只是 UI 状态，任何人都可以改请求参数绕过。
    PRD 明确要求“检索时使用有效知识库、文档范围过滤，不依赖前端过滤”。

    参数
    ----
    requested_kb  : 当前知识库 ID（服务端会话里的值，不是前端随便传的）
    document_kbs  : {document_id: 该文档真实所属 knowledge_base_id}

    异常
    ----
    SystemFault(component="scope") —— 一旦越权就抛错，不做“静默取交集”，
    因为静默取交集会让调用方误以为检索覆盖了全部请求文件。
    """

    if not requested_kb:
        raise SystemFault(
            component=COMPONENT_SCOPE,
            code="missing_knowledge_base",
            message="未指定知识库，拒绝检索。",
            remedy="请先在「知识库管理」页选择或创建知识库。",
        )

    foreign = sorted(
        doc_id for doc_id, kb in document_kbs.items()
        if kb != requested_kb
    )

    if foreign:
        raise SystemFault(
            component=COMPONENT_SCOPE,
            code="cross_kb_request",
            message=f"有 {len(foreign)} 个文件不属于当前知识库 {requested_kb}，已拒绝本次检索。",
            detail=", ".join(foreign[:5]),
            remedy="不同知识库之间不共享检索范围；请切回文件所属的知识库。",
            context={"requested": requested_kb, "foreign_documents": foreign},
        )


# ==========================================================
# 六、自检
# ==========================================================

def self_test() -> None:
    """离线自检：不依赖任何外部服务。"""

    # 1. 不可达的 Qdrant 应被识别为 qdrant_unreachable
    fault = classify_exception(ConnectionError("Connection refused to qdrant at 127.0.0.1:7333"))
    assert fault.component == COMPONENT_QDRANT, fault
    assert fault.code == "qdrant_unreachable", fault.code
    assert "Qdrant" in fault.render()

    # 2. 精排异常必须被识别，且提示“不可当作已评分”
    fault = classify_exception(RuntimeError("cross-encoder predict failed"))
    assert fault.component == COMPONENT_RERANKER, fault

    # 3. 显式指定组件时以指定为准
    fault = classify_exception(ValueError("boom"), component=COMPONENT_LLM)
    assert fault.component == COMPONENT_LLM

    # 4. SystemFault 原样返回，不会被二次包装
    original = SystemFault(component=COMPONENT_PARSER, code="parse_error", message="x")
    assert classify_exception(original) is original

    # 5. 未分类异常仍然是“故障”，不能变成“无证据”
    fault = classify_exception(KeyError("weird"))
    assert fault.component == "unknown"
    assert fault.code == "unclassified_fault"

    # 6. 范围越权必须抛错
    try:
        assert_scope("KB-A", {"d1": "KB-A", "d2": "KB-B"})
    except SystemFault as exc:
        assert exc.code == "cross_kb_request"
    else:
        raise AssertionError("越权请求没有被拒绝")

    # 7. 同库文档正常通过
    assert_scope("KB-A", {"d1": "KB-A", "d2": "KB-A"})

    # 8. 四态文案齐全
    for outcome in (OUTCOME_OK, OUTCOME_FAULT, OUTCOME_NO_HIT,
                    OUTCOME_INSUFFICIENT, OUTCOME_GENERATION_FAILED):
        assert OUTCOME_LABELS[outcome]

    print("error_taxonomy 自检通过：8/8")


if __name__ == "__main__":
    self_test()
