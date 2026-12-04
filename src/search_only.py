"""search_only.py —— 不经大模型的“文档搜索”（RET-003 / RET-006 / RET-007）。

为什么要有这个模式？
--------------------
业务人员最常用的动作其实不是聊天，而是“把这句话出现在哪一页找出来”。
走 LLM 有两个坏处：慢，而且会改写原文（改写就可能失真）。
PRD 把“独立文档搜索模式，直接展示命中原文，不必须调用 LLM”列为 P0。

本模块只做三件事：
1. 调 `RAGRetriever.search()` 拿 Dense / BM25 / RRF 三路结果
2. 可选地用 Cross-Encoder 再排一次（失败必须显式暴露，RET-004）
3. 把**每一路的名次和分数**原样返回，作为“这条为什么被排在这里”的依据

检索轨迹（trace）
-----------------
返回里带的 `trace` 不是给模型看的，是给用户和调试页看的：
- `dense_rank` / `bm25_rank`：两路各自的名次（None 表示该路没召回）
- `rrf_score`：加权 RRF 融合分
- `sources`：这条被哪几路召回（dense / bm25 / both）
- `dedupe`：同一页高度重复的片段会被标记为“与第 N 条近似”

去重只做标记，不删结果 —— 删了用户就不知道“原来这段话重复出现了 5 次”，
而这在招投标文件里恰恰是有意义的信号（例如同一金额在多个表里重复）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from error_taxonomy import (
    COMPONENT_RERANKER,
    COMPONENT_QDRANT,
    COMPONENT_SCOPE,
    SystemFault,
    classify_exception,
)
from rag_config import SEARCH_MODE_FACT, get_search_mode


@dataclass
class SearchHit:
    """一条检索命中（扁平结构，方便直接塞进 DataFrame / JSON）。"""

    rank: int
    document_id: str
    document_name: str
    page: object
    page_label: str
    section: str
    chunk_index: object
    text: str
    dense_rank: int | None = None
    bm25_rank: int | None = None
    rrf_score: float = 0.0
    dense_score: float | None = None
    bm25_score: float | None = None
    rerank_score: float | None = None
    sources: list[str] = field(default_factory=list)
    dedupe_of: int | None = None

    def as_dict(self) -> dict:
        return {
            "rank": self.rank,
            "document_id": self.document_id,
            "document_name": self.document_name,
            "page": self.page,
            "page_label": self.page_label,
            "section": self.section,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "dense_rank": self.dense_rank,
            "bm25_rank": self.bm25_rank,
            "rrf_score": round(self.rrf_score, 6),
            "dense_score": None if self.dense_score is None else round(self.dense_score, 4),
            "bm25_score": None if self.bm25_score is None else round(self.bm25_score, 4),
            "rerank_score": None if self.rerank_score is None else round(self.rerank_score, 4),
            "sources": list(self.sources),
            "dedupe_of": self.dedupe_of,
        }


# ==========================================================
# 一、去重标记
# ==========================================================

def _shingles(text: str, size: int = 5) -> set[str]:
    """字符 n-gram 指纹，用于识别“同一段话重复出现”。"""

    compact = "".join(text.split())

    if len(compact) <= size:
        return {compact}

    return {compact[i:i + size] for i in range(len(compact) - size + 1)}


def _similar(left: str, right: str, threshold: float = 0.85) -> bool:
    a, b = _shingles(left), _shingles(right)

    if not a or not b:
        return False

    return len(a & b) / len(a | b) >= threshold


def _mark_duplicates(hits: list[SearchHit]) -> int:
    """把与前面某条高度相似的命中标成 `dedupe_of`，返回被标记的数量。

    只标记不删除：用户需要看到“这段话在不同页/不同表里重复”，
    这本身就是招投标文件里的重要线索。
    """

    marked = 0

    for index, hit in enumerate(hits):

        for earlier in hits[:index]:

            # 只在同文件内比较，避免把两个投标人的相似模板判成重复
            if earlier.document_id != hit.document_id:
                continue

            if _similar(earlier.text, hit.text):
                hit.dedupe_of = earlier.rank
                marked += 1
                break

    return marked


# ==========================================================
# 二、主入口
# ==========================================================

def search_documents(
    retriever,
    query: str,
    knowledge_base_id: str,
    document_ids: list[str] | None = None,
    top_k: int = 10,
    use_rerank: bool = False,
    reranker=None,
    mode: str = SEARCH_MODE_FACT,
    known_documents: list[dict] | None = None,
) -> dict:
    """执行一次纯检索。

    参数
    ----
    retriever          : RAGRetriever 实例（测试时可传同接口的假对象）
    query              : 检索词
    knowledge_base_id  : 知识库 ID（服务端会话值）
    document_ids       : 文件范围；None = 全库，[] = 什么都没选
    top_k              : 展示条数（RET-007：可调）
    use_rerank         : 是否用 Cross-Encoder 重排
    reranker           : 精排模型（use_rerank=True 时必传）
    mode               : fact / full，只影响召回深度与文本截断
    known_documents    : 该库文档元数据；传了就做**服务端**范围校验（RET-005）

    返回
    ----
    {
      "ok": bool,
      "query": str,
      "hits": [SearchHit.as_dict(), ...],
      "trace": {...},
      "fault": None | {...}
    }

    注意
    ----
    这里**不会**把异常变成“0 条结果”。检索服务挂了就是 `ok=False` + `fault`，
    因为“没有结果”和“服务不可用”是两件事（NFR-REL-02）。
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("检索词不能为空")

    if not knowledge_base_id:
        raise SystemFault(
            component=COMPONENT_SCOPE,
            code="missing_knowledge_base",
            message="未指定知识库，拒绝检索。",
            remedy="请先在「知识库管理」页选择知识库。",
        )

    query = query.strip()

    # ---------- 1. 服务端范围校验 ----------
    # 前端传什么都不能直接信；只有注册表里属于该库的文档才允许参与检索。
    if known_documents is not None:

        scoped = [
            doc for doc in known_documents
            if doc.get("knowledge_base_id", doc.get("project_id")) == knowledge_base_id
        ]

        allowed_ids = {doc["document_id"] for doc in scoped}

        if document_ids is None:
            # 全库检索：只取已索引的（未就绪的文档在向量库里本来也没有点）
            document_ids = sorted(
                doc["document_id"] for doc in scoped
                if doc.get("status") == "indexed"
            )
        else:
            foreign = [doc_id for doc_id in document_ids if doc_id not in allowed_ids]

            if foreign:
                raise SystemFault(
                    component=COMPONENT_SCOPE,
                    code="cross_kb_request",
                    message=f"有 {len(foreign)} 个文件不属于知识库 {knowledge_base_id}，已拒绝。",
                    detail=", ".join(foreign[:5]),
                    remedy="不同知识库之间不共享检索范围。",
                )

        if not document_ids:
            # 范围内没有可检索文档：这是“检索无结果”，不是故障
            return {
                "ok": True,
                "query": query,
                "hits": [],
                "trace": {
                    "knowledge_base_id": knowledge_base_id,
                    "documents": 0,
                    "reason": "no_indexed_document",
                    "message": "该知识库中没有已就绪的文档，请先在「文档中心」完成索引。",
                },
                "fault": None,
            }

    preset = get_search_mode(mode)

    # ---------- 2. 混合召回 ----------
    try:
        raw = retriever.search(
            query=query,
            project_id=knowledge_base_id,
            document_ids=document_ids,
            top_k=max(top_k, int(preset["hybrid_top_k"])) if use_rerank else top_k,
        ) or []
    except Exception as exc:  # noqa: BLE001 —— 必须区分“故障”和“没结果”
        fault = classify_exception(exc, component=COMPONENT_QDRANT)

        return {
            "ok": False,
            "query": query,
            "hits": [],
            "trace": {"knowledge_base_id": knowledge_base_id},
            "fault": fault.as_dict(),
        }

    if not raw:
        return {
            "ok": True,
            "query": query,
            "hits": [],
            "trace": {
                "knowledge_base_id": knowledge_base_id,
                "documents": len(document_ids or []),
                "reason": "no_candidate",
                "message": "检索正常执行，但没有召回到任何片段。",
            },
            "fault": None,
        }

    # ---------- 3. 转成 SearchHit ----------
    hits: list[SearchHit] = []

    for rank, item in enumerate(raw, start=1):

        payload = getattr(item.get("point"), "payload", None) or {}

        sources = []

        if item.get("dense_rank"):
            sources.append("dense")
        if item.get("bm25_rank"):
            sources.append("bm25")

        hits.append(SearchHit(
            rank=rank,
            document_id=str(payload.get("document_id") or ""),
            document_name=str(payload.get("document_name") or ""),
            page=payload.get("page"),
            page_label=payload.get("page_label") or (
                f"第{payload.get('page')}页" if payload.get("page") is not None else "页码未知"
            ),
            section=str(payload.get("section") or ""),
            chunk_index=payload.get("chunk_index"),
            text=str(payload.get("text") or ""),
            dense_rank=item.get("dense_rank"),
            bm25_rank=item.get("bm25_rank"),
            rrf_score=float(item.get("rrf_score") or 0.0),
            dense_score=item.get("dense_score"),
            bm25_score=item.get("bm25_score"),
            sources=sources,
        ))

    rerank_report = None

    # ---------- 4. 可选精排 ----------
    if use_rerank:

        if reranker is None:
            raise ValueError("use_rerank=True 时必须传入 reranker")

        from reranker import RerankError, rerank_detailed

        candidates = [
            {"point": item["point"], "rrf_score": item.get("rrf_score") or 0.0}
            for item in raw
        ]

        try:
            ranked, report = rerank_detailed(
                query, candidates, reranker, top_k=len(candidates)
            )
        except RerankError as exc:
            # 精排整体失败 → 明确报错，不返回“看起来正常”的顺序（RET-004）
            fault = classify_exception(exc, component=COMPONENT_RERANKER)

            return {
                "ok": False,
                "query": query,
                "hits": [],
                "trace": {"knowledge_base_id": knowledge_base_id, "stage": "rerank"},
                "fault": fault.as_dict(),
            }

        rerank_report = {
            "ok": report.ok,
            "degraded": report.degraded,
            "requested": report.requested,
            "scored": report.scored,
            "failed_batches": report.failed_batches,
            "errors": list(report.errors),
        }

        by_id = {
            str(getattr(item.get("point"), "id", "")): hit
            for item, hit in zip(raw, hits)
        }

        reordered: list[SearchHit] = []

        for candidate, score in ranked:
            point_id = str(getattr(candidate.get("point"), "id", ""))
            hit = by_id.get(point_id)

            if hit is None:
                continue

            hit.rerank_score = float(score)
            reordered.append(hit)

        # 精排只对拿到分数的候选排序；没拿到的仍按 RRF 顺序附在末尾，
        # 并保持 rerank_score=None —— 让用户一眼看出“这条没被精排过”。
        scored_ids = {id(hit) for hit in reordered}

        for hit in hits:
            if id(hit) not in scored_ids:
                reordered.append(hit)

        hits = reordered

        hits = hits[:top_k]

    else:
        hits = hits[:top_k]

    # ---------- 5. 重排名次与去重标记 ----------
    for index, hit in enumerate(hits, start=1):
        hit.rank = index

    duplicates = _mark_duplicates(hits)

    return {
        "ok": True,
        "query": query,
        "hits": [hit.as_dict() for hit in hits],
        "trace": {
            "knowledge_base_id": knowledge_base_id,
            "documents": len(document_ids or []),
            "mode": mode,
            "rerank": bool(use_rerank),
            "rerank_report": rerank_report,
            "candidates": len(raw),
            "returned": len(hits),
            "duplicate_hits": duplicates,
            "reason": "ok",
        },
        "fault": None,
    }


# ==========================================================
# 三、渲染为 Markdown（导出 / 报告用）
# ==========================================================

def render_search_markdown(result: dict) -> str:
    """把检索结果渲染成带轨迹的 Markdown 片段。"""

    if not result.get("ok"):
        fault = result.get("fault") or {}
        return f"**检索失败**：{fault.get('message', '未知原因')}"

    hits = result.get("hits") or []

    if not hits:
        trace = result.get("trace") or {}
        return f"没有检索到结果。{trace.get('message', '')}"

    lines = [
        f"检索词：{result['query']}",
        f"命中 {len(hits)} 条"
        + ("（已精排）" if result["trace"].get("rerank") else "（RRF 融合顺序）"),
        "",
    ]

    for hit in hits:

        source = " + ".join(hit.get("sources") or []) or "未知"
        line = (
            f"[{hit['rank']}] {hit['document_name']} · {hit['page_label']} · "
            f"片段 {hit['chunk_index']} · 来源 {source}"
        )

        if hit.get("rerank_score") is not None:
            line += f" · 精排 {hit['rerank_score']:.3f}"

        if hit.get("dense_rank"):
            line += f" · Dense#{hit['dense_rank']}"
        if hit.get("bm25_rank"):
            line += f" · BM25#{hit['bm25_rank']}"

        if hit.get("dedupe_of"):
            line += f" · 与第{hit['dedupe_of']}条高度相似"

        lines.append(line)
        lines.append("> " + hit["text"].replace("\n", " ")[:160])
        lines.append("")

    return "\n".join(lines)


# ==========================================================
# 四、自检（用假 retriever，不依赖 Qdrant）
# ==========================================================

class _FakePoint:
    def __init__(self, point_id, payload):
        self.id = point_id
        self.payload = payload


class _FakeRetriever:
    """模拟 RAGRetriever.search 的返回结构。"""

    def __init__(self, items=None, boom=None):
        self.items = items or []
        self.boom = boom

    def search(self, query, project_id=None, document_ids=None, top_k=10):
        if self.boom:
            raise self.boom

        if document_ids == []:
            return []

        return self.items[:top_k]


def self_test() -> None:
    def make_item(pid, doc, page, text, dense=None, bm25=None, rrf=0.01):
        return {
            "point": _FakePoint(pid, {
                "document_id": doc,
                "document_name": doc,
                "page": page,
                "page_label": f"第{page}页",
                "section": "",
                "chunk_index": pid,
                "text": text,
            }),
            "rrf_score": rrf,
            "dense_rank": dense,
            "bm25_rank": bm25,
            "dense_score": 0.8 if dense else None,
            "bm25_score": 5.0 if bm25 else None,
        }

    docs = [
        {"document_id": "d1", "knowledge_base_id": "KB-A", "status": "indexed"},
        {"document_id": "d2", "knowledge_base_id": "KB-A", "status": "registered"},
        {"document_id": "d9", "knowledge_base_id": "KB-B", "status": "indexed"},
    ]

    # 1. 正常检索：返回排名与来源
    retriever = _FakeRetriever([
        make_item("c1", "d1", 1, "投标总价 103086.57 万元", dense=1, bm25=2),
        make_item("c2", "d1", 3, "投标总价 103086.57 万元", dense=2, bm25=None),
    ])

    result = search_documents(
        retriever, "投标总价", "KB-A",
        document_ids=["d1"], top_k=5, known_documents=docs,
    )

    assert result["ok"] and len(result["hits"]) == 2
    assert result["hits"][0]["sources"] == ["dense", "bm25"]
    assert result["hits"][1]["sources"] == ["dense"]
    # 第二条与前一条高度相似 → 必须被标记而不是删除
    assert result["hits"][1]["dedupe_of"] == 1, result["hits"][1]
    assert result["trace"]["duplicate_hits"] == 1

    # 2. 未就绪文档不应参与全库检索
    result = search_documents(
        _FakeRetriever([]), "x", "KB-A", document_ids=None, known_documents=docs,
    )
    assert result["ok"] and result["hits"] == []
    assert result["trace"]["documents"] == 1  # 只有 d1 是 indexed

    # 3. 跨库文件必须被拒绝
    try:
        search_documents(
            _FakeRetriever([]), "x", "KB-A",
            document_ids=["d9"], known_documents=docs,
        )
    except SystemFault as exc:
        assert exc.code == "cross_kb_request"
    else:
        raise AssertionError("跨库检索没有被拒绝")

    # 4. 检索服务异常 → ok=False + fault，而不是“0 条结果”
    result = search_documents(
        _FakeRetriever(boom=ConnectionError("Connection refused qdrant")),
        "x", "KB-A", document_ids=None, known_documents=docs,
    )
    assert result["ok"] is False
    assert result["fault"]["code"] == "qdrant_unreachable", result["fault"]

    # 5. 范围内没有已索引文档 → 这是“无结果”而不是故障
    result = search_documents(
        _FakeRetriever([]), "x", "KB-A",
        document_ids=None,
        known_documents=[{"document_id": "d2", "knowledge_base_id": "KB-A", "status": "registered"}],
    )
    assert result["ok"] and result["trace"]["reason"] == "no_indexed_document"

    # 6. Markdown 渲染不报错
    assert "检索词" in render_search_markdown({
        "ok": True, "query": "q",
        "hits": [SearchHit(rank=1, document_id="d", document_name="f.pdf",
                           page=1, page_label="第1页", section="", chunk_index=1,
                           text="正文", sources=["dense"]).as_dict()],
        "trace": {"rerank": False},
    })

    print("search_only 自检通过：6/6")


if __name__ == "__main__":
    self_test()
