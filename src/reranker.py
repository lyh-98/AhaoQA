"""reranker.py —— Cross-Encoder 精排（BGE-reranker-base）。

为什么召回之后还要精排？
------------------------
召回阶段（向量 / BM25）是“粗筛”，关注的是“可能相关”，
Cross-Encoder 把 (问题, 候选文本) 拼成一个序列送进模型，
能建模词与词之间的交互，判断“这条证据是否真的回答了问题”，
因此在招投标这种措辞高度相似、但条款细节差异很大的语料上，
精排通常能带来最明显的效果提升。

工程要点
--------
1. **批量预测**：逐条 predict 会浪费大量时间，这里按 batch_size 分批。
2. **长度截断**：BGE-reranker 最大 512 token，超长 Chunk 必须截断，
   否则会报错或显存溢出。这里保守按字符截断（中文 1 字≈1 token）。
3. **失败必须可见**（本版重点）：
   旧实现把预测失败的批次统一记 0 分后继续排序，这会造成一个危险假象 ——
   用户以为这些证据“已经过精排且分数很低”，实际上模型根本没评分。
   现在的规则是：
     - 失败的批次**不产生分数**，其候选直接退出精排集合（不伪造 0 分）；
     - 部分批次失败 → 返回 `RerankReport(ok=False, degraded=True)`，
       上层必须把“部分候选未精排”提示给用户；
     - 全部批次失败 → 抛 `RerankError`，由上层把文档状态置为
       `rerank_failed`，绝不返回一份看似正常的排序结果。
4. **接口分层**：
   - `rerank_detailed()` 返回 (排序结果, 诊断报告)，供检索器使用；
   - `rerank()` 保留旧签名（只返回排序结果），全部失败时抛异常。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from rag_config import (
    RERANKER_BATCH_SIZE,
    RERANKER_MAX_LENGTH,
    RERANKER_MODEL_NAME,
)


class RerankError(RuntimeError):
    """精排整体失败（没有任何一条候选拿到真实分数）。"""


@dataclass
class RerankReport:
    """一次精排的诊断报告。

    这些字段会一路传到 UI 与验收报告里，用来回答
    “这次的排序到底是不是模型算出来的？”
    """

    ok: bool = True                     # 全部批次都成功
    degraded: bool = False              # 部分成功、部分失败
    requested: int = 0                  # 参与精排的候选数（去重后）
    scored: int = 0                     # 真正拿到分数的候选数
    dropped: int = 0                    # 因失败/重复而未能评分的候选数
    failed_batches: int = 0
    errors: list[str] = field(default_factory=list)

    def summary(self) -> str:
        """给界面/日志用的一句话结论。"""

        if self.ok:
            return f"精排完成：{self.scored}/{self.requested} 条候选已由模型评分"

        if not self.scored:
            return (
                f"精排失败：{self.failed_batches} 个批次全部报错，"
                "本次结果未经模型评分，不可视为已精排"
            )

        return (
            f"精排部分失败：{self.failed_batches} 个批次报错，"
            f"仅 {self.scored}/{self.requested} 条候选完成评分"
        )


def load_reranker(
    model_name: str = RERANKER_MODEL_NAME,
    device: str | None = None,
):
    """加载 Cross-Encoder 精排模型（强制离线，避免启动时访问网络）。

    Streamlit / CLI / 测试统一走这里，避免各自的加载方式不一致
    （有人在导入 CrossEncoder 之前没设置离线变量，就会触发下载并因代理失败）。
    """

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    from sentence_transformers import CrossEncoder

    return CrossEncoder(
        model_name,
        device=device,
        max_length=RERANKER_MAX_LENGTH,
        local_files_only=True,
    )


def _candidate_text(candidate: dict) -> str:
    """从检索结果中取出用于精排的原文。"""

    point = candidate.get("point")

    if point is None:
        # 兼容直接传 payload 字典的场景
        payload = candidate.get("payload") or {}
    else:
        payload = getattr(point, "payload", None) or {}

    return str(
        payload.get("text")
        or payload.get("content")
        or ""
    ).strip()


def rerank_detailed(
    query: str,
    candidates: list[dict],
    reranker,
    top_k: int = 10,
    batch_size: int = RERANKER_BATCH_SIZE,
    max_chars: int = RERANKER_MAX_LENGTH * 4,
) -> tuple[list[tuple[dict, float]], RerankReport]:
    """对候选做 Cross-Encoder 精排，并返回诊断报告。

    参数
    ----
    query      : 用户问题
    candidates : RAGRetriever.search 返回的候选（每项含 point/rrf_score…）
    reranker   : 已加载的 CrossEncoder 实例
    top_k      : 返回条数
    batch_size : 每批送入模型的样本数
    max_chars  : 单条文本最大字符数（防止超长输入）

    返回
    ----
    ([(candidate, score), ...] 按分数降序, RerankReport)

    异常
    ----
    RerankError : 所有批次都失败（没有任何一条候选被真正评分）
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("query 必须是非空字符串")

    if top_k < 1:
        raise ValueError("top_k 必须大于 0")

    report = RerankReport()

    if not candidates:
        return [], report

    pairs: list[tuple[str, str]] = []
    retained: list[dict] = []
    seen_texts: set[str] = set()

    for candidate in candidates:

        if not isinstance(candidate, dict):
            continue

        content = _candidate_text(candidate)

        if not content:
            report.dropped += 1
            continue

        # 完全相同的文本只精排一次（重叠窗口会产生近似文本，这里至少去掉完全重复）
        if content in seen_texts:
            report.dropped += 1
            continue
        seen_texts.add(content)

        retained.append(candidate)
        pairs.append((query, content[:max_chars]))

    report.requested = len(pairs)

    if not pairs:
        return [], report

    # ---------- 批量预测 ----------
    scored_pairs: list[tuple[dict, float]] = []

    for start in range(0, len(pairs), max(1, batch_size)):

        batch_index = start // max(1, batch_size) + 1
        batch = pairs[start:start + batch_size]
        batch_candidates = retained[start:start + batch_size]

        try:
            batch_scores = reranker.predict(batch)
        except Exception as exc:
            # 关键改动：不再用 0.0 冒充分数。
            # 这批候选直接不进入排序结果，错误写进报告由上层展示。
            report.failed_batches += 1
            report.errors.append(
                f"第 {batch_index} 批（{len(batch)} 条）：{type(exc).__name__}: {exc}"
            )
            report.dropped += len(batch)
            continue

        values = list(batch_scores)

        if len(values) != len(batch_candidates):
            # 数量不一致同样属于“不可信结果”，整批作废
            report.failed_batches += 1
            report.errors.append(
                f"第 {batch_index} 批：模型返回 {len(values)} 个分数，"
                f"预期 {len(batch_candidates)} 个"
            )
            report.dropped += len(batch_candidates)
            continue

        for candidate, value in zip(batch_candidates, values):

            try:
                score = float(value)
            except (TypeError, ValueError):
                report.dropped += 1
                report.errors.append(
                    f"第 {batch_index} 批：分数无法转换为数值（{value!r}）"
                )
                continue

            # NaN 不是“低分”，而是“无效分数”，同样不参与排序
            if score != score:      # noqa: PLR0124  (NaN 自比较)
                report.dropped += 1
                report.errors.append(f"第 {batch_index} 批：出现 NaN 分数")
                continue

            scored_pairs.append((candidate, score))

    report.scored = len(scored_pairs)

    # ---------- 全部失败：必须显式报错 ----------
    if report.requested and not report.scored:
        report.ok = False
        raise RerankError(
            "精排模型未返回任何有效分数：" + "；".join(report.errors[:3])
        )

    report.ok = report.failed_batches == 0
    report.degraded = report.failed_batches > 0

    ranked = sorted(
        scored_pairs,
        key=lambda item: item[1],
        reverse=True,
    )

    return ranked[:top_k], report


def rerank(
    query: str,
    candidates: list[dict],
    reranker,
    top_k: int = 10,
    batch_size: int = RERANKER_BATCH_SIZE,
    max_chars: int = RERANKER_MAX_LENGTH * 4,
) -> list[tuple[dict, float]]:
    """兼容旧签名的精排入口：只返回排序结果。

    需要诊断信息（是否部分失败）的调用方请使用 `rerank_detailed()`。
    这里保留旧签名是为了不破坏已有脚本；
    一旦整体失败会抛 `RerankError`，不会返回伪造的排序结果。
    """

    ranked, _ = rerank_detailed(
        query,
        candidates,
        reranker,
        top_k=top_k,
        batch_size=batch_size,
        max_chars=max_chars,
    )

    return ranked


def main() -> None:
    """自检：排序方向、批量切分、失败上报、全失败抛错。"""

    from types import SimpleNamespace

    class FakeReranker:
        """分数 = 命中关键词的数量，用来验证排序逻辑。"""

        def predict(self, pairs):
            return [
                float(text.count("招标编号") * 2 + text.count("容量"))
                for _, text in pairs
            ]

    class FlakyReranker(FakeReranker):
        """第二批必失败，用来验证“部分失败”不会被伪装成 0 分。"""

        def __init__(self):
            self.calls = 0

        def predict(self, pairs):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("模拟显存溢出")
            return super().predict(pairs)

    class BrokenReranker:
        def predict(self, pairs):
            raise RuntimeError("模型权重损坏")

    candidates = [
        {"point": SimpleNamespace(id="a", payload={"text": "本项目容量 490MW"})},
        {"point": SimpleNamespace(id="b", payload={"text": "招标编号：CHDTDZ058/19-ZJ-003 容量 490MW"})},
        {"point": SimpleNamespace(id="c", payload={"text": "无关内容"})},
    ]

    ranked, report = rerank_detailed(
        "容量是多少？招标编号是什么？", candidates, FakeReranker(), top_k=2
    )

    assert ranked[0][0]["point"].id == "b"
    assert len(ranked) == 2
    assert report.ok and report.scored == 3

    print("精排自检通过：", [(r[0]["point"].id, r[1]) for r in ranked])

    # ---------- 部分失败：失败的批次不产生分数 ----------
    many = [
        {"point": SimpleNamespace(id=f"p{i}", payload={"text": f"招标编号 内容 {i} 容量"})}
        for i in range(6)
    ]

    flaky = FlakyReranker()
    ranked, report = rerank_detailed(
        "招标编号是多少", many, flaky, top_k=10, batch_size=2
    )

    # 3 批，第 2 批失败 → 只应有 4 条候选被评分
    assert report.degraded and not report.ok
    assert report.scored == 4, report
    assert report.failed_batches == 1
    assert all(score != 0.0 for _, score in ranked), "失败候选被塞进了 0 分"
    print("部分失败上报通过：", report.summary())

    # ---------- 全部失败：必须抛错 ----------
    try:
        rerank_detailed("招标编号是多少", many, BrokenReranker(), top_k=5)
    except RerankError as exc:
        print("全失败抛错通过：", str(exc)[:60])
    else:
        raise AssertionError("全部批次失败时未抛出 RerankError")


if __name__ == "__main__":
    main()
