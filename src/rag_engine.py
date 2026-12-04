"""rag_engine.py —— Dense + BM25 混合召回与 RRF 融合。

流程
----
    用户问题
       ├─ Dense: BGE-small-zh 向量 → Qdrant 相似度检索（语义召回）
       └─ BM25 : jieba 分词 + Okapi BM25（精确词召回，专治编号/金额/型号）
                   ↓
             加权 RRF 融合（无需两路分数可比，只依赖名次）
                   ↓
             候选列表（交给 Cross-Encoder 精排）

为什么要混合召回？
------------------
- 纯向量检索对“CHDTDZ058/19-ZJ-003”“490MW”“103086.57万元”这类精确串不敏感，
  因为 embedding 会把它们压缩成语义，细节容易丢失；
- 纯 BM25 又无法处理“容量是多少”与“装机规模”这种同义表达。
两者互补，RRF 只使用“名次”而不使用原始分数，天然规避了
余弦相似度（0~1）与 BM25 分数（0~几十）量纲不一致的问题。

为什么按范围构建 BM25？
-----------------------
BM25 的 IDF 依赖整个语料的统计量。如果每次都把全库 Chunk 拿来做 BM25，
那么“仅检索 2 份文件”时，其他文件的词频仍会影响 IDF，且计算量浪费。
因此这里按 (project_id, document_ids) 构建独立 BM25 索引并缓存，
保证 Dense 与 BM25 的检索范围完全一致（避免“融合后越界”）。

本模块不做：文档解析、入库、精排、LLM 生成。
"""

from __future__ import annotations

import os
import time
from collections import defaultdict

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import jieba
from qdrant_client import QdrantClient
from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
)
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from rag_config import (
    BGE_QUERY_INSTRUCTION,
    BM25_FAST_PATH_CHUNKS,
    BM25_TOP_K,
    BM25_WARN_CHUNKS,
    COLLECTION_NAME,
    DENSE_TOP_K,
    EMBEDDING_DEVICE,
    EMBEDDING_MAX_SEQ_LENGTH,
    EMBEDDING_MODEL_NAME,
    HYBRID_TOP_K,
    QDRANT_TIMEOUT,
    QDRANT_URL,
    RRF_BM25_WEIGHT,
    RRF_DENSE_WEIGHT,
    RRF_K,
)


def estimate_payload_mb(points: list) -> float:
    """粗略估算这些 payload 占用的内存（MB）。

    只做量级判断，不追求精确：
    中文 str 在 Python 里按 2 字节/字符（部分生僻字 4 字节），
    再加上每个 dict 的固定开销，按 200 字节/Chunk 估。
    """

    chars = sum(
        len(str((getattr(point, "payload", None) or {}).get("text") or ""))
        for point in points
    )

    return (chars * 2 + len(points) * 200) / 1024 / 1024


class RAGRetriever:
    """按项目 / 文件范围执行 Hybrid 检索。"""

    def __init__(
        self,
        collection_name: str = COLLECTION_NAME,
        *,
        qdrant_url: str = QDRANT_URL,
        embedding_model: str = EMBEDDING_MODEL_NAME,
        use_query_instruction: bool = True,
    ):

        self.collection_name = collection_name
        self.use_query_instruction = use_query_instruction

        print("正在初始化 RAG 检索引擎……")
        print("目标 Collection：", self.collection_name)

        self.client = QdrantClient(
            url=qdrant_url,
            check_compatibility=False,
            trust_env=False,
            timeout=QDRANT_TIMEOUT,
        )

        if not self.client.collection_exists(self.collection_name):
            raise RuntimeError(
                f"Qdrant Collection 不存在：{self.collection_name}。"
                "请先在「文档管理」中上传并索引文件，或检查 QDRANT_URL。"
            )

        self.model = SentenceTransformer(
            embedding_model,
            device=EMBEDDING_DEVICE,
            local_files_only=True,
        )
        self.model.max_seq_length = EMBEDDING_MAX_SEQ_LENGTH

        # 一次性把所有 Chunk 的 payload 读进内存：
        # 1) 用于构建 BM25 语料；2) 用于快速判断某个检索范围是否为空。
        # 只取 payload 不取向量，内存占用很小（本项目 1000 级 Chunk）。
        #
        # 注意：这是**单机原型**的做法，启动成本随 Chunk 数线性增长。
        # 到了几十万 Chunk，应该换成外部检索（Elasticsearch / Qdrant 稀疏向量 /
        # 预建 BM25 落盘）。因此这里把耗时、内存估算和规模告警都记录下来，
        # 让“什么时候该换架构”变成界面上看得见的信号，而不是悄悄变慢。
        load_started = time.perf_counter()
        self.points = self._load_all_points()
        load_seconds = time.perf_counter() - load_started

        if not self.points:
            raise RuntimeError("Collection 中没有 Chunk，请先索引文档")

        approx_mb = estimate_payload_mb(self.points)

        self.load_stats = {
            "collection": self.collection_name,
            "chunks": len(self.points),
            "seconds": round(load_seconds, 2),
            "approx_mb": round(approx_mb, 1),
            "warning": None,
            "level": "ok",
        }

        if len(self.points) >= BM25_WARN_CHUNKS:
            self.load_stats["level"] = "danger"
            self.load_stats["warning"] = (
                f"当前 Collection 已有 {len(self.points)} 个 Chunk，"
                "超过单机 BM25 全量加载的合理规模"
                f"（建议上限 {BM25_WARN_CHUNKS}）。启动会明显变慢、内存占用上升；"
                "建议改用外部检索（Elasticsearch / Qdrant 稀疏向量）承载关键词召回。"
            )
        elif len(self.points) >= BM25_FAST_PATH_CHUNKS:
            self.load_stats["level"] = "notice"
            self.load_stats["warning"] = (
                f"当前 Collection 有 {len(self.points)} 个 Chunk，"
                "BM25 全量加载仍可接受，但已接近需要优化的规模"
                f"（阈值 {BM25_FAST_PATH_CHUNKS}）。"
            )

        print("Collection Chunk 数量：", len(self.points))
        print(
            f"payload 加载耗时：{load_seconds:.2f}s，"
            f"估算内存：{approx_mb:.1f}MB"
        )

        if self.load_stats["warning"]:
            print("⚠", self.load_stats["warning"])

        # 不同检索范围使用不同 BM25 索引
        self._scope_cache: dict[tuple, tuple[list, BM25Okapi | None]] = {}
        # 每个范围的构建成本（Chunk 数 / 秒），用于诊断启动与首次查询的延迟
        self.scope_stats: dict[tuple, dict] = {}

        # ---------- 缓存（本轮性能优化的核心）----------
        #
        # 为什么缓存这两样东西？看一次问答实际发生了什么：
        #   身份类问题会展开 6 条探针查询，每条查询要对每个文件各检索一次；
        #   如果换了文件范围（用户勾选不同文件），还会再建一次 BM25。
        # 也就是说**同一句探针**在一轮问答里会被编码 N 次、分词 M 次。
        # 编码（embedding）和 jieba 分词恰好是最贵的两步，所以：
        #   1) 查询向量按「查询原文」缓存 —— 探针是固定文本，第二轮起 0 成本；
        #   2) 每个 Chunk 的分词结果按 point.id 缓存 —— 重建 BM25 时不必再分词。
        self._query_vec_cache: dict[str, list] = {}
        self._token_cache: dict[str, list[str]] = {}

        # 按 document_id 的倒排（避免每份文件都全库扫一遍）
        self._points_by_document: dict[str, list] = {}
        self._index_points_by_document()

        # 供上层（MultiDocumentRetriever）挂「查询无关候选」的缓存：
        # 封面 / 章节 / 编号字段的扫描结果只跟文件内容有关，跨问题可复用。
        self._static_candidate_cache: dict = {}

        print("RAG 检索引擎初始化完成")

    # ======================================================
    # 一、中文分词
    # ======================================================

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """jieba 精确模式分词，过滤空白。

        不做去停用词：BM25 的 IDF 会自动压低“的/是/在”这类高频词的权重，
        手工去停用词反而可能删掉“不”“无”这类对招标条款极关键的否定词。
        """

        return [
            word.strip().lower()
            for word in jieba.cut(str(text))
            if word.strip()
        ]

    # ======================================================
    # 二、读取 Collection 全部 Chunk（仅 payload）
    # ======================================================

    def _load_all_points(self) -> list:

        all_points = []
        offset = None

        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            all_points.extend(points)
            if offset is None:
                break

        return all_points

    def _index_points_by_document(self) -> dict[str, list]:
        """按 document_id 建一次倒排，供按文件范围检索时直接取用。"""

        index: dict[str, list] = {}

        for point in self.points:
            document_id = str((point.payload or {}).get("document_id") or "")
            index.setdefault(document_id, []).append(point)

        self._points_by_document = index

        return index

    # ======================================================
    # 三、Qdrant 过滤条件
    # ======================================================

    @staticmethod
    def _build_filter(project_id, document_ids) -> Filter | None:
        """构造 Qdrant payload 过滤条件。

        注意 document_ids 的三种语义：
        - None：不限制文件（整个项目）
        - []  ：不检索（调用方未选文件，绝不能退化为全库搜索）
        - [id]：只检索这些文件
        """

        conditions = []

        if project_id is not None:
            conditions.append(
                FieldCondition(
                    key="project_id",
                    match=MatchValue(value=project_id),
                )
            )

        if document_ids:
            if len(document_ids) == 1:
                conditions.append(
                    FieldCondition(
                        key="document_id",
                        match=MatchValue(value=document_ids[0]),
                    )
                )
            else:
                conditions.append(
                    FieldCondition(
                        key="document_id",
                        match=MatchAny(any=list(document_ids)),
                    )
                )

        return Filter(must=conditions) if conditions else None

    # ======================================================
    # 四、按范围筛选本地语料
    # ======================================================

    def _select_points(self, project_id, document_ids) -> list:

        # 按 document_id 建过一次索引之后，就不必每份文件都把全库扫一遍。
        # 多文档问答会为每份文件单独建一个检索范围，原来这一步是 O(文件数 × 全库)，
        # 文件一多就变成纯粹的重复遍历。
        if document_ids is not None:

            index = getattr(self, "_points_by_document", None)

            if index is None:
                index = self._index_points_by_document()

            candidates = []

            for document_id in document_ids:
                candidates.extend(index.get(str(document_id), []))

        else:
            candidates = self.points

        allowed_ids = set(document_ids) if document_ids is not None else None
        selected = []

        for point in candidates:

            payload = point.payload or {}

            if project_id is not None and payload.get("project_id") != project_id:
                continue

            if allowed_ids is not None and payload.get("document_id") not in allowed_ids:
                continue

            # 空文本 Chunk 不参与召回（清洗后理论上不会存在）
            if not str(payload.get("text", "")).strip():
                continue

            selected.append(point)

        return selected

    # ======================================================
    # 五、BM25 索引（按范围缓存）
    # ======================================================

    def _get_bm25_scope(self, project_id, document_ids):

        scope_key = (
            project_id,
            tuple(sorted(document_ids)) if document_ids is not None else None,
        )

        if scope_key in self._scope_cache:
            return self._scope_cache[scope_key]

        selected_points = self._select_points(project_id, document_ids)

        if not selected_points:
            self._scope_cache[scope_key] = ([], None)
            return [], None

        build_started = time.perf_counter()

        cached_tokens = 0

        tokenized = []

        for point in selected_points:

            point_id = str(getattr(point, "id", "") or "")

            tokens = self._token_cache.get(point_id)

            if tokens is not None:
                cached_tokens += 1
            else:
                tokens = self._tokenize((point.payload or {}).get("text", ""))
                # 只缓存非空 id：无名点缓存了也用不上
                if point_id:
                    self._token_cache[point_id] = tokens

            tokenized.append(tokens)

        bm25 = BM25Okapi(tokenized)

        build_seconds = time.perf_counter() - build_started

        self._scope_cache[scope_key] = (selected_points, bm25)

        # 记录每个范围的分词/索引成本，便于解释“第一次问为什么慢”
        self.scope_stats[scope_key] = {
            "chunks": len(selected_points),
            "seconds": round(build_seconds, 2),
            "token_cache_hit": cached_tokens,
        }

        print(f"BM25 检索范围 Chunk 数：{len(selected_points)}（构建 {build_seconds:.2f}s）")

        if build_seconds > 3:
            print(
                "⚠ 该范围的 BM25 索引构建超过 3 秒，"
                "若长期如此请考虑把关键词召回交给外部检索引擎。"
            )

        return selected_points, bm25

    # ======================================================
    # 六、Dense Retrieval
    # ======================================================

    def _encode_query(self, query: str):

        # 同一条查询在一轮问答里会被复用很多次（每份文件各一次 + 多条探针），
        # 编码是纯函数，缓存起来不影响正确性。
        cached = self._query_vec_cache.get(query)

        if cached is not None:
            return cached

        # BGE 中文模型建议在查询侧加指令；入库侧不加。
        text = (
            BGE_QUERY_INSTRUCTION + query
            if self.use_query_instruction
            else query
        )

        vector = self.model.encode(
            text,
            normalize_embeddings=True,
        ).tolist()

        # 简单容量上限：只保留最近 256 条，避免长时间运行后无限增长
        if len(self._query_vec_cache) >= 256:
            self._query_vec_cache.pop(next(iter(self._query_vec_cache)), None)

        self._query_vec_cache[query] = vector

        return vector

    def dense_search(
        self,
        query: str,
        project_id=None,
        document_ids=None,
        top_k: int = DENSE_TOP_K,
    ) -> list:
        """向量召回。返回 Qdrant ScoredPoint 列表（含 score）。"""

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=self._encode_query(query),
            query_filter=self._build_filter(project_id, document_ids),
            limit=top_k,
            with_payload=True,
        )

        return response.points

    # ======================================================
    # 七、BM25 Retrieval
    # ======================================================

    def bm25_search(
        self,
        query: str,
        project_id=None,
        document_ids=None,
        top_k: int = BM25_TOP_K,
    ) -> list:
        """关键词召回，返回 (point, score) 列表。"""

        points, bm25 = self._get_bm25_scope(project_id, document_ids)

        if bm25 is None:
            return []

        tokens = self._tokenize(query)

        if not tokens:
            return []

        scores = bm25.get_scores(tokens)

        ranked = sorted(
            zip(points, scores),
            key=lambda item: item[1],
            reverse=True,
        )

        # score<=0 表示一个查询词都没命中，不应进入融合
        return [
            (point, float(score))
            for point, score in ranked
            if score > 0
        ][:top_k]

    # ======================================================
    # 八、Hybrid + 加权 RRF
    # ======================================================

    def search(
        self,
        query: str,
        top_k: int = HYBRID_TOP_K,
        project_id=None,
        document_ids=None,
    ) -> list[dict]:
        """混合召回并做加权 RRF 融合。

        返回
        ----
        [
            {
                "point": Qdrant Point,
                "rrf_score": 0.032,
                "dense_rank": 1,      # 在向量召回中的名次（未召回为 None）
                "bm25_rank": 3,       # 在 BM25 召回中的名次
                "dense_score": 0.71,  # 余弦相似度，仅用于诊断
                "bm25_score": 12.4,   # BM25 原始分，仅用于诊断
            },
            ...
        ]
        """

        if not isinstance(query, str):
            raise ValueError("问题必须是字符串")

        query = query.strip()

        if not query:
            raise ValueError("问题不能为空")

        if project_id is not None:
            if not isinstance(project_id, str) or not project_id.strip():
                raise ValueError("project_id 必须是非空字符串")

        # document_ids=None 表示不按文件过滤；=[] 表示未选文件，直接返回空
        if document_ids is not None:

            if isinstance(document_ids, (str, bytes)):
                raise ValueError("document_ids 必须是列表或元组，不能是字符串")

            if not isinstance(document_ids, (list, tuple)):
                raise ValueError("document_ids 必须是列表或元组")

            if not all(
                isinstance(doc_id, str) and doc_id.strip()
                for doc_id in document_ids
            ):
                raise ValueError("document_ids 中包含无效 ID")

            document_ids = list(dict.fromkeys(document_ids))

            if not document_ids:
                return []

        # 先用本地语料确认范围非空，避免对空范围发起向量查询
        selected_points, _ = self._get_bm25_scope(project_id, document_ids)

        if not selected_points:
            return []

        dense_results = self.dense_search(
            query=query,
            project_id=project_id,
            document_ids=document_ids,
            top_k=DENSE_TOP_K,
        )

        bm25_results = self.bm25_search(
            query=query,
            project_id=project_id,
            document_ids=document_ids,
            top_k=BM25_TOP_K,
        )

        fusion_scores: dict = defaultdict(float)
        point_map: dict = {}
        dense_rank: dict = {}
        bm25_rank: dict = {}
        dense_score: dict = {}
        bm25_score: dict = {}

        # 加权 RRF：score = Σ weight_i / (k + rank_i)
        for rank, point in enumerate(dense_results, start=1):
            fusion_scores[point.id] += RRF_DENSE_WEIGHT / (RRF_K + rank)
            point_map[point.id] = point
            dense_rank[point.id] = rank
            dense_score[point.id] = float(getattr(point, "score", 0.0) or 0.0)

        for rank, (point, score) in enumerate(bm25_results, start=1):
            fusion_scores[point.id] += RRF_BM25_WEIGHT / (RRF_K + rank)
            point_map.setdefault(point.id, point)
            bm25_rank[point.id] = rank
            bm25_score[point.id] = score

        ranked_ids = sorted(
            fusion_scores,
            key=lambda point_id: (
                -fusion_scores[point_id],
                str(point_id),
            ),
        )

        return [
            {
                "point": point_map[point_id],
                "rrf_score": fusion_scores[point_id],
                "dense_rank": dense_rank.get(point_id),
                "bm25_rank": bm25_rank.get(point_id),
                "dense_score": dense_score.get(point_id),
                "bm25_score": bm25_score.get(point_id),
            }
            for point_id in ranked_ids[:top_k]
        ]

    # ======================================================
    # 九、诊断与维护
    # ======================================================

    def collection_stats(self) -> dict:
        """返回当前 Collection 的文档数、Chunk 数等统计。"""

        documents: dict[str, dict] = {}

        for point in self.points:
            payload = point.payload or {}
            doc_id = payload.get("document_id")
            if not doc_id:
                continue
            entry = documents.setdefault(doc_id, {
                "document_id": doc_id,
                "document_name": payload.get("document_name", ""),
                "project_id": payload.get("project_id", ""),
                "chunks": 0,
            })
            entry["chunks"] += 1

        return {
            "collection": self.collection_name,
            "points": len(self.points),
            "documents": len(documents),
            "by_document": list(documents.values()),
        }

    def refresh(self) -> None:
        """文档新增 / 删除 / 重建后刷新缓存。"""

        self.points = self._load_all_points()
        self._scope_cache.clear()
        self.scope_stats.clear()

        # 文档内容变了，按 point.id 缓存的分词结果可能对不上新内容，必须一并丢弃。
        # 查询向量缓存与索引无关，可以保留（同一句探针下次仍然命中）。
        self._token_cache.clear()

        # 倒排与「查询无关候选」缓存都依赖具体文件内容，一起重建
        self._index_points_by_document()
        self._static_candidate_cache.clear()

        self.load_stats["chunks"] = len(self.points)
        self.load_stats["approx_mb"] = round(estimate_payload_mb(self.points), 1)

        print("检索缓存已刷新，Chunk 数：", len(self.points))

    def performance_report(self) -> dict:
        """返回检索层的性能画像，供界面“系统信息”与验收报告使用。"""

        return {
            "collection": self.collection_name,
            "chunks": self.load_stats.get("chunks", len(self.points)),
            "load_seconds": self.load_stats.get("seconds", 0.0),
            "approx_mb": self.load_stats.get("approx_mb", 0.0),
            "warning": self.load_stats.get("warning"),
            "level": self.load_stats.get("level", "ok"),
            "bm25_scopes": [
                {
                    "project": key[0],
                    "documents": len(key[1]) if key[1] else "全部",
                    "chunks": value["chunks"],
                    "seconds": value["seconds"],
                }
                for key, value in self.scope_stats.items()
            ],
        }


# ==========================================================
# 十、独立测试
# ==========================================================

def main() -> None:

    from document_manager import DocumentManager

    print("=" * 55)
    print("多文档 Hybrid 检索测试")
    print("=" * 55)

    manager = DocumentManager()
    indexed = manager.list_documents(project_id="P001", status="indexed")

    if not indexed:
        print("P001 没有已入库文档")
        return

    print("\nP001 已入库文档：")
    for doc in indexed:
        print(" ", doc["document_name"], doc["document_id"])

    retriever = RAGRetriever()
    print("\nCollection 统计：", retriever.collection_stats()["points"], "个 Chunk")

    query = "本项目风力发电机组采购标段二的容量是多少MW？"
    selected_ids = [indexed[0]["document_id"]]

    print("\n问题：", query)
    print("范围：P001 /", selected_ids)

    results = retriever.search(
        query=query,
        top_k=5,
        project_id="P001",
        document_ids=selected_ids,
    )

    print("\n=== Hybrid Top 5 ===")

    for rank, item in enumerate(results, start=1):
        payload = item["point"].payload or {}
        print(f"\nTop {rank}")
        print("  RRF：", round(item["rrf_score"], 6),
              " Dense名次：", item["dense_rank"],
              " BM25名次：", item["bm25_rank"])
        print("  文件：", payload.get("document_name"),
              " 页码：", payload.get("page"),
              " Chunk：", payload.get("chunk_index"))
        print("  内容：", " ".join(payload.get("text", "").split())[:160])

        # 范围校验：结果不得越出指定项目/文件
        assert payload.get("project_id") == "P001"
        assert payload.get("document_id") in selected_ids

    assert results, "指定文档未检索到结果"

    # 空选择不允许退化为全库检索
    assert retriever.search(query=query, project_id="P001", document_ids=[]) == []

    # 不存在的项目不应召回其他项目内容
    assert retriever.search(
        query=query, project_id="NONEXISTENT", document_ids=selected_ids
    ) == []

    print("\n项目过滤 / 文件过滤 / 空选择检查：全部通过")


if __name__ == "__main__":
    main()
