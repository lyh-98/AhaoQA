"""real_document_indexer.py —— 文档索引流水线（解析 → 清洗 → 分块 → 向量入库）。

一次索引经过 6 个步骤
--------------------
    注册记录（document_manager）
        ↓
    1. 校验：文件存在、SHA256 与注册一致（防止“同名换文件”导致证据错位）
        ↓
    2. 解析：PDF / DOCX → 版块记录（带页码）
        ↓
    3. 清洗：去页眉页脚、页码、目录、断行合并（text_cleaner）
        ↓
    4. 分块：按句子边界切 500 字、保留页码与章节（chunker）
        ↓
    5. 向量化：BGE-small-zh → 512 维归一化向量（分批）
        ↓
    6. 写入 Qdrant + 按 document_id 核对数量（不一致则报错，不标记成功）
        ↓
    更新注册表状态 indexed / failed

几个关键设计
------------
- **稳定 Point ID**：id = uuid5(document_id, chunk_number)，
  同一份文件重复索引不会产生重复向量。
- **重建即先删**：重新索引时先删除该文档的旧向量，
  避免“Chunk 数变少后旧尾巴残留”这种隐蔽错误。
- **数量核对**：写入后按 document_id 精确 count，
  与预期不一致就抛错并把状态置为 failed，绝不“看起来成功”。
- **payload 带全溯源字段**：project_id / document_id / document_name /
  page / page_label / chunk_index / section，证据卡片直接可显示。
"""

from __future__ import annotations

import hashlib
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

# 模型库导入前设置离线模式（可用环境变量覆盖）
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)
from sentence_transformers import SentenceTransformer

from chunker import build_chunks
from document_loader import load_document_with_stats
from document_manager import PROJECT_ROOT, DocumentManager
from rag_config import (
    COLLECTION_NAME,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_DEVICE,
    EMBEDDING_MAX_SEQ_LENGTH,
    EMBEDDING_MODEL_NAME,
    QDRANT_TIMEOUT,
    QDRANT_URL,
)
from text_cleaner import clean_records

# 兼容旧代码 / 旧脚本的常量名
NEW_COLLECTION_NAME = COLLECTION_NAME

UPSERT_BATCH_SIZE = 64

DEMO_FILE = PROJECT_ROOT / "data" / "sample_tender.pdf"
DEMO_PROJECT_ID = "P001"
DEMO_DOCUMENT_ROLE = "tender"


class MultiDocumentIndexer:
    """把注册过的文档写入 Qdrant。"""

    def __init__(
        self,
        collection_name: str = COLLECTION_NAME,
        *,
        qdrant_url: str = QDRANT_URL,
        embedding_model: str = EMBEDDING_MODEL_NAME,
    ):

        print("正在初始化多文档索引器……")

        self.collection_name = collection_name
        self.manager = DocumentManager()

        self.client = QdrantClient(
            url=qdrant_url,
            check_compatibility=False,
            trust_env=False,
            timeout=QDRANT_TIMEOUT,
        )

        self.model = SentenceTransformer(
            embedding_model,
            device=EMBEDDING_DEVICE,
            local_files_only=True,
        )
        self.model.max_seq_length = EMBEDDING_MAX_SEQ_LENGTH

        self.vector_size = getattr(self.model, 'get_embedding_dimension', self.model.get_sentence_embedding_dimension)()

        if not isinstance(self.vector_size, int):
            raise RuntimeError("无法获取 Embedding 模型向量维度")

        print("Embedding 维度：", self.vector_size)

    # ------------------------------------------------------
    # 1. 创建 / 校验 Collection
    # ------------------------------------------------------

    def ensure_collection(self) -> None:

        if not self.client.collection_exists(self.collection_name):

            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.vector_size,
                    distance=Distance.COSINE,
                ),
            )

            print("已创建 Collection：", self.collection_name)

        else:
            info = self.client.get_collection(self.collection_name)
            vectors_config = info.config.params.vectors

            # 当前流程使用单一未命名向量
            if isinstance(vectors_config, dict):
                raise RuntimeError(
                    "目标 Collection 使用命名向量，与当前索引器不兼容"
                )

            if vectors_config.size != self.vector_size:
                raise RuntimeError(
                    "Collection 向量维度不匹配："
                    f"数据库={vectors_config.size}，模型={self.vector_size}"
                )

            print("使用已有 Collection：", self.collection_name)

        # 为常用过滤字段建 payload 索引。
        # 不建索引时 Qdrant 仍能过滤，但大 Collection 下会全表扫描。
        for field_name in ("project_id", "document_id"):
            try:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema="keyword",
                )
            except Exception:
                # 索引已存在时会抛错，忽略即可
                pass

    # ------------------------------------------------------
    # 2. 稳定 Point ID
    # ------------------------------------------------------

    @staticmethod
    def make_point_id(document_id: str, chunk_number: int) -> str:
        """uuid5：相同 (document_id, chunk_number) 永远得到同一个 ID。"""

        return str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"power-bid-rag:{document_id}:{chunk_number}",
            )
        )

    # ------------------------------------------------------
    # 3. 统计与删除
    # ------------------------------------------------------

    @staticmethod
    def _document_filter(document_id: str) -> Filter:
        return Filter(
            must=[
                FieldCondition(
                    key="document_id",
                    match=MatchValue(value=document_id),
                )
            ]
        )

    def count_document_points(self, document_id: str) -> int:

        result = self.client.count(
            collection_name=self.collection_name,
            count_filter=self._document_filter(document_id),
            exact=True,
        )

        return result.count

    def delete_document(self, document_id: str) -> int:
        """删除某文档的全部向量，并把注册状态回退到 registered。"""

        deleted = self.count_document_points(document_id)

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=self._document_filter(document_id),
            wait=True,
        )

        record = self.manager.get_document(document_id)

        if record:
            self.manager.update_status(
                document_id=document_id,
                status="registered",
                chunk_count=0,
                error_message=None,
            )

        print(f"已删除文档 {document_id} 的 {deleted} 个向量")

        return deleted

    # ------------------------------------------------------
    # 4. 规范化 Chunk
    # ------------------------------------------------------

    @staticmethod
    def prepare_chunks(chunks: list[dict]) -> list[dict]:
        """校验并补齐 chunker 输出字段。"""

        prepared = []

        for index, chunk in enumerate(chunks):

            if not isinstance(chunk, dict):
                raise TypeError(f"chunker 返回的数据不是字典，位置：{index}")

            text = chunk.get("text", "")

            if text is None:
                continue

            text = str(text).strip()

            if not text:
                continue

            page = chunk.get("page")

            if page is not None:
                try:
                    page = int(page)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"第{index}条 Chunk 的页码无效：{page}") from exc

            prepared.append({
                "text": text,
                "page": page,
                "page_label": chunk.get("page_label") or (
                    f"第{page}页" if page is not None else "页码未知"
                ),
                "chunk_index": chunk.get("chunk_index", index + 1),
                "section": chunk.get("section", ""),
                "chunk_number": len(prepared),
            })

        return prepared

    # ------------------------------------------------------
    # 5. 索引单份文档
    # ------------------------------------------------------

    def index_document(self, document_id: str, progress=None) -> int:
        """解析并索引一份文档，返回写入的 Chunk 数。

        progress: 可选回调 progress(stage: str, current: int, total: int)
        """

        def report(stage: str, current: int = 0, total: int = 0) -> None:
            if progress is not None:
                try:
                    progress(stage, current, total)
                except Exception:
                    pass

        record = self.manager.get_document(document_id)

        if record is None:
            raise ValueError(f"找不到注册文档：{document_id}")

        file_path = Path(record["file_path"])

        if not file_path.is_file():
            raise FileNotFoundError(f"已注册文件不存在：{file_path}")

        # 内容校验：防止用户把同名文件换掉后，旧向量与元数据错位
        actual_sha256 = hashlib.sha256(file_path.read_bytes()).hexdigest()

        if actual_sha256 != record["sha256"]:
            raise RuntimeError("文件内容与注册记录不一致，为避免错误索引已停止处理")

        self.ensure_collection()

        print("\n开始处理文档")
        print("文件名：", record["document_name"])
        print("项目ID：", record["project_id"])
        print("文档ID：", record["document_id"])
        print("文档角色：", record["document_role"])

        existing_count = self.count_document_points(document_id)

        # 已完成且数量一致 → 跳过
        if (
            record["status"] == "indexed"
            and record["chunk_count"] > 0
            and existing_count == record["chunk_count"]
        ):
            print("该文档已完成入库，本次跳过。")
            return existing_count

        # 有历史残留：重建前先清空，避免旧 Chunk 尾巴残留
        if existing_count > 0:
            print(f"检测到 {existing_count} 个历史向量，重建前先删除。")
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=self._document_filter(document_id),
                wait=True,
            )

        self.manager.update_status(
            document_id, status="indexing", chunk_count=0, error_message=None
        )

        try:
            # ---------- 1. 解析 ----------
            report("解析文档", 0, 1)
            records, parse_stats = load_document_with_stats(str(file_path))

            print("原始版块数量：", len(records), " 解析统计：", parse_stats)

            if not records:
                if parse_stats.get("needs_ocr"):
                    raise RuntimeError(
                        "PDF 没有可提取的文本层（疑似扫描件），"
                        "当前流程不支持 OCR，请先做 OCR 再上传"
                    )
                raise RuntimeError("文档没有可提取的文本")

            # ---------- 2. 清洗 ----------
            report("清洗文本", 0, 1)
            cleaned_records, cleaning_stats = clean_records(records)
            print("清洗后版块数量：", len(cleaned_records))
            print("清洗统计：", cleaning_stats)

            if not cleaned_records:
                raise RuntimeError("清洗后没有有效文本")

            # ---------- 3. 分块 ----------
            report("切分 Chunk", 0, 1)
            raw_chunks = build_chunks(cleaned_records)
            chunks = self.prepare_chunks(raw_chunks)

            print("生成 Chunk 数量：", len(chunks))

            if not chunks:
                raise RuntimeError("文档没有生成有效 Chunk")

            # ---------- 4. 向量化 + 写入 ----------
            total = len(chunks)
            indexed_at = datetime.now(timezone.utc).isoformat()

            for start in range(0, total, EMBEDDING_BATCH_SIZE):

                batch = chunks[start:start + EMBEDDING_BATCH_SIZE]

                vectors = self.model.encode(
                    [item["text"] for item in batch],
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )

                points = []

                for chunk, vector in zip(batch, vectors):

                    number = chunk["chunk_number"]

                    payload = {
                        "project_id": record["project_id"],
                        "document_id": document_id,
                        "document_name": record["document_name"],
                        "document_role": record["document_role"],
                        "file_type": record["file_type"],
                        "page": chunk["page"],
                        "page_label": chunk["page_label"],
                        "chunk_index": chunk["chunk_index"],
                        "chunk_number": number,
                        "section": chunk["section"],
                        "review_stage": "unclassified",
                        "indexed_at": indexed_at,
                        "text": chunk["text"],
                    }

                    points.append(
                        PointStruct(
                            id=self.make_point_id(document_id, number),
                            vector=vector.tolist(),
                            payload=payload,
                        )
                    )

                self.client.upsert(
                    collection_name=self.collection_name,
                    points=points,
                    wait=True,
                )

                done = min(start + len(batch), total)
                print(f"已写入 {done}/{total} 个 Chunk")
                report("向量入库", done, total)

            # ---------- 5. 数量核对 ----------
            actual_count = self.count_document_points(document_id)

            if actual_count != total:
                raise RuntimeError(
                    f"入库数量核对失败：预期={total}，实际={actual_count}"
                )

            self.manager.update_status(
                document_id=document_id,
                status="indexed",
                chunk_count=actual_count,
                error_message=None,
            )

            print("\n文档入库成功！")
            print("Collection：", self.collection_name)
            print("文档ID：", document_id)
            print("Chunk 数：", actual_count)

            return actual_count

        except Exception as error:

            self.manager.update_status(
                document_id=document_id,
                status="failed",
                chunk_count=0,
                error_message=str(error),
            )

            print("\n入库失败，文档状态已标记为 failed")
            raise

    # ------------------------------------------------------
    # 6. 重建索引
    # ------------------------------------------------------

    def reindex_document(self, document_id: str, progress=None) -> int:
        """删除旧向量后重新索引。"""

        self.delete_document(document_id)
        return self.index_document(document_id, progress=progress)

    # ------------------------------------------------------
    # 7. 批量索引
    # ------------------------------------------------------

    def index_documents(self, document_ids: list[str], progress=None) -> dict:
        """批量索引，单个失败不影响其他文档。"""

        results = {"success": [], "failed": []}

        for index, document_id in enumerate(document_ids, start=1):
            print(f"\n[{index}/{len(document_ids)}] {document_id}")
            try:
                count = self.index_document(document_id, progress=progress)
                results["success"].append((document_id, count))
            except Exception as error:
                results["failed"].append((document_id, str(error)))

        return results


# ==========================================================
# 演示入口：注册并索引 data/sample_tender.pdf
# ==========================================================

def get_or_register_demo_document(manager: DocumentManager) -> dict:
    """避免重复注册同一个演示文件。"""

    if not DEMO_FILE.is_file():
        raise FileNotFoundError(f"测试文件不存在：{DEMO_FILE}")

    demo_sha256 = hashlib.sha256(DEMO_FILE.read_bytes()).hexdigest()

    for record in manager.list_documents(
        project_id=DEMO_PROJECT_ID,
        status="indexed",
    ):
        if (
            record["sha256"] == demo_sha256
            and record["document_role"] == DEMO_DOCUMENT_ROLE
            and Path(record["file_path"]).is_file()
        ):
            print("找到之前注册的同一份文档，复用 document_id。")
            return record

    print("首次注册测试文档……")

    return manager.register_file(
        file_path=DEMO_FILE,
        project_id=DEMO_PROJECT_ID,
        document_role=DEMO_DOCUMENT_ROLE,
    )


def main() -> None:

    print("=" * 55)
    print("多文档 RAG 向量入库测试")
    print("=" * 55)

    manager = DocumentManager()
    manager.create_project(DEMO_PROJECT_ID, name="演示风电项目")

    record = get_or_register_demo_document(manager)

    indexer = MultiDocumentIndexer()
    count = indexer.index_document(record["document_id"])

    updated = manager.get_document(record["document_id"])

    assert updated["status"] == "indexed"
    assert updated["chunk_count"] == count

    print("\n=== 最终检查 ===")
    print("document_id：", updated["document_id"])
    print("project_id：", updated["project_id"])
    print("状态：", updated["status"])
    print("Chunk 数量：", updated["chunk_count"])
    print("\n测试通过！")


if __name__ == "__main__":
    main()
