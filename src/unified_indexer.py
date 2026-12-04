"""把统一解析结果写入向量库。

与旧链路的区别
--------------
旧链路是「PDF/DOCX → 扁平分块（按字符切）」；新链路是
「任意格式 → 页/幻灯片/图片 → 页内块 → 页内切块」。

这样做的直接好处是每条 Chunk 都能回答三件事：
属于哪份文件、落在第几页/第几张/哪个 OCR 区域、这段文字是原生提取还是识别得来。

兼容性
------
payload 里同时写 `project_id` 与 `knowledge_base_id`（两者同值），
旧的检索器按 project_id 过滤仍然可用，不需要迁移已有 586 个向量。
"""

from __future__ import annotations

from datetime import datetime, timezone

from page_model import STATUS_INDEXED, STATUS_PARTIAL, ParsedDocument


def build_payload(chunk: dict, record: dict, index_version: int = 1) -> dict:
    """把 Chunk 转成 Qdrant payload。

    字段分三组：
    · 兼容字段：project_id / document_role / page / section（老检索器要用）
    · 溯源字段：citation_label / page_type / block_ids / bbox（证据卡要用）
    · 质量字段：extraction_method / ocr_confidence（回答可信度提示要用）
    """

    kb_id = chunk.get("knowledge_base_id") or record.get("project_id", "")

    return {
        # —— 兼容旧链路 ——
        "project_id": kb_id,
        "document_id": chunk.get("document_id") or record["document_id"],
        "document_name": record["document_name"],
        "document_role": record.get("document_role") or "未分类",
        "file_type": chunk.get("file_type") or record.get("file_type", ""),
        "page": chunk.get("page_index", 1),
        "page_label": chunk.get("page_label", ""),
        "chunk_index": chunk.get("chunk_index", 0),
        "chunk_number": chunk.get("chunk_number", 0),
        "section": chunk.get("page_label", ""),
        "review_stage": "unclassified",
        "indexed_at": datetime.now(timezone.utc).isoformat(),
        "text": chunk["text"],

        # —— 新增溯源字段 ——
        "knowledge_base_id": kb_id,
        "page_type": chunk.get("page_type", "pdf_page"),
        "citation_label": chunk.get("citation_label", ""),
        "block_ids": chunk.get("block_ids", []),
        "content_types": chunk.get("content_types", []),
        "bbox": chunk.get("bbox"),
        "block_order": chunk.get("block_order"),
        "block_orders": chunk.get("block_orders", []),

        # —— 新增质量字段 ——
        "extraction_method": chunk.get("extraction_method", "native"),
        "ocr_confidence": chunk.get("ocr_confidence"),
        "ocr_block_ratio": chunk.get("ocr_block_ratio", 0.0),
        "parser_version": chunk.get("parser_version", ""),
        "ocr_engine": chunk.get("ocr_engine", ""),
        "ocr_version": chunk.get("ocr_version", ""),
        "index_version": index_version,
    }


def index_parsed(
    indexer,
    parsed: ParsedDocument,
    record: dict,
    progress=None,
    index_version: int | None = None,
) -> dict:
    """用统一解析结果入库。

    indexer 为 `RealDocumentIndexer` 实例，这里复用它的模型、客户端与
    稳定 Point ID，避免重复加载 BGE 模型（那会让每次上传多花十几秒）。

    返回：
        {ok, chunk_count, written, expected, page_count, ocr_pages,
         warnings, fault}
    """

    from real_document_indexer import EMBEDDING_BATCH_SIZE

    def report(stage: str, current: int = 0, total: int = 0) -> None:
        if progress is not None:
            try:
                progress(stage, current, total)
            except Exception:  # noqa: BLE001 - 进度回调失败不能中断入库
                pass

    document_id = parsed.document_id
    version = index_version if index_version is not None else int(record.get("index_version") or 0) + 1

    chunks = parsed.all_chunks(index_version=version)

    if not chunks:
        # 解析成功但切不出块，属于真实异常，不能当成“空文档”糊过去
        return {
            "ok": False,
            "chunk_count": 0,
            "written": 0,
            "expected": 0,
            "page_count": len(parsed.pages),
            "ocr_pages": parsed.ocr_page_count,
            "warnings": list(parsed.warnings),
            "fault": {
                "code": "no_chunks",
                "message": "解析完成但没有生成可检索片段",
                "detail": f"pages={len(parsed.pages)}, chars={parsed.total_chars}",
            },
        }

    indexer.ensure_collection()
    report("清理旧索引", 0, len(chunks))

    # 重建即先删：避免 Chunk 数变少后旧尾巴残留
    indexer.client.delete(
        collection_name=indexer.collection_name,
        points_selector=indexer._document_filter(document_id),
        wait=True,
    )

    total = len(chunks)
    written = 0

    for start in range(0, total, EMBEDDING_BATCH_SIZE):
        batch = chunks[start:start + EMBEDDING_BATCH_SIZE]

        vectors = indexer.model.encode(
            [item["text"] for item in batch],
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        from qdrant_client.models import PointStruct

        points = [
            PointStruct(
                id=indexer.make_point_id(document_id, chunk["chunk_number"]),
                vector=vector.tolist(),
                payload=build_payload(chunk, record, version),
            )
            for chunk, vector in zip(batch, vectors)
        ]

        indexer.client.upsert(
            collection_name=indexer.collection_name,
            points=points,
            wait=True,
        )

        written += len(points)
        report("向量入库", written, total)

    actual = indexer.count_document_points(document_id)

    if actual != total:
        return {
            "ok": False,
            "chunk_count": total,
            "written": written,
            "expected": total,
            "actual": actual,
            "page_count": len(parsed.pages),
            "ocr_pages": parsed.ocr_page_count,
            "warnings": list(parsed.warnings),
            "fault": {
                "code": "count_mismatch",
                "message": "入库数量与预期不一致",
                "detail": f"expected={total}, actual={actual}",
            },
        }

    return {
        "ok": True,
        "chunk_count": total,
        "written": written,
        "expected": total,
        "actual": actual,
        "page_count": len(parsed.pages),
        "ocr_pages": parsed.ocr_page_count,
        "warnings": list(parsed.warnings),
        "fault": None,
        "index_version": version,
    }


def update_record_after_parse(manager, parsed: ParsedDocument, result: dict, elapsed: float | None = None) -> None:
    """把解析/入库结果写回文档注册表。

    这里刻意**不**只写一个 status：页数、OCR 页数、解析版本、失败页、
    状态说明都要落库，否则文档中心的“详情”无从展示，也没法解释
    “为什么这份文件是部分就绪”。
    """

    status = parsed.status

    if status == STATUS_PARTIAL:
        registry_status = "partial"
    elif status == STATUS_INDEXED:
        registry_status = "indexed"
    else:
        registry_status = "failed"

    fields = {
        "status": registry_status,
        "processing_status": registry_status,
        "chunk_count": result.get("chunk_count", 0),
        "page_count": len(parsed.pages),
        "failed_pages": parsed.failed_pages,
        "parser_version": parsed.parser_version,
        "index_version": result.get("index_version", 0),
        "ocr_engine": parsed.ocr_engine,
        "ocr_version": parsed.ocr_version,
        "ocr_languages": parsed.ocr_languages,
        "ocr_page_count": parsed.ocr_page_count,
        "status_detail": (
            "；".join(parsed.warnings[:6])
            if parsed.warnings
            else ("全部页面解析完成" if registry_status == "indexed" else "")
        ),
        "error_message": None if result.get("ok") else str((result.get("fault") or {}).get("message", "")),
        "failure_reason": None if result.get("ok") else str((result.get("fault") or {}).get("message", "")),
    }

    if elapsed is not None:
        fields["processed_seconds"] = round(elapsed, 2)

    try:
        manager.update_metadata(parsed.document_id, **fields)
    except Exception:  # noqa: BLE001 - 元数据回写失败不应让整体判定为解析失败
        pass


def self_test() -> None:
    from page_model import PAGE_TYPE_PDF, PageRecord, ParsedDocument

    doc = ParsedDocument(document_id="D1", document_name="a.pdf", file_type="pdf", knowledge_base_id="KB1")
    page = PageRecord(page_index=3, page_type=PAGE_TYPE_PDF)
    page.add_text("投标总报价：103086.57 万元")
    doc.pages.append(page)

    chunk = doc.all_chunks(index_version=2)[0]
    payload = build_payload(chunk, {"document_id": "D1", "document_name": "a.pdf", "project_id": "KB1"}, 2)

    assert payload["project_id"] == "KB1"
    assert payload["knowledge_base_id"] == "KB1"
    assert payload["page"] == 3
    assert payload["citation_label"] == "〔a.pdf·PDF第3页〕"
    assert payload["index_version"] == 2
    # 原生文本不得伪造 OCR 置信度
    assert payload["ocr_confidence"] is None

    print("unified_indexer self_test ok")


if __name__ == "__main__":
    import sys

    if "--self-test" in sys.argv:
        self_test()
