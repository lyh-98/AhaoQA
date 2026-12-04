"""图片解析：JPG / JPEG / PNG → OCR → 统一页面模型（FR-OCR-02）。

要点
----
· 记录原始尺寸、文件名与哈希，识别结果保留每个文字块的 bbox，
  引用可以落到“图片·OCR区域N”；
· 不伪造置信度：引擎不给就是 None；
· 识别失败必须返回可见故障，而不是“这张图里没有字”。
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from error_taxonomy import SystemFault
from page_model import (
    CONTENT_IMAGE_OCR,
    EXTRACT_OCR,
    PAGE_TYPE_IMAGE,
    PageRecord,
    ParsedDocument,
    STATUS_FAILED,
    STATUS_PARSING,
)


def _image_size(path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as image:
        return image.size


def parse_image(
    path: Path,
    doc: ParsedDocument,
    enable_ocr: bool = True,
    limits=None,
    progress=None,
) -> ParsedDocument:
    from parsers.base import DEFAULT_LIMITS, check_image_budget, finalize_status

    limits = limits or DEFAULT_LIMITS
    doc.status = STATUS_PARSING
    doc.parser_version = "img-1"

    try:
        width, height = _image_size(path)
    except Exception as exc:  # noqa: BLE001
        doc.status = STATUS_FAILED
        doc.fault = SystemFault(
            component="parser",
            code="image_open_failed",
            message="图片无法读取",
            detail=f"{type(exc).__name__}: {exc}",
            remedy="确认图片未损坏；支持 JPG / JPEG / PNG。",
        ).as_dict()
        return doc

    budget = check_image_budget(width, height, limits)

    if budget:
        doc.status = STATUS_FAILED
        doc.fault = budget.as_dict()
        return doc

    doc.meta.update({
        "width": width,
        "height": height,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "original_name": path.name,
    })

    record = PageRecord(
        page_index=1,
        page_type=PAGE_TYPE_IMAGE,
        width=width,
        height=height,
        image_name=path.name,
    )

    if not enable_ocr:
        doc.status = STATUS_FAILED
        doc.fault = SystemFault(
            component="parser",
            code="ocr_disabled",
            message="图片需要 OCR 才能入库，但 OCR 已关闭",
            detail=path.name,
            remedy="在高级设置中开启 OCR 后重新上传。",
        ).as_dict()
        return doc

    from ocr_engine import assess_quality, recognize_image

    ocr_page = recognize_image(path)
    record.ocr_used = True

    if not ocr_page.ok:
        doc.pages.append(record)
        doc.status = STATUS_FAILED
        doc.fault = SystemFault(
            component="parser",
            code="ocr_failed",
            message="图片文字识别失败",
            detail=ocr_page.fault.message if ocr_page.fault else "",
            remedy="确认图片清晰度与方向；模糊或强反光图片建议重拍。",
            context={"image": path.name},
        ).as_dict()
        return doc

    for block in ocr_page.blocks:
        record.add_text(
            block.text,
            CONTENT_IMAGE_OCR,
            EXTRACT_OCR,
            bbox=block.bbox,
            ocr_confidence=block.confidence,
            meta={"source": "image_ocr"},
        )

    quality = assess_quality(ocr_page)
    record.ocr_quality = quality

    if quality["level"] == "low":
        record.warnings.append(f"识别质量偏低：{quality.get('detail') or '请人工核对'}")
    elif quality["level"] == "failed":
        record.warnings.append("未识别到文字")

    doc.ocr_engine = ocr_page.engine
    doc.ocr_version = ocr_page.engine_version
    doc.ocr_languages = ["zh-Hans", "en-US"]
    doc.pages.append(record)

    if progress:
        progress(1.0, f"识别完成，共 {record.char_count} 字")

    return finalize_status(doc)


def self_test() -> None:
    from page_model import PageRecord

    image = PageRecord(page_index=1, page_type=PAGE_TYPE_IMAGE)
    assert image.citation_label("报价单.png", block_order=3) == "〔报价单.png·OCR区域3〕"
    assert image.citation_label("报价单.png") == "〔报价单.png·OCR区域1〕"

    print("image_parser self_test ok")


if __name__ == "__main__":
    import sys

    if "--self-test" in sys.argv:
        self_test()
