"""PDF 解析：原生文本优先，扫描页按需 OCR（FR-OCR-03）。

三条关键规则
------------
1. **页码必须是物理 PDF 页**，不做任何“重新编号”；
2. **原生文本与 OCR 结果去重**，避免同一句话入库两遍；
3. **逐页决策**：只有文本极少或整页是图的页才 OCR，避免对 200 页文档
   无脑跑 OCR（那会把 16GB 机器拖死，评审 4A.5 专门提醒过）。
"""

from __future__ import annotations

import re
from pathlib import Path

from error_taxonomy import SystemFault
from page_model import (
    CONTENT_TABLE,
    CONTENT_TEXT,
    EXTRACT_NATIVE,
    EXTRACT_OCR,
    PAGE_TYPE_PDF,
    PageRecord,
    ParsedDocument,
    STATUS_FAILED,
    STATUS_PARSING,
    normalize_text,
    table_to_text,
)

# 原生字符数低于此值，认为该页基本没有可读文本
_SCAN_CHAR_THRESHOLD = 50

# 低于此值且整页有图 → 直接判定扫描页
_NEAR_EMPTY_THRESHOLD = 12

# OCR 渲染分辨率：200dpi 在中英文混排与表格上已经够用，
# 再高只是线性增加内存与耗时（300dpi 大约慢 1.8 倍）
_OCR_DPI = 200


def _norm(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", text or "").lower()


def _similar(left: str, right: str) -> bool:
    """判断两行是否重复。

    用“归一化后互相包含 + 长度比”而不是编辑距离，够快且对
    “OCR 多认出一个标点”“原生文本断行不同”这类差异鲁棒。
    """

    a, b = _norm(left), _norm(right)

    if not a or not b:
        return False

    if a == b:
        return True

    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)

    if len(shorter) >= 6 and shorter in longer:
        return True

    return False


def _page_has_image(page) -> bool:
    try:
        return bool(page.get_images(full=True))
    except Exception:  # noqa: BLE001 - 图片探测失败不影响主流程
        return False


def _needs_ocr(native_chars: int, has_image: bool) -> tuple[bool, str]:
    """返回 (是否需要 OCR, 判定理由)。理由会写进页面 warnings，便于解释。"""

    if native_chars == 0:
        return True, "本页没有可提取文本，按扫描页处理"

    if native_chars < _NEAR_EMPTY_THRESHOLD and has_image:
        return True, f"本页仅 {native_chars} 字且含整页图片，疑似扫描页"

    if native_chars < _SCAN_CHAR_THRESHOLD and has_image:
        return True, f"本页文本较少（{native_chars} 字）且含图片，尝试 OCR 补充"

    return False, ""


def _extract_tables(page) -> list[list[list[str]]]:
    """尽力提取表格结构（P1）。pymupdf 版本不支持时静默跳过。"""

    try:
        found = page.find_tables()
    except Exception:  # noqa: BLE001 - 表格识别是增强项，失败不影响正文
        return []

    tables: list[list[list[str]]] = []

    for table in getattr(found, "tables", []) or []:
        try:
            data = table.extract()
        except Exception:  # noqa: BLE001
            continue

        cleaned = [[str(cell or "").strip() for cell in row] for row in data if row]

        if len(cleaned) >= 2 and any(any(cell for cell in row) for row in cleaned):
            tables.append(cleaned)

    return tables


def _render_page_png(page, target: Path, dpi: int = _OCR_DPI) -> Path:
    """把一页渲染成 PNG 落到磁盘，返回路径。

    这里刻意不用 `pixmap.save()`：MuPDF 的 save 在目标文件已存在时走的是
    “先删旧文件、再写新文件”，一旦删除失败就抛
    `FzErrorSystem: cannot remove file ...`。触发条件很现实：

    · 上一轮 OCR 留下的同名中间图（work_dir 按 document_id 命名，会复用）；
    · Windows 上图片正被杀毒/索引服务占用，删除被拒（跨平台必踩）。

    换成 `tobytes()` + 普通文件覆盖写，只做截断不做删除，三端行为一致。
    """

    pixmap = page.get_pixmap(dpi=dpi)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(pixmap.tobytes("png"))
    return target


def _ocr_page(page, page_index: int, work_dir: Path):
    """渲染 + OCR 单页。返回 (OcrPage, 渲染文件路径)。"""

    from ocr_engine import recognize_image

    image_path = _render_page_png(page, work_dir / f"page_{page_index:04d}.png")
    return recognize_image(image_path), image_path


def parse_pdf(
    path: Path,
    doc: ParsedDocument,
    include_notes: bool = False,
    enable_ocr: bool = True,
    limits=None,
    progress=None,
) -> ParsedDocument:
    import pymupdf

    from parsers.base import DEFAULT_LIMITS, check_page_budget, finalize_status

    limits = limits or DEFAULT_LIMITS
    doc.status = STATUS_PARSING

    try:
        version = ".".join(str(part) for part in pymupdf.version[:3])
    except Exception:  # noqa: BLE001 - 版本号只用于元数据，取不到不影响解析
        version = "unknown"

    doc.parser_version = f"pymupdf-{version}"

    try:
        pdf = pymupdf.open(path)
    except Exception as exc:  # noqa: BLE001
        doc.status = STATUS_FAILED
        doc.fault = SystemFault(
            component="parser",
            code="pdf_open_failed",
            message="PDF 无法打开",
            detail=f"{type(exc).__name__}: {exc}",
            remedy="确认文件未损坏、未加密；必要时重新导出 PDF。",
        ).as_dict()
        return doc

    with pdf:
        if getattr(pdf, "needs_pass", False):
            doc.status = STATUS_FAILED
            doc.fault = SystemFault(
                component="parser",
                code="pdf_encrypted",
                message="PDF 已加密，需要密码才能解析",
                remedy="先在阅读器中解除密码保护，再上传。",
            ).as_dict()
            return doc

        budget = check_page_budget(pdf.page_count, limits)

        if budget:
            doc.status = STATUS_FAILED
            doc.fault = budget.as_dict()
            return doc

        work_dir = Path(path).resolve().parent.parent / ".tmp" / "ocr" / doc.document_id
        total_pages = pdf.page_count

        for index in range(total_pages):
            page_index = index + 1

            try:
                page = pdf.load_page(index)
            except Exception as exc:  # noqa: BLE001
                doc.failed_pages.append({"page_index": page_index, "reason": f"页面加载失败：{exc}"})
                continue

            rect = page.rect
            record = PageRecord(
                page_index=page_index,
                page_type=PAGE_TYPE_PDF,
                width=int(rect.width),
                height=int(rect.height),
            )

            native_chars = 0

            # ---- 1. 原生文本块（带 bbox）----
            try:
                blocks = page.get_text("blocks") or []
            except Exception as exc:  # noqa: BLE001
                blocks = []
                record.warnings.append(f"原生文本提取失败：{exc}")

            temp_path = Path(path)
            width = max(rect.width, 1.0)
            height = max(rect.height, 1.0)

            for block in blocks:
                # pymupdf 的 blocks 元素为 (x0, y0, x1, y1, text, block_no, block_type)
                if len(block) < 7 or block[6] != 0:
                    continue

                x0, y0, x1, y1, text = block[0], block[1], block[2], block[3], block[4]
                text = normalize_text(str(text))

                if not text:
                    continue

                bbox = (
                    round(max(0.0, x0 / width), 4),
                    round(max(0.0, y0 / height), 4),
                    round(max(0.0, (x1 - x0) / width), 4),
                    round(max(0.0, (y1 - y0) / height), 4),
                )

                record.add_text(text, CONTENT_TEXT, EXTRACT_NATIVE, bbox=bbox)
                native_chars += len(text)

            # ---- 2. 表格（结构视图单独成块）----
            for table in _extract_tables(page):
                view = table_to_text(table)

                if view:
                    record.add_text(view, CONTENT_TABLE, EXTRACT_NATIVE)

            # ---- 3. 扫描页判定与 OCR ----
            has_image = _page_has_image(page)
            needs, reason = _needs_ocr(native_chars, has_image)

            if needs and not enable_ocr:
                record.warnings.append(f"{reason}，但 OCR 已被关闭，本页可能不完整")
            elif needs:
                ocr_page, image_path = _ocr_page(page, page_index, work_dir)

                if not ocr_page.ok:
                    record.warnings.append(
                        f"{reason}；OCR 失败：{ocr_page.fault.message if ocr_page.fault else '未知原因'}"
                    )
                    doc.failed_pages.append({
                        "page_index": page_index,
                        "reason": ocr_page.fault.message if ocr_page.fault else "OCR 失败",
                    })
                else:
                    record.ocr_used = True
                    record.ocr_quality = {"source": "page_render", "image": str(image_path)}

                    native_lines = [block.text for block in record.blocks]
                    added = 0
                    skipped = 0

                    for ocr_block in ocr_page.blocks:
                        # 与原生文本去重：原生文本更可信（不是识别出来的）
                        if any(_similar(ocr_block.text, line) for line in native_lines):
                            skipped += 1
                            continue

                        record.add_text(
                            ocr_block.text,
                            CONTENT_TEXT,
                            EXTRACT_OCR,
                            bbox=ocr_block.bbox,
                            ocr_confidence=ocr_block.confidence,
                        )
                        added += 1

                    if skipped:
                        record.warnings.append(
                            f"{reason}；OCR 新增 {added} 行，去重 {skipped} 行"
                        )
                    elif added == 0 and native_chars > 0:
                        record.warnings.append(f"{reason}；OCR 未补充到新内容")

            if record.is_empty:
                doc.failed_pages.append({"page_index": page_index, "reason": "本页未提取到任何文字"})

            doc.pages.append(record)

            if progress and (page_index % 5 == 0 or page_index == total_pages):
                progress(page_index / total_pages, f"解析第 {page_index}/{total_pages} 页")

    return finalize_status(doc)


def self_test() -> None:
    from page_model import PageRecord

    # 去重：断行/标点差异应判为重复
    assert _similar("投标总报价：103086.57 万元", "投标总报价 103086.57万元")
    assert _similar("交货期为120日历天。", "交货期为120日历天")
    assert not _similar("交货期为120日历天", "质保期为五年")

    # 扫描页判定
    assert _needs_ocr(0, True)[0] is True
    assert _needs_ocr(5, True)[0] is True
    assert _needs_ocr(5, False)[0] is False
    assert _needs_ocr(300, True)[0] is False
    assert _needs_ocr(300, False)[0] is False

    # 引用标签
    record = PageRecord(page_index=7, page_type=PAGE_TYPE_PDF)
    assert record.citation_label("招标文件.pdf") == "〔招标文件.pdf·PDF第7页〕"

    print("pdf_parser self_test ok")


if __name__ == "__main__":
    import sys

    if "--self-test" in sys.argv:
        self_test()
