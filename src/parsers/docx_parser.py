"""DOCX 解析：段落/标题/表格 → 统一页面模型。

DOCX 没有物理页，这里按字符数切“节”，引用写“第 N 节”。宁可粒度粗一点，
也不伪造一个在不同 Word 版本里都不一样的页码。
"""

from __future__ import annotations

from pathlib import Path

from error_taxonomy import SystemFault
from page_model import (
    CONTENT_TABLE,
    CONTENT_TEXT,
    CONTENT_TITLE,
    EXTRACT_NATIVE,
    PAGE_TYPE_DOCX,
    PageRecord,
    ParsedDocument,
    STATUS_FAILED,
    STATUS_PARSING,
    normalize_text,
    table_to_text,
)

# 一节的目标字符数。取 3000 是为了让一个“节”大致对应 2~3 个打印页，
# 既不会一节过长导致引用定位太粗，也不会碎成一堆只有两句话的节。
SECTION_CHARS = 3000


def _is_heading(paragraph) -> bool:
    style = (getattr(paragraph.style, "name", "") or "")

    if style.startswith("Heading") or style.startswith("标题"):
        # “标题 1”“Heading 2”都算；但“标题”样式有时也用于普通强调文本
        return True

    return False


def parse_docx(
    path: Path,
    doc: ParsedDocument,
    limits=None,
    progress=None,
) -> ParsedDocument:
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    from parsers.base import DEFAULT_LIMITS, finalize_status

    limits = limits or DEFAULT_LIMITS
    doc.status = STATUS_PARSING
    doc.parser_version = "python-docx"

    try:
        document = Document(str(path))
    except Exception as exc:  # noqa: BLE001
        doc.status = STATUS_FAILED
        doc.fault = SystemFault(
            component="parser",
            code="docx_open_failed",
            message="Word 文档无法打开",
            detail=f"{type(exc).__name__}: {exc}",
            remedy="用 Word / WPS 重新另存为 .docx 后再上传；加密文档需先解除密码。",
        ).as_dict()
        return doc

    # 按正文顺序遍历段落与表格：直接 iteration 只给段落，
    # 会丢掉表格位置，导致“表格前后文”错位。
    body = document.element.body
    record = PageRecord(page_index=1, page_type=PAGE_TYPE_DOCX)
    section_chars = 0

    def flush_section() -> None:
        nonlocal record, section_chars
        if record.blocks:
            doc.pages.append(record)
        record = PageRecord(page_index=len(doc.pages) + 1, page_type=PAGE_TYPE_DOCX)
        section_chars = 0

    for child in body.iterchildren():
        if child.tag.endswith("}p"):
            paragraph = Paragraph(child, document)
            text = normalize_text(paragraph.text)

            if not text:
                continue

            content_type = CONTENT_TITLE if _is_heading(paragraph) else CONTENT_TEXT
            record.add_text(text, content_type, EXTRACT_NATIVE)
            section_chars += len(text)

        elif child.tag.endswith("}tbl"):
            table = Table(child, document)
            rows = [
                [cell.text.strip() for cell in row.cells]
                for row in table.rows
            ]
            view = table_to_text(rows)

            if view:
                record.add_text(view, CONTENT_TABLE, EXTRACT_NATIVE)
                section_chars += len(view)

        if section_chars >= SECTION_CHARS:
            flush_section()
            if progress:
                progress(min(0.95, len(doc.pages) * SECTION_CHARS / max(1, SECTION_CHARS * 2)), f"已解析 {len(doc.pages)} 节")

    if record.blocks:
        doc.pages.append(record)

    if progress:
        progress(1.0, f"解析完成，共 {len(doc.pages)} 节")

    return finalize_status(doc)


def self_test() -> None:
    from page_model import PageRecord

    section = PageRecord(page_index=2, page_type=PAGE_TYPE_DOCX)
    assert section.citation_label("规范.docx") == "〔规范.docx·第2节〕"

    print("docx_parser self_test ok")


if __name__ == "__main__":
    import sys

    if "--self-test" in sys.argv:
        self_test()
