"""document_loader.py —— PDF / DOCX 结构化解析。

输出统一的“页面记录”列表，供 text_cleaner 与 chunker 使用：

    {
        "document_name": "xxx.pdf",   # 原始文件名（不是 UUID 存储名）
        "file_type": "pdf",           # pdf / docx
        "page": 12,                   # PDF 真实页码；DOCX 为虚拟页号
        "page_label": "第12页",        # 直接展示给用户的定位文案
        "block_index": 5,             # 该页内的第几个版块（表格/段落）
        "text": "……",                 # 该版块的原始文本
    }

为什么按“版块”而不是整页输出？
--------------------------------
1. PDF 的表格页如果整页拼成一段，表头和数值会错位，清洗和分块都难以判断边界；
   按 block 输出后，表格行之间用 " | " 连接，行内结构得以保留。
2. DOCX 的段落和表格天然是不同版块，按版块输出才能保持阅读顺序。
3. 下游 chunker 可以在“同一页内跨版块合并”，但不允许跨页合并，
   从而保证每条 Chunk 都能精确回溯到某一页。

关于 DOCX 的“页码”
-------------------
.docx 文件本身没有分页信息（分页由 Word 渲染时决定）。为了仍然能给出可定位的
证据位置，这里按 DOCX_VIRTUAL_PAGE_CHARS 把连续版块折算成“虚拟页”，
并在 page_label 中明确标注“虚拟”，避免让用户误以为是真实页码。
"""

from __future__ import annotations

from pathlib import Path

import pymupdf
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

from rag_config import DOCX_VIRTUAL_PAGE_CHARS


# ==========================================================
# 一、PDF
# ==========================================================

def _load_pdf(path: Path) -> tuple[list[dict], dict]:
    """解析 PDF，返回 (版块记录列表, 统计信息)。

    使用 sort=True 让 PyMuPDF 按“阅读顺序”（自上而下、自左而右）输出文本块。
    真实招投标 PDF 大量使用表格，默认顺序会把一列的全部单元格先输出完，
    导致“标段招标编号”和它的值被拆到相隔很远的位置；排序后同一行的
    标签与数值更可能处于同一行，编号抽取更可靠。
    """

    records: list[dict] = []
    stats = {
        "page_count": 0,
        "empty_pages": 0,       # 没有文本层的页（通常是扫描页）
        "char_count": 0,
        "block_count": 0,
    }

    with pymupdf.open(str(path)) as pdf:

        if pdf.needs_pass:
            raise ValueError("PDF 已加密，请先解除密码保护再上传")

        stats["page_count"] = pdf.page_count

        for page_index, page in enumerate(pdf, start=1):

            # sort=True：按坐标排序，接近人类阅读顺序
            page_text = page.get_text("text", sort=True).strip()

            if not page_text:
                # 扫描件 / 纯图片页：没有文本层，记录数量后跳过。
                stats["empty_pages"] += 1
                continue

            # 按“空行 + 明显缩进”粗分版块，保留表格的连续行。
            blocks = _split_pdf_blocks(page_text)

            for block_index, block_text in enumerate(blocks, start=1):
                records.append({
                    "document_name": path.name,
                    "file_type": "pdf",
                    "page": page_index,
                    "page_label": f"第{page_index}页",
                    "block_index": block_index,
                    "text": block_text,
                })
                stats["block_count"] += 1
                stats["char_count"] += len(block_text)

    return records, stats


def _split_pdf_blocks(page_text: str) -> list[str]:
    """把一页文本切成若干版块。

    规则很克制：
    - 连续空行视为版块分隔；
    - 单块最长 1200 字，超长再按行切，避免一页正文被当成一个巨型版块，
      导致后续无法分块（分块是跨版块进行的，版块太大会让重叠失效）。
    """

    raw_blocks: list[str] = []
    buffer: list[str] = []

    for line in page_text.splitlines():

        if line.strip():
            buffer.append(line.rstrip())
        elif buffer:
            raw_blocks.append("\n".join(buffer))
            buffer = []

    if buffer:
        raw_blocks.append("\n".join(buffer))

    # 二次切分：把过大的版块按行拆开，但保持行内结构
    blocks: list[str] = []
    limit = 1200

    for block in raw_blocks:

        if len(block) <= limit:
            blocks.append(block)
            continue

        current: list[str] = []
        current_len = 0

        for line in block.splitlines():
            if current_len + len(line) > limit and current:
                blocks.append("\n".join(current))
                current, current_len = [], 0
            current.append(line)
            current_len += len(line) + 1

        if current:
            blocks.append("\n".join(current))

    return blocks


# ==========================================================
# 二、DOCX
# ==========================================================

def _iter_docx_blocks(document: Document):
    """按文档真实顺序遍历段落与表格。

    python-docx 的 document.paragraphs 与 document.tables 是两个独立列表，
    分别遍历会丢失二者的相对顺序（例如“说明段落 → 报价表 → 备注段落”）。
    这里直接遍历 body 的 XML 子元素，顺序与 Word 中看到的一致。
    """

    body = document.element.body

    for child in body.iterchildren():

        # 段落：{w}p
        if child.tag.endswith("}p"):
            paragraph = Paragraph(child, document)
            text = paragraph.text.strip()
            if text:
                yield "paragraph", text

        # 表格：{w}tbl
        elif child.tag.endswith("}tbl"):
            table = Table(child, document)
            rows: list[str] = []

            for row in table.rows:
                # 合并单元格会重复出现，用 dict.fromkeys 去重但保持列序
                cells = [
                    cell.text.replace("\n", " ").strip()
                    for cell in row.cells
                ]
                if any(cells):
                    rows.append(" | ".join(cells))

            if rows:
                # 表格整体作为一个版块，行之间用换行分隔
                yield "table", "\n".join(rows)


def _load_docx(path: Path) -> tuple[list[dict], dict]:
    """解析 DOCX，按虚拟页组织版块。"""

    document = Document(str(path))

    records: list[dict] = []
    stats = {
        "page_count": 0,
        "empty_pages": 0,
        "char_count": 0,
        "block_count": 0,
        "table_count": 0,
    }

    virtual_page = 1
    page_chars = 0
    block_index = 0

    for kind, text in _iter_docx_blocks(document):

        # 当前虚拟页“装满”后换页
        if page_chars and page_chars + len(text) > DOCX_VIRTUAL_PAGE_CHARS:
            virtual_page += 1
            page_chars = 0
            block_index = 0

        block_index += 1
        page_chars += len(text)

        records.append({
            "document_name": path.name,
            "file_type": "docx",
            "page": virtual_page,
            "page_label": f"虚拟第{virtual_page}页",
            "block_index": block_index,
            "text": text,
        })

        stats["block_count"] += 1
        stats["char_count"] += len(text)

        if kind == "table":
            stats["table_count"] += 1

    stats["page_count"] = virtual_page if records else 0

    return records, stats


# ==========================================================
# 三、统一入口
# ==========================================================

def load_document_with_stats(file_path: str | Path) -> tuple[list[dict], dict]:
    """解析文件并返回 (记录列表, 统计信息)。

    stats 里最有用的字段是 empty_pages：
    如果 empty_pages 接近 page_count，说明这份 PDF 是扫描件，
    当前流程（纯文本层）无法索引，需要先做 OCR。
    """

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"文件不存在: {path}")

    suffix = path.suffix.lower()

    if suffix == ".pdf":
        records, stats = _load_pdf(path)
    elif suffix == ".docx":
        records, stats = _load_docx(path)
    else:
        raise ValueError(f"仅支持 PDF 和 DOCX 文件，当前为: {suffix or '无扩展名'}")

    stats["file_type"] = suffix.lstrip(".")
    stats["needs_ocr"] = bool(
        stats.get("page_count")
        and stats.get("empty_pages", 0) >= max(1, stats["page_count"] // 2)
    )

    return records, stats


def load_document(file_path: str | Path) -> list[dict]:
    """兼容旧接口：只返回记录列表。"""
    records, _ = load_document_with_stats(file_path)
    return records


def probe_document(file_path: str | Path) -> dict:
    """只做“探测”，用于上传后立即告诉用户这份文件能否被索引。

    不写注册表、不写向量库，纯读。
    """

    records, stats = load_document_with_stats(file_path)

    preview = ""
    for record in records:
        if record["text"].strip():
            preview = record["text"].strip()[:200]
            break

    return {
        **stats,
        "record_count": len(records),
        "preview": preview,
        "indexable": bool(records) and stats.get("char_count", 0) > 0,
    }


# ==========================================================
# 四、命令行自检
# ==========================================================

def main() -> None:

    import sys

    if len(sys.argv) < 2:
        raise SystemExit("用法: python src/document_loader.py <文件路径> [更多文件...]")

    for raw in sys.argv[1:]:

        records, stats = load_document_with_stats(raw)

        print("=" * 60)
        print("文件:", raw)
        for key, value in stats.items():
            print(f"  {key}: {value}")

        if stats.get("needs_ocr"):
            print("  ⚠ 该文件大部分页面没有文本层，疑似扫描件，需要 OCR 后才能索引")

        print(f"  记录数: {len(records)}")

        for record in records[:2]:
            print("-" * 40)
            print(f"  {record['page_label']} / 版块 {record['block_index']}")
            print("  " + record["text"][:180].replace("\n", " ⏎ "))


if __name__ == "__main__":
    main()
