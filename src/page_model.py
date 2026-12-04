"""统一的页面 / 文字块模型。

为什么需要它
------------
改造前，PDF 的“页”、PPT 的“幻灯片”、图片的“识别区域”各走各的数据结构，
导致三件事很难做对：

1. **引用定位**：证据只说“第 3 页”，图片和 PPT 无法落到具体张/区域；
2. **状态可见**：解析失败、OCR 低质量、部分页失败混在一个 “ok/失败” 里；
3. **切块边界**：跨页盲目拼接会把不同幻灯片、不同图片的文字粘成一个 Chunk，
   检索命中后无法回溯，评审 4A.3 明确禁止。

这里用一套 PageRecord / PageBlock 把三种输入统一，字段与评审 4A.3 建议的
文档元数据一一对应（file_type / page_type / page_index / block_id / bbox /
content_type / extraction_method / ocr_confidence / index_version / status）。
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

# ==========================================================
# 一、枚举值（用字符串常量，便于直接写进 Qdrant payload 与 JSON）
# ==========================================================

FILE_PDF = "pdf"
FILE_DOCX = "docx"
FILE_PPTX = "pptx"
FILE_PPT = "ppt"
FILE_IMAGE = "image"

SUPPORTED_EXTENSIONS = {
    ".pdf": FILE_PDF,
    ".docx": FILE_DOCX,
    ".pptx": FILE_PPTX,
    ".ppt": FILE_PPT,
    ".jpg": FILE_IMAGE,
    ".jpeg": FILE_IMAGE,
    ".png": FILE_IMAGE,
}

FILE_TYPE_LABELS = {
    FILE_PDF: "PDF",
    FILE_DOCX: "Word",
    FILE_PPTX: "PPTX",
    FILE_PPT: "PPT",
    FILE_IMAGE: "图片",
}

# 页类型：物理页 / 幻灯片 / 图片 / Word 分节
#
# DOCX 没有物理页概念，硬把字符数换算成“第 N 页”会给出错误页码
# （同一份文件在不同 Word 版本里分页都不一样）。所以单独用“节”，
# 引用时写“第 N 节”，宁可粗一点，也不报一个假的页码。
PAGE_TYPE_PDF = "pdf_page"
PAGE_TYPE_SLIDE = "slide"
PAGE_TYPE_IMAGE = "image"
PAGE_TYPE_DOCX = "docx_section"

PAGE_TYPE_LABELS = {
    PAGE_TYPE_PDF: "页",
    PAGE_TYPE_SLIDE: "张",
    PAGE_TYPE_IMAGE: "图",
    PAGE_TYPE_DOCX: "节",
}

# 块内容类型
CONTENT_TEXT = "text"
CONTENT_TITLE = "title"
CONTENT_TABLE = "table"
CONTENT_NOTE = "note"          # PPT 备注，默认不参与正文，标记来源
CONTENT_SHAPE = "shape"        # PPT 形状/文本框里的字
CONTENT_IMAGE_OCR = "image_ocr"  # 图片或幻灯片内截图经 OCR 得到的文字

CONTENT_TYPE_LABELS = {
    CONTENT_TEXT: "正文",
    CONTENT_TITLE: "标题",
    CONTENT_TABLE: "表格",
    CONTENT_NOTE: "备注",
    CONTENT_SHAPE: "图形文字",
    CONTENT_IMAGE_OCR: "图片识别",
}

# 抽取方式：原生文本 / OCR / 两者混合 / 格式转换后抽取
EXTRACT_NATIVE = "native"
EXTRACT_OCR = "ocr"
EXTRACT_CONVERTED = "converted"

EXTRACTION_LABELS = {
    EXTRACT_NATIVE: "原生文本",
    EXTRACT_OCR: "OCR 识别",
    EXTRACT_CONVERTED: "格式转换",
}

# 文档处理状态机（FR-OCR-07）
STATUS_UPLOADED = "uploaded"
STATUS_PARSING = "parsing"
STATUS_OCR = "ocr"
STATUS_INDEXING = "indexing"
STATUS_INDEXED = "indexed"
STATUS_PARTIAL = "partial"
STATUS_FAILED = "failed"

STATUS_ORDER = [
    STATUS_UPLOADED,
    STATUS_PARSING,
    STATUS_OCR,
    STATUS_INDEXING,
    STATUS_INDEXED,
]

STATUS_LABELS = {
    STATUS_UPLOADED: "待处理",
    STATUS_PARSING: "解析中",
    STATUS_OCR: "识别中",
    STATUS_INDEXING: "索引中",
    STATUS_INDEXED: "已就绪",
    STATUS_PARTIAL: "部分就绪",
    STATUS_FAILED: "失败",
    # 兼容历史记录里的旧值
    "registered": "待处理",
    "processing": "处理中",
    "ready": "已就绪",
    "error": "失败",
}

# 状态颜色语义（与 UI token 对应）
STATUS_TONES = {
    STATUS_UPLOADED: "muted",
    STATUS_PARSING: "info",
    STATUS_OCR: "info",
    STATUS_INDEXING: "info",
    STATUS_INDEXED: "success",
    STATUS_PARTIAL: "warning",
    STATUS_FAILED: "danger",
}


# ==========================================================
# 二、数据结构
# ==========================================================


@dataclass
class PageBlock:
    """一页 / 一张幻灯片 / 一张图片里的一个连续文字块。

    bbox 用归一化坐标 (x, y, w, h)，原点左上。原生文本解析通常拿不到精确
    bbox，此时为 None——**不要伪造**一个 (0,0,1,1) 让下游误以为有定位信息。
    """

    text: str
    content_type: str = CONTENT_TEXT
    extraction_method: str = EXTRACT_NATIVE
    bbox: tuple[float, float, float, float] | None = None
    ocr_confidence: float | None = None
    order: int = 0
    block_id: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.text = (self.text or "").strip()
        self.bbox = clamp_bbox(self.bbox)
        if not self.block_id:
            digest = hashlib.sha1(
                f"{self.order}|{self.content_type}|{self.text[:80]}".encode("utf-8")
            ).hexdigest()[:8]
            self.block_id = f"b{digest}"

    @property
    def char_count(self) -> int:
        return len(self.text)

    @property
    def is_ocr(self) -> bool:
        return self.extraction_method == EXTRACT_OCR

    def as_dict(self) -> dict:
        return {
            "block_id": self.block_id,
            "text": self.text,
            "content_type": self.content_type,
            "content_type_label": CONTENT_TYPE_LABELS.get(self.content_type, self.content_type),
            "extraction_method": self.extraction_method,
            "bbox": list(self.bbox) if self.bbox else None,
            "ocr_confidence": self.ocr_confidence,
            "order": self.order,
            "meta": dict(self.meta),
        }


@dataclass
class PageRecord:
    """一页 / 一张幻灯片 / 一张图片。"""

    page_index: int                       # 1-based，与物理页/幻灯片序号一致
    page_type: str = PAGE_TYPE_PDF
    blocks: list[PageBlock] = field(default_factory=list)
    width: int = 0
    height: int = 0
    ocr_used: bool = False
    ocr_quality: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    # 图片类文档的原始文件名（用于“图片文件·OCR区域N”引用）
    image_name: str = ""
    # 页级附加信息：是否含备注、幻灯片内图片数、渲染文件路径等
    meta: dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n".join(block.text for block in self.blocks if block.text)

    @property
    def char_count(self) -> int:
        return sum(block.char_count for block in self.blocks)

    @property
    def is_empty(self) -> bool:
        return self.char_count == 0

    def add_block(self, block: PageBlock) -> None:
        block.order = len(self.blocks) + 1
        self.blocks.append(block)

    def add_text(
        self,
        text: str,
        content_type: str = CONTENT_TEXT,
        extraction_method: str = EXTRACT_NATIVE,
        bbox: tuple[float, float, float, float] | None = None,
        ocr_confidence: float | None = None,
        meta: dict | None = None,
    ) -> PageBlock | None:
        text = (text or "").strip()
        if not text:
            return None
        block = PageBlock(
            text=text,
            content_type=content_type,
            extraction_method=extraction_method,
            bbox=bbox,
            ocr_confidence=ocr_confidence,
            meta=meta or {},
        )
        self.add_block(block)
        return block

    def page_type_label(self) -> str:
        return PAGE_TYPE_LABELS.get(self.page_type, "页")

    def citation_label(self, document_name: str = "", block_order: int | None = None, block_orders: list[int] | None = None) -> str:
        """按评审 4A.2 的统一引用格式生成标签。

        · PDF  → 〔文件名·PDF第3页〕
        · PPT  → 〔文件名·演示文稿·第3张〕
        · 图片 → 〔文件名·OCR区域2〕；覆盖多块时写区间〔…·OCR区域1-4〕
        · DOCX → 〔文件名·第3节〕
        """

        name = document_name or "文档"

        if self.page_type == PAGE_TYPE_SLIDE:
            return f"〔{name}·演示文稿·第{self.page_index}张〕"

        if self.page_type == PAGE_TYPE_IMAGE:
            orders = sorted(block_orders or ([] if not block_order else [block_order]))

            if len(orders) >= 2 and orders[-1] > orders[0]:
                return f"〔{name}·OCR区域{orders[0]}-{orders[-1]}〕"

            region = orders[0] if orders else (block_order or self.page_index)
            return f"〔{name}·OCR区域{region}〕"

        if self.page_type == PAGE_TYPE_DOCX:
            return f"〔{name}·第{self.page_index}节〕"

        return f"〔{name}·PDF第{self.page_index}页〕"

    def as_dict(self) -> dict:
        return {
            "page_index": self.page_index,
            "page_type": self.page_type,
            "page_type_label": self.page_type_label(),
            "width": self.width,
            "height": self.height,
            "ocr_used": self.ocr_used,
            "ocr_quality": dict(self.ocr_quality),
            "warnings": list(self.warnings),
            "meta": dict(self.meta),
            "char_count": self.char_count,
            "blocks": [block.as_dict() for block in self.blocks],
        }

    # ------------------------------------------------------
    # 页内切块
    # ------------------------------------------------------

    def to_chunks(
        self,
        document_id: str = "",
        max_chars: int = 800,
        min_chars: int = 60,
        include_notes: bool = False,
    ) -> list[dict]:
        """把本页切成若干 Chunk。

        三条硬规则（评审 4A.3）：

        1. **只在页内切**：绝不跨页/跨幻灯片/跨图片拼接，否则引用无法回溯；
        2. **保留顺序**：标题在前、正文在后，表格单独成块；
        3. **保留映射**：每个 Chunk 记录它来自哪些 block_id，OCR 校正后
           旧 Chunk 可据此精确失效。
        """

        usable = [
            block for block in self.blocks
            if block.text and (include_notes or block.content_type != CONTENT_NOTE)
        ]

        if not usable:
            return []

        # 表格与备注都单独成块：
        # · 表格被拆开就失去“字段—数值”的对应关系；
        # · 备注（PPT 讲稿）混进正文会让宣传性表述被当成正式承诺，
        #   评审 4A.4 明确禁止这一点。
        _STANDALONE = {CONTENT_TABLE, CONTENT_NOTE}
        chunks: list[dict] = []
        buffer: list[PageBlock] = []
        buffer_len = 0

        def flush() -> None:
            nonlocal buffer, buffer_len
            if not buffer:
                return
            text = "\n".join(block.text for block in buffer).strip()
            if text:
                chunks.append(self._chunk_payload(text, buffer, document_id))
            buffer = []
            buffer_len = 0

        for block in usable:
            if block.content_type in _STANDALONE:
                flush()
                for piece in _split_long_text(block.text, max_chars):
                    chunks.append(self._chunk_payload(piece, [block], document_id))
                continue

            # 单个块本身超过 max_chars：PDF/OCR 经常把整段甚至整页吐成一个块，
            # 直接入库会生成两三千字的 Chunk —— 向量被稀释，检索命中率明显下降。
            # 这里按句切开，块 id 仍指向同一个 block，引用不会因此失真。
            if block.char_count > max_chars:
                flush()
                for piece in _split_long_text(block.text, max_chars):
                    chunks.append(self._chunk_payload(piece, [block], document_id))
                continue

            if buffer_len + block.char_count > max_chars and buffer:
                flush()

            buffer.append(block)
            buffer_len += block.char_count

        flush()

        # 太短的尾块并入前一块，避免产生“只有半句话”的检索噪音。
        #
        # 但表格块与备注块绝不能并：
        # · 一个三行的报价表本身就不足 60 字，并进去会让“设备型号—数量”
        #   这类字段对应关系跟着上一段正文混在一起（实测踩到）；
        # · 备注并进正文，就违反了评审“备注不能与正文混淆”的要求。
        _MERGE_EXEMPT = {CONTENT_TABLE, CONTENT_NOTE}
        if (
            len(chunks) >= 2
            and len(chunks[-1]["text"]) < min_chars
            and not (_MERGE_EXEMPT & set(chunks[-1].get("content_types", [])))
        ):
            tail = chunks.pop()
            chunks[-1]["text"] = f"{chunks[-1]['text']}\n{tail['text']}".strip()
            chunks[-1]["block_ids"].extend(tail["block_ids"])
            chunks[-1]["content_types"] = sorted(
                set(chunks[-1]["content_types"]) | set(tail["content_types"])
            )

        for chunk in chunks:
            chunk["char_count"] = len(chunk["text"])

        return chunks

    def _chunk_payload(self, text: str, blocks: list[PageBlock], document_id: str) -> dict:
        ocr_blocks = sum(1 for block in blocks if block.is_ocr)
        confidences = [b.ocr_confidence for b in blocks if b.ocr_confidence is not None]

        return {
            "text": text,
            "document_id": document_id,
            "page_index": self.page_index,
            "page_type": self.page_type,
            "block_ids": [block.block_id for block in blocks],
            # 图片类文档靠块序号做“OCR区域N”的定位锚点
            "block_order": blocks[0].order if blocks else None,
            # 一个 Chunk 常常覆盖多个区域（整张报价单合成一块检索效果更好），
            # 引用要能说明“覆盖了哪几块”，而不是假装只有一个区域
            "block_orders": [block.order for block in blocks],
            "content_types": sorted({block.content_type for block in blocks}),
            # 只要混入了 OCR 内容就标 ocr，便于后续按来源筛「这一条是否靠识别得来」
            "extraction_method": EXTRACT_OCR if ocr_blocks else EXTRACT_NATIVE,
            "ocr_block_ratio": round(ocr_blocks / len(blocks), 3) if blocks else 0.0,
            "ocr_confidence": round(sum(confidences) / len(confidences), 3) if confidences else None,
            "bbox": list(blocks[0].bbox) if blocks and blocks[0].bbox else None,
        }


@dataclass
class ParsedDocument:
    """一次解析的完整结果，对应一个上传文件。"""

    document_id: str
    document_name: str
    file_type: str
    knowledge_base_id: str = ""
    pages: list[PageRecord] = field(default_factory=list)
    status: str = STATUS_PARSING
    warnings: list[str] = field(default_factory=list)
    failed_pages: list[dict] = field(default_factory=list)
    parser_version: str = ""
    ocr_engine: str = ""
    ocr_version: str = ""
    ocr_languages: list[str] = field(default_factory=list)
    source_hash: str = ""
    elapsed_seconds: float | None = None
    fault: dict | None = None
    meta: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status in (STATUS_INDEXED, STATUS_PARTIAL)

    @property
    def total_chars(self) -> int:
        return sum(page.char_count for page in self.pages)

    @property
    def ocr_page_count(self) -> int:
        return sum(1 for page in self.pages if page.ocr_used)

    @property
    def empty_page_count(self) -> int:
        return sum(1 for page in self.pages if page.is_empty)

    def chunk_count(self, **kwargs) -> int:
        return sum(len(page.to_chunks(document_id=self.document_id, **kwargs)) for page in self.pages)

    def all_chunks(self, index_version: int = 1, max_chars: int = 800, include_notes: bool = False) -> list[dict]:
        """展开为可入库的 Chunk 列表，并补齐 payload 需要的字段。"""

        result: list[dict] = []

        for page in self.pages:
            for chunk in page.to_chunks(
                document_id=self.document_id,
                max_chars=max_chars,
                include_notes=include_notes,
            ):
                chunk.update({
                    "knowledge_base_id": self.knowledge_base_id,
                    "document_name": self.document_name,
                    "file_type": self.file_type,
                    "page_label": f"{page.page_type_label()}{page.page_index}",
                    "citation_label": page.citation_label(
                        self.document_name,
                        block_order=chunk.get("block_order"),
                        block_orders=chunk.get("block_orders"),
                    ),
                    "parser_version": self.parser_version,
                    "ocr_engine": self.ocr_engine,
                    "ocr_version": self.ocr_version,
                    "index_version": index_version,
                    "page_type": page.page_type,
                })
                result.append(chunk)

        for index, chunk in enumerate(result):
            chunk["chunk_index"] = index
            chunk["chunk_number"] = index

        return result

    def stats(self) -> dict:
        return {
            "page_count": len(self.pages),
            "total_chars": self.total_chars,
            "ocr_page_count": self.ocr_page_count,
            "empty_page_count": self.empty_page_count,
            "failed_page_count": len(self.failed_pages),
            "chunk_count": self.chunk_count(),
            "file_type": self.file_type,
            "file_type_label": FILE_TYPE_LABELS.get(self.file_type, self.file_type),
        }

    def as_dict(self) -> dict:
        return {
            "document_id": self.document_id,
            "document_name": self.document_name,
            "file_type": self.file_type,
            "knowledge_base_id": self.knowledge_base_id,
            "status": self.status,
            "status_label": STATUS_LABELS.get(self.status, self.status),
            "warnings": list(self.warnings),
            "failed_pages": list(self.failed_pages),
            "parser_version": self.parser_version,
            "ocr_engine": self.ocr_engine,
            "ocr_version": self.ocr_version,
            "ocr_languages": list(self.ocr_languages),
            "fault": self.fault,
            "stats": self.stats(),
            "pages": [page.as_dict() for page in self.pages],
        }


# ==========================================================
# 三、工具函数
# ==========================================================


def file_type_for(filename: str) -> str | None:
    from pathlib import Path

    return SUPPORTED_EXTENSIONS.get(Path(filename).suffix.lower())


def citation_label(document_name: str, page_index: int, page_type: str = PAGE_TYPE_PDF) -> str:
    """不构造 PageRecord 时也能生成同样的引用标签。"""

    return PageRecord(page_index=page_index, page_type=page_type).citation_label(document_name)


# 句末标点：切超长块时优先在这些位置断开，避免把一句话劈成两半
_SENTENCE_END = "。！？；!?;\n"


def _split_long_text(text: str, max_chars: int) -> list[str]:
    """把超长文本按句切成若干段，每段尽量不超过 max_chars。

    两级策略：
    1. 先按句末标点分句，再贪心装箱；
    2. 单句仍然超长（OCR 整段没标点是常态）就硬切，宁可断开也不能超限。
    """

    text = (text or "").strip()

    if not text:
        return []

    if len(text) <= max_chars:
        return [text]

    sentences = [item for item in re.split(r"(?<=[。！？；!?;\n])", text) if item.strip()]

    pieces: list[str] = []
    buffer = ""

    for sentence in sentences:

        if len(sentence) > max_chars:
            if buffer.strip():
                pieces.append(buffer.strip())
                buffer = ""
            for start in range(0, len(sentence), max_chars):
                pieces.append(sentence[start:start + max_chars].strip())
            continue

        if len(buffer) + len(sentence) > max_chars and buffer.strip():
            pieces.append(buffer.strip())
            buffer = ""

        buffer += sentence

    if buffer.strip():
        pieces.append(buffer.strip())

    return [item for item in pieces if item]


def clamp_bbox(
    bbox: tuple[float, float, float, float] | None,
) -> tuple[float, float, float, float] | None:
    """把 `(x, y, w, h)` 归一化坐标夹到页内。

    为什么要单独做一次夹取
    ---------------------
    真实 PPT/PDF 里形状画出页面边界很常见（母版留白、旋转文本框），
    不夹取会得到 `x + w > 1` 的框，前端按比例定位会跑到画布外面。
    更糟的是不同解析器各自决定要不要夹，跨格式引用就对不齐了 ——
    统一在数据模型入口做，只此一处。

    约定：**四元组是 (x, y, w, h)，不是 (x0, y0, x1, y1)**。
    曾经因为这条没写清楚，测试按 (x0,y0,x1,y1) 断言，把
    `(0.05, 0.2041, 0.7382, 0.175)` 读成 `y1 < y0`，误判成缺陷。
    """

    if not bbox:
        return None

    try:
        x, y, w, h = (float(value) for value in bbox)
    except (TypeError, ValueError):
        return None

    if w <= 0 or h <= 0:
        return None

    x = min(max(x, 0.0), 1.0)
    y = min(max(y, 0.0), 1.0)
    w = min(w, 1.0 - x)
    h = min(h, 1.0 - y)

    if w <= 0 or h <= 0:
        return None

    return (round(x, 4), round(y, 4), round(w, 4), round(h, 4))


def normalize_text(text: str) -> str:
    """轻量清洗：合并多余空白与重复标点，但**不删除**可能承载语义的符号。

    注意不要在这里做“去页眉页脚”之类激进处理——那属于 text_cleaner 的职责，
    放在解析层会让 OCR 页与原生页的清洗口径不一致。
    """

    text = re.sub(r"[ \t\u3000]+", " ", text or "")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def table_to_text(rows: list[list[str]], header: bool = True) -> str:
    """把表格渲染成便于检索的文本视图，保留行列对应关系。

    用 `列名：值` 的成对写法，而不是简单的空格拼接——后者会让
    “投标总报价 103086.57 万元” 这类关键数值在检索时失去字段锚点。
    """

    rows = [[str(cell or "").strip() for cell in row] for row in rows if row]
    rows = [row for row in rows if any(row)]

    if not rows:
        return ""

    if not header or len(rows) < 2:
        return "\n".join(" | ".join(cell for cell in row if cell) for row in rows)

    head = rows[0]
    lines: list[str] = [" | ".join(head)]

    for row in rows[1:]:
        pairs = [
            f"{head[i]}：{row[i]}"
            for i in range(min(len(head), len(row)))
            if head[i] and row[i]
        ]
        lines.append("；".join(pairs) if pairs else " | ".join(row))

    return "\n".join(lines)


def self_test() -> None:
    # 引用格式（评审 4A.2）
    assert PageRecord(page_index=3, page_type=PAGE_TYPE_PDF).citation_label("报价表.pdf") == "〔报价表.pdf·PDF第3页〕"
    assert PageRecord(page_index=2, page_type=PAGE_TYPE_SLIDE).citation_label("方案.pptx") == "〔方案.pptx·演示文稿·第2张〕"
    assert PageRecord(page_index=5, page_type=PAGE_TYPE_IMAGE).citation_label("截图.png") == "〔截图.png·OCR区域5〕"

    # 页内切块不跨页
    page = PageRecord(page_index=1)
    page.add_text("投标总报价：103086.57 万元", CONTENT_TEXT)
    page.add_text("设备型号 | 数量\nGW155 | 12", CONTENT_TABLE)

    chunks = page.to_chunks(document_id="D1")
    assert len(chunks) == 2, chunks
    assert chunks[1]["content_types"] == [CONTENT_TABLE]
    assert all(c["page_index"] == 1 for c in chunks)
    assert all(c["document_id"] == "D1" for c in chunks)

    # 表格与正文不能混在一个 Chunk 里
    assert "GW155" not in chunks[0]["text"]

    # 备注默认不参与切块
    page2 = PageRecord(page_index=2, page_type=PAGE_TYPE_SLIDE)
    page2.add_text("技术方案正文", CONTENT_TEXT)
    page2.add_text("讲稿：这里要多讲两分钟", CONTENT_NOTE, meta={"is_note": True})
    assert len(page2.to_chunks()) == 1
    assert len(page2.to_chunks(include_notes=True)) == 2
    assert "讲稿" not in page2.to_chunks()[0]["text"]

    # 空块被丢弃，不会产生 0 字 Chunk
    page3 = PageRecord(page_index=3)
    page3.add_text("   ")
    assert page3.to_chunks() == []

    # OCR 置信度缺失不伪造
    page4 = PageRecord(page_index=4)
    page4.add_text("识别文字", CONTENT_IMAGE_OCR, EXTRACT_OCR)
    assert page4.to_chunks()[0]["ocr_confidence"] is None

    # 文件类型识别
    assert file_type_for("a.PPTX") == FILE_PPTX
    assert file_type_for("b.jpeg") == FILE_IMAGE
    assert file_type_for("c.doc") is None

    # 表格文本视图保留字段对应
    view = table_to_text([["投标人", "报价"], ["甲公司", "103086.57 万元"]])
    assert "投标人：甲公司" in view and "报价：103086.57 万元" in view

    print("page_model self_test ok")


if __name__ == "__main__":
    import sys

    if "--self-test" in sys.argv:
        self_test()
    else:
        print(STATUS_LABELS)
