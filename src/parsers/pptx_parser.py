"""PPTX 解析：纯标准库（zipfile + ElementTree）。

为什么不用 python-pptx
-----------------------
1. 评审 FR-OCR-01 要求“保留幻灯片序号、**文本块位置和顺序**”。python-pptx
   能拿到形状，但按形状取 bbox 仍要自己算 EMU 归一化，收益不大；
2. 本项目在受限环境里安装第三方包会被沙箱拦截（实测），而 PPTX 本质就是
   zip + XML，用标准库解析零依赖、零风险；
3. 我们需要的不只是文字，还有“这块字来自哪个形状 / 是不是标题 / 是不是备注”，
   直接读 XML 反而更清楚。

覆盖范围
--------
· 文本框、标题占位符、形状内文字（含组合形状递归）
· 表格（转成保留字段对应的文本视图）
· 幻灯片内嵌图片 → OCR（FR-OCR-05）
· 备注页（FR-OCR-09，默认不索引，需要时按备注来源单独标记）
· 每页/每张按 EMU 归一化为 bbox，引用可落到“第 N 张”

不承诺
------
· 复杂 SmartArt / 图表 / 嵌入对象的完整还原（评审也明确不承诺）；
· 版式母版里的装饰性文字（不属于内容）。
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from error_taxonomy import SystemFault
from page_model import (
    CONTENT_IMAGE_OCR,
    CONTENT_NOTE,
    CONTENT_SHAPE,
    CONTENT_TABLE,
    CONTENT_TITLE,
    CONTENT_TEXT,
    EXTRACT_NATIVE,
    EXTRACT_OCR,
    PAGE_TYPE_SLIDE,
    PageRecord,
    ParsedDocument,
    STATUS_FAILED,
    STATUS_PARSING,
    normalize_text,
    table_to_text,
)

NS_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
NS_P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
NS_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"

_EMU_PER_INCH = 914400

# 单个形状里的文字超过这个长度才当成“正文块”，否则可能是页码/水印
_MIN_SHAPE_CHARS = 1

_TITLE_PH_TYPES = {"title", "ctrTitle"}


# ==========================================================
# 一、OOXML 基础读取
# ==========================================================


def _read_xml(archive: zipfile.ZipFile, name: str) -> ET.Element | None:
    try:
        return ET.fromstring(archive.read(name))
    except (KeyError, ET.ParseError):
        return None


def _read_rels(archive: zipfile.ZipFile, part: str) -> dict[str, tuple[str, str]]:
    """读取某个 part 的关系表，返回 {rId: (target, type)}。"""

    rels_name = f"{part.rsplit('/', 1)[0]}/_rels/{part.rsplit('/', 1)[-1]}.rels"
    root = _read_xml(archive, rels_name)

    if root is None:
        return {}

    result: dict[str, tuple[str, str]] = {}

    for rel in root:
        rel_id = rel.get("Id")
        target = rel.get("Target", "")
        rel_type = rel.get("Type", "")

        if not rel_id:
            continue

        # Target 是相对 part 所在目录的路径
        base = part.rsplit("/", 1)[0]
        normalized = _normalize_part_path(f"{base}/{target}")
        result[rel_id] = (normalized, rel_type)

    return result


def _normalize_part_path(path: str) -> str:
    parts: list[str] = []

    for segment in path.split("/"):
        if segment in ("", "."):
            continue
        if segment == "..":
            if parts:
                parts.pop()
            continue
        parts.append(segment)

    return "/".join(parts)


def _slide_order(archive: zipfile.ZipFile) -> list[str]:
    """按 presentation.xml 的 sldIdLst 顺序返回 slide part 名。

    不能直接按 slide1.xml、slide2.xml 排序——用户拖动过顺序后，
    文件编号与放映顺序会不一致。
    """

    presentation = _read_xml(archive, "ppt/presentation.xml")
    rels = _read_rels(archive, "ppt/presentation.xml")
    ordered: list[str] = []

    if presentation is not None:
        id_list = presentation.find(f"{NS_P}sldIdLst")

        if id_list is not None:
            for slide_id in id_list.findall(f"{NS_P}sldId"):
                rel_id = slide_id.get(f"{NS_R}id")
                target = rels.get(rel_id or "", ("", ""))[0]

                if target and target in archive.namelist():
                    ordered.append(target)

    if ordered:
        return ordered

    # 兜底：按文件名数字排序
    slides = [name for name in archive.namelist() if name.startswith("ppt/slides/slide") and name.endswith(".xml")]

    def _num(name: str) -> int:
        digits = "".join(ch for ch in name.rsplit("/", 1)[-1] if ch.isdigit())
        return int(digits or 0)

    return sorted(slides, key=_num)


def _slide_size(archive: zipfile.ZipFile) -> tuple[int, int]:
    presentation = _read_xml(archive, "ppt/presentation.xml")

    if presentation is None:
        return 12192000, 6858000  # 16:9 默认值

    size = presentation.find(f"{NS_P}sldSz")

    if size is None:
        return 12192000, 6858000

    return int(size.get("cx") or 12192000), int(size.get("cy") or 6858000)


# ==========================================================
# 二、形状解析
# ==========================================================


def _shape_bbox(element: ET.Element, slide_w: int, slide_h: int) -> tuple[float, float, float, float] | None:
    """从 p:spPr/a:xfrm 取出归一化 bbox。取不到就返回 None（不伪造坐标）。"""

    xfrm = element.find(f"{NS_P}spPr/{NS_A}xfrm")

    if xfrm is None:
        # 表格等 graphicFrame 的变换直接挂在 p:xfrm 下
        xfrm = element.find(f"{NS_P}xfrm")

    if xfrm is None:
        xfrm = element.find(f"{NS_A}xfrm")

    if xfrm is None:
        return None

    off = xfrm.find(f"{NS_A}off")
    ext = xfrm.find(f"{NS_A}ext")

    if off is None or ext is None:
        return None

    try:
        x = int(off.get("x") or 0)
        y = int(off.get("y") or 0)
        cx = int(ext.get("cx") or 0)
        cy = int(ext.get("cy") or 0)
    except (TypeError, ValueError):
        return None

    if slide_w <= 0 or slide_h <= 0 or cx <= 0 or cy <= 0:
        return None

    return (
        round(min(max(x / slide_w, 0.0), 1.0), 4),
        round(min(max(y / slide_h, 0.0), 1.0), 4),
        round(min(cx / slide_w, 1.0), 4),
        round(min(cy / slide_h, 1.0), 4),
    )


def _shape_text(shape: ET.Element) -> str:
    """提取形状内的全部段落文本，保留段内顺序。"""

    body = shape.find(f"{NS_P}txBody")

    if body is None:
        return ""

    lines: list[str] = []

    for para in body.findall(f"{NS_A}p"):
        # a:r 是普通文本run，a:fld 是域（页码、日期），两者都取 a:t
        text = "".join(node.text or "" for node in para.iter(f"{NS_A}t"))

        if text.strip():
            lines.append(text.strip())

    return "\n".join(lines)


def _is_title(shape: ET.Element) -> bool:
    placeholder = shape.find(f"{NS_P}nvSpPr/{NS_P}nvPr/{NS_P}ph")

    if placeholder is None:
        return False

    return (placeholder.get("type") or "") in _TITLE_PH_TYPES


def _table_rows(frame: ET.Element) -> list[list[str]]:
    table = frame.find(f".//{NS_A}tbl")

    if table is None:
        return []

    rows: list[list[str]] = []

    for row in table.findall(f"{NS_A}tr"):
        cells: list[str] = []

        for cell in row.findall(f"{NS_A}tc"):
            text = "".join(node.text or "" for node in cell.iter(f"{NS_A}t"))
            cells.append(text.strip())

        if any(cells):
            rows.append(cells)

    return rows


def _picture_embed(pic: ET.Element) -> str | None:
    blip_fill = pic.find(f"{NS_P}blipFill")

    if blip_fill is None:
        return None

    blip = blip_fill.find(f"{NS_A}blip")

    if blip is None:
        return None

    return blip.get(f"{NS_R}embed")


def _iter_shapes(container: ET.Element):
    """递归遍历 spTree，产出 (元素, 类型)。

    组合形状（p:grpSp）里的文字同样是内容，不递归会漏。
    组合的坐标是相对父组合的，这里不换算——bbox 只用于“大致定位”，
    精确到像素的定位由后续校正功能承担。
    """

    for child in container:
        tag = child.tag

        if tag == f"{NS_P}sp":
            yield child, "sp"
        elif tag == f"{NS_P}graphicFrame":
            yield child, "frame"
        elif tag == f"{NS_P}pic":
            yield child, "pic"
        elif tag == f"{NS_P}grpSp":
            yield from _iter_shapes(child)


def _notes_text(archive: zipfile.ZipFile, slide_part: str) -> str:
    """读取备注页文字。"""

    rels = _read_rels(archive, slide_part)

    for target, rel_type in rels.values():
        if "notesSlide" not in rel_type:
            continue

        root = _read_xml(archive, target)

        if root is None:
            return ""

        lines = []

        for shape in root.iter(f"{NS_P}sp"):
            text = _shape_text(shape)
            if text:
                lines.append(text)

        # 备注页里有个占位符放的是幻灯片编号，纯数字行直接丢掉
        return "\n".join(line for line in lines if not line.strip().isdigit())

    return ""


# ==========================================================
# 三、主流程
# ==========================================================


def parse_pptx(
    path: Path,
    doc: ParsedDocument,
    include_notes: bool = False,
    enable_ocr: bool = True,
    limits=None,
    progress=None,
) -> ParsedDocument:
    from parsers.base import DEFAULT_LIMITS, check_page_budget, finalize_status

    limits = limits or DEFAULT_LIMITS
    doc.status = STATUS_PARSING
    doc.parser_version = "ooxml-stdlib-1"

    try:
        archive = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as exc:
        doc.status = STATUS_FAILED
        doc.fault = SystemFault(
            component="parser",
            code="pptx_open_failed",
            message="PPTX 无法打开",
            detail=f"{type(exc).__name__}: {exc}",
            remedy="用 PowerPoint / WPS / Keynote 重新另存为 .pptx 后再上传。",
        ).as_dict()
        return doc

    with archive:
        slides = _slide_order(archive)

        budget = check_page_budget(len(slides), limits)

        if budget:
            doc.status = STATUS_FAILED
            doc.fault = budget.as_dict()
            return doc

        slide_w, slide_h = _slide_size(archive)
        doc.meta["slide_size"] = [slide_w, slide_h]
        total = len(slides)

        from ocr_engine import recognize_images

        for index, slide_part in enumerate(slides, start=1):
            record = PageRecord(
                page_index=index,
                page_type=PAGE_TYPE_SLIDE,
                width=slide_w,
                height=slide_h,
            )

            root = _read_xml(archive, slide_part)

            if root is None:
                doc.failed_pages.append({"page_index": index, "reason": "幻灯片 XML 无法解析"})
                doc.pages.append(record)
                continue

            shape_tree = root.find(f"{NS_P}cSld/{NS_P}spTree")

            if shape_tree is None:
                doc.failed_pages.append({"page_index": index, "reason": "幻灯片缺少 spTree"})
                doc.pages.append(record)
                continue

            rels = _read_rels(archive, slide_part)
            # 元素为 (top, left, xml_order, (text, content_type, bbox))
            candidates: list[tuple[float, float, int, tuple]] = []
            pending_images: list[tuple[PageRecord, tuple[float, float, float, float] | None, str]] = []

            for order, (element, kind) in enumerate(_iter_shapes(shape_tree)):
                if kind == "sp":
                    text = _shape_text(element)

                    if len(text) < _MIN_SHAPE_CHARS:
                        continue

                    bbox = _shape_bbox(element, slide_w, slide_h)
                    content_type = CONTENT_TITLE if _is_title(element) else (
                        CONTENT_TEXT if len(text) > 20 else CONTENT_SHAPE
                    )
                    top = bbox[1] if bbox else 1.0
                    left = bbox[0] if bbox else 0.0
                    candidates.append((top, left, order, (text, content_type, bbox)))

                elif kind == "frame":
                    rows = _table_rows(element)

                    if not rows:
                        # 图表/图示等，记录提示但不编造内容
                        record.warnings.append("本页含图表或图示对象，未纳入文本索引")
                        continue

                    view = table_to_text(rows, header=True)

                    if view:
                        bbox = _shape_bbox(element, slide_w, slide_h)
                        top = bbox[1] if bbox else 1.0
                        candidates.append((top, bbox[0] if bbox else 0.0, order, (view, CONTENT_TABLE, bbox)))

                elif kind == "pic":
                    embed = _picture_embed(element)

                    if not embed:
                        continue

                    target = rels.get(embed, ("", ""))[0]

                    if not target or target not in archive.namelist():
                        continue

                    if not any(target.lower().endswith(ext) for ext in (".png", ".jpg", ".jpeg")):
                        continue

                    pending_images.append((record, _shape_bbox(element, slide_w, slide_h), target))

            # 按“从上到下、从左到右”排，比 XML 里的 z 序更接近阅读顺序
            candidates.sort(key=lambda item: (round(item[0], 2), round(item[1], 2), item[2]))

            for _, _, _, payload in candidates:
                text, content_type, bbox = payload
                record.add_text(text, content_type, EXTRACT_NATIVE, bbox=bbox)

            # ---- 幻灯片内图片 OCR ----
            if pending_images and enable_ocr:
                work_dir = Path(path).resolve().parent.parent / ".tmp" / "ocr" / doc.document_id
                work_dir.mkdir(parents=True, exist_ok=True)
                files: list[Path] = []
                metas: list[tuple[PageRecord, tuple[float, float, float, float] | None]] = []

                for slide_no, (target_rec, bbox, target) in enumerate(pending_images):
                    suffix = Path(target).suffix or ".png"
                    out = work_dir / f"slide{index:03d}_img{slide_no}{suffix}"

                    try:
                        out.write_bytes(archive.read(target))
                    except KeyError:
                        continue

                    files.append(out)
                    metas.append((target_rec, bbox))

                if files:
                    ocr_pages = recognize_images([str(f) for f in files])

                    for (target_rec, bbox), ocr_page in zip(metas, ocr_pages):
                        if not ocr_page.ok:
                            target_rec.warnings.append(
                                f"第{index}张内嵌图片识别失败：{ocr_page.fault.message if ocr_page.fault else '未知原因'}"
                            )
                            doc.failed_pages.append({
                                "page_index": index,
                                "reason": f"内嵌图片 OCR 失败：{ocr_page.fault.message if ocr_page.fault else ''}",
                            })
                            continue

                        target_rec.ocr_used = True

                        for block in ocr_page.blocks:
                            # 把图片内坐标映射到幻灯片的绝对坐标，引用才能落到区域
                            if bbox and block.bbox:
                                ox, oy, ow, oh = block.bbox
                                px, py, pw, ph = bbox
                                abs_bbox = (
                                    round(px + ox * pw, 4),
                                    round(py + oy * ph, 4),
                                    round(ow * pw, 4),
                                    round(oh * ph, 4),
                                )
                            else:
                                abs_bbox = bbox

                            target_rec.add_text(
                                block.text,
                                CONTENT_IMAGE_OCR,
                                EXTRACT_OCR,
                                bbox=abs_bbox,
                                ocr_confidence=block.confidence,
                                meta={"source": "slide_image_ocr"},
                            )

            # ---- 备注 ----
            notes = _notes_text(archive, slide_part)

            if notes:
                record.meta["notes_chars"] = len(notes)

                if include_notes:
                    record.add_text(
                        notes,
                        CONTENT_NOTE,
                        EXTRACT_NATIVE,
                        meta={"source": "speaker_notes"},
                    )
                else:
                    record.warnings.append("本页含演讲者备注，默认未纳入索引")

            if record.is_empty:
                doc.failed_pages.append({"page_index": index, "reason": "本页未提取到文字"})

            doc.pages.append(record)

            if progress:
                progress(index / max(total, 1), f"解析第 {index}/{total} 张幻灯片")

    return finalize_status(doc)


def self_test() -> None:
    from page_model import PageRecord

    # 引用格式（评审 4A.2）
    slide = PageRecord(page_index=4, page_type=PAGE_TYPE_SLIDE)
    assert slide.citation_label("技术方案.pptx") == "〔技术方案.pptx·演示文稿·第4张〕"

    # 路径归一化
    assert _normalize_part_path("ppt/slides/../media/a.png") == "ppt/media/a.png"
    assert _normalize_part_path("ppt/\u002e/slides/slide1.xml") == "ppt/slides/slide1.xml"

    print("pptx_parser self_test ok")


if __name__ == "__main__":
    import sys

    if "--self-test" in sys.argv:
        self_test()
