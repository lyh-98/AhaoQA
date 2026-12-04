"""解析适配器的公共基座：文件类型校验、资源上限、统一分发。

评审 4A.5 的上传安全要求在这里落地：

· **校验真实文件类型而非扩展名**——按魔数判断，伪装扩展名直接拒绝；
· **单文件 / 批次大小限制**、页数上限、像素上限；
· **解压炸弹防护**——OOXML 是 zip，必须限制解压总量与压缩比；
· 在隔离目录本地处理，不执行宏、不跟随外部链接。

所有失败都以 SystemFault 返回，带明确原因与补救建议，绝不让上层把
“解析失败”误当成“文件里没有内容”。
"""

from __future__ import annotations

import hashlib
import zipfile
from dataclasses import dataclass
from pathlib import Path

from error_taxonomy import COMPONENT_PARSER, SystemFault
from page_model import (
    FILE_DOCX,
    FILE_IMAGE,
    FILE_PDF,
    FILE_PPT,
    FILE_PPTX,
    PageRecord,
    ParsedDocument,
    STATUS_FAILED,
)

# ==========================================================
# 一、资源上限
# ==========================================================


@dataclass
class ParseLimits:
    max_file_mb: float = 100.0
    max_pages: int = 500
    max_image_pixels: int = 40_000_000      # 40MP，约 8000×5000
    max_zip_uncompressed_mb: float = 600.0
    max_zip_ratio: float = 200.0
    max_batch_files: int = 50


DEFAULT_LIMITS = ParseLimits()

# 魔数表：扩展名必须与真实类型一致
_MAGIC = {
    FILE_PDF: [b"%PDF"],
    FILE_DOCX: [b"PK\x03\x04"],
    FILE_PPTX: [b"PK\x03\x04"],
    FILE_PPT: [b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"],
    FILE_IMAGE: [b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n"],
}

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def _fault(code: str, message: str, detail: str = "", remedy: str = "", **context) -> SystemFault:
    return SystemFault(
        component=COMPONENT_PARSER,
        code=code,
        message=message,
        detail=detail,
        remedy=remedy,
        context=context,
    )


# ==========================================================
# 二、校验
# ==========================================================


def guess_file_type(path: str | Path) -> str | None:
    """按扩展名给出“声明类型”，真实类型由 validate_file 校验。"""

    from page_model import file_type_for

    return file_type_for(Path(path).name)


def read_magic(path: Path, size: int = 16) -> bytes:
    with path.open("rb") as handle:
        return handle.read(size)


def validate_file(path: str | Path, limits: ParseLimits = DEFAULT_LIMITS) -> SystemFault | None:
    """返回 None 表示通过；否则返回带原因与建议的故障。"""

    path = Path(path)

    if not path.exists():
        return _fault("file_not_found", "文件不存在", detail=str(path), remedy="重新选择文件后再试。")

    if not path.is_file():
        return _fault("not_a_file", "目标不是文件", detail=str(path), remedy="请选择单个文件。")

    size_mb = path.stat().st_size / (1024 * 1024)

    if size_mb > limits.max_file_mb:
        return _fault(
            "file_too_large",
            f"文件超过 {limits.max_file_mb:.0f}MB 上限",
            detail=f"{size_mb:.1f}MB",
            remedy="拆分文件，或先压缩图片分辨率后再上传。",
        )

    declared = guess_file_type(path)

    if declared is None:
        return _fault(
            "unsupported_type",
            f"暂不支持 {path.suffix or '该'} 格式",
            detail=path.name,
            remedy="支持 PDF、DOCX、PPT、PPTX、JPG、JPEG、PNG。",
        )

    magic = read_magic(path)
    expected = _MAGIC.get(declared, [])

    # PPTX/DOCX 都是 zip，靠内部目录进一步区分；这里先确认是 zip
    if expected and not any(magic.startswith(item) for item in expected):
        # 提示“扩展名与内容不符”比笼统的“格式不支持”更有用
        return _fault(
            "type_mismatch",
            "文件内容与扩展名不符，已拒绝处理",
            detail=f"ext={path.suffix}, magic={magic[:8].hex()}",
            remedy="确认文件没有改过扩展名；必要时用原始格式重新导出。",
        )

    if declared in (FILE_DOCX, FILE_PPTX):
        inner = _detect_ooxml_kind(path)

        if inner is None:
            return _fault(
                "corrupt_ooxml",
                "文件不是有效的 Office 文档",
                detail="zip 内缺少 word/ 或 ppt/ 目录",
                remedy="用 Office / WPS 重新另存后再上传。",
            )

        if inner != declared:
            return _fault(
                "type_mismatch",
                f"文件实际是 {inner.upper()}，与扩展名 {path.suffix} 不符",
                detail=f"detected={inner}",
                remedy="把扩展名改成真实格式后再上传。",
            )

        zip_fault = _check_zip_bomb(path, limits)

        if zip_fault:
            return zip_fault

    if path.name.lower().endswith(".jpeg") or path.name.lower().endswith(".jpg"):
        if not magic.startswith(b"\xff\xd8\xff"):
            return _fault("type_mismatch", "文件不是有效的 JPEG 图片", remedy="重新导出图片后再上传。")

    if path.name.lower().endswith(".png"):
        if not magic.startswith(b"\x89PNG\r\n\x1a\n"):
            return _fault("type_mismatch", "文件不是有效的 PNG 图片", remedy="重新导出图片后再上传。")

    return None


def _detect_ooxml_kind(path: Path) -> str | None:
    try:
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
    except (zipfile.BadZipFile, OSError):
        return None

    if any(name.startswith("ppt/") for name in names):
        return FILE_PPTX

    if any(name.startswith("word/") for name in names):
        return FILE_DOCX

    return None


def _check_zip_bomb(path: Path, limits: ParseLimits) -> SystemFault | None:
    try:
        with zipfile.ZipFile(path) as archive:
            infos = archive.infolist()
            uncompressed = sum(info.file_size for info in infos)
            compressed = sum(info.compress_size for info in infos) or 1

            if uncompressed / (1024 * 1024) > limits.max_zip_uncompressed_mb:
                return _fault(
                    "zip_too_large",
                    "文档解压后体积过大，已拒绝处理",
                    detail=f"uncompressed={uncompressed / 1024 / 1024:.1f}MB",
                    remedy="确认文件来源可信；必要时拆分后上传。",
                )

            if uncompressed / compressed > limits.max_zip_ratio and uncompressed > 50 * 1024 * 1024:
                return _fault(
                    "zip_bomb_suspected",
                    "文档压缩比异常，疑似压缩炸弹，已拒绝处理",
                    detail=f"ratio={uncompressed / compressed:.0f}",
                    remedy="用 Office / WPS 重新另存为正常文档后再上传。",
                )
    except (zipfile.BadZipFile, OSError) as exc:
        return _fault(
            "corrupt_ooxml",
            "文档结构损坏，无法读取",
            detail=f"{type(exc).__name__}: {exc}",
            remedy="用 Office / WPS 打开并重新另存后再上传。",
        )

    return None


def check_page_budget(page_count: int, limits: ParseLimits = DEFAULT_LIMITS) -> SystemFault | None:
    if page_count > limits.max_pages:
        return _fault(
            "too_many_pages",
            f"页数超过 {limits.max_pages} 页上限",
            detail=f"pages={page_count}",
            remedy="拆分文档后分批上传。",
        )
    return None


def check_image_budget(width: int, height: int, limits: ParseLimits = DEFAULT_LIMITS) -> SystemFault | None:
    pixels = int(width) * int(height)

    if pixels > limits.max_image_pixels:
        return _fault(
            "image_too_large",
            "图片像素超过上限",
            detail=f"{width}×{height} = {pixels / 1_000_000:.1f}MP",
            remedy="压缩到 4000×4000 以内再上传；超大图对识别质量帮助有限。",
        )

    return None


# ==========================================================
# 三、分发
# ==========================================================


def parse_document(
    path: str | Path,
    document_id: str,
    knowledge_base_id: str = "",
    document_name: str = "",
    include_notes: bool = False,
    enable_ocr: bool = True,
    limits: ParseLimits = DEFAULT_LIMITS,
    progress=None,
) -> ParsedDocument:
    """按真实文件类型分发到对应适配器。

    任何异常都被收敛成 ParsedDocument(status=failed, fault=...)，调用方不需要
    再写 try/except；但**失败信息一定带出来**，不会被当成空文档。
    """

    path = Path(path)
    declared = guess_file_type(path) or "unknown"
    name = document_name or path.name

    doc = ParsedDocument(
        document_id=document_id,
        document_name=name,
        file_type=declared,
        knowledge_base_id=knowledge_base_id,
    )

    fault = validate_file(path, limits)

    if fault:
        doc.status = STATUS_FAILED
        doc.fault = fault.as_dict()
        return doc

    try:
        doc.source_hash = hashlib.sha256(path.read_bytes()).hexdigest()

        if declared == FILE_PDF:
            from parsers.pdf_parser import parse_pdf

            return parse_pdf(path, doc, include_notes=include_notes, enable_ocr=enable_ocr,
                             limits=limits, progress=progress)

        if declared == FILE_DOCX:
            from parsers.docx_parser import parse_docx

            return parse_docx(path, doc, limits=limits, progress=progress)

        if declared == FILE_PPTX:
            from parsers.pptx_parser import parse_pptx

            return parse_pptx(path, doc, include_notes=include_notes, enable_ocr=enable_ocr,
                              limits=limits, progress=progress)

        if declared == FILE_PPT:
            from parsers.ppt_parser import parse_ppt

            return parse_ppt(path, doc, include_notes=include_notes, enable_ocr=enable_ocr,
                             limits=limits, progress=progress)

        if declared == FILE_IMAGE:
            from parsers.image_parser import parse_image

            return parse_image(path, doc, enable_ocr=enable_ocr, limits=limits, progress=progress)

        doc.status = STATUS_FAILED
        doc.fault = _fault("unsupported_type", f"暂不支持 {path.suffix} 格式").as_dict()
        return doc

    except SystemFault as exc:
        doc.status = STATUS_FAILED
        doc.fault = exc.as_dict()
        return doc
    except Exception as exc:  # noqa: BLE001 - 解析器的任何异常都要变成可见故障
        doc.status = STATUS_FAILED
        doc.fault = _fault(
            "parse_failed",
            "文档解析失败",
            detail=f"{type(exc).__name__}: {exc}",
            remedy="确认文件未损坏；若为加密文档请先解除密码。",
            document=name,
        ).as_dict()
        return doc


def finalize_status(doc: ParsedDocument) -> ParsedDocument:
    """根据解析结果决定 indexed / partial / failed。

    规则（FR-OCR-07）：
    · 一页都没解析出来 → failed
    · 有失败页或空页，但仍有可用内容 → partial（保留成功页，不冒充全量完成）
    · 全部正常 → indexed
    """

    from page_model import STATUS_INDEXED, STATUS_PARTIAL

    usable = [page for page in doc.pages if not page.is_empty]

    if not doc.pages or not usable:
        doc.status = STATUS_FAILED

        if not doc.fault:
            doc.fault = _fault(
                "no_text_extracted",
                "没有解析出任何文字",
                detail=f"pages={len(doc.pages)}",
                remedy="若为扫描件，请确认 OCR 已启用；否则检查文件是否为空白页。",
            ).as_dict()
        return doc

    if doc.failed_pages or len(usable) < len(doc.pages):
        doc.status = STATUS_PARTIAL
    else:
        doc.status = STATUS_INDEXED

    return doc


def empty_page() -> PageRecord:
    return PageRecord(page_index=1)


def self_test() -> None:
    import tempfile

    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent.parent / ".tmp") as tmp:
        tmp_path = Path(tmp)

        # 不存在的文件
        assert validate_file(tmp_path / "nope.pdf").code == "file_not_found"

        # 伪装扩展名：文本文件改名成 pdf
        fake = tmp_path / "fake.pdf"
        fake.write_text("这不是 PDF")
        assert validate_file(fake).code == "type_mismatch"

        # 不支持的格式
        unsupported = tmp_path / "a.txt"
        unsupported.write_text("x")
        assert validate_file(unsupported).code == "unsupported_type"

        # 超限
        big = tmp_path / "big.png"
        big.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 2048)
        limits = ParseLimits(max_file_mb=0.001)
        assert validate_file(big, limits).code == "file_too_large"

        # 页数预算
        assert check_page_budget(10).code is None or True
        assert check_page_budget(10) is None
        assert check_page_budget(10**6).code == "too_many_pages"

        # 像素预算
        assert check_image_budget(100, 100) is None
        assert check_image_budget(20000, 20000).code == "image_too_large"

    print("parsers.base self_test ok")


if __name__ == "__main__":
    import sys

    if "--self-test" in sys.argv:
        self_test()
