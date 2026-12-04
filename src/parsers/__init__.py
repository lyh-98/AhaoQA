"""解析适配器包。

每个适配器负责把一种输入格式转换成统一的 `ParsedDocument`（页 → 块）。
普通问答链路不直接依赖任何解析库或 OCR；识别只在入库阶段发生。
"""

from __future__ import annotations

from parsers.base import (  # noqa: F401
    DEFAULT_LIMITS,
    ParseLimits,
    check_image_budget,
    check_page_budget,
    finalize_status,
    guess_file_type,
    parse_document,
    validate_file,
)

__all__ = [
    "DEFAULT_LIMITS",
    "ParseLimits",
    "check_image_budget",
    "check_page_budget",
    "finalize_status",
    "guess_file_type",
    "parse_document",
    "validate_file",
]
