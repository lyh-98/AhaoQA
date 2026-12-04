"""text_cleaner.py —— 招投标文档文本清洗。

真实招标 PDF 的文本层通常很“脏”，本项目针对以下问题做处理：

| 问题 | 例子 | 处理方式 |
|------|------|----------|
| 页眉页脚 | 每页顶部“华电新疆发电有限公司相关招标项目…” | 统计跨页高频行并删除 |
| 纯页码行 | “- 12 -”“第12页 共317页” | 正则删除 |
| 竖排文字 | “招\\n标\\n人” | 合并连续单字行 |
| 排版空格 | “风 力 发 电 机 组” | 去掉中日韩字符之间的空格 |
| 目录点线 | “第一章 招标公告 ....... 2” | 去掉点线与页号，保留标题 |
| PDF 硬换行 | 一句话被切成多行 | 按标点/序号规则合并断行 |
| 分隔线与水印 | “──────”“仅供内部使用” | 正则 + 高频短行删除 |

设计约束
--------
1. 只做“格式清洗”，不改写任何事实性内容（数字、编号、单位一律原样保留）。
2. 每条记录的 page / block_index 元数据必须原样透传，否则证据无法溯源。
3. 返回清洗统计，便于在 UI 上解释“为什么这份文件 Chunk 很少”。
"""

from __future__ import annotations

import math
import re
from collections import Counter

from rag_config import HEADER_MIN_REPEAT, HEADER_REPEAT_RATIO

# ==========================================================
# 一、正则常量
# ==========================================================

# 纯页码行：12 / -12- / — 12 — / 第12页 / 第12页 共317页 / 12/317
PAGE_NUMBER_RE = re.compile(
    r"^\s*(?:[-—–－]\s*)?\d{1,4}\s*(?:[-—–－])?\s*$"
    r"|^\s*第\s*\d{1,4}\s*页(?:\s*[/，,]?\s*共\s*\d{1,4}\s*页)?\s*$"
    r"|^\s*\d{1,4}\s*/\s*\d{1,4}\s*$"
)

# 只有分隔符的行（表格横线、装饰线）
SEPARATOR_RE = re.compile(r"^[\s\-=_*~#·•※★☆◆◇■□▲△]{4,}$")

# 目录点线：标题后跟 3 个以上点/空格，再跟页码。
# 归一化后列之间会变成 " | "，所以正则要允许竖线。
TOC_LEADER_RE = re.compile(r"(?:[.．·…]\s*){3,}(?:\|\s*)?\d{1,4}\s*$")
TOC_LEADER_ONLY_RE = re.compile(r"^[.．·…\s|]{8,}\d{0,4}$")

# 零宽字符与不可见控制符
INVISIBLE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff\u00ad\x00-\x08\x0b\x0c\x0e-\x1f]")

# 中日韩字符之间的空格（PDF 常把每个字单独定位）
CJK_SPACE_RE = re.compile(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])")

# 句末标点：出现在行尾说明这一句写完了，不需要与下一行合并。
# 这里用 chr(34) 拼接英文双引号，避免源码里的引号转义问题。
SENTENCE_END = frozenset(
    "。！？；：!?;:）)】」》”’" + chr(34) + "'"
)

# 新条目的开头：出现这些前缀时，不能把该行并到上一行
LIST_START_RE = re.compile(
    r"^\s*(?:"
    r"[（(]\s*\d{1,3}\s*[）)]"          # （1）
    r"|\d{1,3}\s*[）)]"                 # 1）
    r"|\d{1,3}\s*[.、]"                 # 1. / 1、
    r"|第[一二三四五六七八九十百零〇\d]{1,4}[章节条款项]"   # 第一章
    r"|[一二三四五六七八九十]{1,3}\s*[、.]"                  # 一、
    r"|[①-⑳]"
    r"|[•·※◆■▲△]"
    r"|[（(]\s*[a-zA-Z]\s*[）)]"        # （a）
    r")"
)

# 表格行：清洗时不能与相邻行合并，否则列结构会被破坏
TABLE_ROW_RE = re.compile(r"\s\|\s|\t{1,}")

# 这些字符出现在行尾时，说明该行很可能是一个完整的单元格/数值，
# 与下一行合并会破坏语义（如“小写：103086.57万元” + “总报价”）。
NO_MERGE_TAIL = ("元", "万元", "%", "％", "年", "月", "日", "号", "：", ":")

# 以冒号结尾的行是“字段标签”，应与值分行保留，便于编号抽取
LABEL_LINE_RE = re.compile(r"[：:]\s*$")


# ==========================================================
# 二、基础归一化
# ==========================================================

def normalize_whitespace(text: str) -> str:
    """统一空白字符，但不改变文字内容。"""

    if not text:
        return ""

    # 不可见字符直接删除
    text = INVISIBLE_RE.sub("", text)

    # 全角空格、不换行空格、制表符 → 普通空格
    text = (
        text.replace("\u3000", " ")
        .replace("\xa0", " ")
        .replace("\t", " ")
    )

    # 统一换行符
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    normalized_lines: list[str] = []

    for line in text.split("\n"):

        line = line.strip()

        # 1) PDF 表格列之间通常有 4 个以上空格。
        #    先把它变成显式的 " | " 分隔符，避免下一步把相邻单元格粘在一起。
        line = re.sub(r" {4,}", " | ", line)

        # 2) 去掉中日韩字符之间的单个空格：
        #    "风 力 发 电" → "风力发电"，竖排碎片也会被拼接。
        line = CJK_SPACE_RE.sub("", line)

        # 3) 折叠行内多余空格
        line = re.sub(r" {2,}", " ", line)

        # 4) 规范 " | " 分隔符，去掉行首行尾多余的分隔符
        line = re.sub(r"\s*\|\s*", " | ", line)
        line = re.sub(r"^(\s*\|\s*)+|(\s*\|\s*)+$", "", line)

        normalized_lines.append(line.rstrip())

    # 折叠连续空行
    text = "\n".join(normalized_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def _drop_noise_lines(text: str) -> tuple[str, int, int]:
    """删除页码、分隔线、目录点线等“非内容行”。

    返回 (清洗后文本, 删除行数, 目录行数)。
    目录行数用于判断整页是否只是目录页（目录页对问答无价值，应整页丢弃）。
    """

    kept: list[str] = []
    removed = 0
    toc_lines = 0

    for line in text.split("\n"):

        stripped = line.strip()

        if not stripped:
            kept.append("")
            continue

        if PAGE_NUMBER_RE.match(stripped) or SEPARATOR_RE.match(stripped):
            removed += 1
            continue

        if TOC_LEADER_ONLY_RE.match(stripped):
            removed += 1
            toc_lines += 1
            continue

        # 目录行只去掉点线和页号，保留标题本身（标题有检索价值）
        cleaned = TOC_LEADER_RE.sub("", line).rstrip()

        if cleaned != line:
            removed += 1
            toc_lines += 1
            line = cleaned

        kept.append(line)

    return "\n".join(kept), removed, toc_lines


def _merge_vertical_chars(text: str) -> tuple[str, int]:
    """合并连续的单字行（PDF 竖排标题、封面上的竖排单位名）。

    “招/标/人” 三行会被合并成 “招标人”，否则会生成一堆 1 字碎片，
    既污染 BM25 词表，也让分块产生大量无效 Chunk。
    """

    out: list[str] = []
    buffer: list[str] = []
    merged = 0

    def flush():
        nonlocal merged
        if buffer:
            out.append("".join(buffer))
            if len(buffer) > 1:
                merged += len(buffer) - 1
            buffer.clear()

    for line in text.split("\n"):

        stripped = line.strip()

        # 单个中日韩字符视为竖排碎片
        if len(stripped) == 1 and "\u3400" <= stripped <= "\u9fff":
            buffer.append(stripped)
            continue

        flush()
        out.append(line)

    flush()

    return "\n".join(out), merged


def _merge_broken_lines(text: str) -> tuple[str, int]:
    """合并 PDF 造成的硬换行。

    只在“安全”的情况下合并，宁可少合并，也不能把两条独立条款粘在一起：

    - 上一行没有以句末标点结尾；
    - 当前行不是新条目的开头（1.、（1）、一、第一章…）；
    - 两行都不是表格行；
    - 当前行不以数字/编号开头（避免把金额、编号粘到上一行）；
    - 上一行长度 ≥ 12（太短的可能是标题，应与正文分开）。
    """

    lines = text.split("\n")
    out: list[str] = []
    merged = 0

    for line in lines:

        stripped = line.strip()

        if not stripped:
            out.append("")
            continue

        if not out or not out[-1].strip():
            out.append(line)
            continue

        prev = out[-1].rstrip()
        prev_stripped = prev.strip()

        can_merge = (
            len(prev_stripped) >= 12
            and prev_stripped[-1] not in SENTENCE_END
            and not prev_stripped.endswith(NO_MERGE_TAIL)
            and not LABEL_LINE_RE.search(stripped)
            and not LIST_START_RE.match(stripped)
            and not TABLE_ROW_RE.search(prev_stripped)
            and not TABLE_ROW_RE.search(stripped)
            and not stripped[0].isdigit()
            and not stripped.startswith(("CHDT", "ZB", "招标编号", "项目名称", "标段名称"))
        )

        if can_merge:
            out[-1] = prev + stripped
            merged += 1
        else:
            out.append(line)

    return "\n".join(out), merged


# ==========================================================
# 三、页眉页脚识别
# ==========================================================

def _line_key(line: str) -> str:
    """用于比较“是不是同一行”的归一化：去掉所有空白。"""
    return re.sub(r"\s+", "", line)


def _group_pages(records: list[dict]) -> tuple[dict[tuple, list[dict]], list[tuple]]:
    """按 (文档名, 页码) 把版块记录分组，并保持页的原始顺序。"""

    grouped: dict[tuple, list[dict]] = {}
    order: list[tuple] = []

    for record in records:
        key = (record.get("document_name"), record.get("page"))
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(record)

    return grouped, order


def _page_lines(page_records: list[dict]) -> list[str]:
    """取一页中所有非空行（按版块原始顺序）。"""

    lines: list[str] = []

    for record in page_records:
        for line in (record.get("text") or "").split("\n"):
            if line.strip():
                lines.append(line.strip())

    return lines


def _detect_repeated_lines(records: list[dict]) -> tuple[set[str], set[str]]:
    """统计跨页重复出现的页首/页尾行，返回 (页眉集合, 页脚集合)。

    关键点：必须按“页”统计，而不是按“版块”。
    PDF 一页会被拆成几十个版块，如果按版块取首行，
    统计出来的只是“每个版块的第一行”，完全找不到真正的页眉。

    判定条件：
    1. 同一文本出现在至少 HEADER_MIN_REPEAT 页，且覆盖该文档页数的
       HEADER_REPEAT_RATIO 以上；
    2. 长度 ≥ 8；
    3. 不是“字段行”（含冒号且命中编号/金额等关键词）；
    4. 不是长段落（含 2 个以上句号）。
    """

    grouped, order = _group_pages(records)

    if len(order) < HEADER_MIN_REPEAT:
        return set(), set()

    first_counter: Counter[str] = Counter()
    last_counter: Counter[str] = Counter()

    for key in order:

        lines = _page_lines(grouped[key])

        if not lines:
            continue

        first_counter[_line_key(lines[0])] += 1
        last_counter[_line_key(lines[-1])] += 1

    threshold = max(
        HEADER_MIN_REPEAT,
        math.ceil(len(order) * HEADER_REPEAT_RATIO),
    )

    # 这些关键词说明该行可能是“有效字段行”，不能当页眉删掉
    protected_keywords = (
        "编号", "项目名称", "标段", "金额", "报价", "日期",
        "投标人", "招标人", "合计",
    )

    def is_candidate(key: str, count: int) -> bool:

        if count < threshold or len(key) < 8:
            return False

        # 长段落不是页眉
        if key.count("。") >= 2 or len(key) > 160:
            return False

        # “项目名称：xxx”这种字段行即使重复也不能删
        if "：" in key or ":" in key:
            if any(word in key for word in protected_keywords):
                return False

        return True

    headers = {
        key for key, count in first_counter.items()
        if is_candidate(key, count)
        and last_counter.get(key, 0) < count      # 同时是页尾的不算页眉
    }

    footers = {
        key for key, count in last_counter.items()
        if is_candidate(key, count)
        and key not in headers
        and first_counter.get(key, 0) < count
    }

    return headers, footers


def _strip_page_headers(
    page_records: list[dict],
    headers: set[str],
    footers: set[str],
) -> tuple[int, int]:
    """从一页中删除命中的页眉/页脚行（原地修改 page_records 中的字典）。

    页眉只可能在页面的第一行，页脚只可能在最后一行，因此：
    - 页眉：从前往后找第一个非空行；
    - 页脚：从后往前找最后一个非空行。
    首页的页眉通常是文件标题（含项目名称），保留不删。
    """

    header_hits = 0
    footer_hits = 0

    is_first_page = page_records[0].get("page") == 1

    # ---------- 页眉 ----------
    if not is_first_page:
        for record in page_records:
            lines = (record.get("text") or "").split("\n")
            target = next((i for i, line in enumerate(lines) if line.strip()), None)
            if target is None:
                continue
            if _line_key(lines[target]) in headers:
                lines[target] = ""
                record["text"] = "\n".join(line for line in lines if line.strip())
                header_hits += 1
            break      # 只看第一个非空版块

    # ---------- 页脚 ----------
    for record in reversed(page_records):
        lines = (record.get("text") or "").split("\n")
        target = next((i for i in range(len(lines) - 1, -1, -1) if lines[i].strip()), None)
        if target is None:
            continue
        if _line_key(lines[target]) in footers:
            lines[target] = ""
            record["text"] = "\n".join(line for line in lines if line.strip())
            footer_hits += 1
        break          # 只看最后一个非空版块

    return header_hits, footer_hits


# ==========================================================
# 四、主入口
# ==========================================================

def _detect_toc_pages(records: list[dict]) -> set[tuple]:
    """按“页”识别目录页。

    为什么必须按页而不是按版块判断？
    --------------------------------
    PDF 解析后目录页被拆成几十个版块（每行一个 block，甚至标题单独一块），
    单看一个版块永远凑不够“8 条点线”。只有把同一页的版块拼起来，
    才能可靠识别。

    判定条件（满足其一即为目录页）：
    1. 页首是“目录 / 目 录”，且该页有 ≥5 行带点线+页码；
    2. 整页有 ≥12 行带点线+页码（目录续页没有标题，只能用密度判断）。
    """

    grouped: dict[tuple, list[str]] = {}

    for record in records:
        key = (record.get("document_name"), record.get("page"))
        grouped.setdefault(key, []).append(record.get("text") or "")

    toc_keys: set[tuple] = set()

    for key, texts in grouped.items():

        joined = normalize_whitespace("\n".join(texts))
        lines = [line.strip() for line in joined.split("\n") if line.strip()]

        if not lines:
            continue

        leader_count = sum(1 for line in lines if TOC_LEADER_RE.search(line))
        head = lines[0].replace(" ", "")

        if head.startswith("目录") and leader_count >= 5:
            toc_keys.add(key)
        elif leader_count >= 12:
            toc_keys.add(key)

    return toc_keys


def clean_records(records: list[dict]) -> tuple[list[dict], dict]:
    """清洗页面记录。

    参数
    ----
    records : document_loader 输出的记录列表（必须含 text/page 字段）

    返回
    ----
    (清洗后的记录列表, 统计信息)

    返回值保持“元组”形式，兼容旧调用方；
    第二个元素从 int 变成了 dict，包含更细的清洗统计。
    """

    if not isinstance(records, list):
        raise TypeError("records 必须是列表")

    stats = {
        "records_in": len(records),
        "records_out": 0,
        "chars_in": 0,
        "chars_out": 0,
        "header_removed": 0,
        "footer_removed": 0,
        "noise_lines_removed": 0,
        "lines_merged": 0,
        "empty_dropped": 0,
        "toc_blocks_dropped": 0,
    }

    if not records:
        return [], stats

    # 只统计正文字符，用于解释“清洗掉了多少”
    stats["chars_in"] = sum(len(record.get("text") or "") for record in records)

    headers, footers = _detect_repeated_lines(records)
    toc_pages = _detect_toc_pages(records)

    grouped, order = _group_pages(records)

    cleaned_records: list[dict] = []

    for page_key in order:

        page_records = grouped[page_key]

        # 0) 整页目录直接丢弃（页级判断，避免按版块漏判）
        if page_key in toc_pages:
            stats["toc_blocks_dropped"] += len(page_records)
            continue

        cleaned_page: list[dict] = []

        for record in page_records:

            text = record.get("text") or ""

            if not text.strip():
                stats["empty_dropped"] += 1
                continue

            # 1) 空白与不可见字符归一化
            text = normalize_whitespace(text)

            # 2) 删页码、分隔线、目录点线
            text, noise_removed, toc_lines = _drop_noise_lines(text)
            stats["noise_lines_removed"] += noise_removed

            # 单条版块内部的密集目录行（页级判断漏掉时的兜底）
            if toc_lines >= 8:
                stats["toc_blocks_dropped"] += 1
                continue

            if not text.strip():
                stats["empty_dropped"] += 1
                continue

            # 3) 合并竖排单字
            text, vertical_merged = _merge_vertical_chars(text)
            stats["lines_merged"] += vertical_merged

            # 4) 合并 PDF 硬换行
            text, line_merged = _merge_broken_lines(text)
            stats["lines_merged"] += line_merged

            cleaned_page.append({**record, "text": text})

        if not cleaned_page:
            continue

        # 5) 页级删除页眉页脚（只有拼成整页才能判断“页首/页尾”）
        header_hits, footer_hits = _strip_page_headers(
            cleaned_page, headers, footers
        )
        stats["header_removed"] += header_hits
        stats["footer_removed"] += footer_hits

        for record in cleaned_page:

            final_text = record["text"].strip()

            if not final_text:
                stats["empty_dropped"] += 1
                continue

            record["text"] = final_text
            cleaned_records.append(record)
            stats["chars_out"] += len(final_text)

    stats["records_out"] = len(cleaned_records)
    stats["detected_headers"] = sorted(headers)[:5]
    stats["detected_footers"] = sorted(footers)[:5]

    return cleaned_records, stats


# ==========================================================
# 五、命令行自检
# ==========================================================

def main() -> None:

    import sys
    from pathlib import Path

    from document_loader import load_document

    root = Path(__file__).resolve().parent.parent
    target = sys.argv[1] if len(sys.argv) > 1 else str(root / "data" / "sample_tender.pdf")

    records = load_document(target)
    cleaned, stats = clean_records(records)

    print("文件:", target)
    for key, value in stats.items():
        print(f"  {key}: {value}")

    print("\n=== 清洗效果抽样 ===")
    for record in cleaned[:2]:
        print("-" * 50)
        print(record["page_label"], "版块", record["block_index"])
        print(record["text"][:300])


if __name__ == "__main__":
    main()
