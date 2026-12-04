"""chunker.py —— 结构感知的文本分块。

为什么不用旧的“定长切片”
------------------------
旧实现直接 `text[start:start+500]`，会带来三个实际问题：

1. **切断句子/条款**：一条“投标人须提供…”的要求被切成两半，
   精排模型只能看到半句，召回质量明显下降。
2. **页码丢失**：跨页切片后，一条 Chunk 里的文字可能同时来自两页，
   证据溯源只能标一个页码，核验时对不上原文。
3. **章节信息缺失**：“3.2 评标办法”下的 Chunk 无法知道自己在哪一节，
   多文档对比时无法按章节组织证据。

本模块的做法
------------
1. 以“段落 → 句子 → 定长”三级粒度拆成原子单元；
2. 在原子单元边界上贪心装箱，装箱上限 CHUNK_SIZE；
3. 相邻 Chunk 之间按“整句”重叠 CHUNK_OVERLAP 个字符，避免半句重叠；
4. **Chunk 不跨页**：每条 Chunk 的页码唯一，溯源不会歧义；
5. 记录章节标题（第X章 / 一、 / 1.1），随 Chunk 一起入库。

输出字段
--------
    chunk_id      : 文档内 1..N 的连续编号（写入 payload 的 chunk_index）
    chunk_index   : 同上，兼容旧字段名
    document_name : 原始文件名
    page          : 页码（DOCX 为虚拟页）
    page_label    : “第12页 / 虚拟第3页”
    section       : 所属章节标题（识别不到则为空字符串）
    text          : Chunk 正文
    char_count    : 字符数
"""

from __future__ import annotations

import re

from rag_config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    MIN_CHUNK_CHARS,
)

# 章节标题：第X章/节/部分、一、、1.1、1. 、附件一
# 注意：数字型必须带“.”或“、”，否则像 "1 2 3 4 5" 这类表格序号行会被误判为章节。
SECTION_RE = re.compile(
    r"^(?:"
    r"第[一二三四五六七八九十百零〇\d]{1,4}\s*[章篇节部]"      # 第一章 / 第2节 / 第三部分
    r"|[一二三四五六七八九十]{1,3}\s*[、.]"                    # 一、
    r"|\d{1,2}(?:\.\d{1,2}){1,3}\s*[、.]?\s*\S"                # 1.1 xxx / 2.3.1 xxx
    r"|\d{1,2}\s*[.、]\s*(?!\d)\S"                             # 1. 总则
    r"|附件\s*[一二三四五六七八九十\d]{1,3}"                    # 附件一
    r")"
)

# 目录页特征：以“目录”开头，或大量行以页码结尾
_TOC_TITLE_RE = re.compile(r"^目\s*录\s*$|^目\s*录")

# 句子结束符（保留在句子末尾）
SENTENCE_SPLIT_RE = re.compile(r"[^。！？；!?;\n]+[。！？；!?;]?")

# 目录页的标题行往往带点线和页码，不当作章节标题
_TOC_HINT_RE = re.compile(r"[.．·…]{3,}\s*\d{1,4}\s*$")


def _split_units(text: str, chunk_size: int) -> list[str]:
    """把一段文本拆成“原子单元”列表。

    原子单元 = 一个完整句子（或一个短段落、或超长句子的定长片段）。
    每个单元末尾保留原有分隔符，段落末尾额外补一个换行，
    这样拼接后仍能恢复段落结构。
    """

    units: list[str] = []

    for paragraph in text.split("\n"):

        paragraph = paragraph.strip()

        if not paragraph:
            continue

        # 短段落整体作为一个单元（表格行也走这里，保持整行不被拆开）
        if len(paragraph) <= chunk_size:
            units.append(paragraph + "\n")
            continue

        sentences = [s for s in SENTENCE_SPLIT_RE.findall(paragraph) if s.strip()]

        if not sentences:
            sentences = [paragraph]

        for index, sentence in enumerate(sentences):

            sentence = sentence.strip()

            if not sentence:
                continue

            # 超长句子（没有标点的表格串）按定长硬切
            if len(sentence) > chunk_size:
                for start in range(0, len(sentence), chunk_size):
                    piece = sentence[start:start + chunk_size]
                    if piece.strip():
                        units.append(piece)
            else:
                # 只有段落最后一句补换行，段内句子直接相连
                is_last = index == len(sentences) - 1
                units.append(sentence + ("\n" if is_last else ""))

    # 合并过短单元，避免出现“1.”「（续）”这类孤立碎片
    merged: list[str] = []

    for unit in units:

        if merged and len(merged[-1].strip()) < 6 and len(merged[-1]) + len(unit) <= chunk_size:
            merged[-1] = merged[-1] + unit
        else:
            merged.append(unit)

    return merged


def split_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """把长文本按句子边界切分成若干 Chunk。

    参数
    ----
    text       : 原始文本（可含换行）
    chunk_size : 单块最大字符数
    overlap    : 相邻块的重叠字符数（按整句回溯，实际可能略小于该值）

    返回
    ----
    非空 Chunk 字符串列表
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")

    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap 必须满足 0 <= overlap < chunk_size")

    text = (text or "").strip()

    if not text:
        return []

    if len(text) <= chunk_size:
        return [text]

    units = _split_units(text, chunk_size)

    chunks: list[str] = []
    index = 0
    total = len(units)

    while index < total:

        # ---------- 1. 向后装满一个块 ----------
        buffer: list[str] = []
        length = 0
        cursor = index

        while cursor < total:
            unit = units[cursor]

            # 至少放一个单元，避免超长单元导致死循环
            if buffer and length + len(unit) > chunk_size:
                break

            buffer.append(unit)
            length += len(unit)
            cursor += 1

        chunk_text = "".join(buffer).strip()

        if chunk_text:
            chunks.append(chunk_text)

        if cursor >= total:
            break

        # ---------- 2. 计算下一块的起点（整句重叠） ----------
        if overlap <= 0:
            index = cursor
            continue

        back = cursor
        overlap_len = 0

        while back > index:
            candidate = units[back - 1]
            if overlap_len + len(candidate) > overlap:
                break
            overlap_len += len(candidate)
            back -= 1

        # 如果回溯把整块都吃掉了（块本身很小时会发生），
        # 就强制前进一个单元，保证循环收敛。
        index = back if back > index else index + 1

    # ---------- 3. 清理过短碎片 ----------
    cleaned: list[str] = []

    for chunk in chunks:

        if len(chunk) < MIN_CHUNK_CHARS and cleaned:
            # 与上一块同页时合并，避免产生无意义的短块
            cleaned[-1] = cleaned[-1] + "\n" + chunk
        else:
            cleaned.append(chunk)

    return cleaned


def _detect_section(text: str, current: str) -> str:
    """识别文本中的章节标题，返回最新标题（识别不到则沿用上一节）。

    只接受“短行 + 有中文”的标题，避免把表格序号行（"1 | 2 | 3"）
    或纯数字行当成章节。
    """

    section = current
    lines = [line.strip() for line in text.split("\n") if line.strip()]

    if not lines:
        return section

    # 目录页的标题都是章节名，识别它会污染后续所有页的 section
    head = lines[0].replace(" ", "")
    if _TOC_TITLE_RE.match(head):
        return section

    toc_like = sum(
        1 for line in lines if _TOC_HINT_RE.search(line)
    )
    if toc_like >= max(3, len(lines) // 3):
        return section

    for line in lines:

        if not line or len(line) > 40:
            continue

        if _TOC_HINT_RE.search(line):
            continue

        # 至少要有 2 个中文字符，排除 "1 | 2 | 3"
        if sum("\u4e00" <= ch <= "\u9fff" for ch in line) < 2:
            continue

        if SECTION_RE.match(line):
            section = line

    return section


def _group_by_page(records: list[dict]) -> list[list[dict]]:
    """把记录按“页”分组，保持原有顺序。

    为什么要按页重组？
    ------------------
    document_loader 按“版块”输出（一行/一个表格块一条记录），
    如果逐条记录调用 split_text，每条只有几十个字，会生成大量碎片 Chunk。
    正确做法是先把同一页的所有版块拼回整页文本，再在页内做 500 字装箱。
    这样既保证 Chunk 大小合理，又天然满足“Chunk 不跨页”。
    """

    groups: list[list[dict]] = []
    current: list[dict] = []
    current_key = None

    for record in records:

        key = (record.get("document_name"), record.get("page"))

        if current and key != current_key:
            groups.append(current)
            current = []

        current.append(record)
        current_key = key

    if current:
        groups.append(current)

    return groups


def build_chunks(records: list[dict]) -> list[dict]:
    """把清洗后的页面记录转换成带元数据的 Chunk 列表。

    参数
    ----
    records : text_cleaner.clean_records 的输出，
              每条至少包含 text / page / page_label / document_name

    返回
    ----
    Chunk 字典列表（按文档顺序排列）
    """

    if not isinstance(records, list):
        raise TypeError("records 必须是列表")

    all_chunks: list[dict] = []
    section = ""

    for page_records in _group_by_page(records):

        # 同一页的版块按原始顺序拼回整页文本
        page_text = "\n".join(
            str(record.get("text") or "").strip()
            for record in page_records
            if str(record.get("text") or "").strip()
        )

        if not page_text.strip():
            continue

        first = page_records[0]
        page = first.get("page")
        page_label = first.get("page_label") or (
            f"第{page}页" if page is not None else "页码未知"
        )

        # 页首标题对整页有效，先更新章节
        section = _detect_section(page_text, section)

        for chunk_text in split_text(page_text):

            if not chunk_text.strip():
                continue

            chunk_index = len(all_chunks) + 1

            all_chunks.append({
                "chunk_id": chunk_index,
                "chunk_index": chunk_index,
                "document_name": first.get("document_name", ""),
                "page": page,
                "page_label": page_label,
                "section": section,
                "text": chunk_text,
                "char_count": len(chunk_text),
            })

    return all_chunks


def main() -> None:

    import sys
    from pathlib import Path

    from document_loader import load_document_with_stats
    from text_cleaner import clean_records

    root = Path(__file__).resolve().parent.parent
    target = sys.argv[1] if len(sys.argv) > 1 else str(root / "data" / "sample_tender.pdf")

    records, parse_stats = load_document_with_stats(target)
    cleaned, clean_stats = clean_records(records)
    chunks = build_chunks(cleaned)

    print("文件:", target)
    print("解析记录:", len(records), "→ 清洗后:", len(cleaned))
    print("生成 Chunk:", len(chunks))
    print("平均字符数:", round(sum(c["char_count"] for c in chunks) / max(1, len(chunks)), 1))

    for chunk in chunks[:3]:
        print("-" * 60)
        print(f"[{chunk['chunk_index']}] {chunk['page_label']} 章节={chunk['section'] or '—'}")
        print(chunk["text"][:260])


if __name__ == "__main__":
    main()
