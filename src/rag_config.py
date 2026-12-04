"""rag_config.py —— 阿浩问答平台的唯一配置入口。

设计原则
--------
1. 所有模块只从这里读取参数，避免出现“同一个值在多处硬编码”的问题
   （旧代码里 Collection 名、Ollama 地址曾在 3 个文件里分别写死）。
2. 所有参数都可以用环境变量覆盖，便于换机器 / 换模型 / 换 Qdrant 端口，
   不需要改代码。例如：
       QDRANT_URL=http://127.0.0.1:6333 OLLAMA_MODEL=qwen3:14b streamlit run src/streamlit_app.py
3. 本模块只做“配置声明 + 目录创建 + 自检”，不加载模型、不连接数据库。

参数分组
--------
[1] 路径        —— 数据目录、注册表、报告、会话历史
[2] Qdrant      —— 服务地址、Collection 名
[3] Embedding   —— BGE-small-zh
[4] 解析/清洗/分块
[5] 检索        —— Dense / BM25 / RRF / 精排
[6] 证据组织    —— 上下文预算、分批
[7] Ollama      —— 本地 Qwen3
[8] 编号核验    —— 招标编号提取的额外正则
[9] 自检
"""

from __future__ import annotations

import os
from pathlib import Path

# ==========================================================
# [0] 离线运行开关
# ==========================================================
# 默认让 HuggingFace / Transformers 走本地缓存，避免每次启动都探测网络。
# 使用 setdefault 而不是直接赋值：需要联网下载模型时，用户可以用
# `HF_HUB_OFFLINE=0 python ...` 覆盖，而不会被代码强行改回离线。
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
# 关闭 tokenizers 的多进程告警（Streamlit 热重载时常见）
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


# ==========================================================
# [1] 路径
# ==========================================================

# src/ 的上一级就是项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 读取项目根目录的 .env（若存在）。放在这里是因为下方的所有配置项都在本文件里
# 于导入时一次性读取环境变量，而 .env 必须在它们之前生效。
# 已存在的真实环境变量优先，不会被 .env 覆盖（override=False 是默认行为）。
# python-dotenv 缺失时不报错：直接启动也是支持的，只是 .env 不生效。
try:
    from dotenv import load_dotenv
except ModuleNotFoundError:  # pragma: no cover - 仅在用户未装依赖时触发
    pass
else:
    load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"
MANAGED_DOCUMENT_DIR = DATA_DIR / "managed_documents"   # 上传后的受管文件
STORAGE_DIR = PROJECT_ROOT / "storage"
REGISTRY_PATH = STORAGE_DIR / "document_registry.json"  # 文档注册表
PROJECT_REGISTRY_PATH = STORAGE_DIR / "projects.json"   # 项目注册表（空项目也能持久化）
KB_REGISTRY_PATH = STORAGE_DIR / "knowledge_bases.json"  # 知识库注册表（KB-001）
CHAT_HISTORY_DIR = STORAGE_DIR / "chat_history"         # 每个项目一个会话文件
REPORT_DIR = STORAGE_DIR / "reports"                    # 验证/导出报告
PREVIEW_CACHE_DIR = STORAGE_DIR / "previews"            # 解析预览缓存（ING-005）

# 历史作用域的可读名称（评审 4.3：P001 → 电力招投标，界面不直接显示内部 ID）
#
# 为什么写在配置里而不是猜？
# --------------------------
# ID 本身不含任何语义，靠文档内容反推容易猜错，而猜错的知识库名会直接
# 出现在导航里。这里宁可显式列一张迁移表：命中的用人工确认过的名称，
# 没命中的退回「未命名知识库」，由用户自己改名。
LEGACY_KB_NAMES = {
    "P001": "电力招投标",
}

# 支持的上传格式（V1.1 增补 PPT / PPTX / JPG / JPEG / PNG）
#
# 这里只做“扩展名白名单”，真实类型必须由 parsers.base.validate_file 按魔数校验：
# 光看扩展名挡不住伪装文件，也解释不了“为什么这个 doc 打不开”。
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".ppt", ".pptx", ".jpg", ".jpeg", ".png"}
MAX_UPLOAD_BYTES = 100 * 1024 * 1024                    # 单文件 100MB 上限


# ==========================================================
# [2] Qdrant
# ==========================================================

QDRANT_URL = os.environ.get("QDRANT_URL", "http://127.0.0.1:7333")
QDRANT_TIMEOUT = int(os.environ.get("QDRANT_TIMEOUT", "60"))

# 新多文档 Collection：payload 带 project_id / document_id，支持按范围过滤。
COLLECTION_NAME = os.environ.get(
    "QDRANT_COLLECTION",
    "power_bid_documents_v2",
)

# 旧单文档 Collection，仅用于兼容历史脚本，不再写入。
LEGACY_COLLECTION_NAME = "power_bid_clean_chunks"


# ==========================================================
# [3] Embedding
# ==========================================================

EMBEDDING_MODEL_NAME = os.environ.get(
    "EMBEDDING_MODEL",
    "BAAI/bge-small-zh-v1.5",
)
# None 表示由 sentence-transformers 自动选择（有 GPU 用 GPU，否则 CPU）
EMBEDDING_DEVICE = os.environ.get("EMBEDDING_DEVICE") or None
EMBEDDING_BATCH_SIZE = int(os.environ.get("EMBEDDING_BATCH_SIZE", "32"))
# BGE 系列建议 512；超过会被截断，分块时已按 500 字控制
EMBEDDING_MAX_SEQ_LENGTH = int(os.environ.get("EMBEDDING_MAX_SEQ_LENGTH", "512"))

# BGE 中文模型在“查询侧”加指令可以提升短问题召回；
# 入库侧不加（v1.5 官方说明：s2p 检索只需查询加指令）。
BGE_QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


# ==========================================================
# [4] 解析 / 清洗 / 分块
# ==========================================================

# 分块长度（字符）。500 字 ≈ BGE-small-zh 的 512 token 上限内，
# 既能覆盖一个完整条款，又不至于把多个条款混在一起。
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "80"))
# 小于该长度的碎片（多为页脚残留、孤立编号）不单独成块
MIN_CHUNK_CHARS = int(os.environ.get("MIN_CHUNK_CHARS", "25"))

# 页眉/页脚判定：同一行文本在多少页以上重复出现即视为页眉页脚
HEADER_MIN_REPEAT = int(os.environ.get("HEADER_MIN_REPEAT", "5"))
HEADER_REPEAT_RATIO = float(os.environ.get("HEADER_REPEAT_RATIO", "0.15"))

# DOCX 没有真实页码，按字符数折算“虚拟页”，保证证据里仍有可定位的位置
DOCX_VIRTUAL_PAGE_CHARS = int(os.environ.get("DOCX_VIRTUAL_PAGE_CHARS", "1800"))


# ==========================================================
# [5] 检索
# ==========================================================

# Dense / BM25 各自召回多少条
DENSE_TOP_K = int(os.environ.get("DENSE_TOP_K", "30"))
BM25_TOP_K = int(os.environ.get("BM25_TOP_K", "30"))

# RRF 融合常数：k 越大，名次差异的影响越平缓（论文常用 60）
RRF_K = int(os.environ.get("RRF_K", "60"))

# 加权 RRF 的权重。中文招投标文本里，编号、金额、专有名词的精确匹配
# 非常关键，BM25 的权重不宜过低；默认 1.0 : 0.8。
RRF_DENSE_WEIGHT = float(os.environ.get("RRF_DENSE_WEIGHT", "1.0"))
RRF_BM25_WEIGHT = float(os.environ.get("RRF_BM25_WEIGHT", "0.8"))

# 融合后交给精排的候选数
HYBRID_TOP_K = int(os.environ.get("HYBRID_TOP_K", "30"))

# 精排后最终保留的证据条数（单文档场景）
FINAL_TOP_K = int(os.environ.get("FINAL_TOP_K", "5"))

# 多文档场景：每份文件先召回多少条、精排后保留多少条
MULTI_DOC_HYBRID_TOP_K = int(os.environ.get("MULTI_DOC_HYBRID_K", "20"))
MULTI_DOC_RERANK_TOP_K = int(os.environ.get("MULTI_DOC_RERANK_K", "5"))

# 精排模型：bge-reranker-base 是 Cross-Encoder，比双塔模型更准但更慢
RERANKER_MODEL_NAME = os.environ.get(
    "RERANKER_MODEL",
    "BAAI/bge-reranker-base",
)
RERANKER_BATCH_SIZE = int(os.environ.get("RERANKER_BATCH_SIZE", "16"))
RERANKER_MAX_LENGTH = int(os.environ.get("RERANKER_MAX_LENGTH", "512"))


# ==========================================================
# [6] 证据组织
# ==========================================================

# 单条证据最大字符数（超出则围绕关键字段截取）
MAX_CHUNK_CHARS = int(os.environ.get("MAX_CHUNK_CHARS", "900"))
# 单批上下文最大字符数（注意：字符数 != token 数，这里只是保守预算）
MAX_CONTEXT_CHARS = int(os.environ.get("MAX_CONTEXT_CHARS", "6000"))
# 每份文件最多贡献几条证据，防止单份文件占满上下文。
# 默认 4（其中 1 条是封面/首屏固定引用，见 multi_document_retriever._cover_candidates），
# 留给精排结果的位置实际是 3 条。
PER_DOCUMENT_LIMIT = int(os.environ.get("PER_DOCUMENT_LIMIT", "4"))
# 近似去重阈值：同一文档内两段文本的 3-gram Jaccard 相似度超过该值即视为重复
DEDUP_SIMILARITY = float(os.environ.get("DEDUP_SIMILARITY", "0.9"))


# ==========================================================
# [7] Ollama 本地大模型
# ==========================================================

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:8b")
LLM_TEMPERATURE = float(os.environ.get("LLM_TEMPERATURE", "0.1"))
LLM_TIMEOUT = int(os.environ.get("LLM_TIMEOUT", "300"))
# Qwen3 默认上下文 40960，但本地显存/内存有限，限制到 8192 更稳
LLM_NUM_CTX = int(os.environ.get("LLM_NUM_CTX", "8192"))
# 单次回答最多生成多少 token
LLM_NUM_PREDICT = int(os.environ.get("LLM_NUM_PREDICT", "1600"))
# Qwen3 是“思考型”模型：默认关闭 think，避免答案里混入推理过程
LLM_THINK = os.environ.get("LLM_THINK", "0") == "1"


# ==========================================================
# [8] 招标编号核验
# ==========================================================

# 内置识别这些字段名（顺序即优先级，越靠前权重越高）
BID_CODE_LABELS = (
    "招标编号",
    "标段招标编号",
    "采购编号",
    "项目编号",
    "招标文件编号",
    "标段编号",
    "合同编号",
    "寻源单号",
    "公告编号",
    "文件编号",
)

# 项目专用的额外编号格式（正则，需含一个捕获组）。
# 例如某些集团用 "ZBGS-2024-0012" 这种不带“招标编号”字样的编号，
# 可以在不改代码的情况下补充：
#   BID_CODE_EXTRA_PATTERNS='["\\bZBGS-\\d{4}-\\d{4}\\b"]'
import json as _json

try:
    BID_CODE_EXTRA_PATTERNS = tuple(
        _json.loads(os.environ.get("BID_CODE_EXTRA_PATTERNS", "[]"))
    )
except _json.JSONDecodeError:      # 环境变量写错时不要拖垮整个系统
    BID_CODE_EXTRA_PATTERNS = ()

# 编号标签后多少字符内出现“编号样”字符串，才认为标签与编号配对。
# 真实 PDF 经常把标签和值拆到两行甚至两个单元格。
BID_CODE_PROXIMITY = int(os.environ.get("BID_CODE_PROXIMITY", "180"))


# ==========================================================
# [9] 检索模式：事实查询 / 全面核查
# ==========================================================
#
# 为什么需要两档？
# ----------------
# “报价是多少”只需要 1~2 条精确证据，扩大召回只会引入噪音、拖慢回答；
# “是否满足全部技术要求”却需要沿着章节通读，5 条 Top-K 根本不够 ——
# 这时如果仍用同一套参数，系统就会给出“看起来答了、其实没看完”的结论。
#
# 因此这里把检索强度做成显式开关，让用户在提问时就选择“我要多快”
# 还是“我要多全”，而不是让系统偷偷用一个折中值糊过去。

SEARCH_MODE_FACT = "fact"
SEARCH_MODE_FULL = "full"

SEARCH_MODE_PRESETS = {
    SEARCH_MODE_FACT: {
        "label": "事实查询",
        "description": "快速定位少量最相关证据，适合“编号是多少”“报价多少”这类单点事实。",
        # 每份文件先召回多少条
        "hybrid_top_k": int(os.environ.get("FACT_HYBRID_K", str(MULTI_DOC_HYBRID_TOP_K))),
        # 精排后每份文件保留多少条
        "rerank_top_k": int(os.environ.get("FACT_RERANK_K", str(MULTI_DOC_RERANK_TOP_K))),
        # 每份文件最多贡献几条证据
        "per_document_limit": int(os.environ.get("FACT_PER_DOC_LIMIT", str(PER_DOCUMENT_LIMIT))),
        # 拼给模型的最大字符数
        "max_context_chars": MAX_CONTEXT_CHARS,
        # 是否按章节补充取样（保证短条款/附录不被挤掉）
        "section_coverage": False,
        # 单条证据最多保留多少字
        "max_chunk_chars": MAX_CHUNK_CHARS,
    },
    SEARCH_MODE_FULL: {
        # 文案修订（评审 05 节）：“全面核查”会让用户以为系统做了完整合规审查，
        # 实际只是扩大召回。改成“深度检索”，并明确写出它**不等于**全面审查。
        "label": "深度检索",
        "description": (
            "扩大召回并按章节补充取样，覆盖更多条款，更慢、证据更多；"
            "但这不等于已覆盖全部要求，也不能据此下“全部满足/应废标”的结论。"
        ),
        "hybrid_top_k": int(os.environ.get("FULL_HYBRID_K", "48")),
        "rerank_top_k": int(os.environ.get("FULL_RERANK_K", "16")),
        "per_document_limit": int(os.environ.get("FULL_PER_DOC_LIMIT", "10")),
        "max_context_chars": int(os.environ.get("FULL_MAX_CONTEXT", "16000")),
        "section_coverage": True,
        "max_chunk_chars": int(os.environ.get("FULL_MAX_CHUNK_CHARS", "700")),
    },
}

DEFAULT_SEARCH_MODE = SEARCH_MODE_FACT

# 全面核查模式下，每份文件额外按章节取样的上限（章节数 × 1 条）
SECTION_COVERAGE_LIMIT = int(os.environ.get("SECTION_COVERAGE_LIMIT", "12"))

# 两种模式都会做的“首屏补样”：每个文件固定把前 N 个片段（封面/首屏）
# 放进精排候选池。原因是封面这类短文本块虽然装着编号、名称、招标人、
# 装机容量等关键字段，但长度只有一两百字，在向量/BM25 排序里很容易被
# 正文长片段挤掉；交给精排模型判断相关性，比直接丢掉更稳妥。
COVER_SAMPLE_LIMIT = int(os.environ.get("COVER_SAMPLE_LIMIT", "2"))


def get_search_mode(mode: str | None) -> dict:
    """取检索模式预设；未知值回退到事实查询，避免拼错参数直接报错。"""

    preset = SEARCH_MODE_PRESETS.get(mode or DEFAULT_SEARCH_MODE)

    if preset is None:
        preset = SEARCH_MODE_PRESETS[DEFAULT_SEARCH_MODE]

    # 返回副本，防止调用方修改全局预设
    return dict(preset)


# ==========================================================
# [10] 规模与性能阈值
# ==========================================================
#
# 当前实现会把整个 Collection 的 Chunk payload 读进内存来构建 BM25。
# 几百到几万 Chunk 都没问题，但到了几十万级，启动时间与内存会明显变差。
# 这里给出阈值与提示文案，让“什么时候该换架构”变成可见的信号，
# 而不是等用户抱怨“最近怎么这么慢”。

BM25_WARN_CHUNKS = int(os.environ.get("BM25_WARN_CHUNKS", "50000"))
BM25_FAST_PATH_CHUNKS = int(os.environ.get("BM25_FAST_PATH_CHUNKS", "5000"))


# ==========================================================
# [11] 系统定位（界面与报告统一引用，避免各处文案不一致）
#
# 名称的唯一来源就是这里。历史名称「电力招投标文档智能检索与证据核对系统」
# 与「LocalMind」均已废弃，界面上不要再出现，也不要写死在别处。
# ==========================================================

SYSTEM_NAME = "阿浩问答平台"

# Logo 色块里的两个字，短名太长放不进去
SYSTEM_MARK = "阿浩"

# 页面大标题用全名；浏览器标签 / 导出文件头用短名（全名太长会被截断）
SYSTEM_FULL_NAME = "阿浩问答平台｜本地多模态知识库与智能问答"

SYSTEM_TAGLINE = (
    "把自有资料整理成互相隔离的知识库：本地解析 PDF / DOCX / PPT / 扫描件，"
    "在选定范围内检索与问答，每条结论都能回到原文位置。"
)

# 一句话能力边界（界面顶部固定展示）
SYSTEM_BOUNDARY = (
    "本系统负责寻找、提取、整理和辅助解释证据；"
    "涉及合规、归属与评审决策的结论，必须由人工复核。"
)


# ==========================================================
# [11.1] 政策自动更新（规划 P2，尚未实现）
#
# 电力市场政策一年能改好几轮，「这条依据还有效吗」是真实痛点。
# 但完整的政策订阅需要独立的采集与审核服务（见评审文档 9 节）：
# 站点管理、发布日期/文号/失效日期、去重、修订关联、失败重试。
# 在它落地之前，界面**必须如实说「未启用」**，
# 而不是拿原文里的日期假装已经跟进了最新政策。
# ==========================================================

POLICY_FEED_ENABLED = os.environ.get("POLICY_FEED_ENABLED", "0") == "1"

POLICY_FEED_LABEL = "电力市场政策自动更新模块"


# ==========================================================
# [12] 目录与自检
# ==========================================================

def ensure_dirs() -> None:
    """创建运行所需目录（幂等，可重复调用）。"""
    for path in (
        MANAGED_DOCUMENT_DIR,
        STORAGE_DIR,
        CHAT_HISTORY_DIR,
        REPORT_DIR,
        PREVIEW_CACHE_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def show_config() -> None:
    """打印关键配置，便于排查“为什么检索不到”这类环境问题。"""
    rows = [
        ("Qdrant 地址", QDRANT_URL),
        ("Collection", COLLECTION_NAME),
        ("Embedding", EMBEDDING_MODEL_NAME),
        ("Reranker", RERANKER_MODEL_NAME),
        ("分块", f"{CHUNK_SIZE} 字 / 重叠 {CHUNK_OVERLAP}"),
        ("Dense TopK", DENSE_TOP_K),
        ("BM25 TopK", BM25_TOP_K),
        ("RRF", f"k={RRF_K}, dense={RRF_DENSE_WEIGHT}, bm25={RRF_BM25_WEIGHT}"),
        ("精排后保留", FINAL_TOP_K),
        ("单文档召回/精排", f"{MULTI_DOC_HYBRID_TOP_K} / {MULTI_DOC_RERANK_TOP_K}"),
        (
            "深度检索模式",
            f"召回 {SEARCH_MODE_PRESETS[SEARCH_MODE_FULL]['hybrid_top_k']} / "
            f"精排 {SEARCH_MODE_PRESETS[SEARCH_MODE_FULL]['rerank_top_k']} / "
            f"每文件 {SEARCH_MODE_PRESETS[SEARCH_MODE_FULL]['per_document_limit']} 条",
        ),
        ("BM25 规模告警", f"{BM25_WARN_CHUNKS} Chunk"),
        ("上下文预算", f"{MAX_CONTEXT_CHARS} 字 / 单条 {MAX_CHUNK_CHARS} 字"),
        ("每文档证据上限", PER_DOCUMENT_LIMIT),
        ("Ollama", f"{OLLAMA_URL}  model={OLLAMA_MODEL}"),
        ("报告目录", str(REPORT_DIR)),
    ]
    width = max(len(name) for name, _ in rows)
    print("=" * 60)
    print(f"{SYSTEM_NAME} 配置")
    print("=" * 60)
    for name, value in rows:
        print(f"{name.ljust(width)} : {value}")
    print("=" * 60)


if __name__ == "__main__":
    show_config()
