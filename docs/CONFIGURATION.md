# 配置参考

所有配置集中在 `src/rag_config.py`，**没有第二处硬编码**。
每个参数都可以用环境变量覆盖，优先级：

```
真实环境变量  >  项目根目录 .env  >  代码内默认值
```

`.env` 由 `python-dotenv` 加载（`requirements.txt` 已包含）；未安装时不影响启动，只是 `.env` 不生效。

> ⚠️ 改了 `EMBEDDING_MODEL` 或 `CHUNK_SIZE` 之后，**旧索引与新索引的向量空间/切块口径不再一致**，
> 必须重建索引，否则检索结果会变得莫名其妙。

## 服务地址

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `QDRANT_URL` | `http://127.0.0.1:7333` | Qdrant 地址。注意默认端口是 **7333**，不是官方默认的 6333 |
| `QDRANT_COLLECTION` | `power_bid_documents_v2` | 向量集合名 |
| `QDRANT_TIMEOUT` | `60` | 单次请求超时（秒） |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama 地址 |
| `OLLAMA_MODEL` | `qwen3:8b` | 必须与 `ollama list` 里的名字一致 |

## 大模型

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `LLM_TEMPERATURE` | `0.1` | 越低越稳定，问答场景不建议调高 |
| `LLM_TIMEOUT` | `300` | 秒。8B 模型长上下文时可能接近这个值 |
| `LLM_NUM_CTX` | `8192` | 上下文窗口 |
| `LLM_NUM_PREDICT` | `1600` | 最大输出 token |
| `LLM_THINK` | `0` | `1` = 启用 thinking。更慢，仅在强推理需求时开 |

## 模型与向量化

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `EMBEDDING_MODEL` | `BAAI/bge-small-zh-v1.5` | 中文小模型，CPU 也能跑 |
| `EMBEDDING_DEVICE` | 自动 | `cpu` / `mps` / `cuda`，留空自动选 |
| `EMBEDDING_BATCH_SIZE` | `32` | 显存/内存不足时调小 |
| `EMBEDDING_MAX_SEQ_LENGTH` | `512` | BGE 建议值，超出会被截断 |
| `RERANKER_MODEL` | `BAAI/bge-reranker-base` | Cross-Encoder 精排模型 |
| `RERANKER_BATCH_SIZE` | `16` | |
| `RERANKER_MAX_LENGTH` | `512` | |

## 解析与分块

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `CHUNK_SIZE` | `500` | 单块字符数。与 BGE 的 512 token 上限对齐 |
| `CHUNK_OVERLAP` | `80` | 块间重叠，防止条款被切断 |
| `MIN_CHUNK_CHARS` | `25` | 短于此的碎块直接丢弃 |
| `HEADER_MIN_REPEAT` | `5` | 页眉被判定的最少重复次数 |
| `HEADER_REPEAT_RATIO` | `0.15` | 页眉判定：该行出现在 ≥15% 的页面 |
| `DOCX_VIRTUAL_PAGE_CHARS` | `1800` | DOCX 没有真实页码，按此长度模拟分页 |
| `OCR_ENGINE` | `auto` | `auto` / `rapidocr` / `apple-vision` / `tesseract` |

## 检索

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `DENSE_TOP_K` | `30` | 向量召回条数 |
| `BM25_TOP_K` | `30` | 关键词召回条数 |
| `RRF_K` | `60` | RRF 平滑常数，一般不用改 |
| `RRF_DENSE_WEIGHT` | `1.0` | 向量路权重 |
| `RRF_BM25_WEIGHT` | `0.8` | 关键词路权重。专有名词多的资料可调到 1.0+ |
| `HYBRID_TOP_K` | `30` | 融合后进入精排的条数 |
| `FINAL_TOP_K` | `5` | 最终返回条数 |

### 场景预设

问答与"通读全文"用的是不同的参数组，可按需覆盖：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `FACT_HYBRID_K` / `FACT_RERANK_K` | 24 / 5 | 事实型问题：少而准 |
| `FACT_PER_DOC_LIMIT` | `4` | 每份文档最多取几条 |
| `FULL_HYBRID_K` / `FULL_RERANK_K` | 48 / 16 | 通读型：广撒网 |
| `FULL_PER_DOC_LIMIT` | `10` | |
| `FULL_MAX_CONTEXT` | `16000` | 通读模式的上下文预算 |
| `FULL_MAX_CHUNK_CHARS` | `700` | 通读模式单块上限 |
| `MULTI_DOC_HYBRID_K` / `MULTI_DOC_RERANK_K` | 20 / 5 | 跨文档提问 |
| `PER_DOCUMENT_LIMIT` | `4` | 全局每文档条数上限 |
| `DEDUP_SIMILARITY` | `0.9` | 相似度高于此值的命中视为重复 |
| `MAX_CHUNK_CHARS` | `900` | 单条证据送入 prompt 的字符上限 |
| `MAX_CONTEXT_CHARS` | `6000` | 全部证据的字符预算 |
| `SECTION_COVERAGE_LIMIT` | `12` | 章节覆盖最多考察的节数 |
| `COVER_SAMPLE_LIMIT` | `2` | 每节抽样条数 |

> 注：`qa_service.select_evidence` 内部还有一套独立的上限（6 条证据 / 9000 字），
> 它是最后一道保险，优先于上面这些值生效。

## BM25 性能

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `BM25_WARN_CHUNKS` | `50000` | 超过此块数打警告 |
| `BM25_FAST_PATH_CHUNKS` | `5000` | 低于此块数走快速路径 |

## 编号核验

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `BID_CODE_EXTRA_PATTERNS` | `[]` | JSON 数组，追加的编号正则 |
| `BID_CODE_PROXIMITY` | `180` | 编号与关键词的最大字符距离 |
| `POLICY_FEED_ENABLED` | `0` | 政策采集开关，默认关闭且未实现完整链路 |

## 服务与调试

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `PORT` | `8501` | `run.sh` 读取，等价于 `STREAMLIT_SERVER_PORT` |
| `STREAMLIT_SERVER_PORT` | `8501` | Streamlit 原生写法 |
| `STREAMLIT_SERVER_ADDRESS` | `127.0.0.1` | 建议保持本机回环 |
| `HF_HUB_OFFLINE` | `1` | 默认离线，避免每次启动探测网络。要下载模型时设 `0` |
| `TRANSFORMERS_OFFLINE` | `1` | 同上 |
| `AHAOQA_RELAUNCH` | 内部使用 | 自动重启的防循环标记，不要手动设置 |

## 改完怎么验证

```bash
.venv/bin/python src/preflight.py    # 打印当前生效的配置摘要 + 连通性
```

`preflight.py` 会输出实际生效的 Qdrant 地址与 Collection 名，配置没生效时一眼能看出来。
