# 架构说明

这份文档回答一个问题：**一份 PDF 从上传到变成带引用的回答，中间经过哪些环节？**
读懂它，基本就懂了这个项目的全部代码边界。

## 一句话概括

浏览器里四个页面 → 一条入库链路（解析 → 清洗 → 分块 → 向量化 → Qdrant）
→ 一条查询链路（双路召回 → 融合 → 精排 → 证据组织 → 单次 LLM → 引用校验）。

## 全链路

```mermaid
flowchart TD
    subgraph 入库
        A[上传 PDF/DOCX/PPT/图片] --> B[document_manager<br/>登记注册表 + 落地文件]
        B --> C[parsers<br/>按格式抽取文本/页面]
        C --> D[text_cleaner<br/>去页眉页脚/断行/水印]
        D --> E[chunker<br/>500 字/块，重叠 80]
        E --> F[bge-small-zh<br/>批量向量化]
        F --> G[(Qdrant<br/>power_bid_documents_v2)]
    end

    subgraph 查询
        Q[用户提问] --> R[RAGRetriever.search]
        G --> R
        R --> R1[向量召回 top30]
        R --> R2[BM25 召回 top30]
        R1 --> S[加权 RRF 融合]
        R2 --> S
        S --> T[Cross-Encoder 精排<br/>bge-reranker-base]
        T --> U[qa_service.select_evidence<br/>≤6 条 / ≤9000 字]
        U --> V[Ollama qwen3:8b<br/>单次调用]
        V --> W{引用校验}
        W -->|引用有效| X[回答 + 可展开原文]
        W -->|编造 E9| Y[标记无效引用]
    end
```

## 各环节的职责边界

| 模块 | 只做一件事 | 明确不做 |
| --- | --- | --- |
| `streamlit_app.py` | 四个页面的 UI 与状态 | 不写检索逻辑、不拼 prompt |
| `document_manager.py` | 文件登记、状态、删除 | 不解析内容 |
| `parsers/*` | 把文件变成「页 + 文本」 | 不判断内容是否重要 |
| `text_cleaner.py` | 去页眉页脚、修断行、去水印字符 | 不改写语义 |
| `chunker.py` | 按长度切块并保留页码归属 | 不做语义分段 |
| `unified_indexer.py` | 写向量 + payload 到 Qdrant | 不负责问句 |
| `rag_engine.py` | 双路召回 + RRF 融合 | 不调用 LLM |
| `reranker.py` | Cross-Encoder 精排 | 不改召回集合 |
| `search_only.py` | 只检索、不生成，给排查用 | 不碰模型 |
| `qa_service.py` | 证据选择 → 组 prompt → 校验引用 | 不做业务推断 |
| `ollama_client.py` | 与本地 Ollama 的一次 HTTP 交互 | 不做重试编排 |

## 为什么是这套组合

**向量 + BM25 双路**：向量擅长"意思相近但用词不同"，BM25 擅长"编号、专有名词精确匹配"。
合同条款、招标编号这类场景两者都需要，只用一路必然漏。

**RRF 而不是分数加权**：向量余弦分和 BM25 分不在同一量纲，直接相加无意义。
RRF 只看名次，天然免疫量纲问题，且不需要调参。

**精排放在最后**：Cross-Encoder 把「问题 + 片段」拼起来送进模型，精度高但慢。
只对融合后的 top30 做，不对全库做。

**单次 LLM 调用**：不做多轮规划、不做自我反思。理由是本地 8B 模型的可靠性不足以支撑
多跳推理，多一步就多一次幻觉机会；证据找对了，一次生成足够。

## 数据放在哪

| 路径 | 内容 | 是否入库 Git |
| --- | --- | --- |
| `data/managed_documents/` | 上传的原始文件 | ❌ 忽略 |
| `storage/*.json` | 知识库 / 文档注册表、会话历史 | ❌ 忽略 |
| `storage/reports/`、`storage/previews/` | 验证报告与解析预览缓存 | ❌ 忽略 |
| Qdrant 自身数据目录 | 向量与 payload | ❌ 不在本仓库 |

Qdrant 中每个 point 的 payload 同时写 `project_id` 与 `knowledge_base_id`（同值），
这是为了兼容旧检索器按 `project_id` 过滤，避免历史向量迁移。

## 关键设计取舍与代价

1. **先删旧向量再写新向量**（`unified_indexer.index_parsed`）
   代价：重建中途失败会丢数据。当前版本禁止对已有版本覆盖重建，但这不是事务式方案。
2. **JSON 注册表**
   代价：只适合单机单进程，并发写不安全。换 SQLite 是明确的后续项。
3. **本地模型 + 离线优先**
   代价：首次要下载 BGE 模型；换模型要重新建索引。
4. **引用校验只查编号是否存在**
   代价：模型可能引用"存在但不支持该结论"的证据。因此答案始终需要人工复核原文。

## 想继续读代码，建议顺序

`qa_service.py`（最短，200 行内，看清"证据 → 回答"的契约）
→ `search_only.py`（检索入口与错误分类）
→ `rag_engine.py`（检索内部实现，最长）
→ `document_manager.py` + `index_service.py`（入库编排）
