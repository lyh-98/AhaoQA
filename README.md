# 阿浩问答平台

**做小做细的四件事：建立知识库、上传资料、搜索原文、根据证据回答。**

适合的工作：跨多份技术手册查条款、找历史项目相似经验、定位合同补充约定、追溯会议纪要、查询**已收录**的政策。以上能力需经过真实文件测试才能承诺准确度。

不适合的工作：对单个编号用关键词搜索、Excel 大规模统计、实时电价、自动评标、无人审核的安全操作或法律判断。

## 运行（Python 3.12）

最省事的方式——启动脚本会固定使用项目自己的 `.venv/bin/python`，不依赖当前 shell 的 PATH：

```bash
./run.sh            # 默认 http://127.0.0.1:8501
PORT=8600 ./run.sh  # 换端口
```

`.venv` 不存在时脚本会自动创建并安装 `requirements.txt`；依赖缺包会自动补装；
补装后仍缺则直接报出缺哪个包，不会等到浏览器里抛 traceback。

手动方式（效果相同，但**必须**用 `.venv` 里的解释器）：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python src/preflight.py
python -m streamlit run src/streamlit_app.py --server.fileWatcherType none --server.address 127.0.0.1 --server.port 8501
```

默认 Ollama `qwen3:8b`，Qdrant `http://127.0.0.1:7333`。**这两个服务需要预先启动**，Embedding / Reranker 也应在本地准备。

### 报 `ModuleNotFoundError: No module named 'jieba'` 怎么办

**通常不用管**——`src/streamlit_app.py` 开头会自检，并且会自己修好：

| 情况 | 自动处理 |
| --- | --- |
| 当前解释器缺依赖，但项目 `.venv` 齐全 | 用 `.venv/bin/python` 原地重启（同一端口，页面刷新即可） |
| 依赖齐全，但用 `python src/streamlit_app.py` 直接跑 | 自动改用 `streamlit run` 重启，补上服务器 |
| `.venv` 也缺依赖 | 页面显示缺哪个包、当前解释器路径、该执行什么命令 |

控制台会打一行 `[启动] …… 改用 …… 重新启动`，说明发生了什么。
两次重启用环境变量 `AHAOQA_RELAUNCH` 标记，不会循环。

即便如此，仍建议直接用 `./run.sh`，省掉这次重启：

```bash
./run.sh            # 默认 http://127.0.0.1:8501
PORT=8600 ./run.sh  # 换端口
```

判断到底是哪个解释器在跑：

```bash
which -a python3            # 看排在前面的到底是哪个
.venv/bin/python -c "import jieba; print('venv 里是有的')"
```

本机实测过的坑：`/opt/anaconda3/bin/python` 装了 streamlit 但**没有 jieba**，
而 PATH 里排第一的 `python3` 又是编辑器自带的 3.13。这两条都会导致本错误。

## 第一次使用：5 步

1. 「我的知识库」建立一个资料库。
2. 「文档管理」上传已授权使用的 PDF、DOCX、PPT/PPTX、图片；OCR 适合扫描文字，非图形理解。
3. 「搜索原文」用你明确知道存在的短语验证索引和来源。
4. 「智能问答」对同一材料提问，核对回答及 `[E1]` 等证据。
5. 用多个文件测试跨文档定位；如果答案跑题，首先回到原文搜索查看证据。

首页提供工作场景示例；它们只是提问范式，并不意味着没有上传相应资料也能作答。

## 保护数据

- ZIP **不包含**个人资料、存储注册表、模型文件或 Qdrant 数据；新版本先在独立目录测试。
- 当前 `unified_indexer.py` 仍保留历史索引实现，先删旧再写；本版本 `index_service.py` **禁止对已有版本调用覆盖重建**。真正事务式重建仍属后续任务。
- JSON 文件注册表适合单机单进程，不承诺并发写入安全；真实工作文档需自行备份及脱敏。
- 本地运行可减少上传第三方推理 API 的风险，不保证绝对安全。
- `.xlsx/.xls/.csv` 结构化解析未完成，当前**不宣称支持 Excel**。
- 不能自动获取最新政策；政策有效性取决于资料范围和版本。

## 验收

```bash
python -m compileall -q src
python -m pytest -q tests
```

当前环境无法替代你的 Mac 完成真实 Qdrant / Ollama / OCR 端到端测试。**请先使用测试文档验收后再处理重要资料。**

## 技术说明与原有功能

# 阿浩问答平台 · 精简重构版

> **一个面向个人资料的本地知识库：先把原文找对，再根据证据回答。**

这不是新造的 RAG 引擎：保留原项目的 Qdrant、BGE 向量检索、BM25/RRF、Cross-Encoder 和 PDF/DOCX/PPT(X)/图片/OCR 解析模块，**重做的是产品主流程、页面职责和普通问答编排**。

## 1. 目前实现的四个操作

| 页面 | 工作内容 |
|---|---|
| 智能问答 | 检索当前知识库中已索引的文档，用一次本地 LLM 调用直接回答，带可展开原文引用 |
| 搜索原文 | 只查资料，不调用 LLM；用于定位和排查答非所问 |
| 文档管理 | 批量上传、OCR、建立索引、显示状态、删除文档及向量 |
| 我的知识库 | 创建、切换、查看知识库 |

其他领域分析、编号核验、政策采集、复杂多阶段 QA **不在此精简版本的用户主流程中**，并非声称这些需求不再重要。

## 2. 启动

前提：Python 3.12、Qdrant、Ollama、Embedding 和 Reranker 模型已在本地准备就绪。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
ollama list
# 需要有 qwen3:8b 或修改 OLLAMA_MODEL
python -m streamlit run src/streamlit_app.py --server.fileWatcherType none --server.address 127.0.0.1 --server.port 8501
```

默认 Qdrant 地址 `http://127.0.0.1:7333`，Collection `power_bid_documents_v2`。可通过 `QDRANT_URL`、`QDRANT_COLLECTION`、`OLLAMA_MODEL` 环境变量覆盖，详见 `src/rag_config.py`。

**不要在已有线上或重要数据上直接试验重建索引**，参见第 5 节。

## 3. 原有个人数据的迁移

本压缩包刻意 **不包含** 原压缩包中的个人文档、知识库记录、问答历史或模型文件，避免传播敏感资料。

如果你想使用原有文档与知识库，先完整备份旧项目，然后在自己的电脑上复制旧项目的：

- `storage/`（知识库与文档注册表）
- `data/managed_documents/`（实际上传的文件）

这一步必须注意：**旧注册表中的 `file_path` 可能仍指向旧项目的绝对路径**。最稳妥的做法是**将新代码放回原项目根目录、在原位置替换 `src`，并保持原 `storage/`、`data/` 路径不变**；否则需要先迁移路径并校验文件哈希。

Qdrant 原 Collection 仍需保持运行。新项目包没有包含 Qdrant 向量备份。迁移前先备份原项目、注册表、原始文件和 Qdrant 数据。

## 4. 文件支持边界

- 目前保留的解析器支持 `.pdf`、`.docx`、`.ppt`、`.pptx`、`.jpg/.jpeg/.png`。
- OCR 需要安装对应后端依赖；扫描件或低质量 OCR 的准确性需要人工确认。
- **Excel/CSV 尚未实现**。不会只通过修改上传白名单假装已经能正确理解表格。
- 旧格式 `.ppt` 依赖系统上的转换工具；转换器不可用时会明确报错。

## 5. 已知局限 / 后续安全改进

1. **索引重建仍沿用现有 `unified_indexer.index_parsed()` 的先删旧向量、再写新向量机制**。这对重建失败时的数据保留有风险；本版本减少了主动重建入口，但还不是事务式重建。不要在未备份的知识库上做重建/迁移。
2. 当前知识库/文档注册表采用 JSON 文件，适合单机单进程运行；多人并发与长期数据恢复需要 SQLite 与事务管理。
3. 回答中出现有效 `[E1]` 仅表示能定位本次证据，不等于回答结论已验证；重要事实请复核原文。
4. 纯文本问答不具备完整图像语义理解；截图主要通过 OCR 提取文字。
5. 完全准确的表格/公式和复杂文档全量审查不是当前版本承诺。
6. 本版本未在你 Mac 的 Qdrant/Ollama 环境下做真实端到端运行验证；首次运行需按第 7 节手工验收。

## 6. 代码目录

```text
src/
  streamlit_app.py     # 只有 UI，四个页面
  qa_service.py        # 一次检索结果 -> 一次模型生成 -> 引用检查
  ollama_client.py     # 本地 Ollama 轻量接口
  index_service.py     # 多格式解析和入库协调
  search_only.py       # 纯检索服务（复用原代码）
  rag_engine.py        # BGE + Qdrant + BM25/RRF（复用）
  reranker.py          # CrossEncoder 精排（复用）
  kb_manager.py        # 知识库管理（复用）
  document_manager.py  # 文件注册和状态（复用）
  real_document_indexer.py / unified_indexer.py
  parsers/             # PDF/Word/PPT/图片解析器（复用）
  ...                  # 必要解析、配置、OCR 辅助模块

tests/test_qa_service.py  # 新问答服务回归测试
```

这次没有把原 `src` 40 多个文件全部原样带过来，只保留四条主线需要的依赖闭包。

## 7. 最小验收

```bash
python -m compileall -q src
python -m pytest -q tests/test_qa_service.py
```

本包准备阶段：语法检查通过、6 个问答服务单元测试通过；由于当前构建环境缺少 Streamlit 和真实 Qdrant/Ollama 服务，**不能视为完整 UI 与实际检索联调通过**。

在你的 Mac 上：
1. 创建知识库，上传一份文字清晰的 PDF。
2. 进入“搜索原文”，用原文里明确存在的关键词检索，检查文件名/页码和文本是否正确。
3. 进入“智能问答”，用相同事实问题提问，检查生成的答案是否引用正确证据。
4. 关闭 Ollama 重试：应显示“已找到证据但模型生成失败”，不能显示“原文不存在”。
5. 向另一知识库上传另一份文档，确认检索不会串库。

## 8. 开源前须知

不要上传 `storage/`、`data/managed_documents/`、Qdrant 数据目录、模型权重、用户文件、真实招投标资料、密码或密钥。发布前也要检查 Git 提交历史。
