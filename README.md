# 阿浩问答平台

**做小做细的四件事：建立知识库、上传资料、搜索原文、根据证据回答。**

[![CI](https://github.com/lyh-98/AhaoQA/actions/workflows/ci.yml/badge.svg)](https://github.com/lyh-98/AhaoQA/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![Local First](https://img.shields.io/badge/inference-100%25%20local-4c1.svg)](#数据与隐私)
[![Status](https://img.shields.io/badge/status-alpha-orange.svg)](CHANGELOG.md)

一个**完全本地运行**的个人知识库问答工具：文档不出本机，检索用向量 + BM25 混合召回，
回答必须带可展开的原文引用。

> 它不追求"看起来聪明"。它追求的是：你点开 `[E1]` 能真的看到那句原文。

**适合**：跨多份技术手册查条款、找历史项目相似经验、定位合同补充约定、追溯会议纪要、查询**已收录**的政策。

**不适合**：对单个编号用关键词搜索、Excel 大规模统计、实时电价、自动评标、无人审核的安全操作或法律判断。
这些不是"还没做"，而是**不在设计目标内**。

> ⚠️ 准确度需经你自己用真实文件验证后才能承诺。回答中出现有效 `[E1]` 只代表能定位到本次证据，
> **不代表结论已被验证**，重要事实请复核原文。

## 目录

- [前置依赖](#前置依赖)
- [快速开始](#快速开始)
- [配置](#配置)
- [第一次使用：5 步](#第一次使用5-步)
- [支持的文件类型](#支持的文件类型)
- [项目结构](#项目结构)
- [开发与测试](#开发与测试)
- [数据与隐私](#数据与隐私)
- [已知局限](#已知局限)
- [更多文档](#更多文档)
- [贡献](#贡献)
- [许可](#许可)

## 前置依赖

| 依赖 | 版本 | 说明 |
| --- | --- | --- |
| Python | **3.12** | 3.13 部分依赖尚无预编译 wheel |
| [Qdrant](https://qdrant.tech/) | ≥ 1.10 | 向量库。本项目默认连 `127.0.0.1:7333` |
| [Ollama](https://ollama.com/) | 最新 | 本地大模型。默认 `qwen3:8b` |

```bash
# Qdrant（默认端口是 6333，本项目配置连 7333，注意对齐）
docker run -p 7333:6333 -v $(pwd)/qdrant_storage:/qdrant/storage qdrant/qdrant

# Ollama
ollama serve
ollama pull qwen3:8b
```

Embedding（`BAAI/bge-small-zh-v1.5`）与精排（`BAAI/bge-reranker-base`）模型首次使用时自动下载，
之后走本地缓存。**Qdrant 和 Ollama 必须预先启动**，应用不会替你拉起来。

## 快速开始

最省事的方式——启动脚本会固定使用项目自己的 `.venv/bin/python`，不依赖当前 shell 的 PATH：

```bash
git clone git@github.com:lyh-98/AhaoQA.git
cd AhaoQA

./run.sh            # 默认 http://127.0.0.1:8501
PORT=8600 ./run.sh  # 换端口
```

`.venv` 不存在时脚本会自动创建并安装 `requirements.txt`；依赖缺包会自动补装；
补装后仍缺则直接报出缺哪个包，不会等到浏览器里抛 traceback。

手动方式（效果相同，但**必须**用 `.venv` 里的解释器）：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/preflight.py     # 打印生效配置 + 检查连通性
python -m streamlit run src/streamlit_app.py --server.fileWatcherType none --server.address 127.0.0.1 --server.port 8501
```

也可以用 Makefile：

```bash
make install-dev    # 建 .venv 并装运行 + 开发依赖
make run            # 启动
make check          # 提交前检查
```

遇到 `ModuleNotFoundError` 或问答失败，先看 [排查指南](docs/TROUBLESHOOTING.md)。

## 配置

全部参数集中在 `src/rag_config.py`，可用环境变量覆盖，也支持 `.env` 文件：

```bash
cp .env.example .env       # 按需修改，已被 .gitignore 忽略
```

优先级：**真实环境变量 > `.env` > 代码内默认值**。

常改的三个：

```bash
QDRANT_URL=http://127.0.0.1:7333
OLLAMA_MODEL=qwen3:8b
EMBEDDING_DEVICE=cpu          # 留空自动选 cpu / mps / cuda
```

完整清单见 [docs/CONFIGURATION.md](docs/CONFIGURATION.md)。

> 改了 `EMBEDDING_MODEL` 或 `CHUNK_SIZE` 后必须重建索引，否则新旧向量口径不一致。

## 第一次使用：5 步

1. 「我的知识库」建立一个资料库。
2. 「文档管理」上传已授权使用的 PDF、DOCX、PPT/PPTX、图片；OCR 适合扫描文字，非图形理解。
3. 「搜索原文」用你明确知道存在的短语验证索引和来源。
4. 「智能问答」对同一材料提问，核对回答及 `[E1]` 等证据。
5. 用多个文件测试跨文档定位；如果答案跑题，**首先回到原文搜索查看证据**。

> 首页提供工作场景示例；它们只是提问范式，并不意味着没有上传相应资料也能作答。

## 支持的文件类型

| 格式 | 状态 | 说明 |
| --- | --- | --- |
| `.pdf` | ✅ | 文本层抽取 + 扫描件 OCR |
| `.docx` | ✅ | 无真实页码，按 1800 字模拟分页 |
| `.pptx` | ✅ | 按幻灯片为页单位 |
| `.ppt` | ⚠️ | 需系统装有 LibreOffice 或 PowerPoint 做转换 |
| `.jpg` `.jpeg` `.png` | ✅ | 走 OCR，输出的是文字层而非图像理解 |
| `.xlsx` `.xls` `.csv` | ❌ | **未实现**。不会只靠改上传白名单假装支持 |
| `.txt` `.md` | ❌ | 同样未实现（白名单见 `src/page_model.py: SUPPORTED_EXTENSIONS`） |

## 项目结构

```text
src/
  streamlit_app.py        # UI：四个页面，不含业务逻辑
  qa_service.py           # 证据选择 → 组 prompt → 引用校验
  search_only.py          # 纯检索（不调 LLM），用于排查
  rag_engine.py           # 向量 + BM25 + RRF 融合
  reranker.py             # Cross-Encoder 精排
  index_service.py        # 多格式解析与入库协调
  unified_indexer.py      # 向量写入 Qdrant
  document_manager.py     # 文件登记与状态
  kb_manager.py           # 知识库管理
  rag_config.py           # 唯一配置入口
  parsers/                # PDF / DOCX / PPT(X) / 图片解析器
  text_cleaner.py         # 去页眉页脚、修断行
  chunker.py              # 分块
  ocr_engine.py           # OCR 后端适配
  ollama_client.py        # 本地 Ollama 接口
  preflight.py            # 依赖与连通性自检

tests/                    # 单元测试（不需要 Qdrant / Ollama）
docs/                     # 架构、配置、排查
```

各模块职责边界与调用链路见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

## 开发与测试

```bash
make install-dev    # pytest + ruff + pre-commit
make test           # 跑测试
make lint           # 静态检查
make check          # lint + 编译 + 测试（CI 跑的就是这套）
make cov            # 带覆盖率
```

测试只依赖标准库和 pytest，**不需要**启动 Qdrant / Ollama，CI 在 Ubuntu / macOS / Windows 三端跑 Python 3.12。

启用提交前检查（可选）：

```bash
.venv/bin/pre-commit install
```

贡献流程见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 数据与隐私

- 文档、注册表、会话历史全部留在本机：`data/`、`storage/`，以及你的 Qdrant 数据目录。
- 推理走本地 Ollama，**不调用任何第三方推理 API**。
- 服务默认只监听 `127.0.0.1`，没有登录与多租户隔离，**不要暴露到公网**。
- `.gitignore` 已排除 `.venv/`、`data/`、`storage/`、`.env`、模型文件。
- 上传前请自行确认资料授权与脱敏；JSON 注册表适合单机单进程，重要资料请自行备份。

**仓库里没有**：个人资料、真实招投标文件、Qdrant 向量备份、模型权重。

## 已知局限

1. **索引重建非事务式**：`unified_indexer.index_parsed()` 是先删旧向量再写新向量，
   中途失败会丢数据。本版本已限制覆盖重建入口，但**不要在未备份的知识库上重建/迁移**。
2. **注册表是 JSON 文件**：适合单机单进程，不承诺并发写入安全。换 SQLite 属于后续任务。
3. **引用有效 ≠ 结论正确**：校验只确认 `[E1]` 这类编号存在，不确认该证据支撑该结论。
4. **无图像语义理解**：截图只走 OCR 提文字。
5. **不自动获取政策**：政策有效性取决于你上传的资料范围与版本。
6. **表格与公式**：复杂表格、公式的全量准确解析不在当前承诺内。

更完整的技术背景见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

## 更多文档

| 文档 | 内容 |
| --- | --- |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | 全链路、模块边界、设计取舍 |
| [docs/CONFIGURATION.md](docs/CONFIGURATION.md) | 全部环境变量与默认值 |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | 启动、检索、模型常见故障 |
| [CHANGELOG.md](CHANGELOG.md) | 版本变更与路线图 |
| [SECURITY.md](SECURITY.md) | 安全边界与漏洞报告方式 |

## 贡献

欢迎提 issue 和 PR。开始之前请读 [CONTRIBUTING.md](CONTRIBUTING.md)，
参与本项目即表示同意遵守 [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)。

**请不要在 issue / PR 里提交真实文档内容、客户名称或密钥。**

## 许可

[MIT](LICENSE) © 2026 lyh-98

## 致谢

检索与解析部分保留了原项目积累的实现：Qdrant、BGE 向量检索、BM25/RRF 融合、
Cross-Encoder 精排，以及 PDF/DOCX/PPT(X)/图片/OCR 解析模块。重做的是产品主流程、
页面职责与问答编排。
