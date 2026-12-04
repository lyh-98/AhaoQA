# 更新日志

本文件记录所有值得注意的变更。
格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

### 计划中

- 事务式索引重建（当前是「先删旧向量、再写新向量」，重建失败会丢数据）
- JSON 注册表迁移到 SQLite，支持并发与事务
- `.xlsx / .xls / .csv` 结构化解析（当前明确不宣称支持 Excel）
- 知识库级别的增量索引，避免整库重建

## [0.1.0] - 2026-12-04

首个公开版本。定位是**可用的最小闭环**，不是完整产品。

### 新增

- 四个页面的主流程：智能问答、搜索原文、文档管理、我的知识库
- 混合检索：BGE 向量检索 + BM25 + RRF 融合 + Cross-Encoder 精排
- 单次 LLM 调用作答，回答带 `[E1]` 式可展开原文引用
- 证据编号校验：模型编造不存在的引用会被标记为无效
- 多格式解析：PDF、DOCX、PPT、PPTX、JPG/PNG（含 OCR）
- 多知识库隔离，检索不会串库
- 文档注册表、索引状态、删除文档及对应向量
- 启动自检与自动重启：解释器或依赖不对时给出可操作提示，而非 traceback
- 单文件配置入口 `src/rag_config.py`，全部参数可用环境变量覆盖，支持 `.env`

### 工程化

- `run.sh` 一键启动，固定使用项目 `.venv`
- Makefile 常用命令（`make run / test / lint / check`）
- GitHub Actions：三平台 × Python 3.12 的 lint + 测试
- ruff、pre-commit、`.editorconfig`、Dependabot

### 已知限制

- 索引重建非事务式，**不要在未备份的知识库上重建**
- 注册表为 JSON 文件，适合单机单进程
- OCR 对扫描件、手写、低质量图片的准确度需要人工复核
- 纯文本问答不具备图像语义理解能力
- 不做实时政策获取，也无法自动判断政策是否仍有效

[Unreleased]: https://github.com/lyh-98/AhaoQA/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/lyh-98/AhaoQA/releases/tag/v0.1.0
