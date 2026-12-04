# 贡献指南

感谢你愿意改进阿浩问答平台。这个项目的核心目标很克制：**先把原文找对，再根据证据回答**。
任何让"回答看起来很聪明、但证据对不上"的改动，都不符合项目方向。

## 开始之前

1. 读一遍 [README](README.md)，确认你要做的事属于项目当前范围。
2. 搜一下 [已有 issue](https://github.com/lyh-98/AhaoQA/issues)，避免重复。
3. 大改动（新的检索策略、换模型、改数据存储）**先开 issue 讨论**，不要直接提 PR。

## 开发环境

```bash
git clone git@github.com:lyh-98/AhaoQA.git
cd AhaoQA
make install-dev     # 建 .venv 并装运行 + 开发依赖
make check           # lint + 编译 + 测试，应当全绿
make run             # 启动，http://127.0.0.1:8501
```

跑应用还需要本地的 **Qdrant** 与 **Ollama**（见 README「前置依赖」）。
如果只改 `qa_service.py`、`text_cleaner.py` 这类纯逻辑代码，可以不启动服务，直接跑测试。

## 提交前必须通过

```bash
make lint     # ruff check src tests
make test     # pytest
make check    # 两者合并，CI 跑的就是这套
```

不想每次手动跑，可以启用提交前钩子：

```bash
.venv/bin/pre-commit install
```

## 代码约定

- **Python 3.12**，不引入需要编译的系统级依赖（OCR / 解析器已有的除外）。
- 配置只从 `src/rag_config.py` 读，不在别处硬编码端口、模型名、Collection 名。
- 新增可配置项时，同步更新 `.env.example` 和 `docs/CONFIGURATION.md`。
- 注释写**为什么**，不写**是什么**。中文注释，与现有风格一致。
- 单行长度上限 120；项目里允许 `a = 1; b = 2` 的紧凑写法（ruff 已放行）。
- 提交信息用 Conventional Commits：`feat:` `fix:` `docs:` `refactor:` `test:` `chore:`。

## 隐私红线

**不要**在 issue、PR、测试用例或截图里提交真实文档内容、招投标资料、客户名称、
本机绝对路径、API Key 或 Token。复现问题时请用自己编的样例文本。

## 测试要求

- 修 bug 请附带能复现该 bug 的测试。
- 改 `qa_service.py` 的编排逻辑（证据选择、引用校验、错误分类）必须有对应断言。
- 涉及 Qdrant / Ollama 的集成测试请加 `@pytest.mark.skipif`，让 CI 在没有服务时也能通过。

## 提 PR

1. 从 `main` 拉分支，命名 `feat/xxx`、`fix/xxx`。
2. 一个 PR 做一件事，改动尽量小。
3. 按 PR 模板填写：**改了什么、为什么、怎么验证的**。
4. CI 全绿后再请求评审。

## 行为准则

参与本项目即表示同意遵守 [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)。
