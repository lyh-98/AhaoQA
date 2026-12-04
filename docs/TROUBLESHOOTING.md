# 常见问题排查

## 报 `ModuleNotFoundError: No module named 'jieba'`

**通常不用管**——`src/streamlit_app.py` 开头会自检，并且会自己修好：

| 情况 | 自动处理 |
| --- | --- |
| 当前解释器缺依赖，但项目 `.venv` 齐全 | 用 `.venv/bin/python` 原地重启（同一端口，页面刷新即可） |
| 依赖齐全，但用 `python src/streamlit_app.py` 直接跑 | 自动改用 `streamlit run` 重启，补上服务器 |
| `.venv` 也缺依赖 | 页面显示缺哪个包、当前解释器路径、该执行什么命令 |

控制台会打一行 `[启动] …… 改用 …… 重新启动`，说明发生了什么。
两次重启用环境变量 `AHAOQA_RELAUNCH` 标记，不会循环。

即便如此，仍建议直接用 `./run.sh` 或 `make run`，省掉这次重启。

判断到底是哪个解释器在跑：

```bash
which -a python3            # 看排在前面的到底是哪个
.venv/bin/python -c "import jieba; print('venv 里是有的')"
```

本机实测过的坑：`/opt/anaconda3/bin/python` 装了 streamlit 但**没有 jieba**，
而 PATH 里排第一的 `python3` 又是编辑器自带的 3.13。这两条都会导致本错误。

## 页面能打开，但问答一直失败

按顺序排查，**不要跳过第二步**——大部分"答非所问"其实是检索问题，不是模型问题。

1. **先看 `preflight.py` 的输出**
   ```bash
   .venv/bin/python src/preflight.py
   ```
   它会打印 Qdrant / Ollama 连通性和当前生效的 Collection 名。

2. **用「搜索原文」页验证索引**
   输入一个你**确定原文里存在**的短语。搜不到 → 问题在解析或入库，不在模型。
   常见原因：扫描件没开 OCR、页眉页脚清洗过度、文件其实没索引成功。

3. **确认模型名对得上**
   ```bash
   ollama list                  # 看真实存在的模型名
   curl -s http://127.0.0.1:11434/api/tags | head -c 300
   ```
   `OLLAMA_MODEL` 写成 `qwen3`（没有 `:8b`）也可能匹配不上。

## 界面显示"已找到证据但模型生成失败"

这是**符合预期**的行为，不是 bug。含义是：检索成功、证据存在，但调用 Ollama 出错
（超时、模型没加载、显存不足）。

设计上刻意把"没有证据"和"生成失败"分开显示，避免把模型故障误导成"原文不存在"。

排查：

```bash
# 直接测一次生成，绕开界面
curl http://127.0.0.1:11434/api/generate -d '{"model":"qwen3:8b","prompt":"你好","stream":false}'
```

- 超时 → 调大 `LLM_TIMEOUT`
- 显存不足 → 换小模型，或关闭 `LLM_THINK`
- 连接被拒 → Ollama 没启动：`ollama serve`

## 检索结果串库了

知识库隔离靠 Qdrant payload 里的 `project_id` / `knowledge_base_id` 过滤。
串库通常是这两种情况：

1. 索引写入时 payload 缺少 `knowledge_base_id`（多见于老的迁移数据）
2. 检索时没有传 `project_id`

验证方式：在「搜索原文」选一个只有一份文档的知识库，用一个只存在于另一知识库的短语搜索，
应当搜不到。

## 上传后一直停在"待索引"

解析失败会在文档状态里给出原因，常见于：

- `.ppt` 旧格式需要外部转换器（LibreOffice 或 PowerPoint）
- 图片型 PDF 没有可用 OCR 后端
- 加密 / 损坏的 PDF

看具体错误：

```bash
.venv/bin/python -c "
import sys; sys.path.insert(0,'src')
from document_manager import DocumentManager
m = DocumentManager()
for d in m.list_documents():
    if d.get('status') != 'indexed':
        print(d.get('filename'), d.get('status'), d.get('error') or d.get('message'))
"
```

## 首次启动卡在下载模型

默认 `HF_HUB_OFFLINE=1`，是为了避免每次启动都探测网络。
需要下载 BGE 模型时临时关掉：

```bash
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 ./run.sh
```

模型下完会进 `~/.cache/huggingface/`，之后保持默认离线设置即可。

## 端口被占用

```bash
lsof -i :8501              # 看谁占着
PORT=8600 ./run.sh         # 或者直接换端口
```

## 测试跑不过

先确认是用项目解释器跑的：

```bash
.venv/bin/python -m pytest -q tests
make test                  # 等价，且会自动用 .venv/bin/python
```

测试只依赖标准库和 pytest，**不需要** Qdrant / Ollama / 模型文件。
如果 `make test` 报缺 pytest，说明装的是 `requirements.txt` 而不是 `requirements-dev.txt`。

## 还是解决不了

提 issue 时请附上：

- `preflight.py` 的完整输出
- 操作系统、Python 版本（`.venv/bin/python -V`）
- 报错原文（截图或文本）
- **不要**附真实文档内容，用自己编的样例替换
