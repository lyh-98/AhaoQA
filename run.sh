#!/usr/bin/env bash
#
# 阿浩问答平台 · 启动脚本
#
# 为什么需要它：
#   本机 PATH 里的 python3 / python 不一定是项目 .venv（例如某些编辑器自带的
#   解释器排在前面），用错解释器启动就会报
#       ModuleNotFoundError: No module named 'jieba'
#   这个脚本把解释器写死为项目自己的 .venv/bin/python，不再依赖 PATH。
#
# 用法：
#   ./run.sh              # 默认 http://127.0.0.1:8501
#   PORT=8600 ./run.sh    # 换端口
#
set -euo pipefail

cd "$(dirname "$0")"

VENV_PY=".venv/bin/python"
PORT="${PORT:-8501}"

# 依赖存在性检查。
# 用 find_spec 而不是真 import：import 一次 sentence_transformers / torch 要十几秒，
# 而 find_spec 只查包在不在，几十毫秒就完事。
CHECK_SCRIPT='import importlib.util as u, sys
mods = "streamlit jieba rank_bm25 qdrant_client sentence_transformers fitz docx PIL rapidocr_onnxruntime".split()
missing = [m for m in mods if u.find_spec(m) is None]
if missing:
    print("缺少模块：" + " ".join(missing))
    sys.exit(1)'

# ---------- 1. 没有 .venv 就先建 ----------
if [ ! -x "$VENV_PY" ]; then
    echo "找不到 .venv，正在创建（Python 3.12）……"
    if command -v python3.12 >/dev/null 2>&1; then
        python3.12 -m venv .venv
    else
        echo "错误：本机没有 python3.12。请先安装 Python 3.12 再重试。" >&2
        exit 1
    fi
    "$VENV_PY" -m pip install --upgrade pip
    "$VENV_PY" -m pip install -r requirements.txt
fi

echo "解释器：$(cd "$(dirname "$VENV_PY")" && pwd)/$(basename "$VENV_PY")"

# ---------- 2. 依赖缺失时自动补装 ----------
if ! "$VENV_PY" -c "$CHECK_SCRIPT" >/dev/null 2>&1; then
    echo "检测到依赖缺失，开始安装 requirements.txt（首次可能要几分钟）……"
    "$VENV_PY" -m pip install -r requirements.txt
fi

# 再查一次：仍缺就明确报错，不要等到浏览器里抛 traceback
if ! "$VENV_PY" -c "$CHECK_SCRIPT"; then
    echo "依赖仍不完整。请手动执行：" >&2
    echo "    $VENV_PY -m pip install -r requirements.txt" >&2
    exit 1
fi

# ---------- 3. 服务连通性（Qdrant / Ollama）----------
echo "依赖检查："
"$VENV_PY" src/preflight.py || true

echo
echo "启动中…… 浏览器打开 http://127.0.0.1:${PORT}"
exec "$VENV_PY" -m streamlit run src/streamlit_app.py \
    --server.fileWatcherType none \
    --server.address 127.0.0.1 \
    --server.port "$PORT"
