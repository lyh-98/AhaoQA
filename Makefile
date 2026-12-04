# 阿浩问答平台 · 常用命令
#
# 目标：不用记住那一长串 streamlit 参数，也不用记 ruff / pytest 的调用方式。
#   make            # 等价 make help
#   make run        # 启动（默认 8501）
#   make test       # 跑测试
#   make check      # 提交前全套检查（lint + 编译 + 测试）

SHELL := /bin/bash
PY    := .venv/bin/python
PORT  ?= 8501

.PHONY: help venv install install-dev run preflight test cov lint fmt check clean

help:  ## 显示所有可用命令
	@echo "可用命令："
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

venv:  ## 创建 .venv（已存在则跳过）
	@test -x $(PY) || python3.12 -m venv .venv

install: venv  ## 安装运行依赖
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

install-dev: venv  ## 安装运行 + 开发依赖
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements-dev.txt

run:  ## 启动应用（PORT=8600 make run 可换端口）
	@test -x $(PY) || $(MAKE) install
	PORT=$(PORT) ./run.sh

preflight:  ## 只检查依赖与 Qdrant/Ollama 连通性，不启动界面
	$(PY) src/preflight.py

test:  ## 运行测试
	$(PY) -m pytest

cov:  ## 运行测试并输出覆盖率
	$(PY) -m pytest --cov=src --cov-report=term-missing

lint:  ## 静态检查（不修改文件）
	$(PY) -m ruff check src tests

fmt:  ## 自动修复可修复的问题
	$(PY) -m ruff check --fix src tests

check: lint test  ## 提交前检查：lint + 测试
	$(PY) -m compileall -q src

clean:  ## 清理缓存（不动 .venv 与用户数据）
	@find . -type d -name __pycache__ -not -path "./.venv/*" -exec rm -rf {} + 2>/dev/null || true
	@rm -rf .pytest_cache .ruff_cache
	@echo "已清理 __pycache__ / .pytest_cache / .ruff_cache"
