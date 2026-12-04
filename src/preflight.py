"""基本运行依赖检查；不会联网下载模型。"""
from __future__ import annotations
from importlib.util import find_spec
from urllib.request import urlopen

PACKAGES=('streamlit','jieba','rank_bm25','qdrant_client','sentence_transformers','fitz','docx','PIL')

def check():
    absent=[name for name in PACKAGES if find_spec(name) is None]
    if absent:
        print('缺少 Python 模块：'+', '.join(absent))
        print('请先执行：python -m pip install -r requirements.txt')
    else:
        print('主要 Python 依赖检查通过。')
    for label,url in [('Qdrant','http://127.0.0.1:7333/collections'),('Ollama','http://127.0.0.1:11434/api/tags')]:
        try:
            with urlopen(url,timeout=3) as response:
                print(f'{label}: HTTP {response.status}')
        except Exception as exc:
            print(f'{label}: 未连接成功（{type(exc).__name__}）')
    return not absent

if __name__=='__main__':
    raise SystemExit(0 if check() else 1)
