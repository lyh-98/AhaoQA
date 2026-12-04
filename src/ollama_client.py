"""最小化本地 Ollama 调用；不依赖业务分析模块。"""
from __future__ import annotations
import json
from urllib.request import Request, urlopen
from rag_config import OLLAMA_MODEL, OLLAMA_URL


def generate(prompt: str, *, timeout: int = 180) -> str:
    endpoint = OLLAMA_URL.rstrip('/')
    if not endpoint.endswith('/api/chat'):
        endpoint += '/api/chat'
    req = Request(endpoint, data=json.dumps({
        'model': OLLAMA_MODEL,
        'messages':[{'role':'user','content':prompt}],
        'stream':False,'think':False,'options':{'temperature':0,'num_ctx':8192,'num_predict':1200},
    },ensure_ascii=False).encode('utf-8'),headers={'Content-Type':'application/json'})
    with urlopen(req,timeout=timeout) as response:
        data = json.load(response)
    return str((data.get('message') or {}).get('content') or '')
