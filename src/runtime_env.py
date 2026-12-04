"""运行时环境兜底：临时目录不可用时的降级处理。

背景
----
受限环境（沙箱、只读 /tmp、CI）里 `tempfile.gettempdir()` 会直接抛
FileNotFoundError，而且是在 **import torch 时**抛的——表现为一堆看不懂的
transformers 堆栈，实际根因只是“没有可写临时目录”。

这里在进程启动早期探测一次，不可用就把 tempfile 指到项目内的 .tmp，
避免把环境问题伪装成模型加载失败。
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FALLBACK_TMP = ROOT / ".tmp"


def ensure_tempdir() -> dict:
    """确保存在可写的临时目录，返回诊断信息。

    只在默认目录确实不可用时才改全局设置，正常环境（用户本机）行为不变。
    """

    current = os.environ.get("TMPDIR", "")

    try:
        directory = tempfile.gettempdir()

        if directory and os.access(directory, os.W_OK):
            return {"ok": True, "tempdir": directory, "fallback": False}
    except Exception:  # noqa: BLE001 - 探测失败就是要走兜底
        pass

    FALLBACK_TMP.mkdir(parents=True, exist_ok=True)

    # 固定为字符串后，tempfile 不再做“创建并删除探测文件”的动作，
    # 这也是受限环境里唯一稳定的做法
    tempfile.tempdir = str(FALLBACK_TMP)
    os.environ["TMPDIR"] = str(FALLBACK_TMP)

    return {
        "ok": True,
        "tempdir": str(FALLBACK_TMP),
        "fallback": True,
        "previous": current,
    }


def self_test() -> None:
    info = ensure_tempdir()
    assert info["ok"] is True
    assert Path(info["tempdir"]).exists()

    # 兜底后必须能真正创建临时目录
    created = tempfile.mkdtemp()
    assert Path(created).exists()

    print("runtime_env self_test ok ->", info)


if __name__ == "__main__":
    import sys

    if "--self-test" in sys.argv:
        self_test()
    else:
        print(ensure_tempdir())
