"""JSON 注册表的原子写入（跨平台）。

为什么需要单独一个模块
----------------------
`os.replace()` 是 POSIX 上标准的原子替换写法，用来保证“要么是旧文件、
要么是新文件，绝不会读到写了一半的 JSON”。但它在下面几种情况下会直接抛错：

· **Windows**：目标文件正被别的进程打开（杀毒软件正在扫描、资源管理器
  正在预览、上一个进程还没退干净），`MoveFileEx` 会被拒绝；
· 只读目录、部分网络盘/同步盘（OneDrive、坚果云）同样会拒绝替换。

注册表写失败的后果很重：用户刚上传的文档、刚新建的知识库会全部消失。
所以这里做三级降级，宁可牺牲一次原子性，也不能让保存直接失败：

    1. 原子替换（首选，POSIX/Windows 都正常时的路径）
    2. 短暂重试 —— Windows 上的占用往往是瞬时的，几十毫秒后就放开了
    3. 直接覆盖写 —— 不加锁、不 rename，最朴素也最不容易被拒

调用方可以从返回值知道实际走了哪一级，需要时记进日志或诊断信息。
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
import time
from pathlib import Path

# 重试次数与间隔：Windows 上杀毒扫描单个 JSON 通常 <100ms，
# 3 次 × 50ms 足够覆盖绝大多数瞬时占用，又不会把界面卡住。
DEFAULT_RETRIES = 3
DEFAULT_RETRY_DELAY = 0.05

# 实际使用的写入策略
STRATEGY_ATOMIC = "atomic"    # 一次替换成功
STRATEGY_RETRY = "retry"      # 重试后替换成功
STRATEGY_DIRECT = "direct"    # 降级为直接覆盖写


def write_json(
    path: Path,
    data,
    *,
    indent: int = 2,
    retries: int = DEFAULT_RETRIES,
    retry_delay: float = DEFAULT_RETRY_DELAY,
    temp_prefix: str = ".tmp_",
) -> str:
    """把 `data` 以 JSON 写入 `path`，返回实际使用的策略名。

    参数
    ----
    path:    目标文件。父目录不存在会自动创建。
    data:    任何 `json.dump` 能序列化的对象。
    indent:  缩进，默认 2 —— 注册表是给人排查用的，不追求紧凑。
    retries: 原子替换失败后的重试次数。
    temp_prefix: 中间文件名前缀，便于在目录里认出来。

    异常
    ----
    只有三种情况会抛：目录建不出来、序列化失败、连直接覆盖写都失败。
    普通的重试与降级不抛异常，只体现在返回值里。
    """

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    # 先序列化再落盘：序列化失败（比如混进了 set）不应该留下半个文件
    payload = json.dumps(data, ensure_ascii=False, indent=indent)

    # ---- 第 1、2 级：写临时文件 + 原子替换（带重试）----
    last_error: OSError | None = None

    for attempt in range(max(0, retries) + 1):
        temp_path: Path | None = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=target.parent,
                prefix=temp_prefix,
                suffix=".tmp",
                delete=False,
            ) as file:
                temp_path = Path(file.name)
                file.write(payload)
                file.flush()
                os.fsync(file.fileno())

            os.replace(temp_path, target)

            # 替换成功后临时文件已经不存在了，不需要再删
            return STRATEGY_ATOMIC if attempt == 0 else STRATEGY_RETRY

        except OSError as exc:
            last_error = exc

            # 替换失败时临时文件还在：能删就删，删不掉也不能因此中断保存。
            # （删不掉通常意味着环境限制，此时第 3 级会接手。）
            if temp_path is not None:
                with contextlib.suppress(OSError):
                    temp_path.unlink(missing_ok=True)

            if attempt < retries:
                time.sleep(retry_delay * (attempt + 1))

    # ---- 第 3 级：直接覆盖写 ----
    # 打开同一路径做截断写，不涉及删除/改名，被占用时由操作系统排队，
    # 不会像 rename 那样直接抛。代价是写入过程中如果进程被杀，
    # 文件可能是空的一半——好在这只发生在前面两步都失败的环境里。
    try:
        with target.open("w", encoding="utf-8") as file:
            file.write(payload)
            file.flush()
            os.fsync(file.fileno())
    except OSError:
        # 三级全失败才是真的写不进去，这时把最初的错误抛给调用方更有用
        raise last_error or OSError(f"无法写入 {target}")

    return STRATEGY_DIRECT


def read_json(path: Path, default):
    """读 JSON；文件不存在或内容损坏时返回 `default`。

    注册表读失败不应该让应用起不来，这条约定在三个 manager 里是一致的，
    所以收到这里统一实现。
    """

    target = Path(path)

    if not target.exists():
        return default

    try:
        with target.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        return default
