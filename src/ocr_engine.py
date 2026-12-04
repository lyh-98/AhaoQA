"""本地离线 OCR 引擎：跨平台多后端（RapidOCR / Apple Vision / Tesseract）。

为什么重写
----------
上一版只接了 macOS Vision（Swift 调系统框架），在 Windows / Linux 上直接返回
`ocr_unsupported_platform`——也就是「扫描件、截图、扫描 PDF 全部不可用」。
这违反产品要求：**所有功能必须在所有系统的电脑上可用**。

现在的做法
----------
把「后端」抽象出来，同一套 `recognize_images()` 接口后面挂三种实现：

+----------------+-----------------------------+-----------------------------+
| 后端            | 平台                        | 说明                        |
+================+=============================+=============================+
| rapidocr       | Windows / Linux / macOS     | **默认**。pip 装、纯 CPU、   |
|                |                             | ONNX 模型随包，完全离线      |
| apple-vision   | 仅 macOS                    | 可选加速后端，零下载、质量好  |
| tesseract      | Windows / Linux / macOS     | 系统装了 tesseract 才可用    |
+----------------+-----------------------------+-----------------------------+

默认优先级是 `rapidocr → apple-vision → tesseract`：把跨平台后端放第一位，
保证同一份文件在 Mac、Windows、Linux 上用**同一套识别逻辑**，行为可复现。
需要换后端时设环境变量 `OCR_ENGINE=apple-vision`（或 tesseract / auto）。

不变的三条底线
--------------
1. **绝不用「0 个文字块」冒充「文件里没有内容」**：后端不可用 / 识别失败必须
   返回带错误码的故障，由上层把文件标成 failed 或 partial。
2. **置信度缺失就是 None**，不填 1.0。
3. **bbox 统一归一化 (x, y, w, h)**，原点左上，前端可以直接按比例定位。
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parent

from error_taxonomy import COMPONENT_PARSER, SystemFault  # noqa: E402

SWIFT_SOURCE = ROOT / "tools" / "ocr_vision.swift"
SWIFT_BINARY = ROOT / "tools" / "bin" / "ocr_vision"
TMP_DIR = ROOT / ".tmp"

# ---------- 后端标识 ----------
BACKEND_RAPIDOCR = "rapidocr"
BACKEND_VISION = "apple-vision"
BACKEND_TESSERACT = "tesseract"
BACKEND_NONE = "none"

# 跨平台优先：先保证任何系统上都能跑，再考虑 mac 专属加速
BACKEND_ORDER = [BACKEND_RAPIDOCR, BACKEND_VISION, BACKEND_TESSERACT]

# 引擎不可用时的统一故障码
CODE_UNAVAILABLE = "ocr_unavailable"
CODE_FAILED = "ocr_failed"
# 历史代码里出现过，保留常量避免外部判断失效（新版本不会再返回它）
CODE_UNSUPPORTED = "ocr_unsupported_platform"

LANGUAGES = ["zh", "en"]

# 低置信阈值
#
# 不同引擎的置信度分布差别很大（Vision 对中文行常见 0.5，RapidOCR 常见 0.85+），
# 所以阈值压到 0.3 以下，避免把正常文本大面积误判成低质量；真正的识别问题
# 交给可疑字符占比去抓。
LOW_CONFIDENCE = 0.3

# 可疑字符：既不是中日韩汉字、也不是 ASCII 可见字符、也不是常见中文标点
_SUSPICIOUS_RATIO_LIMIT = 0.15


# ==========================================================
# 一、数据结构
# ==========================================================


@dataclass
class OcrBlock:
    """一行识别结果。

    bbox 为归一化坐标 (x, y, w, h)，原点在左上角，便于前端直接按比例定位。
    """

    text: str
    bbox: tuple[float, float, float, float] | None = None
    confidence: float | None = None
    order: int = 0

    def as_dict(self) -> dict:
        return {
            "text": self.text,
            "bbox": list(self.bbox) if self.bbox else None,
            "confidence": self.confidence,
            "order": self.order,
        }

    @property
    def region(self) -> str:
        """区域描述，用于“图片·OCR区域N”这类引用。"""

        return f"OCR区域{self.order}"


@dataclass
class OcrPage:
    ok: bool
    blocks: list[OcrBlock] = field(default_factory=list)
    page_size: tuple[int, int] = (0, 0)
    engine: str = BACKEND_NONE
    engine_version: str = ""
    elapsed_ms: int = 0
    fault: SystemFault | None = None

    @property
    def text(self) -> str:
        return "\n".join(block.text for block in self.blocks)

    @property
    def char_count(self) -> int:
        return sum(len(block.text) for block in self.blocks)

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "page_size": list(self.page_size),
            "engine": self.engine,
            "engine_version": self.engine_version,
            "elapsed_ms": self.elapsed_ms,
            "blocks": [block.as_dict() for block in self.blocks],
            "fault": self.fault.as_dict() if self.fault else None,
        }


def _fault(code: str, message: str, detail: str = "", remedy: str = "") -> SystemFault:
    return SystemFault(
        component=COMPONENT_PARSER,
        code=code,
        message=message,
        detail=detail,
        remedy=remedy,
    )


def _writable_tmp() -> Path:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    return TMP_DIR


# ==========================================================
# 二、后端基类
# ==========================================================


class OcrBackend:
    """后端统一接口。

    子类只需实现 `available` / `recognize`；坐标换算、排序、故障包装等
    公共逻辑都在这里，避免三个实现各写一套、行为不一致。
    """

    name: str = BACKEND_NONE
    label: str = ""
    platforms: tuple[str, ...] = ("Windows", "Linux", "Darwin")
    install_hint: str = ""

    # ---------- 可用性 ----------

    def available(self) -> tuple[bool, str]:
        """返回 (是否可用, 不可用原因)。**不允许抛异常**。"""

        raise NotImplementedError

    def version(self) -> str:
        return ""

    # ---------- 识别 ----------

    def recognize(
        self,
        paths: list[Path],
        languages: list[str],
        orientation: int,
    ) -> dict[str, dict]:
        """识别多张图片。

        返回 {绝对路径: {"ok": bool, "blocks": [...], "page_size": [w,h],
                         "error": str, "elapsed_ms": int}}。
        单张失败只影响自己，不抛异常。
        """

        raise NotImplementedError

    # ---------- 公共小工具 ----------

    @staticmethod
    def _size(path: Path) -> tuple[int, int]:
        try:
            from PIL import Image

            with Image.open(path) as image:
                return image.size
        except Exception:  # noqa: BLE001 - 尺寸拿不到不影响识别
            return (0, 0)

    @staticmethod
    def box_to_bbox(points, width: int, height: int):
        """四点多边形 → 归一化 (x, y, w, h)。

        RapidOCR / Tesseract 给的都是像素坐标，Vision 给的是归一化坐标，
        统一在这里换算，保证下游只面对一种约定。
        """

        if not points or not width or not height:
            return None

        xs = [float(point[0]) for point in points]
        ys = [float(point[1]) for point in points]

        x0, x1 = max(0.0, min(xs)), min(float(width), max(xs))
        y0, y1 = max(0.0, min(ys)), min(float(height), max(ys))

        if x1 <= x0 or y1 <= y0:
            return None

        return (
            round(x0 / width, 4),
            round(y0 / height, 4),
            round((x1 - x0) / width, 4),
            round((y1 - y0) / height, 4),
        )

    @staticmethod
    def reading_order(blocks: list[dict]) -> list[dict]:
        """按「先上后下、同排先左后右」排序，避免检测顺序把表格读串行。"""

        if not blocks:
            return blocks

        heights = [b["bbox"][3] for b in blocks if b.get("bbox")]
        tolerance = (sum(heights) / len(heights) * 0.6) if heights else 0.01

        def key(item: dict):
            bbox = item.get("bbox") or (0, 0, 0, 0)
            row = round(bbox[1] / tolerance) if tolerance else 0
            return (row, bbox[0])

        return sorted(blocks, key=key)


# ==========================================================
# 三、后端一：RapidOCR（默认，全平台）
# ==========================================================


class RapidOcrBackend(OcrBackend):
    """RapidOCR（ONNX Runtime）。模型随 pip 包分发，首次使用不需要联网。"""

    name = BACKEND_RAPIDOCR
    label = "RapidOCR（ONNX，跨平台）"
    install_hint = "pip install rapidocr_onnxruntime"

    _engine = None

    def available(self) -> tuple[bool, str]:
        if importlib.util.find_spec("rapidocr_onnxruntime") is None:
            return False, f"未安装 {self.install_hint}"
        return True, ""

    def version(self) -> str:
        try:
            from importlib.metadata import version

            return f"rapidocr_onnxruntime {version('rapidocr_onnxruntime')}"
        except Exception:  # noqa: BLE001
            return ""

    def _load(self):
        """惰性加载：模型初始化约 1~2 秒，只在真的要识别时做。"""

        if RapidOcrBackend._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            RapidOcrBackend._engine = RapidOCR()

        return RapidOcrBackend._engine

    def recognize(self, paths, languages, orientation) -> dict[str, dict]:
        out: dict[str, dict] = {}

        try:
            engine = self._load()
        except Exception as exc:  # noqa: BLE001 - 依赖装坏要原样报出来
            message = f"{type(exc).__name__}: {exc}"
            for path in paths:
                out[str(path)] = {"ok": False, "error": message}
            return out

        for path in paths:

            started = time.perf_counter()

            try:
                target = _rotated_copy(path, orientation)
                result, _elapse = engine(str(target))
            except Exception as exc:  # noqa: BLE001
                out[str(path)] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                continue

            width, height = self._size(path)

            blocks: list[dict] = []

            for item in result or []:
                # RapidOCR 返回 [box(4点), text, score]
                if not item or len(item) < 3:
                    continue

                text = str(item[1] or "").strip()

                if not text:
                    continue

                blocks.append({
                    "text": text,
                    "bbox": self.box_to_bbox(item[0], width, height),
                    "confidence": round(float(item[2]), 4) if item[2] is not None else None,
                })

            blocks = self.reading_order(blocks)

            for index, block in enumerate(blocks, start=1):
                block["order"] = index

            out[str(path)] = {
                "ok": True,
                "blocks": blocks,
                "page_size": [width, height],
                "elapsed_ms": int((time.perf_counter() - started) * 1000),
            }

        return out


# ==========================================================
# 四、后端二：Apple Vision（仅 macOS，可选加速）
# ==========================================================


class VisionBackend(OcrBackend):
    """Apple Vision：macOS 系统能力，零下载、中文质量好。

    只在 macOS 启用；其他系统 `available()` 返回 False，不会影响默认链路。
    """

    name = BACKEND_VISION
    label = "Apple Vision（仅 macOS）"
    platforms = ("Darwin",)
    install_hint = "安装 Xcode Command Line Tools（xcode-select --install）"

    def available(self) -> tuple[bool, str]:
        if platform.system() != "Darwin":
            return False, f"{self.label} 只能在 macOS 上使用"
        if SWIFT_BINARY.exists():
            return True, ""
        if shutil.which("swiftc") is None:
            return False, self.install_hint
        if not SWIFT_SOURCE.exists():
            return False, f"缺少源码 {SWIFT_SOURCE}"
        # 有编译器就认为可用：真正编译放在 build() 里，失败会带故障返回
        return True, "首次使用需要编译（约 10~30 秒）"

    def version(self) -> str:
        return _source_version()

    def build(self, force: bool = False) -> dict:
        """编译 Swift 源码为本地二进制。失败不抛异常，把原因放进 fault。"""

        if platform.system() != "Darwin":
            return {
                "ok": False,
                "rebuilt": False,
                "binary": str(SWIFT_BINARY),
                "version": "",
                "fault": _fault(
                    CODE_UNAVAILABLE,
                    "Apple Vision 后端只能在 macOS 上使用",
                    detail=f"platform={platform.system()}",
                    remedy="改用默认的 RapidOCR 后端（pip install rapidocr_onnxruntime）。",
                ).as_dict(),
            }

        if SWIFT_BINARY.exists() and not force and not _needs_rebuild():
            return {
                "ok": True,
                "rebuilt": False,
                "binary": str(SWIFT_BINARY),
                "version": _source_version(),
                "fault": None,
            }

        swiftc = shutil.which("swiftc")

        if not swiftc:
            return {
                "ok": False,
                "rebuilt": False,
                "binary": str(SWIFT_BINARY),
                "version": "",
                "fault": _fault(
                    CODE_UNAVAILABLE,
                    "未找到 Swift 编译器，无法启用 Apple Vision OCR",
                    detail="swiftc not found in PATH",
                    remedy="安装 Xcode Command Line Tools（xcode-select --install）后重试。",
                ).as_dict(),
            }

        if not SWIFT_SOURCE.exists():
            return {
                "ok": False,
                "rebuilt": False,
                "binary": str(SWIFT_BINARY),
                "version": "",
                "fault": _fault(
                    CODE_UNAVAILABLE,
                    "OCR 源码缺失，无法编译",
                    detail=str(SWIFT_SOURCE),
                    remedy="确认 tools/ocr_vision.swift 存在。",
                ).as_dict(),
            }

        SWIFT_BINARY.parent.mkdir(parents=True, exist_ok=True)
        tmp = _writable_tmp()

        # 沙箱/受限环境下 /tmp 可能不可用，把编译器自己的临时目录也指到项目内
        env = dict(os.environ)
        env["TMPDIR"] = str(tmp)
        env.setdefault("PYTHONDONTWRITEBYTECODE", "1")

        started = time.time()

        try:
            proc = subprocess.run(
                [
                    swiftc,
                    "-module-cache-path", str(tmp / "mcache"),
                    "-o", str(SWIFT_BINARY),
                    str(SWIFT_SOURCE),
                ],
                capture_output=True,
                text=True,
                timeout=300,
                env=env,
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "rebuilt": False,
                "binary": str(SWIFT_BINARY),
                "version": "",
                "fault": _fault(
                    CODE_UNAVAILABLE,
                    "OCR 引擎编译超时",
                    detail="swiftc timeout 300s",
                    remedy="重试一次；仍然超时请检查 Xcode CLT 是否完整。",
                ).as_dict(),
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": False,
                "rebuilt": False,
                "binary": str(SWIFT_BINARY),
                "version": "",
                "fault": _fault(
                    CODE_UNAVAILABLE,
                    "OCR 引擎编译失败",
                    detail=f"{type(exc).__name__}: {exc}",
                    remedy="手动执行 swiftc tools/ocr_vision.swift 查看完整错误。",
                ).as_dict(),
            }

        if proc.returncode != 0 or not SWIFT_BINARY.exists():
            return {
                "ok": False,
                "rebuilt": False,
                "binary": str(SWIFT_BINARY),
                "version": "",
                "fault": _fault(
                    CODE_UNAVAILABLE,
                    "OCR 引擎编译失败",
                    detail=(proc.stderr or proc.stdout or "").strip()[:600],
                    remedy="手动执行 swiftc tools/ocr_vision.swift 查看完整错误。",
                ).as_dict(),
            }

        return {
            "ok": True,
            "rebuilt": True,
            "binary": str(SWIFT_BINARY),
            "version": _source_version(),
            "elapsed_seconds": round(time.time() - started, 2),
            "fault": None,
        }

    def recognize(self, paths, languages, orientation) -> dict[str, dict]:
        built = self.build()

        if not built["ok"]:
            fault = built["fault"]
            return {
                str(path): {"ok": False, "error": fault.get("message", ""), "fault": fault}
                for path in paths
            }

        # Vision 的语言标识是 BCP-47；把通用 zh/en 映射回去
        vision_languages = ",".join(
            {"zh": "zh-Hans", "en": "en-US"}.get(item, item) for item in languages
        ) or "zh-Hans,en-US"

        cmd = [
            str(SWIFT_BINARY),
            "--lang", vision_languages,
            "--level", "accurate",
            "--orientation", str(orientation),
            *[str(path) for path in paths],
        ]

        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        except subprocess.TimeoutExpired:
            return {
                str(path): {"ok": False, "error": f"{len(paths)} 张图片超过 300 秒未完成"}
                for path in paths
            }
        except Exception as exc:  # noqa: BLE001
            return {
                str(path): {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                for path in paths
            }

        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()[:400]
            return {str(path): {"ok": False, "error": detail} for path in paths}

        try:
            data = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            return {
                str(path): {"ok": False, "error": f"OCR 结果解析失败：{exc}"}
                for path in paths
            }

        out: dict[str, dict] = {}

        for item in data:
            blocks = [
                {
                    "text": str(block.get("text", "")).strip(),
                    "bbox": tuple(block["bbox"]) if block.get("bbox") else None,
                    "confidence": block.get("confidence"),
                    "order": int(block.get("order", index + 1)),
                }
                for index, block in enumerate(item.get("blocks") or [])
                if str(block.get("text", "")).strip()
            ]

            out[str(item.get("file", ""))] = {
                "ok": bool(item.get("ok")) and not item.get("error"),
                "blocks": blocks,
                "page_size": list(item.get("pageSize") or (0, 0)),
                "elapsed_ms": int(item.get("elapsedMs") or 0),
                "error": item.get("error"),
            }

        return out


# ==========================================================
# 五、后端三：Tesseract（全平台，需系统安装）
# ==========================================================


class TesseractBackend(OcrBackend):
    """Tesseract：装了系统包就能用。中文质量不如前两个，仅作兜底。"""

    name = BACKEND_TESSERACT
    label = "Tesseract（系统安装）"
    install_hint = (
        "Windows: 安装 UB Mannheim 版 tesseract 并加入 PATH；"
        "macOS: brew install tesseract tesseract-lang；"
        "Ubuntu: apt install tesseract-ocr tesseract-ocr-chi-sim"
    )

    def _binary(self) -> str | None:
        return shutil.which("tesseract")

    def available(self) -> tuple[bool, str]:
        if not self._binary():
            return False, "未找到 tesseract 可执行文件"
        return True, ""

    def version(self) -> str:
        binary = self._binary()

        if not binary:
            return ""

        try:
            proc = subprocess.run(
                [binary, "--version"], capture_output=True, text=True, timeout=10
            )
            return (proc.stdout or "").splitlines()[0].strip()
        except Exception:  # noqa: BLE001
            return ""

    def recognize(self, paths, languages, orientation) -> dict[str, dict]:
        binary = self._binary()

        if not binary:
            return {
                str(path): {"ok": False, "error": "未找到 tesseract"}
                for path in paths
            }

        # chi_sim / eng：Tesseract 的语种包名
        lang_arg = "+".join({"zh": "chi_sim", "en": "eng"}.get(item, item) for item in languages)

        out: dict[str, dict] = {}

        for path in paths:

            started = time.perf_counter()

            try:
                target = _rotated_copy(path, orientation)
                proc = subprocess.run(
                    [binary, str(target), "stdout", "-l", lang_arg, "--psm", "3", "tsv"],
                    capture_output=True,
                    text=True,
                    timeout=180,
                    encoding="utf-8",
                    errors="replace",
                )
            except Exception as exc:  # noqa: BLE001
                out[str(path)] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                continue

            if proc.returncode != 0:
                out[str(path)] = {
                    "ok": False,
                    "error": (proc.stderr or "").strip()[:300] or "tesseract 返回非零状态",
                }
                continue

            width, height = self._size(path)
            lines = _parse_tesseract_tsv(proc.stdout, width, height)

            out[str(path)] = {
                "ok": True,
                "blocks": lines,
                "page_size": [width, height],
                "elapsed_ms": int((time.perf_counter() - started) * 1000),
            }

        return out


def _parse_tesseract_tsv(tsv: str, width: int, height: int) -> list[dict]:
    """把 tesseract 的 TSV 输出按行聚合。

    TSV 是词级输出，直接当块会让一句话碎成十几个块；这里按
    (block_num, par_num, line_num) 聚成一行，坐标取词的并集。
    """

    grouped: dict[tuple, dict] = {}

    for raw in tsv.splitlines()[1:]:

        parts = raw.split("\t")

        if len(parts) < 12:
            continue

        try:
            block_num, par_num, line_num = parts[2], parts[3], parts[4]
            left, top, w, h = (int(parts[6]), int(parts[7]), int(parts[8]), int(parts[9]))
            conf = float(parts[10])
        except (ValueError, IndexError):
            continue

        text = parts[11].strip()

        if not text:
            continue

        key = (block_num, par_num, line_num)

        item = grouped.setdefault(key, {
            "text": [],
            "x0": left,
            "y0": top,
            "x1": left + w,
            "y1": top + h,
            "conf": [],
        })

        item["text"].append(text)
        item["x0"] = min(item["x0"], left)
        item["y0"] = min(item["y0"], top)
        item["x1"] = max(item["x1"], left + w)
        item["y1"] = max(item["y1"], top + h)

        if conf >= 0:
            item["conf"].append(conf / 100.0)

    blocks: list[dict] = []

    for item in grouped.values():

        bbox = OcrBackend.box_to_bbox(
            [(item["x0"], item["y0"]), (item["x1"], item["y1"])], width, height
        )

        blocks.append({
            "text": "".join(item["text"]),
            "bbox": bbox,
            "confidence": round(sum(item["conf"]) / len(item["conf"]), 4) if item["conf"] else None,
        })

    blocks = OcrBackend.reading_order(blocks)

    for index, block in enumerate(blocks, start=1):
        block["order"] = index

    return blocks


# ==========================================================
# 六、后端注册与选择
# ==========================================================

BACKENDS: dict[str, OcrBackend] = {
    BACKEND_RAPIDOCR: RapidOcrBackend(),
    BACKEND_VISION: VisionBackend(),
    BACKEND_TESSERACT: TesseractBackend(),
}

# 可用性探测结果缓存（key -> (bool, reason)），避免每次渲染都去查 PATH / find_spec
_AVAILABILITY_CACHE: dict[str, tuple[bool, str]] = {}


def _backend_available(name: str) -> tuple[bool, str]:
    if name not in _AVAILABILITY_CACHE:
        try:
            _AVAILABILITY_CACHE[name] = BACKENDS[name].available()
        except Exception as exc:  # noqa: BLE001 - 探测本身不许把界面拖崩
            _AVAILABILITY_CACHE[name] = (False, f"{type(exc).__name__}: {exc}")
    return _AVAILABILITY_CACHE[name]


def clear_cache() -> None:
    """后端刚装好 / 刚编译完时调用，强制重新探测。"""

    _AVAILABILITY_CACHE.clear()
    RapidOcrBackend._engine = None


def preferred_backend_name() -> str:
    """读环境变量 OCR_ENGINE；非法值当作 auto。"""

    value = (os.environ.get("OCR_ENGINE") or "auto").strip().lower()
    aliases = {
        "vision": BACKEND_VISION,
        "apple-vision": BACKEND_VISION,
        "rapid": BACKEND_RAPIDOCR,
        "rapidocr": BACKEND_RAPIDOCR,
        "tesseract": BACKEND_TESSERACT,
    }
    return aliases.get(value, "auto")


def select_backend() -> OcrBackend | None:
    """挑一个能用的后端：显式指定优先，其次按跨平台优先顺序。"""

    wanted = preferred_backend_name()

    if wanted != "auto":
        backend = BACKENDS.get(wanted)
        if backend and _backend_available(wanted)[0]:
            return backend
        return None

    for name in BACKEND_ORDER:
        if _backend_available(name)[0]:
            return BACKENDS[name]

    return None


def _source_version() -> str:
    """用源码内容哈希做版本号，写进索引元数据（ocr_version）。"""

    try:
        return hashlib.sha256(SWIFT_SOURCE.read_bytes()).hexdigest()[:12]
    except OSError:
        return "unknown"


def _needs_rebuild() -> bool:
    if not SWIFT_BINARY.exists():
        return True
    if not SWIFT_SOURCE.exists():
        return False
    try:
        return SWIFT_SOURCE.stat().st_mtime > SWIFT_BINARY.stat().st_mtime
    except OSError:
        return False


def _rotated_copy(path: Path, orientation: int) -> Path:
    """按需生成旋转后的临时图片（手机照片常见 90/180/270 度）。

    Vision 有原生 orientation 参数；RapidOCR / Tesseract 没有，只能先转图。
    orientation 为 1（正常）时原样返回，不产生临时文件。
    """

    if orientation in (0, 1, None):
        return path

    degrees = {3: 180, 6: 270, 8: 90}.get(orientation)

    if degrees is None:
        return path

    try:
        from PIL import Image

        target = _writable_tmp() / f"rot_{degrees}_{path.stem}{path.suffix}"

        with Image.open(path) as image:
            image.rotate(-degrees, expand=True).save(target)

        return target
    except Exception:  # noqa: BLE001 - 转图失败就按原图识别
        return path


# ==========================================================
# 七、对外接口
# ==========================================================


def engine_status() -> dict:
    """只读检查，**不触发重型初始化**（给界面显示用）。

    字段 `available` 是唯一的“能不能用”判断入口，调用方不要再自己拼
    `supported and binary_exists`——曾经因为没这个字段，测试按
    `status["available"]` 取到 None，把“引擎其实可用”误判成“环境不支持”，
    整条 OCR 用例被静默跳过。
    """

    candidates = []

    for name in BACKEND_ORDER:
        backend = BACKENDS[name]
        ok, reason = _backend_available(name)
        candidates.append({
            "name": name,
            "label": backend.label,
            "available": ok,
            "reason": reason,
            "platforms": list(backend.platforms),
            "install_hint": backend.install_hint,
        })

    chosen = select_backend()
    name = chosen.name if chosen else BACKEND_NONE

    return {
        # 现在能不能直接用
        "available": chosen is not None,
        # 选中的后端
        "backend": name,
        "backend_label": chosen.label if chosen else "未检测到可用 OCR 后端",
        # 兼容旧字段
        "engine": name,
        "supported": chosen is not None,
        "portable": True,
        "platform": platform.system(),
        "preferred": preferred_backend_name(),
        "languages": LANGUAGES,
        "version": (BACKENDS[name].version() if chosen else ""),
        "candidates": candidates,
        "hint": "" if chosen else (
            "安装跨平台 OCR 后端：pip install rapidocr_onnxruntime（Windows / Linux / macOS 都可用）"
        ),
    }


def build_engine(force: bool = False) -> dict:
    """准备当前后端。

    · rapidocr：确认依赖可导入；
    · apple-vision：编译 Swift 二进制；
    · tesseract：确认可执行文件存在。

    失败**不抛异常**，原因放进 fault，让上层决定怎么呈现。
    """

    clear_cache()
    wanted = preferred_backend_name()

    if wanted == BACKEND_VISION or (wanted == "auto" and platform.system() == "Darwin"
                                    and not _backend_available(BACKEND_RAPIDOCR)[0]):
        return BACKENDS[BACKEND_VISION].build(force=force)

    backend = select_backend()

    if backend is None:
        return {
            "ok": False,
            "rebuilt": False,
            "backend": BACKEND_NONE,
            "version": "",
            "fault": _fault(
                CODE_UNAVAILABLE,
                "没有可用的 OCR 后端",
                detail=f"platform={platform.system()}",
                remedy=(
                    "执行 pip install rapidocr_onnxruntime 安装跨平台 OCR 依赖；"
                    "或安装 tesseract 并加入 PATH。"
                ),
            ).as_dict(),
        }

    if backend.name == BACKEND_RAPIDOCR:
        try:
            backend._load()  # noqa: SLF001 - 同模块内准备引擎
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": False,
                "rebuilt": False,
                "backend": backend.name,
                "backend_label": backend.label,
                "version": backend.version(),
                "fault": _fault(
                    CODE_UNAVAILABLE,
                    "OCR 依赖无法加载",
                    detail=f"{type(exc).__name__}: {exc}",
                    remedy="重新安装：pip install --force-reinstall rapidocr_onnxruntime",
                ).as_dict(),
            }

    return {
        "ok": True,
        "rebuilt": False,
        "backend": backend.name,
        "backend_label": backend.label,
        "version": backend.version(),
        "fault": None,
    }


def recognize_images(
    paths: list[str | Path],
    languages: list[str] | None = None,
    level: str = "accurate",
    orientation: int = 1,
) -> list[OcrPage]:
    """批量识别图片。返回与输入等长的列表，顺序一一对应。

    单张失败**不影响**其他张：失败项 ok=False 且带 fault，上层可标记 partial。
    `level` 参数保留是为了兼容旧调用（Vision 有 accurate/fast 两档）。
    """

    languages = languages or LANGUAGES
    str_paths = [str(Path(p)) for p in paths]

    if not str_paths:
        return []

    backend = select_backend()

    if backend is None:
        status = engine_status()
        fault = _fault(
            CODE_UNAVAILABLE,
            "没有可用的 OCR 后端，无法识别图片文字",
            detail=f"platform={status['platform']}; preferred={status['preferred']}",
            remedy=(
                "执行 pip install rapidocr_onnxruntime 安装跨平台 OCR；"
                "或在 macOS 上设置 OCR_ENGINE=apple-vision。"
            ),
        )
        return [OcrPage(ok=False, engine=BACKEND_NONE, fault=fault) for _ in str_paths]

    version = backend.version()
    results = backend.recognize([Path(item) for item in str_paths], languages, orientation)

    pages: list[OcrPage] = []

    for path in str_paths:

        item = results.get(path)

        if item is None:
            pages.append(OcrPage(
                ok=False,
                engine=backend.name,
                engine_version=version,
                fault=_fault(
                    CODE_FAILED,
                    "OCR 未返回该图片的结果",
                    detail=path,
                    remedy="确认图片未被其他程序占用，或重新上传。",
                ),
            ))
            continue

        blocks = [
            OcrBlock(
                text=str(block.get("text", "")).strip(),
                bbox=tuple(block["bbox"]) if block.get("bbox") else None,
                confidence=block.get("confidence"),
                order=int(block.get("order") or index + 1),
            )
            for index, block in enumerate(item.get("blocks") or [])
            if str(block.get("text", "")).strip()
        ]

        error = item.get("error")
        raw_fault = item.get("fault")

        pages.append(OcrPage(
            ok=bool(item.get("ok")) and error is None,
            blocks=blocks,
            page_size=tuple(item.get("page_size") or (0, 0)),
            engine=backend.name,
            engine_version=version,
            elapsed_ms=int(item.get("elapsed_ms") or 0),
            fault=None if not error else (
                SystemFault(
                    component=raw_fault.get("component") or COMPONENT_PARSER,
                    code=raw_fault.get("code") or CODE_FAILED,
                    message=raw_fault.get("message") or "图片识别失败",
                    detail=raw_fault.get("detail") or str(error),
                    remedy=raw_fault.get("remedy") or "确认图片清晰度与方向后重试。",
                    context=raw_fault.get("context") or {},
                )
                if raw_fault else _fault(
                    CODE_FAILED,
                    "图片识别失败",
                    detail=str(error),
                    remedy="确认图片未加密、未损坏，且分辨率不低于 8×8 像素。",
                )
            ),
        ))

    return pages


def recognize_image(path: str | Path, **kwargs) -> OcrPage:
    pages = recognize_images([path], **kwargs)
    return pages[0] if pages else OcrPage(ok=False, fault=_fault(CODE_FAILED, "没有可识别的图片"))


# ==========================================================
# 八、识别质量评估
# ==========================================================


def _is_suspicious_char(ch: str) -> bool:
    if ch.isalnum():
        return False
    if "\u4e00" <= ch <= "\u9fff":  # 汉字
        return False
    if "\u3000" <= ch <= "\u303f":  # 中文标点
        return False
    if "\uff00" <= ch <= "\uffef":  # 全角字符
        return False
    return ch not in " \t.,:;!?()[]{}<>/\\|-—_+=*&%$#@'\"~`^"


def assess_quality(page: OcrPage) -> dict:
    """判断这一页识别结果是否可信。

    要求“识别失败/低质量提示准确，不把猜测当成确定事实”，所以这里输出
    多个可解释的信号，而不是给一个笼统的“成功”：

    - empty           : 一个字都没识别到
    - low_confidence  : 低置信块占比过高
    - suspicious      : 可疑字符占比过高（通常是乱码或非目标语言）
    - vertical        : 竖排块占比过高，疑似方向错误（应旋转后重试）
    """

    blocks = page.blocks
    total_chars = sum(len(b.text) for b in blocks)

    if not page.ok:
        return {"level": "failed", "flags": ["engine_error"], "detail": page.fault.message if page.fault else ""}

    if total_chars == 0:
        return {"level": "failed", "flags": ["empty"], "detail": "未识别到任何文字"}

    flags: list[str] = []

    confidences = [b.confidence for b in blocks if b.confidence is not None]
    low_conf_ratio = (
        sum(1 for c in confidences if c < LOW_CONFIDENCE) / len(confidences)
        if confidences else 0.0
    )

    if low_conf_ratio > 0.4:
        flags.append("low_confidence")

    suspicious = sum(1 for ch in "".join(b.text for b in blocks) if _is_suspicious_char(ch))
    suspicious_ratio = suspicious / total_chars if total_chars else 0.0

    if suspicious_ratio > _SUSPICIOUS_RATIO_LIMIT:
        flags.append("suspicious")

    # 竖长块：正常的横排文字 bbox 是宽扁的，h > w 说明方向可能不对
    tall = [b for b in blocks if b.bbox and b.bbox[3] > b.bbox[2] * 1.5]
    if blocks and len(tall) / len(blocks) > 0.5:
        flags.append("vertical")

    if "suspicious" in flags or "vertical" in flags:
        level = "low"
    elif "low_confidence" in flags:
        level = "medium"
    else:
        level = "ok"

    return {
        "level": level,
        "flags": flags,
        "total_chars": total_chars,
        "block_count": len(blocks),
        "low_confidence_ratio": round(low_conf_ratio, 3),
        "suspicious_ratio": round(suspicious_ratio, 3),
        "avg_confidence": round(sum(confidences) / len(confidences), 3) if confidences else None,
        "detail": {
            "empty": "未识别到任何文字",
            "low_confidence": "部分文字识别置信度偏低",
            "suspicious": "识别结果包含较多异常字符，可能是模糊或非目标语言",
            "vertical": "文字框多为竖向，疑似图片方向不正确",
        }.get(flags[0], "") if flags else "",
    }


def render_markdown(pages: list[OcrPage], title: str = "") -> str:
    lines: list[str] = []

    if title:
        lines.append(f"### {title}")
        lines.append("")

    for index, page in enumerate(pages, start=1):
        quality = assess_quality(page)
        lines.append(
            f"- 第 {index} 张：{quality['level']}"
            f"（{page.char_count} 字 / {len(page.blocks)} 块 / {page.engine}）"
        )

        if not page.ok and page.fault:
            lines.append(f"  - 失败原因：{page.fault.message}")

    return "\n".join(lines)


# ==========================================================
# 九、自检
# ==========================================================


def self_test() -> None:
    status = engine_status()

    # 必须有一个明确的后端判断，不能是 None
    assert isinstance(status["available"], bool)
    assert status["portable"] is True
    assert status["backend"] in {BACKEND_RAPIDOCR, BACKEND_VISION, BACKEND_TESSERACT, BACKEND_NONE}

    # 质量评估：失败页不能被判成 ok
    failed = OcrPage(ok=False, fault=_fault(CODE_FAILED, "测试"))
    assert assess_quality(failed)["level"] == "failed"

    empty = OcrPage(ok=True, blocks=[])
    assert assess_quality(empty)["flags"] == ["empty"]

    good = OcrPage(ok=True, blocks=[
        OcrBlock("投标总报价：103086.57 万元", (0.1, 0.2, 0.5, 0.05), 0.9, 1),
        OcrBlock("交货期：120 日历天", (0.1, 0.3, 0.4, 0.05), 0.9, 2),
    ])
    quality = assess_quality(good)
    assert quality["level"] == "ok", quality

    # 竖排块 → 提示方向问题
    vertical = OcrPage(ok=True, blocks=[
        OcrBlock("投标报价一览表", (0.1, 0.1, 0.04, 0.5), 0.9, 1),
    ])
    assert "vertical" in assess_quality(vertical)["flags"]

    # 乱码 → 提示可疑
    garbled = OcrPage(ok=True, blocks=[
        OcrBlock("æŠ•æ ‡æ€»ä»· Â¥103086.57", (0.1, 0.1, 0.5, 0.05), 0.9, 1),
    ])
    assert "suspicious" in assess_quality(garbled)["flags"], assess_quality(garbled)

    # confidence 缺失必须是 None，不能变成 1.0
    assert OcrBlock("x").confidence is None

    # 像素坐标 → 归一化 (x, y, w, h)
    bbox = OcrBackend.box_to_bbox([(100, 200), (300, 260)], 1000, 1000)
    assert bbox == (0.1, 0.2, 0.2, 0.06), bbox

    print("ocr_engine self_test ok ->", status["backend"], status["available"])


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test()
    else:
        print(json.dumps(engine_status(), ensure_ascii=False, indent=2))
