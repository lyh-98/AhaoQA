"""旧版 PPT（.ppt, OLE 二进制）解析：先本地转换，再走 PDF 解析器。

跨平台要求
----------
上一版只走 macOS 的 osascript（PowerPoint / Keynote），Windows 与 Linux 上
等于「.ppt 永远解析不了」。现在按平台能力分三条路，且优先用**全平台都有的**
LibreOffice：

+-------------------+-----------------------------------------------+
| 方式              | 适用范围                                      |
+===================+===============================================+
| LibreOffice       | Windows / Linux / macOS（推荐，先查 PATH，再查 |
|                   | 各平台默认安装目录）                           |
| PowerPoint COM    | 仅 Windows（powershell 调 COM，无需额外依赖）  |
| PowerPoint/Keynote| 仅 macOS（osascript）                          |
+-------------------+-----------------------------------------------+

核心不是转换本身，而是**转换失败时的可操作性**：失败结果会列出尝试过的每一种
转换路径及其原因，让用户知道下一步该做什么（装 LibreOffice / 用 PowerPoint
另存 / 直接导出 PDF），而不是一句“解析失败”。
"""

from __future__ import annotations

import platform
import shutil
import subprocess
from pathlib import Path

from error_taxonomy import SystemFault
from page_model import ParsedDocument, STATUS_FAILED

# 单次转换超时。PPT 转换（尤其经 GUI 应用）可能很慢，但超过这个时间
# 基本可以判定卡住了，继续等只会让用户以为程序挂了。
_SOFFICE_TIMEOUT = 180
_APPLESCRIPT_TIMEOUT = 120
_POWERSHELL_TIMEOUT = 180

# 平台无关的 LibreOffice 候选路径：Windows 和 Linux 发行版装法太多，
# 只查 PATH 经常找不到（尤其是 Windows 的 .exe 没加进 PATH）。
_SOFFICE_CANDIDATES = [
    # Windows
    r"C:\Program Files\LibreOffice\program\soffice.exe",
    r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
    r"C:\Program Files\LibreOffice 7\program\soffice.exe",
    # macOS
    "/Applications/LibreOffice.app/Contents/MacOS/soffice",
    # Linux
    "/usr/bin/soffice",
    "/usr/bin/libreoffice",
    "/usr/lib/libreoffice/program/soffice",
    "/snap/bin/libreoffice",
    "/opt/libreoffice/program/soffice",
]


class _ConversionUnavailable(Exception):
    """某一种转换方式不可用（未安装 / 未授权 / 平台不匹配）。"""


def find_soffice() -> str | None:
    """找一个可用的 LibreOffice 可执行文件（全平台）。"""

    for name in ("soffice", "libreoffice", "soffice.exe"):
        found = shutil.which(name)
        if found:
            return found

    for candidate in _SOFFICE_CANDIDATES:
        if Path(candidate).exists():
            return candidate

    return None


def conversion_status() -> dict:
    """给界面用：这台机器现在能不能转 .ppt，走哪条路。"""

    system = platform.system()

    methods = [
        {
            "name": "LibreOffice",
            "available": find_soffice() is not None,
            "platforms": ["Windows", "Linux", "Darwin"],
            "hint": "https://www.libreoffice.org/download/",
        },
        {
            "name": "Microsoft PowerPoint（COM）",
            "available": system == "Windows",
            "platforms": ["Windows"],
            "hint": "需本机安装 PowerPoint",
        },
        {
            "name": "Microsoft PowerPoint（AppleScript）",
            "available": system == "Darwin"
            and Path("/Applications/Microsoft PowerPoint.app").exists(),
            "platforms": ["Darwin"],
            "hint": "首次使用需在「系统设置 → 隐私与安全性 → 自动化」中授权",
        },
        {
            "name": "Keynote",
            "available": system == "Darwin" and Path("/Applications/Keynote.app").exists(),
            "platforms": ["Darwin"],
            "hint": "仅 macOS",
        },
    ]

    return {
        "supported": any(item["available"] for item in methods),
        "platform": system,
        "methods": methods,
        "soffice": find_soffice(),
    }


def convert_ppt(path: Path, work_dir: Path) -> tuple[Path, str]:
    """把 .ppt 转成 PDF，返回 (转换后文件, 使用的方式)。"""

    work_dir.mkdir(parents=True, exist_ok=True)
    attempts: list[str] = []

    for method, func in (
        ("LibreOffice", _convert_with_soffice),
        ("PowerPoint（COM）", _convert_with_powerpoint_com),
        ("PowerPoint（AppleScript）", _convert_with_powerpoint),
        ("Keynote", _convert_with_keynote),
    ):
        try:
            result = func(path, work_dir)
        except _ConversionUnavailable as exc:
            attempts.append(f"{method}：{exc}")
            continue
        except Exception as exc:  # noqa: BLE001 - 每一路失败都要留下原因
            attempts.append(f"{method}：{type(exc).__name__}: {exc}")
            continue

        if result and result.exists():
            return result, method

        attempts.append(f"{method}：未产出文件")

    raise SystemFault(
        component="parser",
        code="ppt_conversion_unavailable",
        message=".ppt 需要先转换为 PDF 或 PPTX 才能解析，但本机没有可用的转换方式",
        detail="；".join(attempts) or "未找到任何可用的转换工具",
        remedy=(
            "任选其一：① 用 PowerPoint / WPS 打开后「另存为」.pptx 或导出 PDF 再上传；"
            "② 安装 LibreOffice（Windows: winget install TheDocumentFoundation.LibreOffice；"
            "macOS: brew install --cask libreoffice；Ubuntu: apt install libreoffice）后重试；"
            "③ macOS 若已安装 PowerPoint，首次使用需在「系统设置 → 隐私与安全性 → 自动化」中允许终端控制它。"
        ),
        context={"attempts": attempts, "platform": platform.system()},
    )


def _convert_with_soffice(path: Path, work_dir: Path) -> Path:
    executable = find_soffice()

    if not executable:
        raise _ConversionUnavailable("未安装 LibreOffice")

    # 独立的用户配置目录：避免与用户正在使用的 LibreOffice 抢 profile 锁，
    # 在 Linux 服务器（无 $HOME 写权限）上尤其必要
    profile = (work_dir.resolve() / "lo_profile").as_uri()

    proc = subprocess.run(
        [
            executable,
            "--headless",
            "--norestore",
            "--nolockcheck",
            f"-env:UserInstallation={profile}",
            "--convert-to", "pdf",
            "--outdir", str(work_dir),
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=_SOFFICE_TIMEOUT,
    )

    target = work_dir / f"{path.stem}.pdf"

    if not target.exists():
        raise RuntimeError((proc.stderr or proc.stdout or "转换未产出 PDF").strip()[:300])

    return target


def _convert_with_powerpoint_com(path: Path, work_dir: Path) -> Path:
    """Windows：用 PowerShell 调 PowerPoint COM 导出 PDF。

    不引入 comtypes / pywin32 依赖——powershell 是所有 Windows 都有的，
    脚本失败时把完整错误原样抛给上层。
    """

    if platform.system() != "Windows":
        raise _ConversionUnavailable("仅 Windows 可用")

    powershell = shutil.which("powershell") or shutil.which("pwsh")

    if not powershell:
        raise _ConversionUnavailable("未找到 powershell")

    target = work_dir / f"{path.stem}.pdf"

    script = (
        f"$ErrorActionPreference='Stop';"
        f"$app = New-Object -ComObject PowerPoint.Application;"
        f"$pres = $app.Presentations.Open('{path}', $true, $false, $false);"
        f"$pres.SaveAs('{target}', 32);"  # 32 = ppSaveAsPDF
        f"$pres.Close();"
        f"$app.Quit();"
    )

    proc = subprocess.run(
        [powershell, "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True,
        text=True,
        timeout=_POWERSHELL_TIMEOUT,
        encoding="utf-8",
        errors="replace",
    )

    if not target.exists():
        raise RuntimeError((proc.stderr or proc.stdout or "PowerPoint 未导出 PDF").strip()[:300])

    return target


def _convert_with_powerpoint(path: Path, work_dir: Path) -> Path:
    if platform.system() != "Darwin":
        raise _ConversionUnavailable("仅 macOS 可用")

    if shutil.which("osascript") is None:
        raise _ConversionUnavailable("当前系统没有 osascript")

    if not Path("/Applications/Microsoft PowerPoint.app").exists():
        raise _ConversionUnavailable("未安装 Microsoft PowerPoint")

    target = work_dir / f"{path.stem}.pdf"
    script = f'''
with timeout of {_APPLESCRIPT_TIMEOUT} seconds
    tell application "Microsoft PowerPoint"
        activate
        open POSIX file "{path}"
        set theDoc to active presentation
        save theDoc in POSIX file "{target}" as save as PDF
        close theDoc saving no
    end tell
end timeout
'''

    proc = subprocess.run(
        ["osascript", "-e", script],
        capture_output=True,
        text=True,
        timeout=_APPLESCRIPT_TIMEOUT + 20,
    )

    if not target.exists():
        raise RuntimeError((proc.stderr or proc.stdout or "PowerPoint 未导出 PDF").strip()[:300])

    return target


def _convert_with_keynote(path: Path, work_dir: Path) -> Path:
    if platform.system() != "Darwin":
        raise _ConversionUnavailable("仅 macOS 可用")

    if shutil.which("osascript") is None:
        raise _ConversionUnavailable("当前系统没有 osascript")

    if not Path("/Applications/Keynote.app").exists():
        raise _ConversionUnavailable("未安装 Keynote")

    target = work_dir / f"{path.stem}.pdf"
    script = f'''
with timeout of {_APPLESCRIPT_TIMEOUT} seconds
    tell application "Keynote"
        activate
        open POSIX file "{path}"
        set theDoc to document 1
        export theDoc to POSIX file "{target}" as PDF
        close theDoc saving no
    end tell
end timeout
'''

    proc = subprocess.run(
        ["osascript", "-e", script],
        capture_output=True,
        text=True,
        timeout=_APPLESCRIPT_TIMEOUT + 20,
    )

    if not target.exists():
        raise RuntimeError((proc.stderr or proc.stdout or "Keynote 未导出 PDF").strip()[:300])

    return target


def parse_ppt(
    path: Path,
    doc: ParsedDocument,
    include_notes: bool = False,
    enable_ocr: bool = True,
    limits=None,
    progress=None,
) -> ParsedDocument:
    from parsers.pdf_parser import parse_pdf

    work_dir = Path(path).resolve().parent.parent / ".tmp" / "convert" / doc.document_id

    try:
        converted, method = convert_ppt(path, work_dir)
    except SystemFault as exc:
        doc.status = STATUS_FAILED
        doc.fault = exc.as_dict()
        return doc

    doc.meta["converted_from"] = "ppt"
    doc.meta["conversion_method"] = method
    doc.warnings.append(f"已通过 {method} 将 .ppt 转换为 PDF 后解析")

    result = parse_pdf(
        converted,
        doc,
        include_notes=include_notes,
        enable_ocr=enable_ocr,
        limits=limits,
        progress=progress,
    )

    # 引用仍然要对用户显示原始文件名，而不是转换产物
    result.file_type = "ppt"
    result.document_name = doc.document_name
    return result


def self_test() -> None:
    # 转换不可用时必须是可见故障，且带可操作建议
    fault = SystemFault(
        component="parser",
        code="ppt_conversion_unavailable",
        message="测试",
        remedy="另存为 pptx",
    )
    assert fault.as_dict()["code"] == "ppt_conversion_unavailable"

    # 能力探测必须在任何平台都能跑，且不抛异常
    status = conversion_status()
    assert status["platform"] == platform.system()
    assert isinstance(status["supported"], bool)
    assert any(item["name"] == "LibreOffice" for item in status["methods"])

    print("ppt_parser self_test ok ->", status["platform"], "soffice=", status["soffice"])


if __name__ == "__main__":
    import sys

    if "--self-test" in sys.argv:
        self_test()
