"""
document_manager.py

多文档 RAG 的本地文档与项目管理模块。

功能：
1. 注册本地 PDF / DOCX
2. 接收网页上传的 PDF / DOCX 字节内容
3. 自动生成唯一 document_id，按 project_id 隔离
4. 维护文件名、类型、状态、Chunk 数等元数据
5. 项目注册表（空项目也能持久化，便于先建项目再上传）
6. 删除文档（同时清理由本模块管理的文件副本）

注意：
- 本模块不解析 PDF / DOCX
- 本模块不写入 Qdrant（删除文档时由 indexer 负责删向量）
- registered 不等于 indexed
"""

import hashlib
import json
import re
import tempfile
import uuid

from datetime import datetime, timezone
from pathlib import Path

from rag_config import (
    MANAGED_DOCUMENT_DIR,
    PROJECT_REGISTRY_PATH,
    REGISTRY_PATH,
    SUPPORTED_EXTENSIONS,
)

from json_store import write_json

# 项目根目录：src 的上一级
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 兼容旧常量名（其他脚本仍在 import）
DEFAULT_DOCUMENT_DIR = MANAGED_DOCUMENT_DIR
DEFAULT_REGISTRY_PATH = REGISTRY_PATH

SUPPORTED_EXTENSIONS = set(SUPPORTED_EXTENSIONS)

DOCUMENT_ROLES = {
    "tender",
    "bidder",
    "contract",
    "technical",
    "other",
}

DOCUMENT_STATUSES = {
    "registered",
    "indexing",
    "indexed",
    # partial：部分页解析/识别失败，成功页仍然可用。
    # 必须与 indexed 区分开，否则用户会把“只索引了一半”当成“全部就绪”。
    "partial",
    "failed",
}

# 单个上传文件限制为 100 MB
MAX_FILE_SIZE = 100 * 1024 * 1024


class DocumentManager:

    def __init__(
            self,
            document_dir=DEFAULT_DOCUMENT_DIR,
            registry_path=DEFAULT_REGISTRY_PATH,
            project_registry_path=PROJECT_REGISTRY_PATH,
    ):

        self.document_dir = Path(document_dir).resolve()
        self.registry_path = Path(registry_path).resolve()
        # 项目表允许注入，便于单元测试使用临时目录
        self.project_registry_path = Path(project_registry_path).resolve()

        self.document_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.registry_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if not self.registry_path.exists():
            self._save_registry([])

    # ------------------------------------------------------
    # 1. 读取注册表
    # ------------------------------------------------------

    def _load_registry(self):

        with self.registry_path.open(
                "r",
                encoding="utf-8",
        ) as file:
            records = json.load(file)

        if not isinstance(records, list):
            raise ValueError("文档注册表格式不正确")

        return records

    # ------------------------------------------------------
    # 2. 原子保存注册表
    # ------------------------------------------------------

    def _save_registry(self, records):
        """保存文档注册表。

        具体写入交给 `json_store.write_json()`：它负责“原子替换 → 重试 →
        直接覆盖写”的降级，避免 Windows 上文件被占用时整批保存失败。
        """

        write_json(self.registry_path, records, temp_prefix=".registry_")

    # ------------------------------------------------------
    # 3. 参数检查
    # ------------------------------------------------------

    @staticmethod
    def _validate_project_id(project_id):

        if not isinstance(project_id, str):
            raise ValueError("project_id 必须是字符串")

        if not re.fullmatch(
                r"[A-Za-z0-9_-]{1,64}",
                project_id,
        ):
            raise ValueError(
                "project_id 只能包含英文字母、"
                "数字、下划线或连字符，"
                "且长度为1至64"
            )

    @staticmethod
    def _validate_filename(filename):

        if not isinstance(filename, str):
            raise ValueError("文件名必须是字符串")

        # 同时处理 Windows 和 macOS/Linux 的路径分隔符
        filename = (
            filename.replace("\\", "/").split("/")[-1]
        )

        if filename in {"", ".", ".."}:
            raise ValueError("无效文件名")

        extension = Path(filename).suffix.lower()

        if extension not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                "支持的格式：PDF、DOCX、PPT、PPTX、JPG、JPEG、PNG"
            )

        return filename, extension

    @staticmethod
    def _validate_role(document_role):

        if document_role not in DOCUMENT_ROLES:
            raise ValueError(
                f"不支持的文档角色：{document_role}"
            )

    # ------------------------------------------------------
    # 4. 保存文件并注册元数据
    # ------------------------------------------------------

    def _register_bytes(
            self,
            filename,
            content,
            project_id,
            document_role,
    ):

        self._validate_project_id(project_id)
        self._validate_role(document_role)

        filename, extension = self._validate_filename(
            filename
        )

        if not isinstance(content, bytes):
            raise TypeError("文件内容必须是 bytes")

        if not content:
            raise ValueError("不能注册空文件")

        if len(content) > MAX_FILE_SIZE:
            raise ValueError(
                "文件超过100MB大小限制"
            )

        document_id = str(uuid.uuid4())

        target_dir = (
                self.document_dir / project_id
        )

        target_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # 实际存储文件名使用UUID，避免同名覆盖
        stored_filename = (
            f"{document_id}{extension}"
        )

        target_path = (
                target_dir / stored_filename
        )

        # 文件来源仍由 document_name 记录
        record = {
            "document_id": document_id,
            # knowledge_base_id 与 project_id 同值：
            # 前者是 PRD 的“知识库隔离边界”，后者是历史字段（检索/验收脚本仍在用），
            # 两者的关系与取舍见 kb_manager.py 顶部说明。
            "knowledge_base_id": project_id,
            "project_id": project_id,
            "document_name": filename,
            # display_name 支持重命名，document_name 保留原始文件名（KB-005）
            "display_name": filename,
            "document_role": document_role,
            "tags": [],
            "file_type": extension.lstrip("."),
            "file_path": str(target_path),
            "file_size": len(content),
            "sha256": hashlib.sha256(
                content
            ).hexdigest(),
            # source_hash 与 sha256 同义，按 PRD 8.1 的字段名再暴露一个别名，
            # 便于与后续接入的业务系统对齐。
            "source_hash": hashlib.sha256(content).hexdigest(),
            "status": "registered",
            # processing_status 是面向界面的细粒度状态（KB-003）：
            # registered → parsing → indexing → indexed / failed
            "processing_status": "registered",
            "failure_reason": None,
            "chunk_count": 0,
            "page_count": 0,
            "failed_pages": [],
            # 索引与解析版本：换模型或改分块策略后用于区分新旧向量（PRD 5.1）
            "index_version": 0,
            "parser_version": "",
            "processed_seconds": None,
            "error_message": None,
            "created_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

        try:

            # exclusive create：绝不覆盖已有文件
            with target_path.open("xb") as file:
                file.write(content)

            records = self._load_registry()

            records.append(record)

            self._save_registry(records)

        except Exception:

            # 注册表保存失败，清理由本次创建的文件
            target_path.unlink(missing_ok=True)
            raise

        return record

    # ------------------------------------------------------
    # 5. 注册本地文件
    # ------------------------------------------------------

    def register_file(
            self,
            file_path,
            project_id,
            document_role="other",
    ):

        source_path = Path(file_path).expanduser()

        if not source_path.is_file():
            raise FileNotFoundError(
                f"文件不存在：{source_path}"
            )

        # 实际文件大小先检查
        if source_path.stat().st_size > MAX_FILE_SIZE:
            raise ValueError(
                "文件超过100MB大小限制"
            )

        # 当前版本简单读取整个文件
        content = source_path.read_bytes()

        return self._register_bytes(
            filename=source_path.name,
            content=content,
            project_id=project_id,
            document_role=document_role,
        )

    # ------------------------------------------------------
    # 6. 注册网页上传文件
    # ------------------------------------------------------

    def register_upload(
            self,
            filename,
            content,
            project_id,
            document_role="other",
    ):

        return self._register_bytes(
            filename=filename,
            content=content,
            project_id=project_id,
            document_role=document_role,
        )

    # ------------------------------------------------------
    # 7. 查看文档列表
    # ------------------------------------------------------

    def list_documents(
            self,
            project_id=None,
            status=None,
            knowledge_base_id=None,
            include_deleted=False,
    ):

        records = self._load_registry()

        # knowledge_base_id 是 PRD 的叫法，project_id 是历史叫法，这里都支持。
        # 两者传了不同的值说明调用方自己搞混了，直接报错而不是“随便选一个”。
        if (
                knowledge_base_id is not None
                and project_id is not None
                and knowledge_base_id != project_id
        ):
            raise ValueError("knowledge_base_id 与 project_id 不一致")

        scope_id = knowledge_base_id if knowledge_base_id is not None else project_id

        if scope_id is not None:
            records = [
                record
                for record in records
                if record.get("knowledge_base_id", record.get("project_id")) == scope_id
            ]

        if status is not None:
            records = [
                record
                for record in records
                if record["status"] == status
            ]

        return records

    # ------------------------------------------------------
    # 7.1 元数据更新（KB-003 / KB-005 / KB-006 / ING-004）
    # ------------------------------------------------------

    # 允许通过 update_metadata 写入的字段白名单。
    # 白名单而不是 **kwargs 全收：避免调用方把 document_id 之类的主键写坏，
    # 也避免拼错字段名后“静默不生效”。
    METADATA_FIELDS = {
        "display_name",
        "tags",
        "document_role",
        "status",
        "processing_status",
        "failure_reason",
        "chunk_count",
        "page_count",
        "failed_pages",
        "index_version",
        "parser_version",
        "processed_seconds",
        "error_message",
        # OCR / 多格式元数据（评审 4A.3 建议的字段集）
        "ocr_engine",
        "ocr_version",
        "ocr_languages",
        "ocr_page_count",
        "status_detail",
    }

    def update_metadata(self, document_id: str, **fields) -> dict:
        """更新文档元数据（只允许白名单字段）。

        为什么不用一堆 set_xxx 方法？
        ---------------------------
        索引流程、解析预览、重命名、打标签都会改元数据。如果每个动作写一个方法，
        注册表读写会被复制很多遍，也容易出现“某个方法忘了写 updated_at”。
        这里统一成一个入口，附带字段校验。

        异常
        ----
        ValueError —— 字段不在白名单
        KeyError   —— 文档不存在
        """

        unknown = set(fields) - self.METADATA_FIELDS

        if unknown:
            raise ValueError(f"不支持更新的字段：{sorted(unknown)}")

        records = self._load_registry()

        for record in records:

            if record["document_id"] != document_id:
                continue

            record.update(fields)
            record["updated_at"] = datetime.now(timezone.utc).isoformat()

            self._save_registry(records)

            return record

        raise KeyError(f"找不到文档：{document_id}")

    def rename_document(self, document_id: str, new_name: str) -> dict:
        """重命名（只改 display_name，原始文件名与存储路径不变）。"""

        new_name = (new_name or "").strip()

        if not new_name:
            raise ValueError("新名称不能为空")

        return self.update_metadata(document_id, display_name=new_name[:200])

    def set_tags(self, document_id: str, tags) -> dict:
        """设置标签（KB-005）。去重、去空白，最多保留 20 个。"""

        if isinstance(tags, str):
            tags = re.split(r"[,，;；\s]+", tags)

        cleaned = []

        for tag in tags or []:
            tag = str(tag).strip()

            if tag and tag not in cleaned:
                cleaned.append(tag[:24])

        return self.update_metadata(document_id, tags=cleaned[:20])

    def find_by_hash(self, knowledge_base_id: str, sha256: str) -> dict | None:
        """按内容哈希在同一知识库内查重（KB-005）。

        只在同库内查重：不同知识库之间允许存在同一份文件，
        因为它们属于不同使用场景，删库时不应该互相影响。
        """

        if not sha256:
            return None

        for record in self.list_documents(knowledge_base_id=knowledge_base_id):
            if record.get("sha256") == sha256:
                return record

        return None

    # ------------------------------------------------------
    # 8. 根据ID查询
    # ------------------------------------------------------

    def get_document(self, document_id):

        for record in self._load_registry():

            if record["document_id"] == document_id:
                return record

        return None

    # ------------------------------------------------------
    # 9. 更新处理状态
    # ------------------------------------------------------

    def update_status(
            self,
            document_id,
            status,
            chunk_count=None,
            error_message=None,
    ):

        if status not in DOCUMENT_STATUSES:
            raise ValueError(
                f"无效的文档状态：{status}"
            )

        records = self._load_registry()

        for record in records:

            if record["document_id"] != document_id:
                continue

            record["status"] = status

            # 细粒度处理状态：索引成功/失败时同步，其他中间态由调用方显式设置
            if status == "indexed":
                record["processing_status"] = "indexed"
                record["failure_reason"] = None
            elif status == "failed":
                record["processing_status"] = "failed"
                record["failure_reason"] = error_message or "索引失败（未提供原因）"
            elif status == "indexing":
                record["processing_status"] = "indexing"

            if chunk_count is not None:

                if (
                        not isinstance(chunk_count, int)
                        or isinstance(chunk_count, bool)
                        or chunk_count < 0
                ):
                    raise ValueError(
                        "chunk_count 必须是非负整数"
                    )

                record["chunk_count"] = chunk_count

            record["error_message"] = error_message

            record["updated_at"] = datetime.now(
                timezone.utc
            ).isoformat()

            self._save_registry(records)

            return record

        raise KeyError(
            f"找不到文档：{document_id}"
        )

    # ------------------------------------------------------
    # 10. 项目注册表
    # ------------------------------------------------------
    #
    # 为什么需要单独的项目表？
    # 旧实现的项目下拉框来自“已有文档的 project_id 集合”，
    # 这意味着**必须先上传文件才能创建项目**，而且无法保存项目名称。
    # 这里用一个轻量 JSON 表保存项目，空项目也能持久化。

    def _load_projects(self) -> list[dict]:
        """读取项目注册表（文件不存在时返回空列表）。"""

        path = self.project_registry_path

        if not path.exists():
            return []

        try:
            with path.open("r", encoding="utf-8") as file:
                data = json.load(file)
        except (json.JSONDecodeError, OSError):
            # 注册表损坏不应导致整个应用无法启动
            return []

        return data if isinstance(data, list) else []

    def _save_projects(self, projects: list[dict]) -> None:
        """保存项目注册表（同样走 json_store 的降级写入）。"""

        write_json(self.project_registry_path, projects, temp_prefix=".projects_")

    def list_projects(self) -> list[dict]:
        """返回全部项目（含“只存在于文档注册表”的历史项目）。"""

        projects = {item["project_id"]: item for item in self._load_projects() if item.get("project_id")}

        # 历史数据兼容：把文档里出现、但项目表里没有的项目补进来
        for record in self._load_registry():
            project_id = record.get("project_id")
            if project_id and project_id not in projects:
                projects[project_id] = {
                    "project_id": project_id,
                    "name": "",
                    "created_at": record.get("created_at"),
                    "legacy": True,
                }

        return sorted(projects.values(), key=lambda item: item["project_id"])

    def get_project(self, project_id: str) -> dict | None:
        for project in self.list_projects():
            if project["project_id"] == project_id:
                return project
        return None

    def create_project(self, project_id: str, name: str = "") -> dict:
        """创建项目；已存在则直接返回已有记录（幂等）。"""

        self._validate_project_id(project_id)

        existing = self.get_project(project_id)
        if existing:
            return existing

        record = {
            "project_id": project_id,
            "name": name.strip(),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        projects = self._load_projects()
        projects.append(record)
        self._save_projects(projects)

        return record

    # ------------------------------------------------------
    # 11. 删除文档
    # ------------------------------------------------------

    def delete_document(self, document_id: str, delete_file: bool = True) -> dict:
        """从注册表删除文档，并（可选）删除受管文件副本。

        注意：向量删除由 real_document_indexer.delete_document 负责，
        调用方应先删向量再删元数据，否则会留下“孤儿向量”。
        """

        records = self._load_registry()

        target = next(
            (record for record in records if record["document_id"] == document_id),
            None,
        )

        if target is None:
            raise KeyError(f"找不到文档：{document_id}")

        remaining = [record for record in records if record["document_id"] != document_id]
        self._save_registry(remaining)

        if delete_file:
            path = Path(target["file_path"]).resolve()
            root = Path(self.document_dir).resolve()

            # 安全边界：只允许删除受管目录内的文件
            if path.is_file() and root in path.parents:
                try:
                    path.unlink(missing_ok=True)
                except OSError as exc:
                    # Windows 上文件正被阅读器/杀毒软件占用时，删除会被直接拒绝
                    # （PermissionError）。此时注册表记录**已经删掉了**，如果让异常
                    # 继续往上抛，界面会显示“删除失败”，可实际上文档已经不在列表里，
                    # 反而更让人困惑。这里退一步：记录仍在，但如实告诉调用方
                    # “文件没删掉、原因是什么”，由界面提示用户关掉占用程序。
                    target["file_leftover"] = {
                        "path": str(path),
                        "reason": f"{type(exc).__name__}: {exc}",
                    }

        return target

    # ------------------------------------------------------
    # 12. 统计
    # ------------------------------------------------------
    def ensure_schema(self) -> dict:
        """把历史注册表补齐到当前字段结构（幂等）。

        背景：本项目的注册表在 V1 之前就存在，早期记录没有
        knowledge_base_id / display_name / index_version 等字段。
        如果不补齐，界面会到处 KeyError，或者出现“明明有值却显示空白”。

        返回 {"updated": n, "total": m}，方便启动日志里报一行。
        """

        records = self._load_registry()

        changed = 0

        for record in records:

            before = dict(record)

            # 1) 知识库 ID：历史记录的隔离边界就是 project_id
            record.setdefault("knowledge_base_id", record.get("project_id"))

            # 2) 显示名：默认等于原始文件名
            record.setdefault("display_name", record.get("document_name"))

            # 3) 标签
            record.setdefault("tags", [])

            # 4) 内容哈希别名
            record.setdefault("source_hash", record.get("sha256"))

            # 5) 细粒度状态与失败原因
            if "processing_status" not in record:
                record["processing_status"] = record.get("status", "registered")

            record.setdefault("failure_reason", record.get("error_message"))

            # 6) 页码与失败页
            record.setdefault("page_count", 0)
            record.setdefault("failed_pages", [])

            # 7) 版本字段
            record.setdefault("index_version", 0)
            record.setdefault("parser_version", "")
            record.setdefault("processed_seconds", None)
            record.setdefault("updated_at", record.get("created_at"))

            if record != before:
                changed += 1

        if changed:
            self._save_registry(records)

        return {"updated": changed, "total": len(records)}

    def project_stats(self, project_id: str) -> dict:
        """项目级统计（文档数、Chunk 数、各状态数量）。"""

        records = self.list_documents(project_id=project_id)

        return {
            "documents": len(records),
            "indexed": sum(1 for item in records if item["status"] == "indexed"),
            "failed": sum(1 for item in records if item["status"] == "failed"),
            "registered": sum(1 for item in records if item["status"] == "registered"),
            "chunks": sum(int(item.get("chunk_count") or 0) for item in records),
            "file_bytes": sum(int(item.get("file_size") or 0) for item in records),
        }


# ==========================================================
# 10. 独立测试：只操作临时目录
# ==========================================================

def main():
    print("=" * 55)
    print("多文档管理模块独立测试")
    print("=" * 55)

    # 测试使用临时目录，不污染正式知识库
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_root = Path(temp_dir)

        manager = DocumentManager(
            document_dir=(
                    temp_root / "managed_documents"
            ),
            registry_path=(
                    temp_root / "document_registry.json"
            ),
        )

        # 仅用于注册功能测试
        # 不是可解析的正式PDF
        test_content = (
            b"%PDF-1.4\n"
            b"Document registry test only.\n"
        )

        # 项目P001：第一个文档
        doc1 = manager.register_upload(
            filename="sample_tender.pdf",
            content=test_content,
            project_id="P001",
            document_role="tender",
        )

        # 项目P001：第二个同名文档
        doc2 = manager.register_upload(
            filename="sample_tender.pdf",
            content=test_content,
            project_id="P001",
            document_role="technical",
        )

        # 项目P002：另一个项目
        doc3 = manager.register_upload(
            filename="another_project.pdf",
            content=test_content,
            project_id="P002",
            document_role="tender",
        )

        print("\n全部文档：")
        for doc in manager.list_documents():
            print(
                doc["project_id"],
                doc["document_name"],
                doc["document_id"],
                doc["status"],
            )

        print("\nP001文档数量：",
              len(manager.list_documents("P001")))

        print("P002文档数量：",
              len(manager.list_documents("P002")))

        # 检查同名文档不会相互覆盖
        assert doc1["document_id"] != doc2["document_id"]

        assert Path(doc1["file_path"]).exists()
        assert Path(doc2["file_path"]).exists()

        # 更新状态功能测试（模拟入库成功）
        manager.update_status(
            document_id=doc1["document_id"],
            status="indexed",
            chunk_count=5,
        )

        updated = manager.get_document(
            doc1["document_id"]
        )

        assert updated["status"] == "indexed"
        assert updated["chunk_count"] == 5

        # 验证重建管理对象后数据仍可读取
        manager2 = DocumentManager(
            document_dir=(
                    temp_root / "managed_documents"
            ),
            registry_path=(
                    temp_root / "document_registry.json"
            ),
        )

        assert len(manager2.list_documents()) == 3

        assert len(
            manager2.list_documents("P001")
        ) == 2

        assert len(
            manager2.list_documents("P002")
        ) == 1

        print("\n状态更新测试：通过")
        print("持久化读取测试：通过")
        print("同名文件隔离测试：通过")
        print("\n全部测试通过！")

    print("测试使用的临时文件已自动清理。")


if __name__ == "__main__":
    main()
