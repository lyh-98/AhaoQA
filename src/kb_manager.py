"""kb_manager.py —— 知识库（Knowledge Base）管理层。

为什么需要单独一层？
--------------------
旧实现直接用 `project_id` 作为检索作用域，它是“业务项目”的概念，
但 PRD 要求的是**通用本地知识库**：一个用户可能有“Python 学习库”“电力招投标库”
“法律法规库”，彼此完全隔离；电力项目只是某个库里的业务标签。

本模块把两件事拆开：

- `knowledge_base_id`：**存储与检索的隔离边界**，也是向量库 payload 的过滤键
- `project_id / lot_id` 等：**业务元数据**，记录在文档元数据里，不参与隔离

工程上的取舍
------------
为了让已有 586 个 Chunk、注册表、会话历史、验收脚本继续可用，
`knowledge_base_id` 与旧的 `project_id` 字段**共用同一列**（同值）。
这样 Qdrant payload 不需要迁移，检索过滤逻辑也不用改；
将来若要真正拆成两列，只需在 `real_document_indexer` 里加一个 payload 字段
并把 `_build_filter` 改成两级过滤，本模块的接口不用动。

职责
----
1. 知识库的创建 / 重命名 / 归档 / 删除（KB-001）
2. 稳定的 `knowledge_base_id`（重命名不改变 ID，历史引用不失效）
3. 作用域解析与越权校验（KB-002，配合 error_taxonomy.assert_scope）
4. 删除联动：向量 → 受管文件 → 元数据 → 会话引用（KB-004）
5. 统计：文档数、Chunk 数、各状态数量（KB-003 页面用）
"""

from __future__ import annotations

import json
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

from error_taxonomy import SystemFault, COMPONENT_SCOPE
from json_store import write_json
from rag_config import KB_REGISTRY_PATH, LEGACY_KB_NAMES


# 知识库 ID 允许的字符集：与 Qdrant payload 过滤、文件目录名兼容
_KB_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")

# 默认知识库：首次启动时自动创建，避免“空列表 → 无法上传”的死锁
DEFAULT_KB_ID = "KB-DEFAULT"
DEFAULT_KB_NAME = "默认知识库"

# 看起来像纯编号的名字（P001 / KB-12 / 2024-01），不适合直接当展示名
_LOOKS_LIKE_CODE = re.compile(r"^[A-Za-z]{0,4}[-_]?\d{2,}$")


def suggest_kb_name(kb_id: str, documents: list[dict] | None = None) -> str:
    """给知识库取一个**给人看**的名字（评审 4.3：内部 ID 不直接显示）。

    顺序：
    1. `LEGACY_KB_NAMES` 里人工确认过的迁移名（如 P001 → 电力招投标）；
    2. 第一份资料的标题（去掉扩展名），且不像纯编号；
    3. 「未命名知识库」——宁可显示"没起名"，也不要拿 ID 冒充名称。

    为什么不从文档内容里猜主题？
    猜错的库名会直接进导航，用户按错的语义找资料，比"未命名"更糟。
    """

    mapped = LEGACY_KB_NAMES.get(kb_id)

    if mapped:
        return mapped

    for doc in documents or []:
        title = (doc.get("display_name") or doc.get("document_name") or "").strip()

        if not title:
            continue

        stem = Path(title).stem.strip()

        if len(stem) >= 4 and not _LOOKS_LIKE_CODE.match(stem):
            return stem[:40]

    return "未命名知识库"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ==========================================================
# 知识库场景
# ==========================================================
#
# 为什么需要这个概念？
# --------------------
# 「跨文档编号核对」只对招投标/合同类资料有意义：它提取的是
# 招标编号、标段编号、采购编号这些字段。放到一份政策文件或论文库里，
# 这个入口既扫不出东西，又会让用户以为系统「没找到」。
# 因此入口按知识库场景显隐，而不是全平台常驻。

DOMAIN_POWER_BID = "power_bid"
DOMAIN_GENERAL = "general"

# 名称里出现这些词，说明这个库存的是招投标资料
POWER_BID_NAME_HINTS = ("招投标", "招标", "投标", "标段", "评标")


def kb_domain(kb: dict | None) -> str:
    """判断知识库属于哪一类场景。

    优先用记录里的 `domain` 字段（可显式指定）；没有该字段时按名称推断，
    这样已有的历史知识库不需要做数据迁移。
    """

    if not kb:
        return DOMAIN_GENERAL

    explicit = str(kb.get("domain") or "").strip()

    if explicit in (DOMAIN_POWER_BID, DOMAIN_GENERAL):
        return explicit

    name = str(kb.get("name") or "")

    if any(hint in name for hint in POWER_BID_NAME_HINTS):
        return DOMAIN_POWER_BID

    return DOMAIN_GENERAL


def is_power_bid_kb(kb: dict | None) -> bool:
    """这个知识库是否要显示招投标专用工具（编号核对 / 编号目录）。"""

    return kb_domain(kb) == DOMAIN_POWER_BID


class KnowledgeBaseManager:
    """知识库注册表（JSON）。

    为什么用 JSON 而不是 SQLite？
    ----------------------------
    PRD 的技术基线写的是“SQLite / 元数据存储”。当前项目已有 JSON 注册表
    （`document_registry.json`），个人单机场景下读写频率低、并发几乎为零，
    JSON + 原子替换足够，而且便于用户直接查看与备份。
    真到多用户/多进程时再换 SQLite：本类的读写都收敛在 `_load/_save` 两个方法里，
    替换成本很低。
    """

    def __init__(self, registry_path=KB_REGISTRY_PATH):
        self.registry_path = Path(registry_path).resolve()
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)

        if not self.registry_path.exists():
            self._save([])

    # ------------------------------------------------------
    # 1. 读写（原子替换，避免写一半断电留下坏文件）
    # ------------------------------------------------------

    def _load(self) -> list[dict]:
        try:
            with self.registry_path.open("r", encoding="utf-8") as file:
                data = json.load(file)
        except (json.JSONDecodeError, OSError):
            # 注册表损坏不应导致整个应用起不来：
            # 这里返回空表，并由 ensure_default() 重新建一个默认库。
            return []

        return data if isinstance(data, list) else []

    def _save(self, records: list[dict]) -> None:
        """保存知识库注册表。

        写入细节交给 `json_store.write_json()`：Windows 上注册表可能被杀毒
        或同步盘短暂占用，直接 `os.replace` 会抛 PermissionError，
        三级降级能保证“新建的知识库不会因为一次占用就丢掉”。
        """

        write_json(self.registry_path, records, temp_prefix=".kb_")

    # ------------------------------------------------------
    # 2. 创建 / 查询 / 重命名
    # ------------------------------------------------------

    @staticmethod
    def _validate_id(kb_id: str) -> None:
        if not isinstance(kb_id, str) or not _KB_ID_PATTERN.fullmatch(kb_id):
            raise ValueError(
                "knowledge_base_id 只能包含字母、数字、下划线或连字符，长度 1~64"
            )

    def create(
        self,
        name: str,
        description: str = "",
        kb_id: str | None = None,
    ) -> dict:
        """创建知识库。

        `kb_id` 可显式指定（便于导入/迁移时保持稳定），不指定则自动生成
        `KB-<8 位十六进制>`。同一个名字可以建多个库，但 ID 唯一。
        """

        name = (name or "").strip()

        if not name:
            raise ValueError("知识库名称不能为空")

        kb_id = (kb_id or f"KB-{uuid.uuid4().hex[:8].upper()}").strip()
        self._validate_id(kb_id)

        records = self._load()

        if any(item.get("knowledge_base_id") == kb_id for item in records):
            raise ValueError(f"知识库 ID 已存在：{kb_id}")

        record = {
            "knowledge_base_id": kb_id,
            "name": name[:80],
            "description": (description or "").strip()[:300],
            "created_at": _now(),
            "updated_at": _now(),
            "archived": False,
            # 索引版本：换 Embedding 模型或改分块策略时 +1，
            # 用来区分“旧向量”和“新向量”，避免混检（见 PRD 5.1 第 3 条）。
            "index_version": 1,
            "embedding_model": "",
            "parser_version": "",
        }

        records.append(record)
        self._save(records)

        return record

    def list(self, include_archived: bool = False) -> list[dict]:
        records = self._load()

        if not include_archived:
            records = [item for item in records if not item.get("archived")]

        return sorted(records, key=lambda item: item.get("created_at") or "")

    def get(self, kb_id: str) -> dict | None:
        for item in self._load():
            if item.get("knowledge_base_id") == kb_id:
                return item
        return None

    def rename(self, kb_id: str, new_name: str) -> dict:
        """重命名。**ID 不变**，因此历史引用、会话、报告都不会失效。"""

        new_name = (new_name or "").strip()

        if not new_name:
            raise ValueError("新名称不能为空")

        records = self._load()

        for item in records:
            if item.get("knowledge_base_id") != kb_id:
                continue

            item["name"] = new_name[:80]
            item["updated_at"] = _now()
            self._save(records)
            return item

        raise KeyError(f"找不到知识库：{kb_id}")

    def update_fields(self, kb_id: str, **fields) -> dict:
        """更新索引版本、模型名等内部字段（供索引流程调用）。"""

        allowed = {
            "index_version",
            "embedding_model",
            "parser_version",
            "description",
            "domain",
        }

        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"不支持更新的字段：{sorted(unknown)}")

        records = self._load()

        for item in records:
            if item.get("knowledge_base_id") != kb_id:
                continue

            item.update(fields)
            item["updated_at"] = _now()
            self._save(records)
            return item

        raise KeyError(f"找不到知识库：{kb_id}")

    def bump_index_version(self, kb_id: str) -> int:
        """索引版本 +1，返回新版本号。"""

        record = self.get(kb_id)

        if not record:
            raise KeyError(f"找不到知识库：{kb_id}")

        version = int(record.get("index_version") or 1) + 1

        self.update_fields(kb_id, index_version=version)

        return version

    def ensure_default(self) -> dict:
        """保证至少存在一个知识库，返回当前应使用的那个。"""

        kbs = self.list()

        if kbs:
            return kbs[0]

        existing = self.get(DEFAULT_KB_ID)

        if existing:
            return existing

        return self.create(
            name=DEFAULT_KB_NAME,
            description="首次启动时自动创建；可以在「知识库管理」里重命名。",
            kb_id=DEFAULT_KB_ID,
        )

    def seed_from_documents(self, documents: list[dict]) -> list[dict]:
        """把“只存在于文档注册表里”的历史作用域补成知识库记录。

        为什么需要？
        -----------
        升级前用户的数据是按 project_id 存的（例如 P001）。升级后如果知识库表是空的，
        界面会显示“没有知识库”，而文档明明还在注册表里 —— 用户会以为数据丢了。
        这里把历史作用域原样搬成知识库，保证“升级即有数据”。

        命名策略
        --------
        评审 4.3 明确要求「知识库用可读名称（P001 → 电力招投标），内部 ID 不直接显示」。
        所以不能拿 ID 当名字：
        1. 先查 `LEGACY_KB_NAMES` 里的迁移名称；
        2. 查不到就用文档类型 / 文件名给一个可读的推断名（如「2 份资料」）；
        3. 命名失败也要能建库，最后兜底「未命名知识库」。
        ID 始终不变，历史引用不受影响。
        """

        known = {
            item["knowledge_base_id"]: item for item in self._load()
        }

        created: list[dict] = []

        # 先按 kb_id 归拢文档，命名时要用它们做依据
        grouped: dict[str, list[dict]] = {}

        for doc in documents:
            kb_id = doc.get("knowledge_base_id") or doc.get("project_id")

            if not kb_id or kb_id in known:
                continue

            grouped.setdefault(kb_id, []).append(doc)

        for kb_id, docs in grouped.items():

            try:
                record = self.create(
                    name=suggest_kb_name(kb_id, docs),
                    description="由历史数据自动迁移生成，可重命名（ID 保持不变）。",
                    kb_id=kb_id,
                )
            except ValueError:
                # 历史 project_id 可能包含非法字符（理论上不会），跳过而不是让应用起不来
                continue

            known[kb_id] = record
            created.append(record)

        return created

    def humanize_names(self, documents: list[dict]) -> list[dict]:
        """把"名字等于 ID"的历史记录改成可读名称。

        只处理 `name == knowledge_base_id` 或空名的记录：用户自己起过的名字
        一律不动（哪怕名字看起来像编号，那也可能是他有意的命名）。
        """

        renamed: list[dict] = []

        for item in self._load():

            kb_id = item["knowledge_base_id"]
            name = (item.get("name") or "").strip()

            if name and name != kb_id:
                continue

            scoped = [
                doc for doc in documents
                if (doc.get("knowledge_base_id") or doc.get("project_id")) == kb_id
            ]

            # 用 rename() 而不是 update_fields()：后者只允许索引元数据字段，
            # 传 name 会抛 ValueError。曾在这里 try/except 吞掉，结果名字一直
            # 没被修正、测试却"安静通过"——静默失败比报错更难查。
            try:
                record = self.rename(kb_id, suggest_kb_name(kb_id, scoped))
            except KeyError:
                # 记录在遍历期间被删掉了，跳过即可
                continue

            renamed.append(record)

        return renamed

    # ------------------------------------------------------
    # 3. 作用域解析与越权校验
    # ------------------------------------------------------

    @staticmethod
    def resolve_scope(
        kb_id: str,
        document_ids: list[str],
        documents: list[dict],
    ) -> list[str]:
        """把用户勾选的文件解析成服务端认可的检索范围。

        规则（对应 RET-005 / KB-002）
        ---------------------------
        - 不传 document_ids（None）表示“当前知识库内全部已就绪文档”
        - 传空列表表示“用户没有勾选任何文件” → 返回空，不猜
        - 传了不属于本库的文档 → 抛 SystemFault(scope)，不静默取交集
        - 只返回 status == indexed 的文档；未就绪的会被过滤并记录

        参数
        ----
        kb_id        : 当前知识库 ID（来自服务端会话，不是用户可改的参数）
        document_ids : 前端勾选的文档 ID 列表或 None
        documents    : 该知识库下的文档元数据列表（DocumentManager.list_documents）

        返回
        ----
        可安全用于检索的 document_id 列表
        """

        if not kb_id:
            raise SystemFault(
                component=COMPONENT_SCOPE,
                code="missing_knowledge_base",
                message="未指定知识库，拒绝检索。",
                remedy="请先在「知识库管理」页选择知识库。",
            )

        kb_docs = {
            item["document_id"]: item for item in documents
            if item.get("knowledge_base_id") == kb_id
        }

        if document_ids is None:
            return [
                doc_id for doc_id, item in kb_docs.items()
                if item.get("status") == "indexed"
            ]

        if not document_ids:
            return []

        foreign = [doc_id for doc_id in document_ids if doc_id not in kb_docs]

        if foreign:
            raise SystemFault(
                component=COMPONENT_SCOPE,
                code="cross_kb_request",
                message=f"有 {len(foreign)} 个文件不属于知识库 {kb_id}，已拒绝本次检索。",
                detail=", ".join(foreign[:5]),
                remedy="不同知识库之间不共享检索范围；请切回文件所属的知识库。",
                context={"requested": kb_id, "foreign_documents": foreign},
            )

        return [
            doc_id for doc_id in document_ids
            if kb_docs[doc_id].get("status") == "indexed"
        ]

    # ------------------------------------------------------
    # 4. 统计
    # ------------------------------------------------------

    def stats(self, kb_id: str, documents: list[dict]) -> dict:
        """知识库级统计（供界面与验收报告使用）。"""

        scoped = [
            item for item in documents
            if item.get("knowledge_base_id") == kb_id
        ]

        return {
            "knowledge_base_id": kb_id,
            "documents": len(scoped),
            "indexed": sum(1 for item in scoped if item.get("status") == "indexed"),
            "registered": sum(1 for item in scoped if item.get("status") == "registered"),
            "failed": sum(1 for item in scoped if item.get("status") == "failed"),
            "chunks": sum(int(item.get("chunk_count") or 0) for item in scoped),
            "file_bytes": sum(int(item.get("file_size") or 0) for item in scoped),
            "pages": sum(int(item.get("page_count") or 0) for item in scoped),
        }

    # ------------------------------------------------------
    # 5. 删除知识库（含级联清理）
    # ------------------------------------------------------

    def delete(
        self,
        kb_id: str,
        document_manager,
        indexer=None,
        keep_documents: bool = False,
    ) -> dict:
        """删除知识库，并级联清理其下所有文档。

        顺序很重要（KB-004 / R-08）：
        1. 先删 **向量**（否则删了元数据就再也找不到这些 point，会留下孤儿向量）
        2. 再删 **受管原文件**
        3. 最后删 **元数据记录**
        任一步失败都会把错误收集到返回值的 `errors` 里，而不是假装成功。
        """

        record = self.get(kb_id)

        if record is None:
            raise KeyError(f"找不到知识库：{kb_id}")

        removed_documents: list[dict] = []
        errors: list[str] = []

        if not keep_documents:

            for doc in document_manager.list_documents(knowledge_base_id=kb_id):
                doc_id = doc["document_id"]

                try:
                    # 1) 向量
                    if indexer is not None:
                        indexer.delete_document(doc_id)

                    # 2) 文件 + 3) 元数据
                    removed = document_manager.delete_document(doc_id, delete_file=True)

                    entry = {
                        "document_id": doc_id,
                        "document_name": doc.get("document_name"),
                    }

                    # 记录删了、原件因为被占用没删掉：照样算“已移除”，
                    # 但要把这件事带出去，不能让用户以为磁盘上已经干净了。
                    leftover = (removed or {}).get("file_leftover") if isinstance(removed, dict) else None

                    if leftover:
                        entry["file_leftover"] = leftover
                        errors.append(
                            f"{doc.get('document_name')}: 原件未能删除"
                            f"（{leftover.get('reason')}），请关闭占用该文件的程序后手动清理"
                        )

                    removed_documents.append(entry)

                except Exception as exc:  # noqa: BLE001 —— 必须逐条收集，不能中断整批
                    errors.append(f"{doc.get('document_name')}: {type(exc).__name__}: {exc}")

        # 4) 删除知识库记录本身
        records = [item for item in self._load()
                   if item.get("knowledge_base_id") != kb_id]
        self._save(records)

        return {
            "knowledge_base_id": kb_id,
            "name": record.get("name"),
            "removed_documents": removed_documents,
            "errors": errors,
        }


# ==========================================================
# 自检
# ==========================================================

def self_test() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        manager = KnowledgeBaseManager(Path(tmp) / "kb.json")

        # 1. 空表时 ensure_default 会建默认库
        default = manager.ensure_default()
        assert default["knowledge_base_id"] == DEFAULT_KB_ID
        assert manager.ensure_default()["knowledge_base_id"] == DEFAULT_KB_ID

        # 2. 创建 + 生成稳定 ID
        kb = manager.create("电力招投标", "示例库")
        assert kb["knowledge_base_id"].startswith("KB-")
        assert manager.get(kb["knowledge_base_id"])["name"] == "电力招投标"

        # 3. 重命名不改变 ID
        renamed = manager.rename(kb["knowledge_base_id"], "电力招投标（改名）")
        assert renamed["knowledge_base_id"] == kb["knowledge_base_id"]

        # 4. 重名 ID 拒绝
        try:
            manager.create("另一个", kb_id=kb["knowledge_base_id"])
        except ValueError:
            pass
        else:
            raise AssertionError("重复 ID 没有被拒绝")

        # 5. 非法 ID 拒绝
        try:
            manager.create("x", kb_id="../etc/passwd")
        except ValueError:
            pass
        else:
            raise AssertionError("非法 ID 没有被拒绝")

        # 6. 作用域解析
        docs = [
            {"document_id": "d1", "knowledge_base_id": kb["knowledge_base_id"], "status": "indexed"},
            {"document_id": "d2", "knowledge_base_id": kb["knowledge_base_id"], "status": "registered"},
            {"document_id": "d9", "knowledge_base_id": "KB-OTHER", "status": "indexed"},
        ]

        assert KnowledgeBaseManager.resolve_scope(
            kb["knowledge_base_id"], None, docs
        ) == ["d1"], "未就绪文档不应进入检索范围"

        assert KnowledgeBaseManager.resolve_scope(
            kb["knowledge_base_id"], ["d1"], docs
        ) == ["d1"]

        assert KnowledgeBaseManager.resolve_scope(
            kb["knowledge_base_id"], [], docs
        ) == []

        try:
            KnowledgeBaseManager.resolve_scope(kb["knowledge_base_id"], ["d9"], docs)
        except SystemFault as exc:
            assert exc.code == "cross_kb_request"
        else:
            raise AssertionError("跨库文件没有被拒绝")

        # 7. 索引版本自增
        assert manager.bump_index_version(kb["knowledge_base_id"]) == 2

        # 8. 统计
        stats = manager.stats(kb["knowledge_base_id"], docs)
        assert stats["documents"] == 2 and stats["indexed"] == 1, stats

        # 9. 删除后列表为空
        manager.delete(kb["knowledge_base_id"], document_manager=_FakeDM(), keep_documents=True)
        assert manager.get(kb["knowledge_base_id"]) is None

    print("kb_manager 自检通过：9/9")


class _FakeDM:
    """自检用的空文档管理器（不碰磁盘）。"""

    def list_documents(self, knowledge_base_id=None, **kwargs):
        return []

    def delete_document(self, document_id, delete_file=True):
        return {}


if __name__ == "__main__":
    self_test()
