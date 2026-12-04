"""所有格式共享的登记、解析和入库服务（已有索引不会在页面启动时重建）。"""
from __future__ import annotations
from pathlib import Path
from time import perf_counter
from parsers.base import parse_document
from page_model import STATUS_FAILED
from unified_indexer import index_parsed, update_record_after_parse


def index_registered(indexer, manager, record: dict, *, enable_ocr: bool=True):
    start=perf_counter()
    # 安全保护：当前索引器采用先删后建；严禁对已有索引直接覆盖。
    # 用户需在备份后使用将来的版本化重建流程，而不是悄悄丢失旧向量。
    if record.get('status') in ('indexed', 'partial') or int(record.get('index_version') or 0)>0:
        return {
            'ok': False,
            'stage': 'index',
            'fault': {'code':'unsafe_reindex',
                      'message':'为了保护已有索引，当前版本拒绝覆盖已索引文档。请先备份并采用版本化重建。'},
        }
    doc_id=record['document_id']
    parsed=parse_document(
        path=Path(record['file_path']), document_id=doc_id,
        knowledge_base_id=record.get('knowledge_base_id') or record['project_id'],
        document_name=record['document_name'], enable_ocr=enable_ocr,
    )
    if parsed.status==STATUS_FAILED:
        fault=parsed.fault or {'message':'解析失败'}
        manager.update_status(doc_id,status='failed',error_message=str(fault.get('message')))
        return {'ok':False,'fault':fault,'stage':'parse'}
    try:
        result=index_parsed(indexer,parsed,record)
    except Exception as exc:
        manager.update_status(doc_id,status='failed',error_message=f'{type(exc).__name__}: {exc}')
        return {'ok':False,'fault':{'message':str(exc)},'stage':'index'}
    update_record_after_parse(manager,parsed,result,elapsed=perf_counter()-start)
    return result
