"""阿浩问答平台｜四件事：创建知识库、上传文档、搜索原文、基于原文问答。"""
from __future__ import annotations
import os
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
from pathlib import Path
from datetime import datetime
import streamlit as st

# ---------- 启动自检与自救（必须在导入本项目模块之前）----------
#
# 这一段处理两种「跑不起来」，并且尽量自动修好，而不是让用户去读 traceback：
#
#   ① 用错解释器。命令行里的 python / streamlit 可能来自 anaconda、
#      编辑器自带的 Python 或其他环境。本项目模块一 import 就会报
#          ModuleNotFoundError: No module named 'jieba'
#      → 自动改用项目 .venv 里的解释器重启。
#
#   ② 用 python 直接跑这个文件，而不是 streamlit run。
#      那样只会把脚本执行一遍，没有服务器，看起来像「打开没反应」。
#      → 自动改用 streamlit run 重启。
#
# 两条都通过 os.execv 原地替换进程，不会留下两个进程占同一端口。
import importlib.util
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_PACKAGES = {
    "jieba": "jieba",
    "rank_bm25": "rank-bm25",
    "qdrant_client": "qdrant-client",
    "sentence_transformers": "sentence-transformers",
    "fitz": "pymupdf",
    "docx": "python-docx",
    "PIL": "pillow",
    "rapidocr_onnxruntime": "rapidocr-onnxruntime",
}

missing_packages = [
    f"{module}（pip 包名 {package}）"
    for module, package in REQUIRED_PACKAGES.items()
    if importlib.util.find_spec(module) is None
]

_VENV_CANDIDATES = (
    PROJECT_ROOT / ".venv" / "bin" / "python",
    PROJECT_ROOT / ".venv" / "Scripts" / "python.exe",
)

# 子进程探测用：只查包在不在，不真 import（import 一次 torch 要十几秒）
_PROBE = (
    "import importlib.util as u, sys;"
    " mods = '%s'.split();"
    " sys.exit(0 if all(u.find_spec(m) for m in mods) else 1)"
) % " ".join(["streamlit", *REQUIRED_PACKAGES])


def _venv_interpreter():
    """返回依赖齐全的 .venv 解释器；找不到或它自己也缺包时返回 None。"""

    for candidate in _VENV_CANDIDATES:
        if not candidate.exists():
            continue
        try:
            done = subprocess.run(
                [str(candidate), "-c", _PROBE], capture_output=True, timeout=120
            )
        except Exception:
            continue
        if done.returncode == 0:
            return candidate

    return None


def _relaunch(python, *, headless, reason):
    """用指定解释器以 streamlit run 重新启动本文件，替换当前进程。"""

    port = (
        st.config.get_option("server.port")
        or os.environ.get("STREAMLIT_SERVER_PORT")
        or 8501
    )

    address = (
        st.config.get_option("server.address")
        or os.environ.get("STREAMLIT_SERVER_ADDRESS")
        or "127.0.0.1"
    )

    command = [
        str(python), "-m", "streamlit", "run", str(Path(__file__).resolve()),
        "--server.port", str(port),
        "--server.address", str(address),
        "--server.fileWatcherType", "none",
    ]

    if headless:
        command.append("--server.headless=true")

    print(f"[启动] {reason}，改用 {python} 重新启动……", file=sys.stderr, flush=True)

    os.environ["AHAOQA_RELAUNCH"] = "1"
    os.chdir(PROJECT_ROOT)          # 工作目录固定到项目根，别受启动位置影响
    os.execv(str(python), command)


# 只自救一次：重启用环境变量标记，避免两个环境都不健全时来回重启
if os.environ.get("AHAOQA_RELAUNCH") != "1":

    from streamlit.runtime import exists as _runtime_exists

    if missing_packages:

        venv_python = _venv_interpreter()

        if venv_python is not None:
            _relaunch(
                venv_python,
                headless=True,
                reason="当前解释器缺少依赖",
            )

        # 连 .venv 都没有或它自己也缺包，只能如实报错
        st.error(
            "缺少 Python 依赖，应用无法启动：\n\n"
            + "\n".join(f"- {item}" for item in missing_packages)
            + f"\n\n当前解释器：`{sys.executable}`\n\n"
            "项目自己的 `.venv` 同样不可用。请在项目根目录执行：\n\n"
            "```bash\n"
            f"{PROJECT_ROOT}/run.sh\n"
            "```"
        )
        st.stop()

    elif not _runtime_exists():
        # 依赖齐全，但不是通过 streamlit run 启动的 → 补上服务器
        _relaunch(
            sys.executable,
            headless=False,
            reason="这次是直接运行脚本，没有启动服务器",
        )


from document_manager import DocumentManager
from kb_manager import KnowledgeBaseManager
from rag_engine import RAGRetriever
from rag_config import COLLECTION_NAME, SUPPORTED_EXTENSIONS, OLLAMA_MODEL
from real_document_indexer import MultiDocumentIndexer
from search_only import search_documents
from reranker import load_reranker
from qa_service import answer_question
from ollama_client import generate
from index_service import index_registered

st.set_page_config(page_title='阿浩问答平台', page_icon='📚',layout='wide')
st.markdown('''<style>
.block-container{max-width:1140px;padding-top:1.8rem}
[data-testid="stSidebar"]{background:#f7f8fa}
[data-testid="stMetric"]{background:#f7f8fa;border-radius:12px;padding:12px}
h1,h2,h3{letter-spacing:-.025em}
</style>''', unsafe_allow_html=True)

@st.cache_resource(show_spinner='连接向量检索服务…')
def retriever():return RAGRetriever(collection_name=COLLECTION_NAME)

@st.cache_resource(show_spinner='加载精排模型…')
def reranker():return load_reranker()

@st.cache_resource(show_spinner='加载索引模型…')
def indexer():return MultiDocumentIndexer(collection_name=COLLECTION_NAME)


def show_error(exc):
    st.error(f'{type(exc).__name__}：{exc}')


def ensure_default(km):
    bases=km.list()
    return bases or [km.create('我的知识库')]


def source_cards(evidences):
    if not evidences:return
    with st.expander(f'查看原文依据（{len(evidences)} 条）',expanded=True):
        for e in evidences:
            st.markdown(f"**[{e['ref']}] {e['document_name']} · {e['location']}**")
            st.text(e['text'])
            if e.get('truncated'):st.caption('这条原文因上下文长度限制进行了截取。')
            st.divider()


def run_search(question,kb_id,docs,top_k=10):
    return search_documents(
        retriever(),query=question,knowledge_base_id=kb_id,
        document_ids=[d['document_id'] for d in docs], top_k=top_k,
        use_rerank=True,reranker=reranker(),known_documents=docs,
    )


SCENARIOS = {
    '学习与培训资料': [
        '我的资料中哪些章节解释了这个概念？分别在哪一页？',
        '找出资料里对这个主题的不同解释，并给出出处。',
    ],
    '项目、合同与会议': [
        '哪些会议纪要提到了项目交付日期的调整？请列出来源。',
        '合同和补充协议分别如何规定质保期？',
    ],
    '设备与技术文档': [
        '哪些设备手册描述了这个型号的常见故障？',
        '这份技术规范对工作环境温度有什么要求？',
    ],
    '电力与行业政策': [
        '已收录的资料中哪些文件涉及现货市场交易规则？',
        '这几份政策的发布机关和发布日期分别是什么？',
    ],
}


def document_scope(docs, key):
    """默认查全库；用户主动选择文件才限制范围。"""
    choices={d['document_id']:d for d in docs}
    ids=st.multiselect(
        '限定文件范围（可选，不选则搜索整个知识库）',
        options=list(choices),
        format_func=lambda doc_id: choices[doc_id].get('display_name') or choices[doc_id]['document_name'],
        key=key,
        help='只有在你明确想搜索特定文件时才需要勾选。',
    )
    return [choices[i] for i in ids] if ids else docs


def example_prompts():
    with st.expander('不知道问什么？查看工作场景示例',expanded=False):
        st.caption('示例说明适合问什么，不保证当前知识库包含相应资料。')
        for name, questions in SCENARIOS.items():
            st.markdown(f'**{name}**')
            for q in questions:
                st.caption('· '+q)


def answer_view(kb_id,docs):
    st.subheader('根据自己的资料提问')
    st.caption('先找到原文，再生成简短答案；每个关键结论应提供证据。')
    example_prompts()
    selected_docs=document_scope(docs,'qa_scope_'+kb_id)
    with st.form('qa_form'):
        question=st.text_area('你想从资料中了解什么？',
            placeholder='例如：过去哪些项目使用过某型号设备？出处分别在哪里？',height=100)
        submitted=st.form_submit_button('查找并回答',type='primary',use_container_width=True)
    if submitted:
        if not question.strip():st.warning('请输入问题。')
        elif not selected_docs:st.warning('还没有可检索的文件，请先上传文档。')
        else:
            try:
                with st.spinner('查找相关原文…'):
                    search_result=run_search(question.strip(),kb_id,selected_docs,top_k=10)
                # 检索没有结果或发生故障时不会尝试调用 LLM。
                with st.spinner('根据原文组织答案…'):
                    answer=answer_question(question.strip(),search_result,generate)
                st.session_state['last_answer']=(kb_id,question.strip(),answer,
                    [d['document_id'] for d in selected_docs])
            except Exception as exc:show_error(exc)
    saved=st.session_state.get('last_answer')
    if saved and saved[0]==kb_id:
        _,q,a,*_=saved
        st.markdown('### 回答')
        st.markdown(a['answer'])
        if a.get('error'):st.error(a['error'])
        if a.get('invalid_citations'):st.warning('回答引用了不存在的证据编号，请核对原文。')
        source_cards(a.get('evidences',[]))
        if a.get('note'):st.caption(a['note'])
        with st.expander('技术诊断（仅用于排查问题）'):
            st.code(a.get('prompt',''),language='text')
            st.caption('当前问答不提供具有统计意义的“可信度百分比”。')


def search_view(kb_id,docs):
    st.subheader('搜索原文')
    st.caption('无需调用大语言模型，直接寻找资料内容。即使问答不理想，也可以用这里找到原始依据。')
    selected_docs=document_scope(docs,'search_scope_'+kb_id)
    with st.form('search_form'):
        q=st.text_input('搜索关键词或描述',placeholder='例如：交货期变更、设备型号、质保期')
        submitted=st.form_submit_button('搜索资料',type='primary')
    if submitted:
        if not q.strip():st.warning('请输入搜索内容。')
        elif not selected_docs:st.warning('知识库没有已索引的文档。')
        else:
            try:
                with st.spinner('检索中…'):
                    result=run_search(q.strip(),kb_id,selected_docs,top_k=15)
                st.session_state['last_search']=(kb_id,q.strip(),result)
            except Exception as exc:show_error(exc)
    saved=st.session_state.get('last_search')
    if saved and saved[0]==kb_id:
        _,q,result=saved
        if not result.get('ok'):
            st.error((result.get('fault') or {}).get('message','检索服务故障'))
        elif not result.get('hits'):
            st.info('没有找到匹配片段。请换关键词，或者检查文件解析是否成功。')
        else:
            st.caption(f"找到 {len(result['hits'])} 条原文片段，排序表示相关性而非事实正确性。")
            for hit in result['hits']:
                with st.container(border=True):
                    st.markdown(f"**{hit.get('document_name','未知文件')} · {hit.get('page_label') or hit.get('page') or '位置未知'}**")
                    st.text(str(hit.get('text') or '')[:2200])


def documents_view(kb_id,manager,kb_docs):
    st.subheader('文档管理')
    st.caption('上传并建立索引后，即可搜索和问答。当前版本支持 PDF / Word / PPT / 图片及 OCR；Excel 尚未实现，不会假装支持。')
    formats=sorted(e.lstrip('.') for e in SUPPORTED_EXTENSIONS)
    uploads=st.file_uploader('上传文件（支持多选）',type=formats,accept_multiple_files=True)
    ocr=st.checkbox('对扫描件和图片使用本地 OCR',value=True)
    if st.button('上传并索引',type='primary',disabled=not uploads):
        try:idx=indexer()
        except Exception as exc:show_error(exc);return
        any_success=False
        for upload in uploads:
            try:
                existing=manager.find_by_hash(kb_id,__import__('hashlib').sha256(upload.getvalue()).hexdigest())
                if existing and existing.get('status')=='indexed':
                    st.info(f'{upload.name}：相同内容已入库，跳过。');continue
                record=manager.register_upload(upload.name,upload.getvalue(),project_id=kb_id,document_role='other')
                with st.spinner(f'处理 {upload.name}…'):
                    result=index_registered(idx,manager,record,enable_ocr=ocr)
                if result.get('ok'):
                    st.success(f"{upload.name}：已索引 {result['chunk_count']} 个文本片段")
                    any_success=True
                else:st.error(f"{upload.name}：{(result.get('fault') or {}).get('message','处理失败')}")
            except Exception as exc:show_error(exc)
        if any_success:
            retriever.clear()
            st.rerun()
    st.divider()
    st.markdown('#### 本库文件')
    if not kb_docs:st.info('暂无文件。');return
    for doc in kb_docs:
        with st.container(border=True):
            left,right=st.columns([5,1])
            with left:
                st.markdown(f"**{doc.get('display_name') or doc['document_name']}**")
                st.caption(f"{doc.get('file_type','').upper()} · 状态：{doc.get('status')} · 文本片段：{doc.get('chunk_count',0)}")
                if doc.get('error_message'):st.caption(f"处理说明：{doc['error_message']}")
            with right:
                if st.button('删除',key=f"delete_{doc['document_id']}"):
                    try:
                        indexer().delete_document(doc['document_id'])
                        manager.delete_document(doc['document_id'])
                        retriever.clear();st.rerun()
                    except Exception as exc:show_error(exc)


def bases_view(manager,km):
    st.subheader('我的知识库')
    with st.form('create_kb'):
        name=st.text_input('新知识库名称',placeholder='例如：Python 学习资料')
        if st.form_submit_button('创建知识库',type='primary'):
            try:
                record=km.create(name)
                st.session_state['kb_id']=record['knowledge_base_id'];st.rerun()
            except Exception as exc:show_error(exc)
    st.divider()
    st.markdown('#### 已有知识库')
    for k in km.list():
        count=len(manager.list_documents(knowledge_base_id=k['knowledge_base_id']))
        st.markdown(f"- **{k['name']}** · {count} 份文件")


def main():
    manager=DocumentManager();km=KnowledgeBaseManager()
    bases=ensure_default(km)
    names={k['knowledge_base_id']:k['name'] for k in bases}
    if st.session_state.get('kb_id') not in names:
        st.session_state['kb_id']=bases[0]['knowledge_base_id']
    with st.sidebar:
        st.title('📚 阿浩问答平台')
        st.caption('本地知识库 · 搜索 · 问答')
        selected=st.selectbox('当前知识库',list(names),index=list(names).index(st.session_state['kb_id']),format_func=lambda x:names[x])
        st.session_state['kb_id']=selected
        page=st.radio('功能', ['智能问答','搜索原文','文档管理','我的知识库'],label_visibility='collapsed')
        st.divider()
        st.caption(f'本地生成模型：{OLLAMA_MODEL}')
        st.caption('问答基于所选资料，不能代替专业判断。')
    st.title(page)
    st.caption('在自己的资料中找到答案，并能回到原文核对。')
    docs=manager.list_documents(knowledge_base_id=selected)
    indexed=[d for d in docs if d.get('status')=='indexed']
    if not indexed and page in ('智能问答','搜索原文'):
        st.info('开始使用：先进入「文档管理」上传一份 PDF、Word、PPT 或图片并建立索引；然后回到这里查找原文或提问。')
        st.caption('建议先用一份内容熟悉的文档验证：能否搜到原文、能否正确引用。')
    if page=='智能问答':answer_view(selected,indexed)
    elif page=='搜索原文':search_view(selected,indexed)
    elif page=='文档管理':documents_view(selected,manager,docs)
    else:bases_view(manager,km)

if __name__=='__main__':main()
