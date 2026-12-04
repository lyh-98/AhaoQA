"""不依赖向量库和大模型的行为回归。"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from qa_service import answer_question,select_evidence

def test_no_results_never_calls_model():
    def bad_llm(prompt):
        raise AssertionError('no evidence should not call model')
    result=answer_question('question',{'ok':True,'hits':[]},bad_llm)
    assert result['status']=='no_evidence'

def test_failed_search_never_calls_model():
    def bad_llm(prompt):
        raise AssertionError('search failed')
    result=answer_question('question',{'ok':False,'fault':{'message':'offline'}},bad_llm)
    assert result['status']=='search_error'

def test_evidence_keeps_source():
    result=select_evidence([{'text':'ABC', 'document_name':'manual.pdf','page_label':'第3页'}])
    assert result[0]['document_name']=='manual.pdf'
    assert result[0]['location']=='第3页'
