import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from qa_service import answer_question, select_evidence, make_prompt

def test_qa_happy_path():
    result=answer_question('质保期？',{'ok':True,'hits':[{'text':'质保期两年','document_name':'a.pdf','page_label':'第2页'}]},lambda p:'质保期两年 [E1]')
    assert result['status']=='answered'
    assert result['evidences'][0]['ref']=='E1'
    assert not result['invalid_citations']

def test_errors_are_not_no_evidence():
    result=answer_question('问题',{'ok':False,'fault':{'message':'Qdrant 未启动'}},lambda p:'不要调用')
    assert result['status']=='search_error'
    assert 'Qdrant' in result['error']

def test_empty_hits_skips_llm():
    def fail(p):raise AssertionError('should not call')
    assert answer_question('问题',{'ok':True,'hits':[]},fail)['status']=='no_evidence'

def test_long_hit_truncation():
    ev=select_evidence([{'text':'A'*2000,'document_name':'long.pdf'}],max_chars=300)
    assert len(ev)==1 and ev[0]['truncated'] and len(ev[0]['text'])<300

def test_invalid_citation_detected():
    result=answer_question('问题',{'ok':True,'hits':[{'text':'事实','document_name':'a'}]},lambda p:'猜测 [E9]')
    assert result['invalid_citations']==[9]

def test_generation_error_preserves_sources():
    def fail(p):raise TimeoutError('offline')
    result=answer_question('问题',{'ok':True,'hits':[{'text':'原文','document_name':'a'}]},fail)
    assert result['status']=='llm_error' and len(result['evidences'])==1
