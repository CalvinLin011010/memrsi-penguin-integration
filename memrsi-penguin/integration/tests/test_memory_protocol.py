import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pytest

from memory_benchmark.data import load_dataset, score_answer, split_of, pack_records
from memory_benchmark.budget import Account, BudgetExceeded
from memory_benchmark.methods import original_q_updater
from memory_benchmark.retrieval import two_phase

ROOT = Path(__file__).resolve().parents[2]


def test_complete_disjoint_dataset_and_no_gold_in_public():
    dataset = load_dataset(ROOT/'upstream/locomo')
    assert len(dataset['public_test']) == 1682
    assert sum(c['category'] != 5 for c in dataset['public_test']) == 1307
    assert {c['conversation_id'] for c in dataset['public_test']}.isdisjoint(
        c['conversation_id'] for c in dataset['train']+dataset['dev'])
    assert len(dataset['train'])+len(dataset['dev']) == 304
    assert all(not ({'answer','evidence','adversarial_answer'} & set(c)) for c in dataset['public_test'])
    assert all(c['answer'] == 'No information available' for c in
               dataset['train']+dataset['dev']+dataset['private_test'] if c['category']==5)
    assert all(split_of(c['case_id'],c['conversation_id'])=='train' for c in dataset['train'])


def test_official_category_scoring_and_refusal():
    assert score_answer('cats, dogs', 'cats,dogs', 1) == 1
    assert score_answer('dogs', 'cats,dogs', 1) == .5
    assert score_answer('Paris', 'Paris; capital of France', 3) == 1
    assert score_answer('No information available', 'made up distractor', 5) == 1
    assert score_answer('Paris', 'Paris', 5) == 0
    assert score_answer('Not mentioned', '', 5) == 1


def test_budget_packing_retains_whole_records_and_utf8():
    rows=[{'id':'a','text':'猫'*5},{'id':'b','text':'short'},{'id':'c','text':'x'*100}]
    text,ids=pack_records(rows, max_bytes=22)
    assert len(text.encode())<=22
    assert ids==['a']
    assert '猫'*5 in text


def test_currency_reservation_is_atomic_and_survives_restart(tmp_path):
    account=Account(tmp_path,limit_cny=1)
    def reserve(_):
        try:return account.reserve(.3, 'test')
        except BudgetExceeded:return None
    with ThreadPoolExecutor(max_workers=8) as pool:
        ids=[v for v in pool.map(reserve,range(8)) if v]
    assert len(ids)==3
    assert Account(tmp_path,limit_cny=1).summary()['reserved_cny']==pytest.approx(.9)
    account.charge(ids[0],.1,{'status':'success'})
    account.release(ids[0])
    assert account.summary()['spent_upper_cny']==pytest.approx(.1)
    assert account.summary()['reserved_cny']==pytest.approx(.6)
    with pytest.raises(BudgetExceeded):account.reserve(.31,'too much')
    with pytest.raises(ValueError):Account(tmp_path,limit_cny=2)


def test_existing_project_budget_can_expand_only_to_authorized_45_cny(tmp_path):
    Account(tmp_path,limit_cny=35)
    account=Account(tmp_path,limit_cny=45)
    state=account.summary()
    assert state['limit_cny']==45
    assert state['limit_changes'][-1]['from_cny']==35
    assert state['limit_changes'][-1]['to_cny']==45


def test_budget_unknown_request_remains_charged(tmp_path):
    account=Account(tmp_path,limit_cny=1)
    rid=account.reserve(.8,'timeout')
    account.charge(rid,.4,{'status':'transport_error','usage_unknown':True})
    account.release(rid)
    assert account.summary()['spent_upper_cny']==.4
    assert account.summary()['reserved_cny']==0


def test_gateway_interruption_after_transport_start_is_conservatively_charged(tmp_path,monkeypatch):
    import httpx
    from memory_benchmark.budget import Gateway
    monkeypatch.setenv('DEEPSEEK_API_KEY','unit-test-not-a-secret')
    def handler(_request):raise KeyboardInterrupt()
    g=Gateway(tmp_path,transport=httpx.MockTransport(handler))
    with pytest.raises(KeyboardInterrupt):
        g.chat([{'role':'user','content':'question'}],purpose='interrupted',max_tokens=8)
    summary=g.account.summary()
    assert summary['attempts']==1
    assert summary['spent_upper_cny']>0
    assert summary['reserved_cny']==0
    record=json.loads((tmp_path/'calls.jsonl').read_text().splitlines()[-1])
    assert record['status']=='interrupted_request'
    assert record['usage_unknown'] is True
    assert 'unit-test-not-a-secret' not in (tmp_path/'calls.jsonl').read_text()


def test_real_upstream_q_update_and_two_phase_gate():
    rows=[{'id':'a','text':'experience','q_value':.5}]
    updater=original_q_updater(rows)
    assert updater.update('a',1)==pytest.approx(.55)
    assert rows[0]['q_visits']==1
    candidates=[{'id':'a','q_value':0},{'id':'b','q_value':1},{'id':'c','q_value':100}]
    selected=two_phase(candidates,[.8,.79,.2],top_k=1,weight=.75)
    assert selected[0]['id']=='b'


def test_gateway_success_cache_and_unknown_usage_budget(tmp_path,monkeypatch):
    import httpx
    from memory_benchmark.budget import Gateway
    monkeypatch.setenv('DEEPSEEK_API_KEY','unit-test-not-a-secret')
    calls=[]
    def handler(request):
        calls.append(request)
        return httpx.Response(200,json={'id':'test','model':'deepseek-flash',
            'choices':[{'message':{'content':'answer'},'finish_reason':'stop'}],
            'usage':{'prompt_tokens':10,'completion_tokens':2,'total_tokens':12,'prompt_cache_hit_tokens':5}})
    g=Gateway(tmp_path,transport=httpx.MockTransport(handler))
    messages=[{'role':'user','content':'question'}]
    assert g.chat(messages,purpose='test')['text']=='answer'
    assert g.chat(messages,purpose='test')['cached'] is True
    assert len(calls)==1
    assert g.account.summary()['spent_upper_cny']==pytest.approx((5*.04+5*2+2*8)/1e6)
    assert g.account.summary()['reserved_cny']==0
    assert 'unit-test-not-a-secret' not in (tmp_path/'calls.jsonl').read_text()


def test_memrl_context_keeps_whole_conversation_records_and_credits_only_injected():
    from memory_benchmark.methods import memrl_context, update_injected_q
    long='tail '*25
    raw=[{'id':'evidence-1','text':'first paragraph\n\n'+long}]
    guides=[{'id':'g0','intent':'strategy','text':'short reusable strategy'}]
    guides += [{'id':f'g{i}','intent':'strategy','text':('rule '*400)} for i in (1,2)]
    context,audit=memrl_context(raw,guides,max_bytes=500)
    assert len(context.encode())<=500
    assert audit['evidence_kept']==['evidence-1']
    assert long in context
    assert 'first paragraph\n\n'+long in context
    assert audit['guidance_injected']==['g0']
    assert audit['guidance_dropped']==['g1','g2']
    for row in guides:row['q_value']=.5
    changes=update_injected_q(guides,guides,audit['guidance_injected'],1.)
    assert [r['id'] for r in changes]==['g0']
    assert changes[0]['q_before']==.5 and changes[0]['q_after']==pytest.approx(.55)
    assert guides[0]['q_value']==pytest.approx(.55)
    assert guides[1]['q_value']==.5 and guides[2]['q_value']==.5


def test_embedding_fingerprint_covers_weights_and_tokenizer_assets(tmp_path):
    from memory_benchmark.retrieval import model_file_manifest
    model=tmp_path/'e5';model.mkdir()
    (model/'config.json').write_text('{}')
    (model/'model.safetensors').write_bytes(b'weights-v1')
    (model/'tokenizer.json').write_text('{"vocab":1}')
    first=model_file_manifest(model)
    (model/'model.safetensors').write_bytes(b'weights-v2')
    second=model_file_manifest(model)
    assert first.keys()==second.keys()
    assert first['model.safetensors']!=second['model.safetensors']


def test_memrl_training_memory_does_not_receive_or_store_question_or_prediction(tmp_path):
    from memory_benchmark.methods import train_memrl
    class Embedder:
        def encode(self,texts,kind='passage'):
            import numpy as np
            return np.zeros((len(texts),4),dtype=np.float32)
    class Gateway:
        def __init__(self):self.calls=[]
        def chat(self,messages,*,purpose,max_tokens=128,json_mode=False):
            self.calls.append((purpose,json.dumps(messages,ensure_ascii=False)))
            text='Paris secret name' if purpose.endswith('/answer/conv-26-q0001') else 'Prefer dated evidence.'
            return {'text':text,'record':{'purpose':purpose},'cached':False}
    gateway=Gateway()
    row={'case_id':'conv-26-q0001','conversation_id':'conv-26','question':'Where did Alice travel?',
         'answer':'Paris secret name','category':4,'split':'train'}
    records=train_memrl([row],{row['case_id']:{'retrieved_records':[{'id':'s0','text':'Alice visited Paris.'}]}},
                        Embedder(),gateway,tmp_path)
    lesson=next(payload for purpose,payload in gateway.calls if '/lesson/' in purpose)
    assert row['question'] not in lesson and row['answer'] not in lesson
    assert records[0]['intent']=='LoCoMo category 4: single-hop factual retrieval'
    assert row['question'] not in records[0]['intent']
    assert row['answer'] not in records[0]['text']


def test_memrsi_manager_module_loading_is_thread_safe():
    from concurrent.futures import ThreadPoolExecutor
    from memrsi_penguin.upstream import load_memory_manager
    path=ROOT/'upstream/MemRSI'
    with ThreadPoolExecutor(max_workers=12) as pool:
        modules=list(pool.map(lambda _:load_memory_manager(path),range(48)))
    assert all(m is modules[0] for m in modules)
    assert callable(modules[0].build_manager_prompt)


def test_memrsi_output_length_fallback_splits_complete_observation_records():
    from memory_benchmark.methods import split_observations
    rows=[{'dialogue_id':f'D4:{i}','text':f'turn {i}'} for i in range(5)]
    left,right=split_observations(rows)
    assert [r['dialogue_id'] for r in left]==['D4:0','D4:1']
    assert [r['dialogue_id'] for r in right]==['D4:2','D4:3','D4:4']
    assert left+right==rows
    with pytest.raises(ValueError,match='single observation'):
        split_observations(rows[:1])
