"""End-to-end common LoCoMo benchmark. Run stages are resumable and cost bounded."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
import random
from pathlib import Path
import subprocess
import time

from memrsi_penguin.provenance import manifest,resource_snapshot,sha256,write_json,append_json,now
from .budget import Gateway,Account
from .data import ROOT,LOCOMO_COMMIT,LOCOMO_SHA256,load_dataset,raw_records,read_jsonl,write_jsonl,score_answer,exact_match
from .methods import (build_memrsi,memrsi_records,reader_messages,train_memrl,
                      retrieve_procedures,retrieve_procedures_for_query,memrl_context)
from .retrieval import Embedder,Index,model_file_manifest

METHODS=('rag','memrsi','memrl','memfactory_base','memfactory_grpo')
PUBLIC_KEYS=('case_id','conversation_id','question','category','split')


def api_state_dir(args):
    return args.api_dir if args.api_dir else args.output/'api'


def checkpoint_stage(args):
    args.output.mkdir(parents=True,exist_ok=True)
    info=manifest(ROOT/'upstream/MemRSI',{'output':str(args.output/('manifest-'+args.stage)),
                 'stage':args.stage,'cpu_threads':8,'api_concurrency':args.workers,'limit_cny':45,
                 'api_state_dir':str(api_state_dir(args))})
    info['evidence_class']='API-adaptation / reduced-scale'
    info['deviations']=['Common LoCoMo heldout transfer protocol, not any original paper protocol',
        'DeepSeek flash shared reader, CPU E5 retrieval, 8000 UTF-8 byte evidence cap',
        'LoCoMo adversarial free-form refusal adaptation; separate from primary F1',
        'MemFactory LoRA GRPO uses shared API reader reward; one local model on GPU2',
        'MemRL freezes training experience memory before heldout evaluation']
    info['source_locks']=json.loads((ROOT/'sources.lock.json').read_text())
    for name,entry in info['source_locks'].items():
        p=ROOT/'upstream'/name
        actual=subprocess.check_output(['git','-C',str(p),'rev-parse','HEAD'],text=True).strip()
        if actual!=entry['commit']:raise ValueError('Upstream source commit drift: '+name)
        status=subprocess.check_output(['git','-C',str(p),'status','--porcelain','--untracked-files=no'],text=True).strip()
        if status:raise ValueError('Upstream source changed: '+name)
    info['resource_snapshot']['allocation']={'cpu_threads':8,'gpu_devices':[], 'api_concurrency':args.workers,
        'embedding':'CPU E5-base-v2; 512 embedding tokens per record, complete reader records'}
    write_json(args.output/('manifest-'+args.stage+'.json'),info)


def prepare(args):
    dataset=load_dataset(ROOT/'upstream/locomo')
    write_jsonl(args.output/'train.jsonl',dataset['train'])
    write_jsonl(args.output/'dev.jsonl',dataset['dev'])
    write_jsonl(args.output/'public-test.jsonl',dataset['public_test'])
    write_jsonl(args.output/'private-test.jsonl',dataset['private_test'])
    all_cases=sorted(dataset['train']+dataset['dev']+dataset['public_test'],key=lambda r:r['case_id'])
    all_public=[{k:c[k] for k in PUBLIC_KEYS} for c in all_cases]
    embedder=Embedder(args.output/'embeddings')
    queries=embedder.encode([r['question'] for r in all_public],'query')
    by_cid={cid:Index(raw_records(sessions),embedder) for cid,sessions in dataset['conversations'].items()}
    contexts=[]
    for row,qvec in zip(all_public,queries):
        detail=by_cid[row['conversation_id']].context_details(row['question'],query_vector=qvec)
        contexts.append({**row,'context':detail['context'],'retrieved_records':detail['candidate_records'],
                         'retrieved_ids':detail['kept_ids'],'retrieval_audit':{k:v for k,v in detail.items() if k!='candidate_records'},
                         'context_bytes':detail['context_bytes']})
    write_jsonl(args.output/'rag-contexts.jsonl',contexts)
    context_map={c['case_id']:c['context'] for c in contexts}
    factory_train=[{**{k:r[k] for k in ('case_id','conversation_id','question','answer','category')},
                    'context':context_map[r['case_id']]} for r in dataset['train']]
    write_jsonl(args.output/'factory-train.jsonl',factory_train)
    write_jsonl(args.output/'factory-test-public.jsonl',[
        {'case_id':r['case_id'],'question':r['question'],'context':context_map[r['case_id']]} for r in dataset['public_test']])
    # Pilot/generation checks use development rows only.
    write_jsonl(args.output/'factory-dev-public.jsonl',[
        {'case_id':r['case_id'],'question':r['question'],'context':context_map[r['case_id']]} for r in dataset['dev']])
    lock={'protocol':'penguin-memory-locomo-v1','dataset_commit':LOCOMO_COMMIT,'dataset_sha256':LOCOMO_SHA256,
        'training_count':len(dataset['train']),'development_count':len(dataset['dev']),
        'test_count':len(dataset['public_test']),'primary_count':1307,'adversarial_count':375,
        'train_conversations':['conv-26','conv-30'],'test_conversations':list(dataset['conversations'])[2:],
        'split_rule':'first2 conversations; SHA256(case_id) %5==0 development, rest training; other8 test',
        'methods':METHODS,'seed':20261211,'context_cap_utf8_bytes':8000,'reader_max_tokens':128,
        'reader':'deepseek-flash','temperature':0,'thinking':'disabled',
        'embedding_model':'intfloat/e5-base-v2','embedding_revision':'local content-addressed files; Hub revision unavailable',
        'embedding_files':embedder.model_files,
        'files':{p.name:sha256(p) for p in args.output.glob('*.jsonl')},'frozen_at':now()}
    write_json(args.output/'protocol-lock.json',lock)
    print(json.dumps({k:v for k,v in lock.items() if k.endswith('count')}),flush=True)


def verify_prepared(output):
    lock=json.loads((output/'protocol-lock.json').read_text())
    for name,digest in lock['files'].items():
        if sha256(output/name)!=digest:raise ValueError('Prepared data drift: '+name)
    current_embedding_files=model_file_manifest('/gemini/code/AgenticRL/model/E5/e5-base-v2')
    if current_embedding_files!=lock.get('embedding_files'):
        raise ValueError('E5 tokenizer/model files changed after prepared embeddings were frozen')
    return lock


def memrsi(args):
    verify_prepared(args.output)
    dataset=load_dataset(ROOT/'upstream/locomo')
    embedder=Embedder(args.output/'embeddings');gateway=Gateway(api_state_dir(args),args.credentials)
    # Training conversations are not needed for this fixed, non-trained manager.
    cids=list(dataset['conversations'])[2:]
    with ThreadPoolExecutor(max_workers=min(3,args.workers)) as pool:
        futures=[pool.submit(build_memrsi,cid,dataset['conversations'][cid],embedder,gateway,args.output/'memrsi') for cid in cids]
        for future in as_completed(futures):future.result()


def memrl(args):
    verify_prepared(args.output)
    contexts={r['case_id']:r for r in read_jsonl(args.output/'rag-contexts.jsonl')}
    train_memrl(read_jsonl(args.output/'train.jsonl'),contexts,Embedder(args.output/'embeddings'),
                Gateway(api_state_dir(args),args.credentials),args.output/'memrl')


def factory_inference_outputs(output):
    configs={'memfactory_base':'factory-base-256r1-infer-config.json',
             'memfactory_grpo':'factory-trained-256r1-infer-config.json'}
    paths={}
    for method,name in configs.items():
        config=json.loads((output/name).read_text(encoding='utf-8'))
        path=Path(config['output_dir'])
        paths[method]=path if path.is_absolute() else output/path
    return paths


def evaluation_contexts(args):
    cases=read_jsonl(args.output/'public-test.jsonl')
    rag={r['case_id']:r for r in read_jsonl(args.output/'rag-contexts.jsonl')}
    embedder=Embedder(args.output/'embeddings')
    bank=json.loads((args.output/'memrl/frozen-bank.json').read_text())
    mindex={cid:Index(memrsi_records(json.loads((args.output/'memrsi'/f'{cid}-bank.json').read_text())),embedder)
            for cid in sorted({r['conversation_id'] for r in cases})}
    factory_outputs=factory_inference_outputs(args.output)
    factories={m:{r['case_id']:r for r in read_jsonl(factory_outputs[m]/'memories.jsonl')}
               for m in ('memfactory_base','memfactory_grpo')}
    for m,rows in factories.items():
        if set(rows)!={r['case_id'] for r in cases}:raise ValueError('Incomplete factory inference: '+m)
    contexts=[]
    for row in cases:
        cid=row['case_id'];query=row['question']
        memrsi_detail=mindex[row['conversation_id']].context_details(query)
        proc=retrieve_procedures_for_query(bank,query,embedder)
        memrl_text,memrl_audit=memrl_context(rag[cid]['retrieved_records'],proc)
        variants={'rag':(rag[cid]['context'],rag[cid]['retrieval_audit']),
            'memrsi':(memrsi_detail['context'],{k:v for k,v in memrsi_detail.items() if k!='candidate_records'}),
            'memrl':(memrl_text,memrl_audit),
            'memfactory_base':(factories['memfactory_base'][cid]['memory'],{'candidate_ids':[],'kept_ids':[],'dropped_ids':[]}),
            'memfactory_grpo':(factories['memfactory_grpo'][cid]['memory'],{'candidate_ids':[],'kept_ids':[],'dropped_ids':[]})}
        for method,(text,audit) in variants.items():
            if len(text.encode())>8000:raise ValueError('Evidence cap violated')
            contexts.append({**row,'method':method,'context':text,'context_bytes':len(text.encode()),'context_audit':audit})
    write_jsonl(args.output/'evaluation-contexts.jsonl',contexts)
    frozen={'time':now(),'protocol_sha256':sha256(args.output/'protocol-lock.json'),
        'context_sha256':sha256(args.output/'evaluation-contexts.jsonl'),
        'memrl_sha256':sha256(args.output/'memrl/frozen-bank.json'),
        'factory_inputs_sha256':sha256(args.output/'factory-test-public.jsonl'),
        'methods':METHODS,'expected_rows':len(cases)*len(METHODS)}
    write_json(args.output/'evaluation-freeze.json',frozen)
    return contexts


def evaluate(args):
    verify_prepared(args.output)
    cpath=args.output/'evaluation-contexts.jsonl'
    if not cpath.exists():contexts=evaluation_contexts(args)
    else:
        freeze=json.loads((args.output/'evaluation-freeze.json').read_text())
        if sha256(cpath)!=freeze['context_sha256']:raise ValueError('Frozen contexts changed')
        contexts=read_jsonl(cpath)
    labels={r['case_id']:r for r in read_jsonl(args.output/'private-test.jsonl')}
    results_path=args.output/'results.jsonl'
    done={(r['case_id'],r['method']) for r in read_jsonl(results_path)} if results_path.exists() else set()
    random.Random(20261211).shuffle(contexts)
    gateway=Gateway(api_state_dir(args),args.credentials)
    def one(row):
        result=gateway.chat(reader_messages(row['question'],row['context']),
                           purpose=f'eval/{row["method"]}/{row["case_id"]}',max_tokens=128)
        text=result['text'].strip();label=labels[row['case_id']]
        return {'case_id':row['case_id'],'conversation_id':row['conversation_id'],'category':row['category'],
            'method':row['method'],'prediction':text,'status':'success',
            'score':score_answer(text,label['answer'],label['category']),
            'exact_match':exact_match(text,label['answer'],label['category']),
            'duration_ms':result['record']['duration_ms'],'cost_cny':None,
            'estimated_cny':result['record']['estimated_cny'],'context_bytes':row['context_bytes'],
            'context_audit':row['context_audit'],
            'api_usage':result['record']['usage'],'request_id':result['record'].get('request_id'),
            'resolved_model':result['record']['resolved_model'],'api_record':result['record'],
            'response_cache_hit':result.get('cached',False)}
    pending=[r for r in contexts if (r['case_id'],r['method']) not in done]
    failed=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(one,r):r for r in pending}
        for f in as_completed(futures):
            r=futures[f]
            try:
                result=f.result();append_json(results_path,result);done.add((r['case_id'],r['method']))
                if len(done)%100==0:print(json.dumps({'event':'evaluation_progress','completed':len(done),'expected':len(contexts),
                    'budget':gateway.account.summary()['spent_upper_cny']}),flush=True)
            except Exception as exc:
                failure={'case_id':r['case_id'],'method':r['method'],'error_type':type(exc).__name__,'time':now()}
                append_json(args.output/'evaluation_failures.jsonl',failure);failed.append(failure)
    if failed:raise RuntimeError(f'{len(failed)} evaluation cells failed; no complete scoreboard exported')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',required=True,choices=('prepare','memrsi','memrl','evaluate','report'))
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--credentials',type=Path,default=Path('tmp/deepseek-api'))
    p.add_argument('--api-dir',type=Path,default=None,
                   help='Optional shared response cache and CNY ledger directory')
    p.add_argument('--workers',type=int,default=6)
    args=p.parse_args()
    if not 1<=args.workers<=8:raise ValueError('Concurrency must be 1..8')
    checkpoint_stage(args)
    started=time.monotonic()
    if args.stage=='report':
        from .report import report
        report(args.output)
    else:globals()[args.stage](args)
    write_json(args.output/('stage-'+args.stage+'.json'),{'status':'completed','finished_at':now(),
                    'seconds':time.monotonic()-started})


if __name__=='__main__':main()
