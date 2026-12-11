"""Frozen LoCoMo protocol. Dataset answers never enter public observations."""
from __future__ import annotations
import ast
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import string

LOCOMO_SHA256 = '79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4'
LOCOMO_COMMIT = '3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376'
ROOT = Path(__file__).resolve().parents[2]
TRAIN_CONVERSATIONS = ('conv-26', 'conv-30')


def split_of(case_id, conversation_id):
    if conversation_id not in TRAIN_CONVERSATIONS:
        return 'test'
    return 'dev' if int(hashlib.sha256(case_id.encode()).hexdigest(),16)%5==0 else 'train'


def read_jsonl(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def write_jsonl(path, rows):
    Path(path).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))


def load_dataset(upstream):
    source=Path(upstream)/'data/locomo10.json'
    if hashlib.sha256(source.read_bytes()).hexdigest()!=LOCOMO_SHA256:
        raise ValueError('LoCoMo dataset checksum does not match frozen protocol')
    raw=json.loads(source.read_text())
    out={'train':[],'dev':[],'public_test':[],'private_test':[],'conversations':{}}
    for i,c in enumerate(raw):
        cid=c['sample_id']
        if (i<2)!=(cid in TRAIN_CONVERSATIONS):
            raise ValueError('Frozen conversation ordering changed')
        sessions=[]
        keys=sorted((k for k in c['conversation'] if re.fullmatch(r'session_\d+',k)),
                    key=lambda k:int(k.split('_')[-1]))
        for k in keys:
            stamp=c['conversation'][k+'_date_time']
            obs=[]
            for t in c['conversation'][k]:
                text=t['speaker']+': '+t['text']
                caption=t.get('blip_caption') or t.get('caption')
                if caption:text+=' [Image caption: '+str(caption)+']'
                obs.append({'dialogue_id':t['dia_id'],'timestamp':stamp,'text':text})
            sessions.append({'session_id':k,'timestamp':stamp,'observations':obs})
        # Never consume upstream generated observations/session_summary/event_summary.
        out['conversations'][cid]=sessions
        for qi,q in enumerate(c['qa']):
            case_id=f'{cid}-q{qi:04d}'
            public={'case_id':case_id,'conversation_id':cid,'question':q['question'],
                    'category':q['category'],'split':split_of(case_id,cid)}
            private={**public,'answer':('No information available' if q['category']==5 else str(q['answer'])),
                     'evidence':q.get('evidence',[])}
            if public['split']=='test':
                out['public_test'].append(public);out['private_test'].append(private)
            else:out[public['split']].append(private)
    return out


def raw_records(sessions):
    records=[]
    for s in sessions:
        for start in range(0,len(s['observations']),4):
            obs=s['observations'][start:start+4]
            ids=[o['dialogue_id'] for o in obs]
            text='Date: '+s['timestamp']+'\n'+'\n'.join(o['dialogue_id']+' '+o['text'] for o in obs)
            records.append({'id':f'{s["session_id"]}-{start:04d}', 'text':text,'source_ids':ids})
    return records


def pack_records(records,max_bytes=8000):
    text,kept,_=pack_records_audited(records,max_bytes)
    return text,kept


def pack_records_audited(records,max_bytes=8000):
    """Pack complete records and return retained and omitted candidate IDs."""
    chunks,kept,dropped=[],[],[]
    size=0
    for record in records:
        piece='['+str(record['id'])+'] '+record['text']
        extra=len(piece.encode('utf-8'))+(2 if chunks else 0)
        if size+extra>max_bytes:
            dropped.append(record['id'])
            continue
        chunks.append(piece);kept.append(record['id']);size+=extra
    return '\n\n'.join(chunks),kept,dropped


@lru_cache(maxsize=1)
def official_metrics():
    # Select only the actual official lexical functions. Avoid eager bert_score/model downloads.
    import numpy as np
    import regex
    from nltk.stem import PorterStemmer
    path=ROOT/'upstream/locomo/task_eval/evaluation.py'
    tree=ast.parse(path.read_text())
    names={'normalize_answer','exact_match_score','f1_score','f1'}
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes}!=names:raise RuntimeError('Official scorer functions missing')
    env={'np':np,'regex':regex,'string':string,'Counter':Counter,'ps':PorterStemmer()}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),env)
    return env


def score_answer(prediction,answer,category):
    if category==5:
        return float('no information available' in prediction.lower() or 'not mentioned' in prediction.lower())
    funcs=official_metrics()
    if category==3:answer=answer.split(';')[0].strip()
    if category not in (1,2,3,4):raise ValueError('Unknown category')
    return float(funcs['f1' if category==1 else 'f1_score'](prediction,str(answer)))


def exact_match(prediction,answer,category):
    if category==5:return score_answer(prediction,answer,category)
    if category==3:answer=answer.split(';')[0].strip()
    return float(official_metrics()['exact_match_score'](prediction,str(answer)))
