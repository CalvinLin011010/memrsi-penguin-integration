"""CPU E5 retrieval with content-addressed embeddings and whole-record budgets."""
import hashlib
import json
import threading
import uuid
from pathlib import Path
import numpy as np
from .data import pack_records,pack_records_audited


def model_file_manifest(model_path):
    root=Path(model_path)
    files={}
    for path in sorted(p for p in root.rglob('*') if p.is_file()):
        digest=hashlib.sha256()
        with path.open('rb') as handle:
            for block in iter(lambda:handle.read(8*1024*1024),b''):digest.update(block)
        files[str(path.relative_to(root))]=digest.hexdigest()
    if not files:raise ValueError('Embedding model directory is empty')
    return files


class Embedder:
    def __init__(self,cache,model_path='/gemini/code/AgenticRL/model/E5/e5-base-v2',threads=8):
        import torch
        from transformers import AutoModel,AutoTokenizer
        self.torch=torch;torch.set_num_threads(threads)
        self.cache=Path(cache);self.cache.mkdir(parents=True,exist_ok=True)
        self.tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
        self.model=AutoModel.from_pretrained(model_path,local_files_only=True).eval().to('cpu')
        self.model_files=model_file_manifest(model_path)
        self.fingerprint=hashlib.sha256(json.dumps(self.model_files,sort_keys=True).encode()).hexdigest()
        self.memory={};self.lock=threading.RLock()

    def encode(self,texts,kind='passage'):
        with self.lock:
            if texts and all((kind,t) in self.memory for t in texts):
                return np.stack([self.memory[(kind,t)] for t in texts])
            missing=list(dict.fromkeys(t for t in texts if (kind,t) not in self.memory))
            fresh=self._encode(missing,kind)
            for t,v in zip(missing,fresh):self.memory[(kind,t)]=v
            return np.stack([self.memory[(kind,t)] for t in texts]) if texts else fresh

    def _encode(self,texts,kind):
        if not texts:return np.zeros((0,768),dtype=np.float32)
        key=hashlib.sha256(json.dumps([self.fingerprint,kind,texts],ensure_ascii=False).encode()).hexdigest()
        path=self.cache/(key+'.npy')
        if path.exists():return np.load(path,allow_pickle=False)
        chunks=[]
        for start in range(0,len(texts),24):
            inp=self.tokenizer([kind+': '+t for t in texts[start:start+24]],padding=True,
                               truncation=True,max_length=512,return_tensors='pt')
            with self.torch.inference_mode():
                hidden=self.model(**inp).last_hidden_state
                mask=inp['attention_mask'].unsqueeze(-1)
                pooled=(hidden*mask).sum(1)/mask.sum(1)
                pooled=self.torch.nn.functional.normalize(pooled,p=2,dim=1)
            chunks.append(pooled.numpy())
        result=np.concatenate(chunks,axis=0)
        # Cache is acceleration only; deterministic duplicate computation is harmless.
        tmp=path.with_suffix('.'+uuid.uuid4().hex+'.tmp.npy');np.save(tmp,result);tmp.replace(path)
        return result


class Index:
    def __init__(self,records,embedder):
        self.records=records;self.embedder=embedder
        self.vectors=embedder.encode([r['text'] for r in records])

    def search(self,question,top_k=16,query_vector=None):
        if not self.records:return []
        q=self.embedder.encode([question],'query')[0] if query_vector is None else query_vector
        scores=self.vectors@q
        indices=np.argsort(-scores,kind='stable')[:top_k]
        return [{**self.records[int(i)],'similarity':float(scores[i])} for i in indices]

    def context(self,question,max_bytes=8000,query_vector=None):
        return pack_records(self.search(question,query_vector=query_vector),max_bytes)

    def context_details(self,question,max_bytes=8000,query_vector=None):
        candidates=self.search(question,top_k=16,query_vector=query_vector)
        text,kept,dropped=pack_records_audited(candidates,max_bytes)
        return {'context':text,'candidate_records':candidates,'candidate_ids':[r['id'] for r in candidates],
                'kept_ids':kept,'dropped_ids':dropped,'context_bytes':len(text.encode('utf-8'))}


def two_phase(records,similarities,*,candidate_k=16,top_k=3,threshold=.5,weight=.5):
    """MemRL paper Eq6/7: semantic gate, then equal z-scored similarity and Q."""
    pool=[i for i in np.argsort(-np.asarray(similarities),kind='stable') if similarities[i]>threshold][:candidate_k]
    if not pool:return []
    sims=np.asarray([similarities[i] for i in pool]);qs=np.asarray([records[i]['q_value'] for i in pool])
    norm=lambda x:(x-x.mean())/(x.std() if x.std()>1e-8 else 1.)
    scores=(1-weight)*norm(sims)+weight*norm(qs)
    order=np.argsort(-scores,kind='stable')[:top_k]
    return [records[pool[int(i)]] for i in order]
