"""Shared, crash-persistent CNY budget; reserve before requests, never log secrets."""
from __future__ import annotations
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import uuid
from zoneinfo import ZoneInfo

from memrsi_penguin.provider import DeepSeekClient, BudgetExceeded, load_credentials


class Account:
    def __init__(self,path,limit_cny=45):
        self.path=Path(path);self.path.mkdir(parents=True,exist_ok=True)
        self.state_path=self.path/'account.json';self.mutex=threading.RLock()
        with self.locked():
            if self.state_path.exists():
                state=self._read()
                if abs(state['limit_cny']-limit_cny)>1e-9:
                    held=sum(r['remaining_cny'] for r in state['reservations'].values())
                    if state['limit_cny']==35 and limit_cny==45 and held==0:
                        state.setdefault('limit_changes',[]).append({'from_cny':35,'to_cny':45,
                            'reason':'user-authorized full benchmark allocation with CNY 5 reserve',
                            'time_unix':time.time(),'pid':os.getpid()})
                        state['limit_cny']=45;self._save(state)
                    else:raise ValueError('Cannot change an existing run budget')
            else:self._save({'limit_cny':limit_cny,'spent_upper_cny':0.,'estimated_cny':0.,
                            'reservations':{},'attempts':0,'prompt_tokens':0,'completion_tokens':0})

    @contextmanager
    def locked(self):
        # mkdir provides cross-process exclusion on JuiceFS, unlike advisory flock.
        with self.mutex:
            lock=self.path/'.account-lock';deadline=time.monotonic()+45
            while True:
                try:lock.mkdir();break
                except FileExistsError:
                    if time.monotonic()>deadline:raise RuntimeError('Account lock timeout; inspect owner before recovery')
                    time.sleep(.02)
            try:
                (lock/'owner.json').write_text(json.dumps({'pid':os.getpid(),'time':time.time()}))
                yield
            finally:
                (lock/'owner.json').unlink(missing_ok=True);lock.rmdir()

    def _read(self):return json.loads(self.state_path.read_text())
    def _save(self,state):
        tmp=self.path/('account-'+uuid.uuid4().hex+'.tmp')
        tmp.write_text(json.dumps(state,indent=2));os.replace(tmp,self.state_path)

    def reserve(self,cny,purpose):
        if cny<0:raise ValueError('Negative reservation')
        with self.locked():
            state=self._read()
            held=sum(r['remaining_cny'] for r in state['reservations'].values())
            if state['spent_upper_cny']+held+cny>state['limit_cny']+1e-10:
                raise BudgetExceeded('Shared CNY budget exhausted before request')
            rid=uuid.uuid4().hex
            state['reservations'][rid]={'remaining_cny':cny,'purpose':purpose,'pid':os.getpid()}
            self._save(state);return rid

    def charge(self,rid,cny,record,estimate=None):
        if cny<0:raise ValueError('Negative charge')
        with self.locked():
            state=self._read();reservation=state['reservations'][rid]
            if cny>reservation['remaining_cny']+1e-8:
                raise RuntimeError('Provider usage exceeded conservative reservation')
            reservation['remaining_cny']-=cny
            state['spent_upper_cny']+=cny
            state['estimated_cny']+=cny if estimate is None else estimate
            state['attempts']+=1
            usage=record.get('usage',{})
            state['prompt_tokens']+=usage.get('prompt_tokens',0)
            state['completion_tokens']+=usage.get('completion_tokens',0)
            row={**record,'charge_upper_cny':cny,'estimated_cny':cny if estimate is None else estimate,
                 'reservation_id':rid}
            with (self.path/'calls.jsonl').open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
            self._save(state)

    def release(self,rid):
        with self.locked():
            state=self._read();state['reservations'].pop(rid,None);self._save(state)

    def summary(self):
        with self.locked():state=self._read()
        return {**state,'reserved_cny':sum(r['remaining_cny'] for r in state['reservations'].values())}


def upper_cost(usage):
    prompt=usage['prompt_tokens'];completion=usage['completion_tokens']
    hit=usage.get('prompt_cache_hit_tokens',0)
    if not isinstance(hit,int) or not 0<=hit<=prompt:hit=0
    return (hit*.04+(prompt-hit)*2+completion*8)/1e6


def estimate_cost(usage,start_time):
    stamp=datetime.fromisoformat(start_time).astimezone(ZoneInfo('Asia/Shanghai'))
    peak=stamp.weekday()<5 and (9<=stamp.hour<12 or 14<=stamp.hour<18)
    # Conservative on statutory holidays: they can only reduce the charge.
    return upper_cost(usage)*(1 if peak else .5)


class Gateway:
    def __init__(self,path,credentials_path=None,limit_cny=45,*,transport=None):
        self.account=Account(path,limit_cny);self.path=Path(path)
        self.credentials=load_credentials(credentials_path)
        if self.credentials.base_url!='https://api.deepseek.com/v1':
            raise ValueError('This fixed price budget supports the official DeepSeek endpoint only')
        self.cache=self.path/'responses';self.cache.mkdir(exist_ok=True)
        self.transport=transport

    def chat(self,messages,*,purpose,max_tokens=128,json_mode=False):
        request={'messages':messages,'purpose':purpose,'max_tokens':max_tokens,'json_mode':json_mode,
                 'model':'deepseek-flash','temperature':0,'thinking':'disabled'}
        digest=hashlib.sha256(json.dumps(request,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        path=self.cache/(digest+'.json')
        if path.exists():return {**json.loads(path.read_text()),'cached':True}
        reserve_prompt=len(json.dumps(messages,ensure_ascii=False).encode())+128
        reserve_one=(reserve_prompt*2+max_tokens*8)/1e6
        rid=self.account.reserve(reserve_one*2,purpose)
        account=self.account
        request_inflight=False
        class Metered(DeepSeekClient):
            def _request_started(self,record):
                nonlocal request_inflight
                request_inflight=True
            def _record(self,record):
                nonlocal request_inflight
                cost=upper_cost(record['usage']) if 'usage' in record else (
                    reserve_one if record.get('usage_unknown') else 0.)
                estimate=estimate_cost(record['usage'],record['start_time']) if 'usage'in record else cost
                record.update(charge_upper_cny=cost,estimated_cny=estimate)
                account.charge(rid,cost,record,estimate)
                request_inflight=False
        client=Metered(self.credentials.base_url,self.credentials.api_key,'deepseek-flash',
                       self.path/'unused.jsonl',max_calls=2,max_total_tokens=2000000,
                       retries=1,transport=self.transport)
        try:
            result=client.chat(messages,purpose=purpose,max_tokens=max_tokens,json_mode=json_mode)
            tmp=path.with_suffix('.'+uuid.uuid4().hex+'.tmp')
            tmp.write_text(json.dumps(result,ensure_ascii=False));os.replace(tmp,path)
            return result
        except BaseException as exc:
            if request_inflight:
                # The provider may have accepted and billed the call before local interruption.
                account.charge(rid,reserve_one,{'status':'interrupted_request','usage_unknown':True,
                    'error_type':type(exc).__name__,'purpose':purpose,
                    'endpoint_type':'chat/completions','requested_model':'deepseek-flash'},reserve_one)
                request_inflight=False
            raise
        finally:
            client.close();account.release(rid)
