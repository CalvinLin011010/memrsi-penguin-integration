"""Auditable LoCoMo analysis and Penguin export for a complete run."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

import numpy as np

from memrsi_penguin.provenance import now,write_json
from .data import read_jsonl
from .penguin import METHODS,export_benchmarks


def _bootstrap_delta(matrix, cases, method, reference, *, seed=20261211, reps=10000):
    conversations=sorted({row['conversation_id'] for row in cases})
    by_conversation=defaultdict(list)
    for row in cases:
        by_conversation[row['conversation_id']].append(row['case_id'])
    left_sums=np.asarray([sum(matrix[(method,cid)]['score'] for cid in by_conversation[c]) for c in conversations])
    right_sums=np.asarray([sum(matrix[(reference,cid)]['score'] for cid in by_conversation[c]) for c in conversations])
    counts=np.asarray([len(by_conversation[c]) for c in conversations])
    rng=np.random.default_rng(seed)
    sampled=rng.integers(0,len(conversations),size=(reps,len(conversations)))
    left=left_sums[sampled].sum(axis=1)/counts[sampled].sum(axis=1)
    right=right_sums[sampled].sum(axis=1)/counts[sampled].sum(axis=1)
    lo,hi=np.quantile(left-right,[.025,.975])
    observed=mean(matrix[(method,r['case_id'])]['score'] for r in cases)-mean(
        matrix[(reference,r['case_id'])]['score'] for r in cases)
    return {'difference':observed,'conversation_cluster_bootstrap_95ci':[float(lo),float(hi)],
            'clusters':len(conversations),'bootstrap_replicates':reps}


def _api_records(output,results):
    records=[]
    for path in sorted((output/'memrsi').glob('*-transactions.jsonl')) if (output/'memrsi').exists() else []:
        for row in read_jsonl(path):
            if row.get('parts'):
                records.extend(part['request'] for part in row['parts'] if part.get('request'))
            elif row.get('request'):records.append(row['request'])
            records.extend(failure['request'] for failure in row.get('failed_requests',[]) if failure.get('request'))
    learning=output/'memrl'/'learning.jsonl'
    if learning.exists():
        for row in read_jsonl(learning):
            records.extend(row[key] for key in ('answer_api','lesson_api') if row.get(key))
    records.extend(row['api_record'] for row in results if row.get('api_record'))
    for path in sorted(output.rglob('training_steps.jsonl')):
        for row in read_jsonl(path):records.extend(row.get('api_records',[]))
    unique=[];seen_request_ids=set()
    for record in records:
        request_id=record.get('request_id')
        if request_id:
            if request_id in seen_request_ids:continue
            seen_request_ids.add(request_id)
        elif record.get('cached'):
            continue
        unique.append(record)
    return unique


def _method_rows(results):
    matrix={}
    for row in results:
        key=(row['method'],row['case_id'])
        if key in matrix:raise ValueError('Duplicate scored method/case result')
        matrix[key]=row
    return matrix


def report(output):
    output=Path(output)
    public=read_jsonl(output/'public-test.jsonl')
    private=read_jsonl(output/'private-test.jsonl')
    results=read_jsonl(output/'results.jsonl')
    matrix=_method_rows(results)
    expected={(method,row['case_id']) for method in METHODS for row in public}
    missing=expected-set(matrix);extra=set(matrix)-expected
    if missing or extra or len(public)!=1682:
        status={'status':'incomplete','public_cases':len(public),'results':len(results),
                'missing_cells':len(missing),'unexpected_cells':len(extra),'expected_public_cases':1682}
        write_json(output/'report.json',status)
        raise RuntimeError('Run is incomplete; no Penguin leaderboard was exported')
    if len({row['case_id'] for row in private})!=len(public):raise ValueError('Private references are incomplete')
    primary=[row for row in public if row['category']!=5]
    adversarial=[row for row in public if row['category']==5]
    summary={'status':'complete','evidence_class':'API-adaptation / reduced-scale',
             'primary_cases':len(primary),'adversarial_cases':len(adversarial),
             'heldout_conversations':len({r['conversation_id'] for r in public}),
             'methods':{},'paired_conversation_bootstrap':{},'api':{}}
    for method in METHODS:
        rows=[matrix[(method,c['case_id'])] for c in primary]
        adversarial_rows=[matrix[(method,c['case_id'])] for c in adversarial]
        all_rows=[matrix[(method,c['case_id'])] for c in public]
        candidate_count=dropped_count=0
        for result in all_rows:
            audit=result.get('context_audit',{})
            candidate_count+=len(audit.get('candidate_ids',audit.get('evidence_candidates',[])))
            dropped_count+=len(audit.get('dropped_ids',[]))+len(audit.get('evidence_dropped',[]))+len(audit.get('guidance_dropped',[]))
        per_category={}
        for category in range(1,5):
            selected=[matrix[(method,c['case_id'])] for c in primary if c['category']==category]
            per_category[str(category)]={'cases':len(selected),'official_f1_mean':mean(r['score'] for r in selected),
                'official_em_mean':mean(r['exact_match'] for r in selected)}
        by_conversation={}
        for conversation in sorted({r['conversation_id'] for r in primary}):
            selected=[r for r in rows if r['conversation_id']==conversation]
            by_conversation[conversation]={'cases':len(selected),'official_f1_mean':mean(r['score'] for r in selected)}
        summary['methods'][method]={'primary_cases':len(rows),'official_category_aware_f1_mean':mean(r['score'] for r in rows),
            'official_em_mean':mean(r['exact_match'] for r in rows),'per_category':per_category,
            'per_conversation':by_conversation,
            'adversarial_cases':len(adversarial_rows),
            'adversarial_refusal_accuracy':mean(r['score'] for r in adversarial_rows),
            'adversarial_em_mean':mean(r['exact_match'] for r in adversarial_rows),
            'mean_context_bytes':mean(r['context_bytes'] for r in [matrix[(method,c['case_id'])] for c in public]),
            'mean_reader_duration_ms':mean(r['duration_ms'] for r in rows+adversarial_rows),
            'context_candidates':candidate_count,'context_candidates_dropped_by_cap':dropped_count,
            'reader_prompt_tokens':sum(r.get('api_usage',{}).get('prompt_tokens',0) for r in rows+adversarial_rows),
            'reader_completion_tokens':sum(r.get('api_usage',{}).get('completion_tokens',0) for r in rows+adversarial_rows)}
    for method,reference in [('memrsi','rag'),('memrl','rag'),('memfactory_base','rag'),
                             ('memfactory_grpo','memfactory_base')]:
        summary['paired_conversation_bootstrap'][f'{method} - {reference}']=_bootstrap_delta(
            matrix,primary,method,reference)
    api_records=_api_records(output,results)
    api_by_stage=defaultdict(lambda:{'requests':0,'prompt_tokens':0,'completion_tokens':0,
                                    'estimated_cny':0.,'upper_cny':0.})
    for record in api_records:
        purpose=record.get('purpose','unknown')
        stage=('MemRSI construction' if purpose.startswith('memrsi/write/') else
               'MemRL training' if purpose.startswith('memrl/train/') else
               'MemFactory reward' if purpose.startswith('memfactory-train:') else
               'held-out reader' if purpose.startswith('eval/') else 'other')
        row=api_by_stage[stage];row['requests']+=1
        usage=record.get('usage',{})
        row['prompt_tokens']+=usage.get('prompt_tokens',0)
        row['completion_tokens']+=usage.get('completion_tokens',0)
        row['estimated_cny']+=record.get('estimated_cny',0.) or 0.
        row['upper_cny']+=record.get('charge_upper_cny',0.) or 0.
    summary['api']={'unique_logged_requests':len(api_records),'by_stage':dict(api_by_stage),
        'estimated_cny':sum(r['estimated_cny'] for r in api_by_stage.values()),
        'conservative_upper_cny':sum(r['upper_cny'] for r in api_by_stage.values()),
        'actual_billed_cost':'not returned by provider; costs are usage-based estimates'}
    lock=json.loads((output/'protocol-lock.json').read_text())
    budget_dir=output/'api'
    manifest=output/'manifest-evaluate.json'
    if manifest.exists():
        api_dir=json.loads(manifest.read_text()).get('config',{}).get('api_state_dir')
        if api_dir:budget_dir=Path(api_dir)
    account_path=budget_dir/'account.json'
    if account_path.exists():
        account=json.loads(account_path.read_text())
        summary['api']['shared_account']={'limit_cny':account['limit_cny'],
            'spent_upper_cny':account['spent_upper_cny'],'estimated_cny':account.get('estimated_cny'),
            'prompt_tokens':account.get('prompt_tokens'),'completion_tokens':account.get('completion_tokens'),
            'scope':'shared ledger includes any earlier exploratory calls using this account'}
    summary['data']={'dataset_commit':lock['dataset_commit'],'dataset_sha256':lock['dataset_sha256'],
                     'split_rule':lock['split_rule'],'test_conversations':lock['test_conversations'],
                     'context_cap_utf8_bytes':lock['context_cap_utf8_bytes'],
                     'reader_model':lock['reader'],'expected_result_cells':len(expected)}
    write_json(output/'report.json',summary)
    lines=['# LoCoMo Memory Benchmark v2 实验报告','',
        '> 本结果属于 API adaptation / reduced-scale；不是 MemRSI、MemRL 或 MemFactory 原论文协议复现。',
        '> 主榜使用 LoCoMo category-aware token F1 的逐题均值；类别 5 为独立自由回答拒答适配。',
        '',f"测试覆盖 {len(primary)} 道可回答题、{len(adversarial)} 道 adversarial 拒答题及 {summary['heldout_conversations']} 个 held-out conversations。",
        '', '## 主榜与拒答', '',
        '| 方法 | Answerable F1 | 官方 EM | Category 5 拒答准确率 | 平均 reader 时延 (ms) |',
        '| --- | ---: | ---: | ---: | ---: |']
    for method in METHODS:
        row=summary['methods'][method]
        lines.append(f"| {method} | {row['official_category_aware_f1_mean']:.4f} | {row['official_em_mean']:.4f} | "
                     f"{row['adversarial_refusal_accuracy']:.4f} | {row['mean_reader_duration_ms']:.1f} |")
    lines+=['','## Conversation-cluster 配对差异','',
        '95% 区间按 8 个 held-out conversation 有放回抽样；QA 数量不作为独立聚类单位。','',
        '| 对比 | F1 差 | 95% cluster bootstrap 区间 |','| --- | ---: | ---: |']
    for label,row in summary['paired_conversation_bootstrap'].items():
        lo,hi=row['conversation_cluster_bootstrap_95ci']
        lines.append(f"| {label} | {row['difference']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    lines+=['','## API 用量与限制','','成本是按实际 usage 及 DeepSeek 公布价推算；provider 未返回账单金额。Penguin case 级 cost 保留 null，estimate 单独记账。',
        '', '| 阶段 | 请求数 | Prompt tokens | Completion tokens | 估算 CNY | 预算上界 CNY |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for stage,row in sorted(api_by_stage.items()):
        lines.append(f"| {stage} | {row['requests']} | {row['prompt_tokens']} | {row['completion_tokens']} | {row['estimated_cny']:.4f} | {row['upper_cny']:.4f} |")
    lines+=['','## 可复核产物','','- `protocol-lock.json`：数据集、切分、embedding 和输入哈希。',
        '- `results.jsonl`：逐题、逐方法回答、官方评分、usage、延迟和证据截断审计。',
        '- `evaluation-freeze.json`：评测上下文冻结哈希。',
        '- `penguin-export/`：Penguin 主榜与 adversarial benchmark 离线包；trace ID 是本地 ID，不是宿主 Session。',
        '- 原始训练日志、API cache、模型权重和运行中间数据留在 ignored artifacts。','']
    (output/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    export_metadata={'run_id':'2026-12-11-memorybench-locomo-v2','timestamp':now(),
        'dataset_commit':lock['dataset_commit'],'dataset_sha256':lock['dataset_sha256'],
        'dataset_repository':'https://github.com/snap-research/locomo','dataset_path':'data/locomo10.json',
        'evidence_class':'API-adaptation / reduced-scale','results_path':str(output/'results.jsonl'),
        'private_reference_path':str(output/'private-test.jsonl')}
    export_benchmarks(output/'public-test.jsonl',output/'results.jsonl',output/'penguin-export',
                      export_metadata,private_references=output/'private-test.jsonl')
    return summary
