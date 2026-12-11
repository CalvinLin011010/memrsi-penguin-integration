#!/usr/bin/env python3
"""Publish small, answer-free evidence from a local experiment artifact directory."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from statistics import mean


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--pricing-snapshot', type=Path, required=True)
    args = parser.parse_args()
    src, out = args.run.resolve(), args.output
    out.mkdir(parents=True, exist_ok=True)
    for name in ('manifest.json', 'summary_final.json', 'selection.json', 'training_steps.jsonl', 'scoreboard.yaml'):
        if (src/name).exists():
            shutil.copyfile(src/name, out/name)
    summary = json.loads((src/'summary_final.json').read_text())
    cases = read_lines(src/'case_scores.jsonl')
    keep = ('method','qa_id','data_name','session','category','status','token_f1','exact_match','judge_score',
            'context_chars','context_sha256','duration_ms')
    if cases:
        (out/'case_metrics.jsonl').write_text(''.join(json.dumps({k:r[k] for k in keep if k in r})+'\n' for r in cases))
    calls = read_lines(src/'api_calls.jsonl')
    cost_groups = defaultdict(lambda: {'calls':0,'cache_hit_tokens':0,'cache_miss_tokens':0,'completion_tokens':0,'retries':0})
    for call in calls:
        parts = call['purpose'].split('/')
        role = '/'.join(parts[:2]) if parts[0] in ('reader','judge') else parts[0]
        item = cost_groups[role]
        item['calls'] += 1
        item['retries'] += int(call.get('retry',0)>0)
        usage = call.get('usage')
        if usage:
            item['cache_hit_tokens'] += usage.get('prompt_cache_hit_tokens',0)
            item['cache_miss_tokens'] += usage.get('prompt_cache_miss_tokens',usage['prompt_tokens'])
            item['completion_tokens'] += usage['completion_tokens']
    for item in cost_groups.values():
        item['estimated_offpeak_usd'] = (item['cache_hit_tokens']*.003+item['cache_miss_tokens']*.15+item['completion_tokens']*.6)/1e6
    pricing = {'source_url':'https://api-docs.deepseek.com/quick_start/pricing',
        'snapshot_sha256':digest(args.pricing_snapshot), 'retrieved_date':'2026-12-11',
        'model':'deepseek-flash', 'documented_model_version':'DeepSeek-V4.1-Flash-1017',
        'offpeak_usd_per_million':{'cache_hit':.003,'cache_miss':.15,'completion':.6},
        'peak_usd_per_million':{'cache_hit':.006,'cache_miss':.3,'completion':1.2},
        'status':'estimate from public prices and observed usage, not provider billing statement',
        'groups':dict(cost_groups), 'estimated_offpeak_usd':sum(x['estimated_offpeak_usd'] for x in cost_groups.values())}
    if calls:
        begin = datetime.fromisoformat(summary.get('start_time') or json.loads((src/'manifest.json').read_text())['start_time'])
        end = datetime.fromisoformat(summary['end_time'])
        # These recorded runs are wholly within a single off-peak UTC hour. Refuse
        # to extrapolate this report's date-specific price assumption to other runs.
        hours = (begin.astimezone(timezone.utc).hour, end.astimezone(timezone.utc).hour)
        known_offpeak = begin.date()==end.date() and hours[0]==hours[1] and hours[0] not in (1,2,3,6,7,8,9)
        pricing['verified_offpeak_window'] = known_offpeak
        pricing['estimated_usd'] = pricing['estimated_offpeak_usd'] if known_offpeak else None
        pricing['unknown_usage_attempts'] = sum(bool(c.get('usage_unknown')) for c in calls)
        write(out/'api_cost_estimate.json',pricing)
    analysis = {}
    for method in sorted({r['method'] for r in cases}):
        group=[r for r in cases if r['method']==method]
        analysis[method]={'count':len(group),'category_counts':dict(Counter(r['category'] for r in group)),
            'mean_context_chars':mean(r['context_chars'] for r in group),
            'reader_prompt_tokens':sum(r['generation']['usage']['prompt_tokens'] for r in group),
            'judge_mean':mean(r['judge_score'] for r in group) if all('judge_score' in r for r in group) else None,
            'judge_rounded_ge_0_5':mean(r['judge_score']>=.5 for r in group) if all('judge_score' in r for r in group) else None,
            'judge_distribution':dict(Counter(str(r.get('judge_score')) for r in group))}
    tx=read_lines(src/'transactions.jsonl')
    if tx:
        analysis['memory']={'transactions':len(tx),'strict_valid':sum(t['log']['valid_action'] for t in tx),
            'operation_counts':dict(Counter(op for t in tx for op in t['log']['applied_operations'])),
            'record_provenance_coverage':sum(t['records_with_provenance'] for t in tx)/sum(t['memory_count'] for t in tx),
            'source_id_grounding_rate':sum(t['provenance_ids_grounded'] for t in tx)/sum(t['provenance_ids'] for t in tx),
            'note':'Coverage is checked at each memory snapshot; reused records appear in multiple snapshots.'}
    if cases:
        write(out/'analysis.json',analysis)
    write(out/'artifact_inventory.json',{'server_path':str(src),'files':[
        {'path':str(p.relative_to(src)),'size_bytes':p.stat().st_size,'sha256':digest(p)}
        for p in sorted(src.rglob('*')) if p.is_file()]})
    print(json.dumps({'run':src.name,'output':str(out),'calls':len(calls),'cases':len(cases)}))


if __name__=='__main__':
    main()
