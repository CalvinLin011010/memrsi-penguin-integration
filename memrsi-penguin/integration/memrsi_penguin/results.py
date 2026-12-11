"""Paired metrics and Penguin scoreboard interchange (a custom development benchmark)."""
from collections import Counter
from statistics import mean

METHODS = ('full_history', 'memrsi')


def summarize(rows, expected_ids):
    expected = Counter(expected_ids)
    if any(n != 1 for n in expected.values()) or not expected:
        raise ValueError('Expected QA coverage must be unique and nonempty')
    result = {}
    for method in METHODS:
        group = [r for r in rows if r['method'] == method]
        if Counter(r['qa_id'] for r in group) != expected or any(r['status'] != 'success' for r in group):
            raise ValueError('Incomplete or failed paired coverage: ' + method)
        metrics = ('token_f1', 'exact_match') + (('judge_score',) if all('judge_score' in r for r in group) else ())
        result[method] = {'count': len(group), **{k: mean(r[k] for r in group) for k in metrics}}
        result[method]['by_conversation'] = {
            name: {'count': sum(r['data_name'] == name for r in group),
                   **{k: mean(r[k] for r in group if r['data_name'] == name) for k in metrics}}
            for name in sorted({r['data_name'] for r in group})}
    return result


def export_scoreboard(rows, *, run_id, model, timestamp):
    metric = 'judge_score' if rows and all('judge_score' in r for r in rows) else 'token_f1'
    evaluations = []
    for method in METHODS:
        group = [r for r in rows if r['method'] == method]
        cases = []
        for row in group:
            run = {'score': round(row[metric] * 100, 2), 'cost': None,
                   'duration_ms': row['duration_ms'], 'session_id': f'{run_id}/{method}/{row["qa_id"]}'}
            cases.append({'case': row['qa_id'], **{k: v for k, v in run.items() if k != 'session_id'}, 'runs': [run]})
        evaluations.append({'time': timestamp, 'agent_id': method, 'version': run_id,
            'provider': 'deepseek', 'model_id': model, 'thinking_level': 'disabled',
            'summary_title': 'MemRSI custom development benchmark',
            'summary': f'API-adaptation; training-prefix; caption-only; 100 * {metric}; not an existing leaderboard benchmark',
            'score': round(mean(c['score'] for c in cases), 2), 'cost': None,
            'duration_ms': round(mean(c['duration_ms'] for c in cases)), 'cases': cases})
    return {'evaluations': evaluations}
