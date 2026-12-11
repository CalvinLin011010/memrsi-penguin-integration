import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from memrsi_penguin.runner import execute_run
from memrsi_penguin.provider import APIError

UPSTREAM = Path(__file__).resolve().parents[2] / 'upstream' / 'MemRSI'


def config(tmp_path):
    credential = tmp_path / 'secret'
    credential.write_text('api_key: fake-key\nbase_url: https://api.deepseek.com\n')
    return SimpleNamespace(upstream=UPSTREAM, output=tmp_path / 'out', credentials_file=credential,
        model='deepseek-flash', conversations=1, sessions=1, max_qas=1, max_api_calls=5,
        max_total_tokens=100000, judge=False, manager_max_tokens=8192, context_chars=100000)


def test_end_to_end_keeps_gold_out_of_manager_and_reader(tmp_path):
    calls = []
    class Client:
        def __init__(self, *args, **kwargs): pass
        def chat(self, messages, *, purpose, **kwargs):
            calls.append((purpose, messages))
            return {'text': '{"actions":[]}' if purpose.startswith('manager') else 'Not mentioned.',
                    'record': {'duration_ms': 1, 'usage': {'total_tokens': 3}, 'resolved_model': 'test'}}
        def summary(self): return {'attempts': len(calls)}
        def close(self): pass
    args = config(tmp_path)
    summary = execute_run(args, client_factory=Client)
    assert summary['status'] == 'completed'
    assert summary['metrics']['memrsi']['count'] == 1
    assert summary['metrics']['full_history']['count'] == 1
    for purpose, messages in calls:
        rendered = json.dumps(messages)
        assert 'gold_answer' not in rendered and 'Ground Truth:' not in rendered
        if purpose.startswith('manager'):
            assert 'Which image shown in 2024-06-17' not in rendered
    assert (args.output / 'scoreboard.yaml').exists()
    assert 'fake-key' not in (args.output / 'manifest.json').read_text()


def test_failed_run_retains_evidence_without_publishing_scoreboard(tmp_path):
    class Client:
        def __init__(self, *args, **kwargs): pass
        def chat(self, *args, **kwargs): raise APIError('Provider HTTP 402')
        def summary(self): return {'attempts': 1}
        def close(self): pass
    args = config(tmp_path)
    with pytest.raises(APIError):
        execute_run(args, client_factory=Client)
    summary = json.loads((args.output / 'summary_final.json').read_text())
    assert summary['status'] == 'failed' and summary['error_type'] == 'APIError'
    assert not (args.output / 'scoreboard.yaml').exists()
