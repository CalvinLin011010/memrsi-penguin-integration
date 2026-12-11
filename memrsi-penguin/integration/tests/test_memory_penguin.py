"""Regression tests for complete, gold-isolated Penguin benchmark exports."""
import copy
import importlib
import json
import tomllib
import zipfile

import pytest
import yaml


METHODS = ('rag', 'memrsi', 'memrl', 'memfactory_base', 'memfactory_grpo')


def fixture():
    public = [
        {'case_id': 'conv-a-qa-1', 'conversation_id': 'conv-a', 'question': 'When?', 'category': 1},
        {'case_id': 'conv-b-qa-2', 'conversation_id': 'conv-b', 'question': 'Where?', 'category': 4},
        {'case_id': 'conv-b-qa-3', 'conversation_id': 'conv-b', 'question': 'Unknown?', 'category': 5},
    ]
    rows = [{**{k: c[k] for k in ('case_id', 'conversation_id', 'category')},
             'method': m, 'prediction': 'A prediction', 'score': s,
             'duration_ms': t, 'cost_cny': None}
            for m in METHODS for c, s, t in zip(public, (0.25, 1.0, 1.0), (10, 30, 50))]
    metadata = {'dataset_commit': 'a' * 40, 'dataset_sha256': 'b' * 64,
                'run_id': 'fixture', 'timestamp': '2026-12-11T00:00:00Z',
                'private_reference_path': 'private-test.jsonl', 'evidence_class': 'smoke',
                'expected_counts': {'primary': 2, 'adversarial': 1}}
    return public, rows, metadata


def exporter():
    # A missing implementation is reported as an assertion failure in the initial red run.
    spec = importlib.util.find_spec('memory_benchmark.penguin')
    assert spec is not None, 'the benchmark exporter must exist'
    return importlib.import_module('memory_benchmark.penguin').export_benchmarks


def test_export_micro_average_private_gold_and_portable_packages(tmp_path):
    public, rows, metadata = fixture()
    refs = {c['case_id']: {'answer': 'PRIVATE-GOLD-SECRET', 'evidence': ['D1:2']} for c in public}
    out = tmp_path / 'export'
    exported = exporter()(public, rows, out, metadata, private_references=refs)
    assert exported['status'] == 'complete'
    assert exported['case_counts'] == {'primary': 2, 'adversarial': 1}
    primary = out / exported['benchmarks']['primary']['id']
    manifest = tomllib.loads((primary / 'benchmark_config.toml').read_text())
    assert manifest['status'] == 'published'
    assert manifest['origin']['kind'] in ('manual', 'agent', 'git', 'zip', 'builtin')
    assert manifest['version'] == '2026.12.11.1'
    board = yaml.safe_load((primary / 'scoreboard.yaml').read_text())
    assert [e['agent_id'] for e in board['evaluations']] == list(METHODS)
    for evaluation in board['evaluations']:
        assert evaluation['score'] == 62.5
        assert evaluation['cost'] is None
        assert evaluation['duration_ms'] == 20
        assert len(evaluation['cases']) == 2
        assert all(c['runs'][0]['session_id'].startswith('local-trace:') for c in evaluation['cases'])
    for kind in ('primary', 'adversarial'):
        with zipfile.ZipFile(out / exported['benchmarks'][kind]['archive']) as archive:
            names = archive.namelist()
            assert not any('scoreboard' in n or '/.jobs/' in n for n in names)
            assert all('/benchmark_config.toml' in n or '/CASE-' in n for n in names)
            assert any(n.endswith('/rubric/reference.json') for n in names)
            for name in names:
                if '/statement/' in name:
                    text = archive.read(name).decode()
                    assert 'PRIVATE-GOLD-SECRET' not in text
                    assert 'a' * 40 in text


@pytest.mark.parametrize('damage', ('missing', 'duplicate', 'unexpected', 'failed', 'wrong_category', 'bad_score'))
def test_incomplete_or_invalid_results_do_not_publish(tmp_path, damage):
    public, rows, metadata = fixture()
    if damage == 'missing': rows.pop()
    elif damage == 'duplicate': rows.append(copy.deepcopy(rows[0]))
    elif damage == 'unexpected': rows[0]['method'] = 'unplanned'
    elif damage == 'failed': rows[0].update(status='error', score=0, error='transport failed')
    elif damage == 'wrong_category': rows[0]['category'] = 4
    elif damage == 'bad_score': rows[0]['score'] = float('nan')
    out = tmp_path / 'invalid'
    with pytest.raises(ValueError):
        exporter()(public, rows, out, metadata)
    assert not out.exists()


def test_public_gold_and_truncated_final_protocol_are_rejected(tmp_path):
    public, rows, metadata = fixture()
    public[0]['answer'] = 'private'
    with pytest.raises(ValueError, match='public'):
        exporter()(public, rows, tmp_path / 'leak', metadata)
    public[0].pop('answer')
    metadata.pop('evidence_class')
    with pytest.raises(ValueError, match='smoke'):
        exporter()(public, rows, tmp_path / 'truncated', metadata)


def test_jsonl_input_and_known_cost_means(tmp_path):
    public, rows, metadata = fixture()
    for r in rows:
        if r['category'] == 1: r['cost_cny'] = 0.2
    public_path, rows_path = tmp_path / 'public.jsonl', tmp_path / 'rows.jsonl'
    public_path.write_text(''.join(json.dumps(c) + '\n' for c in public))
    rows_path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    exported = exporter()(public_path, rows_path, tmp_path / 'out', metadata)
    primary = tmp_path / 'out' / exported['benchmarks']['primary']['id']
    board = yaml.safe_load((primary / 'scoreboard.yaml').read_text())
    assert all(e['cost'] == 0.2 for e in board['evaluations'])
    assert 'not Penguin' in board['evaluations'][0]['summary']


def test_existing_output_is_preserved(tmp_path):
    public, rows, metadata = fixture()
    out = tmp_path / 'existing'
    out.mkdir()
    marker = out / 'marker'
    marker.write_text('preserve')
    with pytest.raises(FileExistsError):
        exporter()(public, rows, out, metadata)
    assert marker.read_text() == 'preserve'
