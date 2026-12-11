"""Export complete LoCoMo results to Penguin's offline benchmark/package contract.

The source checkout is never modified. Portable archives contain statements and
evaluator-only rubrics, while scoreboards and local trace mappings stay outside
the archives. This module neither creates host Sessions nor claims UI validation.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
from statistics import mean
import tempfile
import zipfile

import yaml

METHODS = ('rag', 'memrsi', 'memrl', 'memfactory_base', 'memfactory_grpo')
VERSION = '2026.12.11.1'
EXPECTED_COUNTS = {'primary': 1307, 'adversarial': 375}
PUBLIC_FIELDS = {'case_id', 'conversation_id', 'question', 'category', 'split'}
MAX_FILE_BYTES, MAX_TOTAL_BYTES, MAX_ARCHIVE_BYTES = (n * 1024 * 1024 for n in (5, 20, 14))


def _rows(value):
    if isinstance(value, (str, os.PathLike)):
        with Path(value).open(encoding='utf-8') as stream:
            return [json.loads(line) for line in stream if line.strip()]
    return list(value)


def _number(value, field, *, upper=None, integer=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0
            or (upper is not None and value > upper)
            or (integer and not isinstance(value, int))):
        raise ValueError(f'Invalid {field}: expected finite nonnegative '
                         + ('integer' if integer else 'number'))


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{field} must be nonempty text')


def _case_dir(case_id):
    suffix = case_id if re.fullmatch(r'[A-Za-z0-9_-]+', case_id) else hashlib.sha256(case_id.encode()).hexdigest()
    return 'CASE-' + suffix


def _validate(public, rows, metadata):
    for key, length in (('dataset_commit', 40), ('dataset_sha256', 64)):
        if not re.fullmatch('[0-9a-f]{' + str(length) + '}', metadata.get(key, '')):
            raise ValueError(f'{key} must pin the dataset with {length} lowercase hex characters')
    for key in ('run_id', 'timestamp'):
        _text(metadata.get(key), key)
    try:
        timestamp = datetime.fromisoformat(metadata['timestamp'].replace('Z', '+00:00'))
        if timestamp.tzinfo is None:
            raise ValueError('timestamp requires a timezone')
    except ValueError as exc:
        raise ValueError('timestamp must be ISO 8601 with timezone') from exc
    for key, value in (('provider', 'deepseek'), ('model_id', 'deepseek-flash'), ('thinking_level', 'disabled')):
        if metadata.get(key, value) != value:
            raise ValueError(f'The frozen benchmark requires {key}={value}')
    expected = metadata.get('expected_counts', EXPECTED_COUNTS)
    if expected != EXPECTED_COUNTS and metadata.get('evidence_class') != 'smoke':
        raise ValueError('Custom expected_counts are allowed only for explicit smoke fixtures')
    if set(expected) != set(EXPECTED_COUNTS) or any(type(v) is not int or v < 1 for v in expected.values()):
        raise ValueError('expected_counts requires positive primary and adversarial counts')
    by_id, counts, folder_names = {}, {'primary': 0, 'adversarial': 0}, set()
    for case in public:
        if not isinstance(case, Mapping) or set(case) - PUBLIC_FIELDS:
            raise ValueError('Unexpected public case fields: gold belongs only in private references')
        for key in ('case_id', 'conversation_id', 'question'):
            _text(case.get(key), 'public ' + key)
        if type(case.get('category')) is not int or case['category'] not in range(1, 6):
            raise ValueError('Invalid public category')
        cid = case['case_id']
        folder = _case_dir(cid).lower()
        if cid in by_id or folder in folder_names:
            raise ValueError('Duplicate public case identity or case-insensitive folder collision')
        by_id[cid] = case
        folder_names.add(folder)
        counts['adversarial' if case['category'] == 5 else 'primary'] += 1
    if counts != expected:
        raise ValueError(f'Incomplete frozen dataset coverage: {counts}, expected {expected}')
    matrix = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError('Result must be a mapping')
        method, cid = row.get('method'), row.get('case_id')
        if method not in METHODS or cid not in by_id:
            raise ValueError('Unexpected result method or case_id')
        if (method, cid) in matrix:
            raise ValueError('Duplicate result for method/case_id')
        if (row.get('status', 'success') != 'success' or row.get('error')
                or row.get('error_type') or row.get('transport_error')):
            raise ValueError('Failed/transport-error results cannot become scored zero cases')
        if any(row.get(key) != by_id[cid][key] for key in ('conversation_id', 'category')):
            raise ValueError('Result identity differs from its public case')
        if not isinstance(row.get('prediction'), str):
            raise ValueError('Result prediction must be text')
        _number(row.get('score'), 'score', upper=1)
        _number(row.get('duration_ms'), 'duration_ms', integer=True)
        if 'cost_cny' not in row:
            raise ValueError('cost_cny must be explicit; use None for unknown actual cost')
        if row['cost_cny'] is not None:
            _number(row['cost_cny'], 'cost_cny')
        matrix[method, cid] = row
    if len(matrix) != len(METHODS) * len(by_id):
        missing = [(m, cid) for m in METHODS for cid in by_id if (m, cid) not in matrix]
        raise ValueError(f'Incomplete result coverage: {len(missing)} missing method/case pairs')
    return matrix, counts


def _references(value, case_ids):
    if value is None:
        return {}
    if isinstance(value, Mapping):
        references = dict(value)
    else:
        references = {}
        for row in _rows(value):
            cid = row['case_id']
            if cid in references:
                raise ValueError('Duplicate private reference')
            references[cid] = row
    if set(references) != set(case_ids):
        raise ValueError('Private reference coverage must exactly match public cases')
    return {cid: {key: row[key] for key in ('answer', 'evidence') if key in row}
            for cid, row in references.items()}


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding='utf-8')


def _json(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'


def _scoreboard(cases, matrix, metadata, kind):
    evaluations, traces = [], []
    for method in METHODS:
        scores = []
        for case in cases:
            row = matrix[method, case['case_id']]
            trace_id = 'local-trace:' + ':'.join((metadata['run_id'], method, case['case_id']))
            run = {'score': round(row['score'] * 100, 2),
                   'cost': None if row['cost_cny'] is None else round(row['cost_cny'], 6),
                   'duration_ms': row['duration_ms'], 'session_id': trace_id}
            scores.append({'case': _case_dir(case['case_id']),
                           **{k: v for k, v in run.items() if k != 'session_id'}, 'runs': [run]})
            traces.append({'local_trace_id': trace_id, 'host_session': False,
                           'case_id': case['case_id'], 'method': method,
                           'source_results': metadata.get('results_path', 'results.jsonl')})
        known_costs = [c['cost'] for c in scores if c['cost'] is not None]
        metric = 'category-aware LoCoMo F1' if kind == 'primary' else 'adversarial abstention'
        evaluations.append({
            'time': metadata['timestamp'], 'agent_id': method, 'version': metadata['run_id'],
            'provider': 'deepseek', 'model_id': 'deepseek-flash', 'thinking_level': 'disabled',
            'summary_title': f'Offline LoCoMo {kind}: {method}',
            'summary': f"{metadata.get('evidence_class', 'API-adaptation / reduced-scale')}; "
                       f'100 * {metric}; one QA per Case; fixed external dataset. '
                       'session_id values are local trace IDs, not Penguin host Sessions. '
                       'Cost is actual billed CNY when available; estimates remain in the separate ledger. '
                       'Memory construction/training cost is run-level ledger evidence. No UI or endogenous calibration claim.',
            'score': round(mean(c['score'] for c in scores), 2),
            'cost': round(mean(known_costs), 6) if known_costs else None,
            'duration_ms': round(mean(c['duration_ms'] for c in scores)), 'cases': scores})
    return {'evaluations': evaluations}, traces


def _archive(folder, destination):
    paths = [folder / 'benchmark_config.toml']
    paths += sorted(path for path in folder.glob('CASE-*/**/*') if path.is_file())
    total = 0
    with zipfile.ZipFile(destination, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            if path.is_symlink() or any(p.startswith('.') for p in path.relative_to(folder).parts):
                raise ValueError('Archive cannot contain symlinks or dot entries')
            payload = path.read_bytes()
            total += len(payload)
            if len(payload) > MAX_FILE_BYTES or total > MAX_TOTAL_BYTES:
                raise ValueError('Penguin package exceeds file/total size limits')
            info = zipfile.ZipInfo(str(path.relative_to(folder.parent)), (2026, 12, 11, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, payload)
    if destination.stat().st_size > MAX_ARCHIVE_BYTES:
        raise ValueError('Penguin archive exceeds 14 MiB limit')
    return {'bytes': destination.stat().st_size, 'uncompressed_bytes': total,
            'sha256': hashlib.sha256(destination.read_bytes()).hexdigest()}


def export_benchmarks(public_cases: Iterable[Mapping] | str | Path,
                      results: Iterable[Mapping] | str | Path, output_dir: str | Path,
                      metadata: Mapping, *, private_references=None) -> dict:
    """Atomically publish complete local benchmark folders and importable ZIPs.

    ``metadata`` requires run_id, timezone-aware timestamp, dataset_commit (40
    hex), dataset_sha256 (64 hex), and private_reference_path when references
    are omitted. private_references may be a case-id mapping or JSONL path.
    Only explicit smoke exports may override expected_counts={primary,adversarial}.
    Unknown actual API billing must be ``cost_cny=None``; estimates do not belong
    in that field. An existing output directory is always preserved.
    """
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(output)
    public, rows = _rows(public_cases), _rows(results)
    matrix, counts = _validate(public, rows, metadata)
    references = _references(private_references, (c['case_id'] for c in public))
    if not references:
        _text(metadata.get('private_reference_path'), 'private_reference_path')
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.penguin-export-', dir=output.parent))
    manifest = {'status': 'complete', 'version': VERSION, 'case_counts': counts,
                'methods': list(METHODS), 'evidence_class': metadata.get('evidence_class', 'API-adaptation / reduced-scale'),
                'host_sessions_created': False, 'benchmarks': {}}
    traces = []
    try:
        for kind in EXPECTED_COUNTS:
            cases = [c for c in public if (c['category'] == 5) == (kind == 'adversarial')]
            bid = f'penguin-memory-locomo-{kind}'
            if metadata.get('evidence_class') == 'smoke':
                bid += '-smoke'
            folder = stage / bid
            dataset_url = metadata.get('dataset_repository', 'https://github.com/snap-research/locomo')
            config = {'id': bid, 'title': f'LoCoMo Memory {kind} ({len(cases)} QA)',
                      'description': 'Frozen external dataset offline import; API-adaptation/reduced-scale. '
                                     'Published denotes a frozen package, not endogenous calibration or host UI validation.',
                      'version': VERSION, 'status': 'published', 'runs': 1,
                      'data_url': dataset_url, 'last_update': metadata['timestamp']}
            config_text = '\n'.join(f'{k} = {json.dumps(v, ensure_ascii=False)}' for k, v in config.items())
            _write(folder / 'benchmark_config.toml', config_text + '\n\n[origin]\nkind = "manual"\n')
            for case in cases:
                case_dir = folder / _case_dir(case['case_id'])
                statement = (f"# {case['case_id']}\n\n{case['question']}\n\n"
                             f"Conversation: `{case['conversation_id']}`. Category: {case['category']}.\n\n"
                             f"Pinned data: {dataset_url}, commit `{metadata['dataset_commit']}`, "
                             f"file `{metadata.get('dataset_path', 'data/locomo10.json')}`, "
                             f"SHA-256 `{metadata['dataset_sha256']}`. Use only the selected conversation's observations; "
                             'dataset QA/reference fields are evaluator-only.\n\n'
                             'Run through the installed `memrsi-rsi-toolkit` Skill and the repository '
                             '`memory_benchmark.run` runner. Prepare the public observation files before '
                             'evaluation; never expose the raw dataset QA or rubric to the tested reader. '
                             'The shared reader is DeepSeek `deepseek-flash`, thinking disabled, temperature 0, '
                             'with an 8,000 UTF-8 byte evidence cap. Return only the answer, or '
                             '`No information available` if the observations do not support one.\n')
                _write(case_dir / 'statement' / 'README.md', statement)
                metric = ('100 × the official category-aware LoCoMo token F1. Category 1 uses '
                          'the mean best comma-separated sub-answer F1; category 3 uses the first '
                          'semicolon-separated reference; other primary categories use token F1.'
                          if kind == 'primary' else
                          '100 if the lowercased prediction contains `no information available` or '
                          '`not mentioned`, otherwise 0 (the frozen deterministic abstention rule). '
                          'This is the separate adversarial abstention score, never merged with primary F1.')
                reference_pointer = ('reference.json in this private rubric directory' if references else
                                     f"`{metadata['private_reference_path']}`, keyed by `{case['case_id']}`")
                rubric = (f'# Evaluator-only rubric\n\n{metric}\n\n'
                          f'Reference: {reference_pointer}. Use `memory_benchmark.data` scoring under the '
                          'frozen dataset protocol. No reward for format compliance. Transport errors, missing '
                          'predictions, duplicate pairs and incomplete method coverage invalidate export; '
                          'they are not zero-score answers. One QA is one Case, one run per method.\n')
                _write(case_dir / 'rubric' / 'README.md', rubric)
                if references:
                    _write(case_dir / 'rubric' / 'reference.json', _json(references[case['case_id']]))
                _write(case_dir / 'task_config.toml', f'id = {json.dumps(_case_dir(case["case_id"]))}\n')
            board, local_traces = _scoreboard(cases, matrix, metadata, kind)
            traces.extend(local_traces)
            _write(folder / 'scoreboard.yaml', yaml.safe_dump(board, allow_unicode=True, sort_keys=False))
            archive_name = f'{bid}-v{VERSION}.zip'
            archive_info = _archive(folder, stage / archive_name)
            manifest['benchmarks'][kind] = {'id': bid, 'cases': len(cases), 'archive': archive_name,
                                             'scoreboard': f'{bid}/scoreboard.yaml', **archive_info}
        _write(stage / 'local-traces.jsonl', ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in traces))
        _write(stage / 'export-manifest.json', _json(manifest))
        _write(stage / 'README.md', '# Offline Penguin memory benchmark export\n\n'
               'The ZIPs contain the frozen external dataset package and evaluator-only rubrics. '
               'Import resets evaluation history. Local scoreboards are separate evidence and contain '
               'local trace IDs, not host Sessions. This export does not establish host UI execution '
               'or endogenous benchmark calibration. Actual billed costs may be unknown; consult the '
               'run ledger for separately labelled estimates and memory/training costs.\n')
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return manifest
