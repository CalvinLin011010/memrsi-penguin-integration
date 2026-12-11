import json
from pathlib import Path

import pytest

from memrsi_penguin.data import load_training_episodes, select_episodes
from memrsi_penguin.upstream import load_memory_manager
from memrsi_penguin.results import summarize, export_scoreboard

UPSTREAM = Path(__file__).resolve().parents[2] / 'upstream' / 'MemRSI'


def test_selection_preserves_prefix_and_keeps_qa_out_of_observations():
    rows = load_training_episodes(UPSTREAM)
    selected = select_episodes(rows, conversations=2, sessions=2, max_qas=8)
    names = {r['data_name'] for r in selected}
    assert len(names) == 2
    for name in names:
        group = [r for r in selected if r['data_name'] == name]
        assert group[0]['start_turn'] == 0
        assert group[1]['start_turn'] == group[0]['end_turn'] + 1
        assert 'qa_group' not in json.dumps(group[0]['segment_turns'])
    assert sum(len(r['qa_group']) for r in selected) <= 8


def test_test_conversation_is_rejected():
    row = {'data_name': 'Technology_Ethics_Future_Society'}
    with pytest.raises(ValueError, match='held.out'):
        select_episodes([row], conversations=1, sessions=1, max_qas=1)


def test_strict_invalid_transaction_retains_invalid_flag_and_upstream_fallback():
    mm = load_memory_manager(UPSTREAM)
    batch = mm.parse_manager_batch_strict('{"actions":[{"operation":"DELETE","target_memory_indices":[9],"memory":null}]}', 0)
    bank, log = mm.apply_manager_action([], [{'text': 'Alice lives in Paris', 'dialogue_id': 'D1:1'}], batch, [])
    assert not log['valid_action']
    assert log['fallback_applied'] == 'ADD'
    assert len(bank) == 1 and bank[0]['text'] == 'Alice lives in Paris'


def test_paired_results_refuse_missing_cases():
    with pytest.raises(ValueError, match='coverage'):
        summarize([{'method': 'memrsi', 'qa_id': 'q1', 'status': 'success', 'token_f1': 1, 'exact_match': 1}], ['q1'])


def test_scoreboard_uses_0_to_100_and_separate_methods():
    rows = [{'method': m, 'qa_id': 'q1', 'data_name': 'conv', 'status': 'success',
             'token_f1': score, 'exact_match': 0, 'duration_ms': 10}
            for m, score in [('memrsi', .5), ('full_history', .25)]]
    board = export_scoreboard(rows, run_id='run', model='deepseek-flash', timestamp='2026-12-11T00:00:00+08:00')
    assert [e['score'] for e in board['evaluations']] == [25.0, 50.0]
    assert len(board['evaluations']) == 2
    assert all(e['cost'] is None for e in board['evaluations'])


def test_caption_runtime_rejects_silent_prompt_overrides(monkeypatch):
    monkeypatch.setenv('MEMORY_R1_MANAGER_PROMPT_VERSION', 'pixel_instruction')
    with pytest.raises(ValueError, match='prompt override'):
        load_memory_manager(UPSTREAM)
