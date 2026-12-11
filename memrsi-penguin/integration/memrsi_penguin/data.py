"""Training-prefix episodes only; manager inputs never include question or reward data."""
import copy
import json
from pathlib import Path

HELD_OUT = frozenset({
    'Parenting_Commuting_Hobbies_Travel_Gear', 'Python_Botany_AI_Student_Life',
    'Real_Estate_Home_Decor_DIY_Lifestyle', 'Technology_Ethics_Future_Society',
})
DEV = 'Fashion_Personal_Care_Lifestyle_Shopping'
EPISODES = 'benchmark/episodes/episodes_train15_grpo_session.jsonl'


def load_training_episodes(upstream):
    return [json.loads(line) for line in (Path(upstream) / EPISODES).read_text().splitlines() if line.strip()]


def select_episodes(rows, *, conversations, sessions, max_qas):
    if min(conversations, sessions, max_qas) < 1:
        raise ValueError('conversations, sessions and max_qas must be positive')
    for row in rows:
        if row['data_name'] in HELD_OUT or row['data_name'] == DEV:
            raise ValueError('held-out/dev conversation is forbidden in training-prefix selection')
    names = list(dict.fromkeys(r['data_name'] for r in rows))[:conversations]
    selected = []
    for name in names:
        group = sorted((r for r in rows if r['data_name'] == name), key=lambda r: r['start_turn'])[:sessions]
        expected = 0
        for row in group:
            if row['start_turn'] != expected:
                raise ValueError('Episode selection must retain a contiguous conversation prefix')
            expected = row['end_turn'] + 1
            selected.append(copy.deepcopy(row))
    # Round-robin across conversations avoids letting the first one consume the QA cap.
    pools = {n: [(r, q) for r in selected if r['data_name'] == n for q in r['qa_group']
                 if not q.get('question_image')] for n in names}
    for r in selected:
        r['qa_group'] = []
    count = 0
    while count < max_qas and any(pools.values()):
        for name in names:
            if pools[name] and count < max_qas:
                row, qa = pools[name].pop(0)
                row['qa_group'].append(qa)
                count += 1
    return selected
