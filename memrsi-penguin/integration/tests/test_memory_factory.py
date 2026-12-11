"""Behavioral contracts for the bounded MemFactory adaptation."""
from pathlib import Path
import contextlib
import hashlib
import json

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / 'upstream' / 'MemFactory'


def training_case():
    i = 0
    while int(hashlib.sha256(f'conv-26-q{i:04d}'.encode()).hexdigest(), 16) % 5 == 0:
        i += 1
    return dict(case_id=f'conv-26-q{i:04d}', conversation_id='conv-26',
                question='Where?', context='In Paris.', answer='Paris', category=1)


def test_zero_variance_group_is_skipped_and_nonfinite_reward_rejected():
    from memory_benchmark.factory import group_advantages
    assert group_advantages([1., 1., 1., 1.]) is None
    with pytest.raises(ValueError, match='finite'):
        group_advantages([0., float('nan'), 1., 1.])
    result = group_advantages([0., 0., 1., 1.])
    assert result.tolist() == pytest.approx([-0.8660254, -0.8660254, 0.8660254, 0.8660254])


def test_group_loss_has_policy_gradient_at_on_policy_ratio_and_masks_padding():
    from memory_benchmark.factory import grpo_loss
    current = torch.tensor([[-2., -3.], [-1., -5.]], requires_grad=True)
    old = current.detach().clone()
    mask = torch.tensor([[1., 1.], [1., 0.]])
    loss, metrics = grpo_loss(current, old, old, torch.tensor([1., -1.]), mask, beta=0.)
    loss.backward()
    assert current.grad.tolist() == [[-0.25, -0.25], [0.5, 0.0]]
    assert metrics['kl'] == 0.


def test_ppo_clips_only_improving_out_of_range_ratio_and_kl_regularizes():
    from memory_benchmark.factory import grpo_loss
    current = torch.tensor([[0.5], [-0.5]], requires_grad=True)
    old = torch.zeros_like(current)
    loss, _ = grpo_loss(current, old, old, torch.tensor([1., -1.]), torch.ones_like(current), beta=0.)
    loss.backward()
    assert current.grad.tolist() == [[0.], [0.]]
    current.grad.zero_()
    loss, metrics = grpo_loss(current, old, old, torch.zeros(2), torch.ones_like(current), beta=0.001)
    loss.backward()
    assert metrics['kl'] > 0
    assert current.grad[0] > 0 and current.grad[1] < 0


def test_input_guards_reject_heldout_development_labels_and_oversize():
    from memory_benchmark.factory import validate_rows
    item = training_case()
    assert validate_rows([item], training=True) == [item]
    heldout = dict(item, conversation_id='conv-41')
    with pytest.raises(ValueError, match='training conversation'):
        validate_rows([heldout], training=True)
    dev_id = next(f'conv-26-q{i:04d}' for i in range(100) if int(hashlib.sha256(f'conv-26-q{i:04d}'.encode()).hexdigest(), 16) % 5 == 0)
    with pytest.raises(ValueError, match='development'):
        validate_rows([dict(item, case_id=dev_id)], training=True)
    with pytest.raises(ValueError, match='public'):
        validate_rows([item], training=False)
    public = {key: item[key] for key in ['case_id', 'question', 'context']}
    assert validate_rows([public], training=False) == [public]
    with pytest.raises(ValueError, match='8000'):
        validate_rows([dict(public, context='中' * 2667)], training=False)
    with pytest.raises(ValueError, match='duplicate'):
        validate_rows([public, public], training=False)


def test_upstream_loader_retains_real_module_without_importing_api_side_effects(tmp_path):
    from memory_benchmark.factory_upstream import literal_constant, load_recurrent_class
    sentinel = tmp_path / 'executed'
    source = tmp_path / 'utils.py'
    source.write_text(f"from pathlib import Path\nPath({str(sentinel)!r}).touch()\nTEMPLATE = 'hello {{prompt}}'\n")
    assert literal_constant(source, 'TEMPLATE') == 'hello {prompt}'
    assert not sentinel.exists()
    module_class, provenance = load_recurrent_class(UPSTREAM)
    assert module_class.__name__ == 'RecurrentMemoryModule'
    assert callable(module_class.rollout)
    assert provenance['upstream_commit'] == 'de026d8f1f7a9913a5a9cb42e15c38cbad9544da'
    assert '<section>' in provenance['template']


class CharacterTokenizer:
    """Small reversible tokenizer; inference boundary has genuine torch tensors."""
    pad_token = '<pad>'
    eos_token = '<eos>'
    pad_token_id = 0
    eos_token_id = 1
    padding_side = 'left'
    def encode(self, text, **kwargs):
        return [ord(c) + 2 for c in text]
    def decode(self, ids, **kwargs):
        return ''.join(chr(int(i) - 2) for i in ids if int(i) > 1)
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs.get('enable_thinking') is False
        return 'USER:' + messages[0]['content'] + '\nASSISTANT:'
    def __call__(self, texts, **kwargs):
        ids = [self.encode(text) for text in texts]
        width = max(map(len, ids))
        return {'input_ids': torch.tensor([[0] * (width-len(row)) + row for row in ids]),
                'attention_mask': torch.tensor([[0] * (width-len(row)) + [1] * len(row) for row in ids])}


class FixedGenerator:
    def generate(self, input_ids, attention_mask, **kwargs):
        assert kwargs['do_sample'] is False
        assert kwargs['max_new_tokens'] == 3
        response = torch.tensor([[ord('M') + 2, 1, 0]] * len(input_ids))
        return torch.cat([input_ids, response], dim=1)


def test_recurrent_inference_preserves_every_chunk_and_supports_unequal_lengths():
    from memory_benchmark.factory import create_memory_module
    tokenizer = CharacterTokenizer()
    module = create_memory_module(tokenizer, UPSTREAM, device='cpu', chunk_size=2, max_new_tokens=3)
    rows = [{'case_id': 'a', 'question': 'Q', 'context': 'ABCDE'},
            {'case_id': 'b', 'question': 'Q', 'context': 'X'}]
    results = module.compress_batch(FixedGenerator(), rows, sample=False)
    assert [x.memory for x in results] == ['M', 'M']
    assert [len(x.transitions) for x in results] == [3, 1]
    assert [x.chunk for x in results[0].transitions] == ['AB', 'CD', 'E']
    assert results[0].transitions[1].previous_memory == 'M'
    assert results[0].input_tokens == 5
    assert results[0].generated_tokens == 6
    assert results[0].finish_reason == 'stop'
    assert results[0].truncated_chunks == 0
    assert results[0].transitions[0].completion_ids == [ord('M')+2, 1]


def test_completion_logprobs_include_first_response_and_have_no_prompt_gradient():
    from memory_benchmark.factory import completion_logprobs
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = torch.nn.Parameter(torch.zeros(1, 5, 7))
        def forward(self, **kwargs):
            return type('Result', (), {'logits': self.logits})()
    model = Model()
    probs = completion_logprobs(model, [2, 3, 4], [5, 1], device='cpu')
    assert probs.shape == (1, 2)
    probs.sum().backward()
    assert model.logits.grad[0, :2].abs().sum() == 0
    assert model.logits.grad[0, 2:4].abs().sum() > 0
    assert model.logits.grad[0, 4].abs().sum() == 0


def test_real_policy_update_changes_parameters_and_zero_advantage_never_counts():
    from memory_benchmark.factory import Transition, update_group
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(8, 4)
            self.head = torch.nn.Linear(4, 8)
        def forward(self, input_ids, **kwargs):
            return type('Result', (), {'logits': self.head(self.embedding(input_ids))})()
        def disable_adapter(self):
            return contextlib.nullcontext()
    torch.manual_seed(17)
    model = Model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    transitions = [Transition([2,3], [4,1], 'x', 'No previous memory', 'm', 'stop'),
                   Transition([2,3], [5,1], 'x', 'No previous memory', 'n', 'stop')]
    before = [p.detach().clone() for p in model.parameters()]
    result = update_group(model, optimizer, [[transitions[0]], [transitions[1]]], [0., 1.], device='cpu')
    assert result['effective_update'] is True
    assert result['gradient_norm'] > 0
    assert any(not torch.equal(a,b) for a,b in zip(before, model.parameters()))
    before = [p.detach().clone() for p in model.parameters()]
    result = update_group(model, optimizer, [[transitions[0]], [transitions[1]]], [1., 1.], device='cpu')
    assert result['effective_update'] is False
    assert result['skip_reason'] == 'zero_reward_variance'
    assert all(torch.equal(a,b) for a,b in zip(before, model.parameters()))


def test_config_rejects_unbounded_training_and_keeps_decoder_same():
    from memory_benchmark.factory import FactoryConfig
    required = dict(model_path='/models/qwen', input_path='/data/train.jsonl', output_dir='/run', upstream_path=str(UPSTREAM))
    assert FactoryConfig.from_dict(required).max_new_tokens == 256
    for key, value in [('max_steps',17), ('max_groups',65), ('num_generations',1), ('max_new_tokens',257), ('memory_cap_gib',40)]:
        with pytest.raises(ValueError):
            FactoryConfig.from_dict(dict(required, **{key:value}))
    with pytest.raises(ValueError, match='Unknown'):
        FactoryConfig.from_dict(dict(required, silent_truncate=True))


def test_adapter_save_reload_checks_actual_disk_weights_and_preserves_training_adapter(tmp_path):
    from memory_benchmark.factory import save_checkpoint
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from peft import get_peft_model, LoraConfig
    config = Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2, head_dim=8)
    base = Qwen3ForCausalLM(config)
    base_path=tmp_path/'base-model';base.save_pretrained(base_path,safe_serialization=True)
    model = get_peft_model(base, LoraConfig(r=2,lora_alpha=4,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if 'lora_B' in name:
                param.fill_(0.125)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=5e-6)
    state = {'effective_steps':1,'attempted_groups':2,'input_sha256':'abc','records':[]}
    result = save_checkpoint(model, optimizer, tmp_path, state, [2,3,4], device='cpu',base_model_path=base_path)
    assert result['passed'] is True
    assert result['max_abs_diff'] == 0.
    assert result['finite'] is True
    assert (tmp_path/'adapter'/'adapter_model.safetensors').exists()
    assert (tmp_path/'optimizer.pt').exists()
    assert json.loads((tmp_path/'training_state.json').read_text())['effective_steps'] == 1
    assert model.active_adapter == 'default'
    assert all(param.requires_grad for name,param in model.named_parameters() if 'lora_' in name)


def test_completion_logprobs_requests_only_needed_logits():
    from memory_benchmark.factory import completion_logprobs
    class Model:
        def __call__(self, input_ids, logits_to_keep=None, **kwargs):
            assert logits_to_keep == 3
            # Response length 2: the final 3 logits contain first response,
            # second response and the unused position after the response.
            return type('Result', (), {'logits':torch.zeros(1, logits_to_keep, 9)})()
    result = completion_logprobs(Model(), [2,3,4,5,6], [7,1], device='cpu')
    assert result.shape == (1,2)
    assert result.tolist()[0] == pytest.approx([-2.197224577, -2.197224577])


def test_resume_fingerprint_excludes_run_paths_but_includes_training_semantics():
    from memory_benchmark.factory import FactoryConfig, training_fingerprint
    required = dict(model_path='/models/qwen',input_path='/data/train.jsonl',output_dir='/gate',upstream_path=str(UPSTREAM))
    gate = FactoryConfig.from_dict(dict(required,max_steps=1))
    main = FactoryConfig.from_dict(dict(required,output_dir='/main',max_steps=16,resume_from='/gate'))
    assert training_fingerprint(gate) == training_fingerprint(main)
    changed = FactoryConfig.from_dict(dict(required,seed=12))
    assert training_fingerprint(gate) != training_fingerprint(changed)
