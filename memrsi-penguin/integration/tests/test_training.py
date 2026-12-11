import pytest
import torch
import torch.nn.functional as F

from memrsi_penguin.train import completion_loss, encode_example, audit_generation_sources


def test_completion_tail_loss_matches_masked_full_objective_and_gradients():
    torch.manual_seed(42)
    logits = torch.randn(1, 8, 13, requires_grad=True)
    ids = torch.randint(0, 13, (1, 8))
    labels = ids.clone()
    labels[:, :5] = -100
    reference = F.cross_entropy(logits[:, :-1].reshape(-1, 13), labels[:, 1:].reshape(-1))
    candidate = completion_loss(logits[:, -4:], ids[:, -3:])
    assert torch.allclose(candidate, reference)
    assert torch.allclose(torch.autograd.grad(reference, logits, retain_graph=True)[0],
                          torch.autograd.grad(candidate, logits)[0])


def test_training_never_truncates_a_transaction_target():
    class Tokenizer:
        eos_token_id = 99
        def encode(self, text, **kwargs): return list(range(len(text)))
    with pytest.raises(ValueError, match='overflow'):
        encode_example({'prompt': 'abc', 'completion': 'def'}, Tokenizer(), max_length=6)
    item = encode_example({'prompt': 'abc', 'completion': 'de'}, Tokenizer(), max_length=6)
    assert item['completion_length'] == 3
    assert item['input_ids'].tolist() == [[0, 1, 2, 0, 1, 99]]


def test_qwen_chat_boundary_wraps_only_prompt_and_disables_thinking():
    class Tokenizer:
        eos_token_id = 99
        def encode(self, text, **kwargs): return [ord(c) for c in text]
        def apply_chat_template(self, messages, **kwargs):
            assert messages == [{'role': 'user', 'content': 'abc'}]
            assert kwargs == {'tokenize': False, 'add_generation_prompt': True, 'enable_thinking': False}
            return 'USER:abc;ASSISTANT:'
    item = encode_example({'prompt': 'abc', 'completion': '{}'}, Tokenizer(), max_length=50, prompt_format='chat')
    assert item['input_ids'][0, -3:].tolist() == [ord('{'), ord('}'), 99]
    assert item['prompt_length'] == len('USER:abc;ASSISTANT:')


def test_schema_shaped_output_with_invented_source_id_fails_provenance():
    text = '{"actions":[{"operation":"ADD","memory":{"metadata":{"source_dialogue_ids":["D1:1:1"]}}}]}'
    result = audit_generation_sources(text, {'D1:1'})
    assert result['grounded'] is False
    assert result['unknown_source_ids'] == ['D1:1:1']
    assert audit_generation_sources(text.replace('D1:1:1', 'D1:1'), {'D1:1'})['grounded'] is True
