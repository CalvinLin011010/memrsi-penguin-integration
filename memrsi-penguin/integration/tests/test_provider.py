import json

import httpx
import pytest

from memrsi_penguin.provider import APIError, BudgetExceeded, DeepSeekClient, load_credentials


def test_credentials_do_not_appear_in_repr(tmp_path):
    path = tmp_path / 'credential'
    path.write_text('model_name: descriptive-name\nbase_url: https://api.deepseek.com\napi_key: secret-value\n')
    config = load_credentials(path)
    assert config.base_url == 'https://api.deepseek.com/v1'
    assert 'secret-value' not in repr(config)


def test_success_records_usage_and_resolved_model_without_prompt(tmp_path):
    def handle(request):
        assert request.headers['authorization'] == 'Bearer secret-value'
        return httpx.Response(200, json={'id': 'req1', 'model': 'resolved-revision',
            'choices': [{'message': {'content': 'answer'}, 'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 10, 'completion_tokens': 3, 'total_tokens': 13}})
    client = DeepSeekClient('https://api.deepseek.com/v1', 'secret-value', 'deepseek-flash',
        tmp_path / 'calls.jsonl', max_calls=2, max_total_tokens=1000,
        transport=httpx.MockTransport(handle))
    result = client.chat([{'role': 'user', 'content': 'private prompt'}], purpose='test', max_tokens=8)
    assert result['text'] == 'answer'
    assert client.total_tokens == 13
    ledger = (tmp_path / 'calls.jsonl').read_text()
    assert 'secret-value' not in ledger and 'private prompt' not in ledger
    assert json.loads(ledger)['resolved_model'] == 'resolved-revision'


def test_budget_stops_before_network(tmp_path):
    def handle(request):
        pytest.fail('network must not run after budget is exhausted')
    client = DeepSeekClient('https://api.deepseek.com/v1', 'key', 'deepseek-flash',
        tmp_path / 'calls.jsonl', max_calls=0, max_total_tokens=100,
        transport=httpx.MockTransport(handle))
    with pytest.raises(BudgetExceeded):
        client.chat([{'role': 'user', 'content': 'x'}], purpose='test')


def test_payment_error_is_not_retried_and_is_redacted(tmp_path):
    seen = []
    def handle(request):
        seen.append(request)
        return httpx.Response(402, text='secret-value provider echoed secret')
    client = DeepSeekClient('https://api.deepseek.com/v1', 'secret-value', 'deepseek-flash',
        tmp_path / 'calls.jsonl', max_calls=3, max_total_tokens=10000,
        transport=httpx.MockTransport(handle))
    with pytest.raises(APIError, match='402') as exc:
        client.chat([{'role': 'user', 'content': 'x'}], purpose='test', max_tokens=8)
    assert len(seen) == 1
    assert 'secret-value' not in str(exc.value)
    assert 'secret-value' not in (tmp_path / 'calls.jsonl').read_text()


def test_truncated_response_is_a_failure(tmp_path):
    client = DeepSeekClient('https://api.deepseek.com/v1', 'key', 'deepseek-flash',
        tmp_path / 'calls.jsonl', max_calls=3, max_total_tokens=10000,
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json={
            'model': 'deepseek-flash', 'choices': [{'message': {'content': '{'}, 'finish_reason': 'length'}],
            'usage': {'prompt_tokens': 10, 'completion_tokens': 8, 'total_tokens': 18}})))
    with pytest.raises(APIError, match='length'):
        client.chat([{'role': 'user', 'content': 'x'}], purpose='test', max_tokens=8)
    assert client.total_tokens == 18


def test_malformed_usage_keeps_failed_attempt_and_reserves_budget(tmp_path):
    client = DeepSeekClient('https://api.deepseek.com/v1', 'key', 'deepseek-flash',
        tmp_path / 'calls.jsonl', max_calls=3, max_total_tokens=10000,
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json={
            'model': 'deepseek-flash', 'choices': [{'message': {'content': 'ok'}, 'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': None, 'completion_tokens': 8, 'total_tokens': 18}})))
    with pytest.raises(APIError, match='invalid response'):
        client.chat([{'role': 'user', 'content': 'x'}], purpose='test', max_tokens=8)
    assert json.loads((tmp_path / 'calls.jsonl').read_text())['status'] == 'invalid_response'
    assert client.total_tokens > 18


def test_server_error_reserves_unknown_usage_before_retry(tmp_path):
    client = DeepSeekClient('https://api.deepseek.com/v1', 'key', 'deepseek-flash',
        tmp_path / 'calls.jsonl', max_calls=3, max_total_tokens=300,
        transport=httpx.MockTransport(lambda _: httpx.Response(503)), retries=0)
    with pytest.raises(APIError, match='503'):
        client.chat([{'role': 'user', 'content': 'x'}], purpose='test', max_tokens=8)
    assert client.total_tokens > 0
    with pytest.raises(BudgetExceeded):
        client.chat([{'role': 'user', 'content': 'x'}], purpose='test', max_tokens=8)
