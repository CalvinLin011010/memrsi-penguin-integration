"""Bounded DeepSeek calls. Credentials and prompt contents never enter the ledger."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from .provenance import now


class APIError(RuntimeError):
    pass


class BudgetExceeded(APIError):
    pass


@dataclass(frozen=True)
class Credentials:
    base_url: str
    api_key: str = field(repr=False)


def load_credentials(path: Path | None = None) -> Credentials:
    fields = {}
    if path:
        fields = dict(re.findall(r'^\s*([A-Za-z_]+)\s*[:=]\s*(.*?)\s*$',
                                 Path(path).read_text(), re.M))
    key = os.environ.get('DEEPSEEK_API_KEY') or fields.get('api_key', '').strip('\"\'')
    base = (os.environ.get('DEEPSEEK_BASE_URL') or fields.get('base_url') or
            'https://api.deepseek.com').strip('\"\'').rstrip('/')
    url = urlsplit(base)
    if not key or url.scheme != 'https' or url.username or url.query or url.fragment:
        raise ValueError('A credential and a clean HTTPS provider endpoint are required')
    return Credentials(base if base.endswith('/v1') else base + '/v1', key)


class DeepSeekClient:
    def __init__(self, base_url, api_key, model, ledger: Path, *, max_calls=64,
                 max_total_tokens=200000, transport=None, retries=2):
        self.base_url, self.model = base_url, model
        self.ledger = Path(ledger)
        self.max_calls, self.max_total_tokens = max_calls, max_total_tokens
        self.attempts = self.total_tokens = 0
        self.prompt_tokens = self.completion_tokens = 0
        self.retries = retries
        self.resolved_models = set()
        self.http = httpx.Client(timeout=httpx.Timeout(180, connect=20), transport=transport,
                                 headers={'Authorization': 'Bearer ' + api_key})

    def _record(self, record):
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger.open('a') as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')

    def _request_started(self, record):
        """Hook for callers that must account for an interrupted in-flight request."""
        return None

    def chat(self, messages, *, purpose, max_tokens=2048, json_mode=False):
        payload = {'model': self.model, 'messages': messages, 'temperature': 0,
                   'max_tokens': max_tokens, 'stream': False,
                   'thinking': {'type': 'disabled'}}
        if json_mode:
            payload['response_format'] = {'type': 'json_object'}
        # UTF-8 bytes provide a conservative input-token reservation, including framing.
        reservation = len(json.dumps(messages, ensure_ascii=False).encode()) + 128 + max_tokens
        request_hash = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        for retry in range(self.retries + 1):
            if self.attempts >= self.max_calls or self.total_tokens + reservation > self.max_total_tokens:
                raise BudgetExceeded('API call/token budget exhausted before request')
            self.attempts += 1
            start = time.monotonic()
            record = {'call_index': self.attempts, 'purpose': purpose, 'retry': retry, 'start_time': now(),
                      'requested_model': self.model, 'request_sha256': request_hash,
                      'endpoint_type': 'chat/completions', 'cost_usd': None,
                      'cost_status': 'provider_did_not_return_billed_cost'}
            self._request_started(record)
            try:
                response = self.http.post(self.base_url + '/chat/completions', json=payload)
            except httpx.HTTPError as exc:
                record.update(status='transport_error', error_type=type(exc).__name__,
                              duration_ms=round((time.monotonic() - start) * 1000),
                              usage_unknown=True)
                self._record(record)
                # An ambiguous timeout may already be billed: reserve the entire request.
                self.total_tokens += reservation
                if retry < self.retries:
                    time.sleep(min(2 ** retry, 8))
                    continue
                raise APIError('Transport failed: ' + type(exc).__name__) from None
            record.update(http_status=response.status_code,
                          duration_ms=round((time.monotonic() - start) * 1000))
            if not response.is_success:
                record['status'] = 'http_error'
                if response.status_code >= 500:
                    self.total_tokens += reservation
                    record.update(usage_unknown=True, reserved_tokens=reservation)
                self._record(record)
                if (response.status_code == 429 or response.status_code >= 500) and retry < self.retries:
                    time.sleep(min(2 ** retry, 8))
                    continue
                raise APIError('Provider HTTP ' + str(response.status_code))
            try:
                body = response.json()
                choice = body['choices'][0]
                usage = body['usage']
                used, prompt_tokens, completion_tokens = (usage[k] for k in
                    ('total_tokens', 'prompt_tokens', 'completion_tokens'))
                if any(isinstance(n, bool) or not isinstance(n, int) or n < 0
                       for n in (used, prompt_tokens, completion_tokens)):
                    raise ValueError('Invalid usage')
                if used < prompt_tokens + completion_tokens:
                    raise ValueError('Inconsistent usage')
                text = choice['message'].get('content') or ''
                resolved = body.get('model', self.model)
                if not isinstance(text, str) or not isinstance(resolved, str) or not resolved:
                    raise ValueError('Invalid response text/model')
            except (ValueError, KeyError, TypeError, IndexError, AttributeError):
                record.update(status='invalid_response', usage_unknown=True, reserved_tokens=reservation)
                self.total_tokens += reservation
                self._record(record)
                raise APIError('Provider returned an invalid response envelope') from None
            self.total_tokens += used
            self.prompt_tokens += prompt_tokens
            self.completion_tokens += completion_tokens
            self.resolved_models.add(resolved)
            record.update(usage=usage, request_id=body.get('id'), resolved_model=resolved,
                          finish_reason=choice.get('finish_reason'),
                          response_sha256=hashlib.sha256(text.encode()).hexdigest())
            if choice.get('finish_reason') != 'stop' or not text.strip():
                record['status'] = 'incomplete_response'
                self._record(record)
                error=APIError('Incomplete response: ' + str(choice.get('finish_reason')))
                error.record=dict(record)
                raise error
            record['status'] = 'success'
            self._record(record)
            return {'text': text, 'record': record}
        raise APIError('Retry loop exhausted')

    def summary(self):
        return {'attempts': self.attempts, 'total_tokens_or_reserved': self.total_tokens,
                'prompt_tokens': self.prompt_tokens, 'completion_tokens': self.completion_tokens,
                'resolved_models': sorted(self.resolved_models), 'cost_usd': None,
                'cost_status': 'unknown; no verified price table or billed cost supplied'}

    def close(self):
        self.http.close()
