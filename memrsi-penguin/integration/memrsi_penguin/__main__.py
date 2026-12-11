import argparse
import json
from pathlib import Path

from .data import EPISODES, HELD_OUT, DEV, load_training_episodes
from .provenance import manifest, now, sha256, write_json
from .provider import DeepSeekClient, load_credentials
from .runner import execute_run
from .upstream import audit_upstream


def main():
    parser = argparse.ArgumentParser(description='MemRSI API adaptation for Penguin; isolated training-prefix experiments')
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('audit', 'probe', 'run'):
        p = sub.add_parser(name)
        p.add_argument('--upstream', type=Path, default=Path('memrsi-penguin/upstream/MemRSI'))
        if name != 'audit':
            p.add_argument('--credentials-file', type=Path)
            p.add_argument('--model', default='deepseek-flash')
            p.add_argument('--output', type=Path, required=True)
        if name == 'probe':
            p.add_argument('--max-api-calls', type=int, default=3)
            p.add_argument('--max-total-tokens', type=int, default=2000)
        if name == 'run':
            p.add_argument('--conversations', type=int, default=2)
            p.add_argument('--sessions', type=int, default=2)
            p.add_argument('--max-qas', type=int, default=8)
            p.add_argument('--max-api-calls', type=int, default=64)
            p.add_argument('--max-total-tokens', type=int, default=200000)
            p.add_argument('--manager-max-tokens', type=int, default=8192)
            p.add_argument('--context-chars', type=int, default=100000)
            p.add_argument('--judge', action='store_true')
    args = parser.parse_args()
    if args.command == 'audit':
        rows = load_training_episodes(args.upstream)
        names = sorted({r['data_name'] for r in rows})
        assert not (set(names) & (HELD_OUT | {DEV})), 'held-out contamination'
        assert len(rows) == 181 and len(names) == 15 and sum(len(r['qa_group']) for r in rows) == 1091
        result = {'source_audit': audit_upstream(args.upstream), 'episodes': len(rows), 'conversations': names,
                  'qas': sum(len(r['qa_group']) for r in rows), 'held_out_overlap': [],
                  'episodes_sha256': sha256(args.upstream / EPISODES)}
    elif args.command == 'probe':
        args.output.mkdir(parents=True, exist_ok=False)
        info = manifest(args.upstream, {'model': args.model, 'command': 'probe', 'output': str(args.output),
            'max_api_calls': args.max_api_calls, 'max_total_tokens': args.max_total_tokens})
        info['source_audit'] = audit_upstream(args.upstream)
        write_json(args.output / 'manifest.json', info)
        creds = load_credentials(args.credentials_file)
        client = DeepSeekClient(creds.base_url, creds.api_key, args.model, args.output/'api_calls.jsonl',
                               max_calls=args.max_api_calls, max_total_tokens=args.max_total_tokens)
        result = {'status': 'failed', 'evidence_class': 'smoke', 'requested_model': args.model}
        try:
            response = client.chat([{'role': 'user', 'content': 'Return JSON only: {"ok":true}'}],
                                   purpose='provider_probe', max_tokens=64, json_mode=True)
            result.update(status='success' if json.loads(response['text']).get('ok') is True else 'invalid',
                          resolved_model=response['record']['resolved_model'])
        finally:
            result.update(api=client.summary(), end_time=now())
            write_json(args.output / 'summary_final.json', result)
            client.close()
    else:
        result = execute_run(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
