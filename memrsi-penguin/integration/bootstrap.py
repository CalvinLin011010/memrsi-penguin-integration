#!/usr/bin/env python3
"""Fetch immutable source checkouts and install isolated package overlays.

Run with the existing server Python. No global package is uninstalled or upgraded.
"""
import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'memrsi-penguin'


def run(command):
    subprocess.run([str(x) for x in command], check=True, cwd=ROOT)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sources', action='store_true')
    p.add_argument('--api', action='store_true')
    p.add_argument('--train', action='store_true')
    args = p.parse_args()
    if not any(vars(args).values()):
        p.error('Select --sources, --api and/or --train')
    if args.sources:
        for name, source in json.loads((BASE/'sources.lock.json').read_text()).items():
            checkout = BASE/'upstream'/name
            if not checkout.exists():
                run(['git', 'clone', '--no-checkout', source['url'], checkout])
                run(['git', '-C', checkout, 'checkout', '--detach', source['commit']])
            actual = subprocess.check_output(['git','-C',str(checkout),'rev-parse','HEAD'], text=True).strip()
            if actual != source['commit']:
                raise SystemExit(f'{name}: existing checkout differs from pinned commit; left unchanged')
    for kind in ('api', 'train'):
        if not getattr(args, kind):
            continue
        env = ROOT/'.venv'/('memrsi-'+kind)
        if not env.exists():
            run([sys.executable, '-m', 'venv', '--without-pip', '--system-site-packages', env])
        run([sys.executable, '-m', 'pip', 'install', '--index-url', 'https://pypi.org/simple',
             '--timeout', '20', '--retries', '1', '--ignore-installed', '--no-deps', '--prefix', env,
             '-r', BASE/'integration'/f'requirements-{kind}.lock'])
        if kind == 'train':
            run([env/'bin/python', '-c', 'import torch,transformers,peft; print(torch.__version__,transformers.__version__,peft.__version__)'])
    print('Use the environment-base.json reference to verify inherited base packages on another server.')


if __name__ == '__main__':
    main()
