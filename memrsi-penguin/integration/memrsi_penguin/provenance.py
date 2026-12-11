"""Small manifests; raw runtime data belongs in the ignored artifact directory."""
import hashlib
import importlib.metadata
import json
import os
import platform
import shlex
import shutil
import socket
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def append_json(path, value):
    with Path(path).open('a') as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + '\n')


def command(args):
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=20)
        return {'exit_code': p.returncode, 'stdout': p.stdout.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'error_type': type(exc).__name__}


def resource_snapshot():
    return {'time': now(), 'hostname': socket.gethostname(), 'cpu_count': os.cpu_count(),
        'cpu_affinity': sorted(os.sched_getaffinity(0)),
        'gpu': command(['nvidia-smi']),
        'gpu_processes': command(['nvidia-smi', '--query-compute-apps=pid,process_name,gpu_uuid,used_gpu_memory', '--format=csv']),
        'processes': command(['ps', '-eo', 'user,pid,ppid,pcpu,pmem,comm', '--sort=-pcpu']),
        'memory': command(['free', '-b']), 'disk': command(['df', '-h', '.', '/tmp']),
        'allocation': {'gpu_devices': [], 'cpu_threads': int(os.environ.get('OMP_NUM_THREADS', '4')),
                       'embedding': 'none; complete memory bank fits this bounded prefix'}}


def manifest(upstream, config):
    upstream = Path(upstream).resolve()
    integration = Path(__file__).resolve().parents[1]
    packages = {}
    for name in ('httpx', 'pytest', 'nltk', 'PyYAML', 'torch', 'transformers', 'peft'):
        try: packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: packages[name] = None
    files = {str(p.relative_to(integration)): sha256(p)
             for p in integration.rglob('*.py') if '__pycache__' not in str(p)}
    snapshot = None
    if config.get('output'):
        snapshot = Path(config['output'])/'source_snapshot'
        for relative in files:
            target = snapshot/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(integration/relative, target)
    return {'schema_version': 1, 'start_time': now(), 'evidence_class': 'API-adaptation',
        'exact_command': shlex.join(sys.orig_argv),
        'config': config, 'resource_snapshot': resource_snapshot(),
        'python': sys.version, 'python_executable': sys.executable, 'platform': platform.platform(),
        'packages': packages, 'source_commit': command(['git', 'rev-parse', 'HEAD']),
        'source_branch': command(['git', 'branch', '--show-current']),
        'upstream_commit': command(['git', '-C', str(upstream), 'rev-parse', 'HEAD']),
        'upstream_status': command(['git', '-C', str(upstream), 'status', '--porcelain']),
        'integration_files': files, 'source_snapshot': str(snapshot) if snapshot else None,
        'deviations': ['DeepSeek API replaces local Qwen3.5-9B manager and reader; no policy gradients',
            'caption-only inputs; no pixel model or paper embedding models',
            'all prefix memory records provided to reader; no learned retrieval',
            'bounded official training prefixes; no held-out leaderboard claim',
            'Python 3.11 environment differs from paper Python 3.12/CUDA 12.8 stack'],
        'peak_gpu_vram_bytes': 0}
