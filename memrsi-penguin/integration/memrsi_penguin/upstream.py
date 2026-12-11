"""Import pinned upstream implementations directly, without eager MemEngine imports."""
import importlib
import importlib.util
import os
import hashlib
import subprocess
import sys
import threading
from pathlib import Path

MEMRSI_COMMIT = 'c294fbe0f6236469a53ce9d9f27b3901942e189d'
EPISODE_SHA256 = 'e6e3b8a8ae9add62e8745d63d931d7d51c583420d7584d958e6f9be5ec09d622'
_MANAGER_MODULE_LOCK = threading.RLock()


def audit_upstream(upstream):
    root = Path(upstream).resolve()
    commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != MEMRSI_COMMIT:
        raise ValueError('Upstream commit does not match sources.lock.json')
    if subprocess.check_output(['git', '-C', str(root), 'status', '--porcelain', '--untracked-files=no'], text=True).strip():
        raise ValueError('Upstream tracked source has local changes')
    digest = hashlib.sha256((root/'benchmark/episodes/episodes_train15_grpo_session.jsonl').read_bytes()).hexdigest()
    if digest != EPISODE_SHA256:
        raise ValueError('Upstream episode checksum mismatch')
    mm = load_memory_manager(root)
    return {'commit': commit, 'episodes_sha256': digest, 'manager_prompt_version': 'original',
            'manager_prompt_sha256': hashlib.sha256(mm.MANAGER_SYSTEM_PROMPT.encode()).hexdigest()}


def load_memory_manager(upstream):
    if (os.environ.get('MEMORY_R1_MANAGER_PROMPT_VERSION', 'original') not in ('', 'original')
            or os.environ.get('MEMORY_R1_MANAGER_PROMPT_PATH')
            or os.environ.get('MEMORY_R1_RECONCILIATION_PACKET')):
        raise ValueError('Unrecorded prompt override is forbidden in the fixed caption-only runtime')
    path = Path(upstream).resolve() / 'benchmark/memengine/operation/memory_manager.py'
    name = '_penguin_memrsi_canonical_manager'
    with _MANAGER_MODULE_LOCK:
        if name in sys.modules:
            existing = sys.modules[name]
            if Path(existing.__file__) != path:
                raise ValueError('Cannot mix two upstream memory manager versions in one process')
            return existing
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError('Upstream memory manager not found')
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            if sys.modules.get(name) is module:
                sys.modules.pop(name, None)
            raise
        return module


def load_metrics(upstream):
    sys.path.insert(0, str(Path(upstream).resolve() / 'benchmark'))
    return importlib.import_module('baselines.evaluation')
