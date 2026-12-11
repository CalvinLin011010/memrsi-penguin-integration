"""Side-effect-free loading of Apache-2.0 MemFactory primitives.

Source: https://github.com/MemTensor/MemFactory (the checkout remote is
recorded at runtime). Original LICENSE remains in upstream/MemFactory/LICENSE.
This loader extracts the original TEMPLATE and class definitions; it does not
execute common/utils.py, whose import otherwise instantiates API dependencies.
The benchmark subclass in factory.py changes decoding, resource controls and
reward delivery. It is a reduced-scale adaptation, not the upstream trainer.
"""
from __future__ import annotations

import __future__
import ast
import hashlib
from pathlib import Path
import subprocess
from abc import ABC, abstractmethod


def literal_constant(path: Path, name: str) -> str:
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            value = ast.literal_eval(node.value)
            if not isinstance(value, str):
                raise TypeError(f'{name} must be a literal string')
            return value
    raise ValueError(f'{path} has no literal {name}')


def _class_from_source(path: Path, name: str, namespace: dict):
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    selected = next((node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name), None)
    if selected is None:
        raise ValueError(f'{path} has no class {name}')
    selected.decorator_list = []  # Registry registration is not needed here.
    module = ast.fix_missing_locations(ast.Module(body=[selected], type_ignores=[]))
    exec(compile(module, str(path), 'exec', flags=__future__.annotations.compiler_flag), namespace)
    return namespace[name]


def load_recurrent_class(upstream_path: Path):
    """Load original class code without importing OpenAI, dotenv or SwanLab."""
    import torch
    path = Path(upstream_path).resolve()
    utils = path / 'memfactory/common/utils.py'
    base = path / 'memfactory/modules/base.py'
    recurrent = path / 'memfactory/modules/memory_agent.py'
    template = literal_constant(utils, 'TEMPLATE')
    namespace = {'__name__': 'memory_benchmark.memfactory_upstream', 'ABC': ABC,
                 'abstractmethod': abstractmethod, 'torch': torch, 'F': torch.nn.functional,
                 'TEMPLATE': template, 'TEMPLATE_FINAL_BOXED': literal_constant(utils, 'TEMPLATE_FINAL_BOXED')}
    _class_from_source(base, 'BaseModule', namespace)
    module_class = _class_from_source(recurrent, 'RecurrentMemoryModule', namespace)
    commit = subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
    remote = subprocess.check_output(['git', '-C', str(path), 'remote', 'get-url', 'origin'], text=True).strip()
    provenance = {'upstream_commit': commit, 'upstream_remote': remote,
                  'license': 'Apache-2.0', 'license_path': str(path / 'LICENSE'),
                  'template': template, 'template_sha256': hashlib.sha256(template.encode()).hexdigest(),
                  'source_sha256': {str(p.relative_to(path)): hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in [utils, base, recurrent]}}
    return module_class, provenance
