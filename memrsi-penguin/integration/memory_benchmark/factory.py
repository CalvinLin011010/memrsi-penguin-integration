"""Bounded Qwen3 MemFactory recurrent-memory LoRA GRPO adaptation.

MemFactory upstream is Apache-2.0; see factory_upstream.py and its recorded
checkout LICENSE. We reuse the original prompt and RecurrentMemoryModule
constructor, preserve recurrent updates and group-relative trajectory credit,
and replace the local final-answer step with the benchmark's shared reader.
No API calls or model loading occur on module import.

CLI: python -m memory_benchmark.factory {train,infer} --config CONFIG.json
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import torch
import torch.nn.functional as F

from .factory_upstream import load_recurrent_class


def group_advantages(rewards: list[float]) -> torch.Tensor | None:
    values = torch.tensor(rewards, dtype=torch.float32)
    if len(values) < 2 or not torch.isfinite(values).all():
        raise ValueError('A group needs at least two finite rewards')
    std = values.std(unbiased=True)  # Same sample normalization as upstream.
    if std.item() < 1e-6:
        return None
    return (values - values.mean()) / (std + 1e-8)


def grpo_loss(current, old, reference, advantages, action_mask, *, beta=0.001, clip_eps=0.2):
    """Token PPO clipping and k3 KL, normalized equally per completion.

Old/reference scores are frozen; detaching current would silently eliminate
on-policy gradients. Padding contributes to neither PPO nor KL objectives.
"""
    if current.shape != old.shape or current.shape != reference.shape or current.shape != action_mask.shape:
        raise ValueError('log probabilities and action mask must have matching shapes')
    mask = action_mask.to(current.dtype)
    counts = mask.sum(dim=1)
    if (counts <= 0).any():
        raise ValueError('empty completion in GRPO loss')
    ratio = torch.exp(current - old.detach())
    unclipped = ratio * advantages.detach().unsqueeze(1)
    clipped = ratio.clamp(1-clip_eps, 1+clip_eps) * advantages.detach().unsqueeze(1)
    ref_delta = reference.detach() - current
    kl = torch.exp(ref_delta) - 1 - ref_delta
    loss = ((-torch.minimum(unclipped, clipped) + beta*kl)*mask).sum(dim=1).div(counts).mean()
    metrics = {'kl': float(((kl*mask).sum(dim=1)/counts).mean().detach()),
               'clip_fraction': float((((ratio-1).abs()>clip_eps)*mask).sum().detach()/mask.sum())}
    return loss, metrics


def validate_rows(rows: list[dict], *, training: bool, context_cap_bytes=8000) -> list[dict]:
    seen = set()
    allowed = {'case_id', 'question', 'context'}
    training_keys = allowed | {'conversation_id', 'answer', 'category'}
    for row in rows:
        if not isinstance(row, dict) or set(row) != (training_keys if training else allowed):
            raise ValueError('Expected exact training schema' if training else 'Inference requires public case_id/question/context only; labels are forbidden')
        for key in allowed:
            if not isinstance(row[key], str):
                raise ValueError(f'{key} must be text')
        if not row['case_id'] or not row['question'].strip():
            raise ValueError('case_id and question must be nonempty')
        if row['case_id'] in seen:
            raise ValueError(f'duplicate case_id {row["case_id"]}')
        seen.add(row['case_id'])
        if len(row['context'].encode('utf-8')) > context_cap_bytes:
            raise ValueError(f'context exceeds {context_cap_bytes} UTF-8 bytes; refusing silent truncation')
        if training:
            if row['conversation_id'] not in {'conv-26', 'conv-30'}:
                raise ValueError('Only the frozen training conversations conv-26/conv-30 are allowed')
            if not row['case_id'].startswith(row['conversation_id'] + '-q'):
                raise ValueError('case_id must belong to its training conversation')
            if int(hashlib.sha256(row['case_id'].encode()).hexdigest(), 16) % 5 == 0:
                raise ValueError('development rows cannot enter training')
            if type(row['category']) is not int or row['category'] not in {1,2,3,4,5}:
                raise ValueError('invalid category')
            if not isinstance(row['answer'], str):
                raise ValueError('training answer must be text')
    if not rows:
        raise ValueError('input dataset is empty')
    return rows


def split_context(text, tokenizer, chunk_size):
    """Preserve all source characters, including UTF-8 token boundaries."""
    if chunk_size < 1:
        raise ValueError('chunk_size must be positive')
    if not text:
        return ['']
    chunks, remaining = [], text
    while remaining:
        ids = tokenizer.encode(remaining, add_special_tokens=False)
        end = min(chunk_size, len(ids))
        piece = tokenizer.decode(ids[:end], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        while end > 0 and (not piece or not remaining.startswith(piece)):
            end -= 1
            piece = tokenizer.decode(ids[:end], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if end == 0 or not piece:
            raise ValueError('Tokenizer cannot split this context losslessly at the configured chunk size')
        chunks.append(piece)
        remaining = remaining[len(piece):]
    assert ''.join(chunks) == text
    return chunks


@dataclass
class Transition:
    prompt_ids: list[int]
    completion_ids: list[int]
    chunk: str
    previous_memory: str
    response: str
    finish_reason: str


@dataclass
class MemoryResult:
    memory: str = 'No previous memory'
    transitions: list[Transition] = field(default_factory=list)
    input_tokens: int = 0
    prompt_tokens: int = 0
    generated_tokens: int = 0
    truncated_chunks: int = 0
    finish_reason: str = 'stop'


def create_memory_module(tokenizer, upstream_path, *, device='cuda:0', chunk_size=512, max_new_tokens=256, num_generations=4):
    original_class, provenance = load_recurrent_class(Path(upstream_path))

    class BenchmarkRecurrentMemoryModule(original_class):
        """Original recurrent module with batched, exact-token trajectories."""
        def compress_batch(self, model, rows, *, sample=False):
            chunks = [split_context(row['context'], self.tokenizer, self.chunk_size) for row in rows]
            results = [MemoryResult(input_tokens=len(self.tokenizer.encode(row['context'], add_special_tokens=False))) for row in rows]
            for step in range(max(map(len, chunks))):
                active = [i for i, row_chunks in enumerate(chunks) if step < len(row_chunks)]
                prompts = [provenance['template'].format(prompt=rows[i]['question'], memory=results[i].memory, chunk=chunks[i][step]) for i in active]
                formatted = [self.tokenizer.apply_chat_template([{'role':'user', 'content':prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for prompt in prompts]
                encoded = self.tokenizer(formatted, padding=True, truncation=False, return_tensors='pt', add_special_tokens=False)
                encoded = {key: value.to(self.device) for key, value in encoded.items()}
                kwargs = dict(max_new_tokens=self.max_generate_length, do_sample=sample, pad_token_id=self.tokenizer.pad_token_id,
                              eos_token_id=self.tokenizer.eos_token_id, use_cache=True)
                if sample:
                    kwargs.update(temperature=1.0, top_p=1.0, top_k=0)
                else:
                    kwargs.update(temperature=None, top_p=None, top_k=None)
                with torch.no_grad():
                    outputs = model.generate(**encoded, **kwargs)
                width = encoded['input_ids'].shape[1]
                for local_index, case_index in enumerate(active):
                    result = results[case_index]
                    completion = outputs[local_index, width:].tolist()
                    eos = self.tokenizer.eos_token_id
                    if eos in completion:
                        completion = completion[:completion.index(eos)+1]
                        reason = 'stop'
                    else:
                        reason = 'length' if len(completion) >= self.max_generate_length else 'stop'
                    if not completion:
                        raise ValueError('Model returned an empty token completion')
                    text = self.tokenizer.decode(completion, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
                    # Match upstream's completed-thought cleanup, but never silently
                    # substitute the last 100 characters for an incomplete thought.
                    if '<think>' in text:
                        if '</think>' not in text:
                            raise ValueError('Unexpected unterminated thinking despite enable_thinking=False')
                        text = text.split('</think>')[-1].strip()
                    prompt_ids = encoded['input_ids'][local_index][encoded['attention_mask'][local_index].bool()].tolist()
                    result.transitions.append(Transition(prompt_ids, completion, chunks[case_index][step], result.memory, text, reason))
                    result.memory = text
                    result.prompt_tokens += len(prompt_ids)
                    result.generated_tokens += len(completion)
                    result.truncated_chunks += int(reason == 'length')
                    result.finish_reason = reason
            return results

    module = BenchmarkRecurrentMemoryModule(tokenizer, device=device, chunk_size=chunk_size,
                                            max_chunk_number=math.inf, num_generations=num_generations,
                                            max_generate_length=max_new_tokens)
    module.provenance = provenance
    return module


def completion_logprobs(model, prompt_ids, completion_ids, *, device):
    ids = torch.tensor([prompt_ids + completion_ids], dtype=torch.long, device=device)
    outputs = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                    logits_to_keep=len(completion_ids)+1)
    # Request the completion tail before the language-model projection and
    # float32 softmax: avoid allocating full context x vocabulary logits.
    logits = outputs.logits[:, -(len(completion_ids)+1):-1, :].float()
    labels = ids[:, len(prompt_ids):]
    return -F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), reduction='none').reshape_as(labels)


def update_group(model, optimizer, trajectories, rewards, *, device, beta=0.001, clip_eps=0.2):
    advantages = group_advantages(rewards)
    if advantages is None:
        return {'effective_update': False, 'skip_reason': 'zero_reward_variance'}
    if len(trajectories) != len(rewards) or any(not t for t in trajectories):
        raise ValueError('Every reward needs a nonempty trajectory')
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters:
        return {'effective_update': False, 'skip_reason': 'no_trainable_parameters'}
    optimizer.zero_grad(set_to_none=True)
    # No dropout is used by the adapter; eval also disables base-model dropout.
    model.eval()
    total_loss = total_kl = total_clip = 0.
    for trajectory, advantage in zip(trajectories, advantages):
        scale = 1.0 / (len(trajectories) * len(trajectory))
        for transition in trajectory:
            model.eval()
            with torch.no_grad():
                old = completion_logprobs(model, transition.prompt_ids, transition.completion_ids, device=device)
                with model.disable_adapter():
                    reference = completion_logprobs(model, transition.prompt_ids, transition.completion_ids, device=device)
            model.train()  # Enable activation checkpointing; base and LoRA dropout are zero.
            current = completion_logprobs(model, transition.prompt_ids, transition.completion_ids, device=device)
            loss, metrics = grpo_loss(current, old, reference, advantage.reshape(1).to(device), torch.ones_like(current), beta=beta, clip_eps=clip_eps)
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError('nonfinite GRPO loss')
            (loss*scale).backward()
            total_loss += float(loss.detach())*scale
            total_kl += metrics['kl']*scale
            total_clip += metrics['clip_fraction']*scale
    gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0)
    if not torch.isfinite(gradient_norm):
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError('nonfinite gradient norm')
    if float(gradient_norm) == 0:
        optimizer.zero_grad(set_to_none=True)
        return {'effective_update': False, 'skip_reason': 'zero_gradient', 'loss':total_loss}
    before = [parameter.detach().cpu().clone() for parameter in parameters]
    optimizer.step()
    changed = any(not torch.equal(previous, parameter.detach().cpu()) for previous, parameter in zip(before, parameters))
    optimizer.zero_grad(set_to_none=True)
    return {'effective_update':changed, 'skip_reason':None if changed else 'no_parameter_change',
            'loss':total_loss, 'kl':total_kl, 'clip_fraction':total_clip, 'gradient_norm':float(gradient_norm)}


@dataclass
class FactoryConfig:
    model_path: str
    input_path: str
    output_dir: str
    upstream_path: str
    model_id: str = 'Qwen/Qwen3-1.7B'
    model_revision: str = 'local content-addressed snapshot; original Hub revision unavailable'
    budget_dir: str | None = None
    credentials_path: str | None = None
    adapter_path: str | None = None
    resume_from: str | None = None
    max_steps: int = 16
    max_groups: int = 64
    num_generations: int = 4
    learning_rate: float = 5e-6
    beta: float = 0.001
    clip_eps: float = 0.2
    lora_rank: int = 8
    lora_alpha: int = 16
    chunk_size: int = 512
    max_new_tokens: int = 256
    batch_size: int = 16
    context_cap_bytes: int = 8000
    memory_cap_gib: float = 24.
    spare_gib: float = 2.
    cpu_threads: int = 4
    seed: int = 20261211

    @classmethod
    def from_dict(cls, values):
        from dataclasses import fields
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f'Unknown configuration keys: {sorted(unknown)}')
        result = cls(**values)
        if not (1 <= result.max_steps <= 16 and 1 <= result.max_groups <= 64):
            raise ValueError('Training is bounded at 16 effective updates and 64 attempted groups')
        if result.num_generations != 4:
            raise ValueError('Frozen protocol requires four generations per group')
        if not (1 <= result.max_new_tokens <= 256 and result.chunk_size >= 1 and 1 <= result.batch_size <= 16):
            raise ValueError('Invalid bounded decoding configuration')
        if not (0 < result.memory_cap_gib <= 24 and result.spare_gib >= 2 and 1 <= result.cpu_threads <= 4):
            raise ValueError('GPU/CPU resource limits exceed the approved allocation')
        if result.context_cap_bytes != 8000:
            raise ValueError('Shared evidence cap is fixed at 8000 UTF-8 bytes')
        if result.model_id != 'Qwen/Qwen3-1.7B':
            raise ValueError('Only Qwen/Qwen3-1.7B is authorized for this local run')
        if result.beta != .001 or result.clip_eps != .2 or result.learning_rate != 5e-6:
            raise ValueError('GRPO beta, clip and learning rate were frozen before evaluation')
        return result


def training_fingerprint(config):
    keys = ['model_id','seed','num_generations','learning_rate','beta','clip_eps',
            'lora_rank','lora_alpha','chunk_size','max_new_tokens','context_cap_bytes']
    return hashlib.sha256(json.dumps({key:getattr(config,key) for key in keys},sort_keys=True).encode()).hexdigest()


def _write_json(path, value):
    import os
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _model_tree_manifest(root):
    root=Path(root);files={}
    for path in sorted(p for p in root.rglob('*') if p.is_file()):
        files[str(path.relative_to(root))]={'bytes':path.stat().st_size,'sha256':_sha256(path)}
    if not files:raise ValueError('Base model directory is empty')
    return files


def save_checkpoint(model, optimizer, output_dir, state, probe_ids, *, device, base_model_path):
    """Save adapter and verify it on a newly loaded copy of the pinned base model."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    adapter = output / 'adapter'
    model.eval()
    ids = torch.tensor([probe_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        expected = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, logits_to_keep=1).logits[:, -1].float().cpu()
    model.save_pretrained(adapter, safe_serialization=True)
    torch.save(optimizer.state_dict(), output / 'optimizer.pt')
    torch.save({'torch':torch.get_rng_state(), 'python':random.getstate(),
                'cuda':torch.cuda.get_rng_state_all() if str(device).startswith('cuda') else []}, output / 'rng.pt')
    fresh_model = None
    try:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM
        base_dtype=next(model.get_base_model().parameters()).dtype
        fresh_base=AutoModelForCausalLM.from_pretrained(base_model_path,local_files_only=True,
            torch_dtype=base_dtype,attn_implementation='sdpa',low_cpu_mem_usage=True).to(device)
        fresh_model=PeftModel.from_pretrained(fresh_base,adapter,is_trainable=False)
        fresh_model.eval()
        with torch.no_grad():
            actual = fresh_model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, logits_to_keep=1).logits[:, -1].float().cpu()
    finally:
        if fresh_model is not None:
            del fresh_model
        if str(device).startswith('cuda'):
            torch.cuda.empty_cache()
    finite = bool(torch.isfinite(expected).all() and torch.isfinite(actual).all())
    check = {'passed':finite and bool(torch.allclose(expected, actual, atol=1e-5, rtol=1e-4)),
             'finite':finite, 'max_abs_diff':float((expected-actual).abs().max()),
             'atol':1e-5, 'rtol':1e-4, 'probe_tokens':len(probe_ids),
             'verification':'fresh adapter deserialization on the unchanged frozen base'}
    torch.save({'expected':expected, 'reloaded':actual}, output / 'reload_logits.pt')
    _write_json(output / 'reload_check.json', check)
    _write_json(output / 'training_state.json', state)
    _write_json(output / 'checkpoint_files.json', {
        str(path.relative_to(output)):{'bytes':path.stat().st_size, 'sha256':_sha256(path)}
        for path in sorted(output.rglob('*')) if path.is_file() and path.name in {
            'adapter_model.safetensors','adapter_config.json','optimizer.pt','rng.pt','reload_logits.pt','training_state.json'}})
    if not check['passed']:
        raise RuntimeError('Saved adapter reload logits failed the numerical equivalence gate')
    return check


def _resource_snapshot(output_dir):
    import os
    import shutil
    import socket
    import subprocess
    from datetime import datetime, timezone
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    def command(argv):
        result = subprocess.run(argv, capture_output=True, text=True, timeout=30)
        return {'returncode':result.returncode, 'stdout':result.stdout, 'stderr':result.stderr}
    meminfo = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, value = line.split(':', 1)
        if key in {'MemTotal','MemAvailable'}:
            meminfo[key] = int(value.split()[0])*1024
    return {'time_utc':datetime.now(timezone.utc).isoformat(), 'hostname':socket.gethostname(),
            'pid':os.getpid(), 'uid':os.getuid(), 'cpu_affinity_count':len(os.sched_getaffinity(0)),
            'ram_bytes':meminfo, 'disk_bytes':dict(zip(['total','used','free'],shutil.disk_usage(output))),
            'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
            'gpus':command(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu','--format=csv,noheader']),
            'gpu_processes':command(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv,noheader']),
            'processes':command(['ps','-eo','pid,user,etimes,comm'])}


def _read_rows(config, training):
    rows = [json.loads(line) for line in Path(config.input_path).read_text(encoding='utf-8').splitlines() if line.strip()]
    return validate_rows(rows, training=training, context_cap_bytes=config.context_cap_bytes)


def _runtime(config, *, training):
    """Record resource state and enforce allocation before loading any weights."""
    import os
    import platform
    import peft
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, PeftModel, get_peft_model
    output = Path(config.output_dir)
    snapshot = _resource_snapshot(output)
    _write_json(output/'resources_before.json', snapshot)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Exactly one visible CUDA device is required')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '2':
        raise RuntimeError('This run is authorized on CUDA_VISIBLE_DEVICES=2 only')
    if snapshot['disk_bytes']['free'] < 2*1024**3 or snapshot['ram_bytes']['MemAvailable'] < 8*1024**3:
        raise RuntimeError('Insufficient free disk or host RAM for the bounded run')
    torch.set_num_threads(config.cpu_threads)
    torch.manual_seed(config.seed)
    random.seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    free, total = torch.cuda.mem_get_info(0)
    if free < (config.memory_cap_gib+config.spare_gib)*1024**3:
        raise RuntimeError('GPU memory gate failed: cap plus spare VRAM unavailable')
    torch.cuda.set_per_process_memory_fraction(config.memory_cap_gib*1024**3/total, 0)
    torch.cuda.reset_peak_memory_stats(0)
    model_path = Path(config.model_path)
    if not model_path.is_dir():
        raise ValueError('model_path must be an existing local checkpoint directory')
    files = _model_tree_manifest(model_path)
    model_digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    module = create_memory_module(tokenizer, config.upstream_path, device='cuda:0', chunk_size=config.chunk_size,
                                  max_new_tokens=config.max_new_tokens, num_generations=config.num_generations)
    safe_config = asdict(config)
    safe_config['credentials_path'] = 'secret file supplied' if config.credentials_path else 'environment'
    manifest = {'evidence_class':'reduced-scale' if training else 'reduced-scale-evaluation',
                'method':'MemFactory recurrent memory + LoRA GRPO', 'config':safe_config,
                'resources_before':snapshot, 'model_files':files, 'model_content_sha256':model_digest,
                'input_sha256':_sha256(config.input_path), 'input_path':config.input_path,
                'upstream':{k:v for k,v in module.provenance.items() if k != 'template'},
                'implementation_sha256':{p.name:_sha256(p) for p in [Path(__file__),Path(__file__).with_name('factory_upstream.py')]},
                'software':{'python':platform.python_version(),'torch':torch.__version__,
                            'transformers':transformers.__version__,'peft':peft.__version__},
                'decoder':{'thinking':False,'chunk_tokens':config.chunk_size,'max_new_tokens':config.max_new_tokens,
                           'training_sampling':{'temperature':1.,'top_p':1.,'top_k':0},'evaluation_sampling':'greedy'},
                'training_objective':'upstream token PPO clipping, completion-normalized; final shared-reader F1 credit propagated to each memory transition',
                'deviations':['LoRA instead of full-parameter updates','shared DeepSeek reader instead of local final answer',
                              '512-token recurrent chunks and 256-token memory output cap','at most 16 effective updates and 64 groups',
                              'fresh full base reload from disk validates each saved LoRA adapter checkpoint']}
    manifest_path = output/('manifest_resume.json' if (output/'manifest.json').exists() else 'manifest.json')
    _write_json(manifest_path, manifest)
    base = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, torch_dtype=torch.bfloat16,
                                              attn_implementation='sdpa', low_cpu_mem_usage=True).to('cuda:0')
    if base.config.model_type != 'qwen3':
        raise ValueError('Expected the approved Qwen3 local checkpoint')
    adapter = Path(config.resume_from)/'adapter' if config.resume_from else (Path(config.adapter_path) if config.adapter_path else None)
    if adapter:
        model = PeftModel.from_pretrained(base, adapter, is_trainable=training)
        manifest['loaded_adapter'] = {'path':str(adapter), 'files':{p.name:_sha256(p) for p in sorted(adapter.iterdir()) if p.is_file()}}
        _write_json(manifest_path, manifest)
    elif training:
        model = get_peft_model(base, LoraConfig(r=config.lora_rank, lora_alpha=config.lora_alpha,lora_dropout=0,
                                              target_modules=['q_proj','k_proj','v_proj','o_proj'],task_type='CAUSAL_LM'))
    else:
        model = base
    if training:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.eval()
    return model, tokenizer, module, manifest


def train_main(config: FactoryConfig | dict):
    """Train toward a total effective-step target; resume includes smoke steps."""
    config = FactoryConfig.from_dict(config) if isinstance(config,dict) else config
    rows = _read_rows(config, training=True)
    if not config.budget_dir:
        raise ValueError('budget_dir is required for shared-reader reward')
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output/'training_state.json').exists() and not config.resume_from:
        raise ValueError('Existing training checkpoint requires an explicit resume_from')
    started = time.monotonic()
    from .budget import Gateway
    from .data import score_answer
    from .methods import reader_messages
    gateway = Gateway(Path(config.budget_dir), credentials_path=Path(config.credentials_path) if config.credentials_path else None, limit_cny=45)
    model, tokenizer, module, manifest = _runtime(config, training=True)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=config.learning_rate, weight_decay=0.)
    state = {'effective_steps':0,'attempted_groups':0,'input_sha256':manifest['input_sha256'],
             'model_content_sha256':manifest['model_content_sha256'],
             'training_fingerprint':training_fingerprint(config),'records':[]}
    if config.resume_from:
        previous = Path(config.resume_from)
        state = json.loads((previous/'training_state.json').read_text())
        if state['input_sha256'] != manifest['input_sha256'] or state['model_content_sha256'] != manifest['model_content_sha256']:
            raise ValueError('Resume input or base checkpoint differs from the saved run')
        if state.get('training_fingerprint') != training_fingerprint(config):
            raise ValueError('Resume changes frozen training semantics')
        if not json.loads((previous/'reload_check.json').read_text())['passed']:
            raise ValueError('Resume requires a passed save/reload gate')
        optimizer.load_state_dict(torch.load(previous/'optimizer.pt',map_location='cuda:0'))
        rng = torch.load(previous/'rng.pt',map_location='cpu')
        torch.set_rng_state(rng['torch']); random.setstate(rng['python'])
        if rng['cuda']:
            torch.cuda.set_rng_state_all(rng['cuda'])
    ordered = list(rows)
    random.Random(config.seed).shuffle(ordered)
    probe_ids = tokenizer.encode('Memory checkpoint reload verification.', add_special_tokens=False)
    try:
        while state['effective_steps'] < config.max_steps and state['attempted_groups'] < config.max_groups:
            group_index = state['attempted_groups']
            row = ordered[group_index % len(ordered)]
            public = {key:row[key] for key in ['case_id','question','context']}
            group_started = time.monotonic()
            model.eval()
            rollouts = module.compress_batch(model, [public]*config.num_generations, sample=True)
            rewards, api_records = [], []
            for candidate, rollout in enumerate(rollouts):
                response = gateway.chat(reader_messages(row['question'], rollout.memory),
                                        purpose=f'memfactory-train:{row["case_id"]}:group{group_index}:candidate{candidate}',max_tokens=128,json_mode=False)
                rewards.append(float(score_answer(response['text'], row['answer'], row['category'])))
                api_records.append({**response['record'], 'cached':response.get('cached',False)})
            update = update_group(model, optimizer, [rollout.transitions for rollout in rollouts], rewards,
                                  device='cuda:0', beta=config.beta, clip_eps=config.clip_eps)
            state['attempted_groups'] += 1
            state['effective_steps'] += int(update['effective_update'])
            record = {'group_index':group_index,'case_id':row['case_id'],'category':row['category'],
                      'rewards':rewards,'reward_mean':sum(rewards)/len(rewards),'reward_std':float(torch.tensor(rewards).std()),
                      **update,'effective_steps':state['effective_steps'], 'elapsed_seconds':time.monotonic()-group_started,
                      'local_prompt_tokens':sum(r.prompt_tokens for r in rollouts),'local_completion_tokens':sum(r.generated_tokens for r in rollouts),
                      'recurrent_completions':sum(len(r.transitions) for r in rollouts),
                      'length_limited_completions':sum(r.truncated_chunks for r in rollouts),'api_records':api_records}
            state['records'].append(record)
            with (output/'training_steps.jsonl').open('a',encoding='utf-8') as handle:
                handle.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
            _write_json(output/'progress.json', {key:value for key,value in state.items() if key != 'records'})
            print(json.dumps({key:record[key] for key in ['group_index','case_id','rewards','effective_update','effective_steps','skip_reason']},ensure_ascii=False),flush=True)
            if update['effective_update']:
                probe_ids = rollouts[0].transitions[-1].prompt_ids
                save_checkpoint(model, optimizer, output, state, probe_ids, device='cuda:0',base_model_path=config.model_path)
        check = save_checkpoint(model, optimizer, output, state, probe_ids, device='cuda:0',base_model_path=config.model_path)
        tokenizer.save_pretrained(output/'tokenizer')
        total_completions = sum(record['recurrent_completions'] for record in state['records'])
        summary = {'status':'target_reached' if state['effective_steps'] >= config.max_steps else 'group_limit_reached',
                   'effective_steps':state['effective_steps'],'attempted_groups':state['attempted_groups'],
                   'zero_variance_groups':sum(record.get('skip_reason')=='zero_reward_variance' for record in state['records']),
                   'reward_variance_groups':sum(record['reward_std'] >= 1e-6 for record in state['records']),
                   'elapsed_seconds_this_process':time.monotonic()-started,'reload_check':check,
                   'peak_vram_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_vram_reserved_bytes':torch.cuda.max_memory_reserved(),
                   'length_limited_completion_rate':sum(record['length_limited_completions'] for record in state['records'])/max(1,total_completions),
                   'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
                   'adapter_path':str(output/'adapter'),'api_ledger':str(Path(config.budget_dir)),
                   'budget_limit_cny_shared':45,'resumed_from':config.resume_from}
        _write_json(output/'summary.json',summary)
        return summary
    except Exception as exc:
        # API ledger retains retry/budget details; avoid duplicating credentials or
        # provider exception payloads into training logs.
        _write_json(output/'failure.json',{'exception_type':type(exc).__name__,
                    'effective_steps':state['effective_steps'],'attempted_groups':state['attempted_groups'],
                    'elapsed_seconds':time.monotonic()-started})
        raise


def infer_main(config: FactoryConfig | dict):
    config = FactoryConfig.from_dict(config) if isinstance(config,dict) else config
    rows = _read_rows(config, training=False)
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    path = output/'memories.jsonl'
    existing = []
    previous = None
    if path.exists():
        existing = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        ids = [row['case_id'] for row in existing]
        if ids != [row['case_id'] for row in rows[:len(ids)]]:
            raise ValueError('Inference resume requires an exact ordered prefix without duplicates')
        previous = json.loads((output/'manifest.json').read_text())
        old_config = previous['config']
        for key in ['model_path','model_id','model_revision','adapter_path','chunk_size','max_new_tokens','batch_size','seed']:
            if old_config[key] != getattr(config,key):
                raise ValueError(f'Inference resume changes frozen configuration: {key}')
        if previous['input_sha256'] != _sha256(config.input_path):
            raise ValueError('Inference input changed during resume')
    started = time.monotonic()
    model, tokenizer, module, manifest = _runtime(config, training=False)
    if previous is not None:
        if previous['model_content_sha256'] != manifest['model_content_sha256'] or previous.get('loaded_adapter') != manifest.get('loaded_adapter'):
            raise ValueError('Inference resume base or adapter contents changed')
    try:
        with path.open('a',encoding='utf-8') as handle:
            for offset in range(len(existing), len(rows), config.batch_size):
                batch = rows[offset:offset+config.batch_size]
                batch_started = time.monotonic()
                results = module.compress_batch(model,batch,sample=False)
                batch_elapsed = time.monotonic()-batch_started
                for row, result in zip(batch, results):
                    record = {'case_id':row['case_id'],'memory':result.memory,'finish_reason':result.finish_reason,
                              'token_usage':{'source_context_tokens':result.input_tokens,'prompt_tokens':result.prompt_tokens,
                                             'completion_tokens':result.generated_tokens,'recurrent_completions':len(result.transitions),
                                             'length_limited_completions':result.truncated_chunks},
                              'batch_seconds':batch_elapsed,'batch_size':len(batch),'amortized_generation_seconds':batch_elapsed/len(batch)}
                    handle.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
                    existing.append(record)
                handle.flush()
                print(json.dumps({'generated':len(existing),'total':len(rows),'batch_seconds':batch_elapsed}),flush=True)
        summary = {'status':'complete','cases':len(existing),'elapsed_seconds_this_process':time.monotonic()-started,
                   'model_id':config.model_id,'adapter_path':config.adapter_path,
                   'peak_vram_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_vram_reserved_bytes':torch.cuda.max_memory_reserved(),
                   'length_limited_completion_rate':sum(r['token_usage']['length_limited_completions'] for r in existing)/max(1,sum(r['token_usage']['recurrent_completions'] for r in existing)),
                   'final_memory_length_limited_cases':sum(r['finish_reason']=='length' for r in existing),
                   'output_path':str(path),'output_sha256':_sha256(path)}
        _write_json(output/'summary.json',summary)
        return summary
    except Exception as exc:
        _write_json(output/'failure.json',{'exception_type':type(exc).__name__,'completed_cases':len(existing),
                    'elapsed_seconds':time.monotonic()-started})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['train','infer'])
    parser.add_argument('--config',type=Path,required=True)
    args = parser.parse_args(argv)
    config = FactoryConfig.from_dict(json.loads(args.config.read_text(encoding='utf-8')))
    result = train_main(config) if args.mode == 'train' else infer_main(config)
    print(json.dumps(result,ensure_ascii=False,allow_nan=False),flush=True)


if __name__ == '__main__':
    main()
