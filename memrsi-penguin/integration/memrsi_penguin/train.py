"""Reduced-scale MemRSI warmup SFT on an existing Qwen3 causal LM.

This is not the Qwen3.5-9B paper trainer or SC-GRPO. Complete official targets
are retained; overlong examples are excluded explicitly, never truncated.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from .provenance import append_json, manifest, now, sha256, write_json
from .upstream import audit_upstream, load_memory_manager


def format_prompt(prompt, tokenizer, prompt_format):
    if prompt_format == 'chat':
        return tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return prompt


def encode_example(row, tokenizer, max_length, prompt_format='raw'):
    prompt = tokenizer.encode(format_prompt(row['prompt'], tokenizer, prompt_format), add_special_tokens=False)
    target = tokenizer.encode(row['completion'], add_special_tokens=False) + [tokenizer.eos_token_id]
    if len(prompt) + len(target) > max_length:
        raise ValueError('Training example overflow; transaction targets are never truncated')
    return {'input_ids': torch.tensor([prompt + target], dtype=torch.long),
            'completion_length': len(target), 'prompt_length': len(prompt)}


def completion_loss(tail_logits, completion_ids):
    # Last C+1 positions start at the final prompt token, which predicts target[0].
    return F.cross_entropy(tail_logits[:, :-1].float().reshape(-1, tail_logits.size(-1)),
                           completion_ids.reshape(-1))


def audit_generation_sources(completion, known_ids):
    try:
        actions = json.loads(completion)['actions']
        source_ids, missing = [], 0
        for action in actions:
            if action['operation'] in ('ADD', 'UPDATE'):
                ids = action['memory']['metadata']['source_dialogue_ids']
                if not isinstance(ids, list) or any(not isinstance(i, str) for i in ids):
                    raise ValueError('Invalid source IDs')
                missing += int(not ids)
                source_ids.extend(ids)
        unknown = sorted(set(source_ids)-set(known_ids))
        return {'grounded': not unknown and missing == 0, 'unknown_source_ids': unknown,
                'missing_source_actions': missing, 'source_ids': source_ids}
    except (ValueError, TypeError, KeyError):
        return {'grounded': False, 'unknown_source_ids': [], 'parseable': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', type=Path, default=Path('memrsi-penguin/upstream/MemRSI'))
    parser.add_argument('--model-path', type=Path, default=Path('/gemini/code/AgenticRL/model/Qwen/Qwen3-1.7B'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', type=int, choices=(2, 3), default=2)
    parser.add_argument('--steps', type=int, default=1)
    parser.add_argument('--max-length', type=int, default=12288)
    parser.add_argument('--max-gpu-gib', type=float, default=20)
    parser.add_argument('--cpu-threads', type=int, default=4)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--init-adapter', type=Path)
    parser.add_argument('--prompt-format', choices=('raw', 'chat'), default='chat')
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(args.gpu):
        raise SystemExit('Set CUDA_VISIBLE_DEVICES to the single authorized --gpu before launching')
    if args.steps < 1 or args.max_length < 2 or not 0 < args.max_gpu_gib <= 24:
        raise SystemExit('Require positive steps/length and max-gpu-gib in (0, 24]')
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    info = manifest(args.upstream, {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    info['evidence_class'] = 'reduced-scale'
    info['deviations'] = ['Qwen3-1.7B replaces paper Qwen3.5-9B',
        'length-filtered official warmup SFT training rows; complete prompt and completion preserved',
        'single GPU, LoRA r=8/alpha=16, short optimizer budget; no SC-GRPO or recursive policy evolution',
        'Python 3.11, torch 2.1.2+cu121, Transformers 4.51.3 instead of paper stack',
        'completion-tail logits produce the same masked completion objective with lower memory']
    info['deviations'].append('prompt_format=' + args.prompt_format + '; chat uses Qwen3 template with thinking disabled in both training and inference')
    info['resource_snapshot']['allocation'] = {'gpu_devices': [args.gpu], 'max_gpu_gib': args.max_gpu_gib,
        'cpu_threads': args.cpu_threads, 'loader_workers': 0}
    write_json(output/'manifest.json', info)
    summary = {'status': 'running', 'evidence_class': 'reduced-scale', 'start_time': now()}
    try:
        info['source_audit'] = audit_upstream(args.upstream)
        torch.set_num_threads(args.cpu_threads)
        torch.manual_seed(args.seed)
        torch.cuda.set_device(0)
        free, total = torch.cuda.mem_get_info()
        if free < (args.max_gpu_gib + 2) * 1024**3:
            raise RuntimeError('GPU memory gate failed: configured budget plus 2 GiB reserve unavailable')
        torch.cuda.set_per_process_memory_fraction(args.max_gpu_gib * 1024**3 / total, 0)
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
        source = args.upstream/'benchmark/sft_data/sft_qwen2vl7b_gemini_train6_caption_only_v1/train.jsonl'
        rows = [json.loads(line) for line in source.read_text().splitlines()]
        mm = load_memory_manager(args.upstream)
        encoded, indices, excluded = [], [], []
        for i, row in enumerate(rows):
            if not mm.parse_manager_batch_strict(row['completion']).valid:
                raise ValueError('Invalid canonical SFT transaction at row ' + str(i))
            try:
                encoded.append(encode_example(row, tokenizer, args.max_length, args.prompt_format))
                indices.append(i)
            except ValueError:
                excluded.append(i)
        if not encoded:
            raise ValueError('No full training examples fit the selected length')
        model_files = {p.name: {'size': p.stat().st_size, 'sha256': sha256(p)}
                       for p in args.model_path.iterdir()
                       if p.suffix in {'.safetensors', '.json'} and p.is_file()}
        info.update(model={'id': 'Qwen/Qwen3-1.7B', 'path': str(args.model_path),
            'revision': 'local content-addressed snapshot; upstream revision not recorded in local download',
            'files': model_files}, dataset={'file': str(source), 'sha256': sha256(source),
            'included_row_indices': indices, 'excluded_overlength_row_indices': excluded,
            'total_rows': len(rows), 'selected_rows': len(encoded), 'split': 'official warmup train'},
            lora={'rank': 8, 'alpha': 16, 'dropout': 0,
                  'targets': ['q_proj', 'k_proj', 'v_proj', 'o_proj']})
        write_json(output/'manifest.json', info)
        base = AutoModelForCausalLM.from_pretrained(args.model_path, local_files_only=True,
            torch_dtype=torch.bfloat16, attn_implementation='sdpa', low_cpu_mem_usage=True).to('cuda')
        base.config.use_cache = False
        if args.init_adapter:
            model = PeftModel.from_pretrained(base, args.init_adapter, is_trainable=True)
        else:
            model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0,
                target_modules=['q_proj','k_proj','v_proj','o_proj'], task_type=TaskType.CAUSAL_LM))
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0)
        summary['trainable_parameters'] = sum(p.numel() for p in params)
        before = [p.detach().cpu().clone() for p in params]
        model.train()
        torch.cuda.reset_peak_memory_stats()
        for step in range(args.steps):
            item = encoded[step % len(encoded)]
            ids = item['input_ids'].to('cuda')
            count = item['completion_length']
            optimizer.zero_grad(set_to_none=True)
            tick = time.monotonic()
            logits = model(input_ids=ids, use_cache=False, logits_to_keep=count+1).logits
            loss = completion_loss(logits, ids[:, -count:])
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if not torch.isfinite(norm):
                raise RuntimeError('Non-finite gradient norm')
            optimizer.step()
            torch.cuda.synchronize()
            row = {'step': step+1, 'source_row': indices[step % len(encoded)], 'loss': loss.item(),
                   'grad_norm': norm.item(), 'seconds': time.monotonic()-tick,
                   'sequence_length': ids.shape[1], 'completion_tokens': count,
                   'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                   'peak_reserved_bytes': torch.cuda.max_memory_reserved()}
            append_json(output/'training_steps.jsonl', row)
            print(json.dumps(row), flush=True)
            del logits, loss, ids
        changed = sum(not torch.equal(old, new.detach().cpu()) for old, new in zip(before, params))
        if not changed:
            raise RuntimeError('Optimizer failed to change any LoRA parameter')
        adapter = output/'adapter'
        model.save_pretrained(adapter, safe_serialization=True)
        tokenizer.save_pretrained(adapter)
        torch.save({'optimizer': optimizer.state_dict(), 'steps': args.steps,
                    'rng_state': torch.get_rng_state(), 'cuda_rng_state': torch.cuda.get_rng_state()},
                   output/'training_state.pt')
        model.eval()
        probe_ids = torch.tensor([[tokenizer.bos_token_id or tokenizer.eos_token_id, 100, 200]], device='cuda')
        with torch.no_grad():
            expected = model(input_ids=probe_ids, logits_to_keep=1).logits.float().cpu()
        del optimizer, model, base, params
        gc.collect()
        torch.cuda.empty_cache()
        reloaded_base = AutoModelForCausalLM.from_pretrained(args.model_path, local_files_only=True,
            torch_dtype=torch.bfloat16, attn_implementation='sdpa', low_cpu_mem_usage=True).to('cuda')
        reloaded = PeftModel.from_pretrained(reloaded_base, adapter).eval()
        with torch.no_grad():
            actual = reloaded(input_ids=probe_ids, logits_to_keep=1).logits.float().cpu()
        reload_error = float((expected-actual).abs().max())
        if not torch.allclose(expected, actual, atol=.02, rtol=.005):
            raise RuntimeError('Reload logits do not match saved adapter')
        # Validate a full canonical manager transaction after reload; this is an ability
        # diagnostic, not a requirement that a short optimizer smoke already learns it.
        prompt = mm.build_manager_prompt([{'text': 'Alice moved to Paris on 2026-12-01.',
            'dialogue_id':'D1:1', 'timestamp':'2026-12-01'}], [], max_text_chars=4000)
        prompt = format_prompt(prompt, tokenizer, args.prompt_format)
        model_input = tokenizer(prompt, return_tensors='pt').to('cuda')
        reloaded.config.use_cache = True
        with torch.no_grad():
            generated = reloaded.generate(**model_input, do_sample=False, temperature=None, top_p=None, top_k=None, max_new_tokens=1024,
                eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id)
        completion = tokenizer.decode(generated[0,model_input['input_ids'].shape[1]:], skip_special_tokens=True)
        generated_batch = mm.parse_manager_batch_strict(completion, 0)
        source_audit = audit_generation_sources(completion, {'D1:1'})
        write_json(output/'reload_generation.json', {'completion':completion, 'strict_valid':generated_batch.valid,
            'provenance_audit': source_audit,
            'parse_error':generated_batch.parse_error, 'new_tokens':generated.shape[1]-model_input['input_ids'].shape[1],
            'prompt_sha256': __import__('hashlib').sha256(prompt.encode()).hexdigest()})
        gate_passed = generated_batch.valid and source_audit['grounded']
        summary.update(status='completed' if gate_passed else 'completed_with_failed_generation_gate', optimizer_steps=args.steps, changed_lora_tensors=changed,
            selected_examples=len(encoded), reload_max_abs_logit_error=reload_error,
            generated_transaction_valid=generated_batch.valid,
            generated_provenance_grounded=source_audit['grounded'],
            peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            adapter_files={p.name:{'size':p.stat().st_size,'sha256':sha256(p)} for p in adapter.iterdir() if p.is_file()})
    except BaseException as exc:
        summary.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        summary.update(end_time=now(), runtime_seconds=time.monotonic()-start)
        write_json(output/'summary_final.json',summary)


if __name__ == '__main__':
    main()
