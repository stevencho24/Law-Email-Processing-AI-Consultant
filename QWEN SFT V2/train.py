"""Local Qwen3.5-9B QLoRA runner with exact field masks and resumable checkpoints."""
import argparse
from collections import Counter
import gc
from hashlib import sha256
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import threading
import time
import traceback

CACHE = Path('/home/stvch/.cache/law_email_processing')
for directory in (CACHE / 'qlora_9k_probe/deps', CACHE / 'qwen_sft_v2/deps'):
    sys.path.insert(0, str(directory))
for key, value in {'PYTORCH_ALLOC_CONF': 'expandable_segments:True', 'HF_HUB_OFFLINE': '1',
                   'TRANSFORMERS_OFFLINE': '1', 'WANDB_DISABLED': 'true', 'DO_NOT_TRACK': '1'}.items():
    os.environ.setdefault(key, value)

import torch


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.chmod(0o600)
    temporary.replace(path)


def gpu():
    values = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used,memory.total,temperature.gpu,utilization.gpu',
        '--format=csv,noheader,nounits'], text=True).strip().splitlines()[0]
    return dict(zip(('used_mib', 'total_mib', 'temperature_c', 'utilization_percent'), map(int, values.split(','))))


def load_rows(data_dir):
    snapshot = read(data_dir / 'dataset_snapshot.json')
    result = {}
    for split in ('train', 'validation'):
        path = data_dir / (split + '.jsonl')
        if digest(path) != snapshot['dataset_sha256'][path.name]:
            raise ValueError('Dataset checksum mismatch: ' + str(path))
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        for row in rows:
            n = len(row['input_ids'])
            if n != len(row['labels']) or n != len(row['attention_mask']) or n != row['combined_tokens']:
                raise ValueError('Sequence/mask length mismatch: ' + row['id'])
            if row['input_tokens'] > 8192 or row['input_tokens'] < 1:
                raise ValueError('Input-only budget violation: ' + row['id'])
            if any(x != -100 for x in row['labels'][:row['input_tokens']]):
                raise ValueError('Prompt tokens received loss: ' + row['id'])
            if any(label != -100 and label != token for label, token in zip(row['labels'], row['input_ids'])):
                raise ValueError('Labels differ from actual target tokens: ' + row['id'])
            if row['purpose'] != ('training' if split == 'train' else 'evaluation_only'):
                raise ValueError('Fold-purpose mismatch')
            if row['category'] not in ('01', '02', '03', '04', '06', '07', '10'):
                raise ValueError('Excluded category')
            row['_supervised'] = sum(x != -100 for x in row['labels'][1:])
            if not row['_supervised']:
                raise ValueError('No supervised tokens: ' + row['id'])
        if len(rows) != snapshot['counts'][split]:
            raise ValueError('Dataset count mismatch')
        result[split] = rows
    if {r['id'] for r in result['train']} & {r['id'] for r in result['validation']}:
        raise ValueError('Training/validation IDs overlap')
    return result, snapshot


def causal_loss(model, row, device):
    """Project only positions predicting supervised labels, including exact causal shift."""
    ids = torch.tensor([row['input_ids']], dtype=torch.long, device=device)
    labels = torch.tensor(row['labels'], dtype=torch.long, device=device)
    mask = labels[1:] != -100
    positions = mask.nonzero(as_tuple=False).flatten()
    targets = labels[1:][mask]
    if not len(targets):
        raise ValueError('No supervised causal targets')
    output = model(input_ids=ids,
        attention_mask=torch.tensor([row['attention_mask']], dtype=torch.long, device=device),
        use_cache=False, logits_to_keep=positions)
    if output.logits.shape[:2] != (1, len(targets)):
        raise ValueError('Target-only logits shape mismatch')
    loss = torch.nn.functional.cross_entropy(output.logits.reshape(-1, output.logits.shape[-1]).float(),
        targets, reduction='sum')
    if not torch.isfinite(loss):
        raise RuntimeError('Nonfinite loss')
    return loss, len(targets)


def training_group(rows, state, size, seed, shuffle=True):
    if state['next_row'] >= len(rows):
        state['epoch'] += 1
        state['next_row'] = 0
    order = list(rows)
    if shuffle:
        random.Random(seed + state['epoch']).shuffle(order)
    return order[state['next_row']:state['next_row'] + size]


def evaluate(model, rows, device, writer, step, label='validation'):
    model.eval()
    total, tokens = 0., 0
    with torch.no_grad():
        for i, row in enumerate(rows, 1):
            loss, count = causal_loss(model, row, device)
            total += float(loss); tokens += count
            if i % 10 == 0:
                print('EVAL', label, step, i, '/', len(rows), 'running_loss', total / tokens, flush=True)
            del loss
    result = total / tokens
    writer.add_scalar('validation/loss', result, step)
    writer.add_scalar('validation/supervised_tokens', tokens, step)
    writer.flush()
    return result


def load_model(model_dir, resume=None):
    from peft import LoraConfig, get_peft_model, PeftModel
    from transformers import BitsAndBytesConfig, Qwen3_5ForConditionalGeneration
    model = Qwen3_5ForConditionalGeneration.from_pretrained(str(model_dir), local_files_only=True,
        trust_remote_code=False, device_map={'': 0}, dtype=torch.bfloat16, attn_implementation='sdpa',
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16))
    model.config.use_cache = False
    model.config.text_config.use_cache = False
    model.requires_grad_(False)
    for module in model.modules():
        if 'norm' in type(module).__name__.lower():
            module.float()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    if resume:
        model = PeftModel.from_pretrained(model, str(resume / 'adapter'), is_trainable=True, local_files_only=True)
    else:
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.,
            target_modules='all-linear', bias='none', task_type='CAUSAL_LM'))
    if {str(p.device) for p in model.parameters()} != {'cuda:0'}:
        raise ValueError('CPU/offloaded parameters are not permitted in this test')
    if any(p.requires_grad and 'lora_' not in name for name, p in model.named_parameters()):
        raise ValueError('Frozen base parameter became trainable')
    return model


def checkpoint(output, model, optimizer, scheduler, state, config):
    folder = output / f'checkpoint-{state["global_step"]:06d}'
    temporary = output / (folder.name + '.building')
    if folder.exists() or temporary.exists():
        raise ValueError('Checkpoint already exists: ' + str(folder))
    temporary.mkdir(mode=0o700)
    model.save_pretrained(temporary / 'adapter', safe_serialization=True, save_embedding_layers=False)
    torch.save({'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
        'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state()}, temporary / 'optimizer.pt')
    (temporary / 'optimizer.pt').chmod(0o600)
    save(temporary / 'state.json', {'state': state, 'configuration': config})
    hashes = {str(p.relative_to(temporary)): digest(p) for p in temporary.rglob('*') if p.is_file()}
    save(temporary / 'checksums.json', hashes)
    temporary.rename(folder)
    save(output / 'latest.json', {'checkpoint': folder.name, 'step': state['global_step']})
    if state['last_validation_loss'] == state['best_validation_loss']:
        save(output / 'best.json', {'checkpoint': folder.name, 'step': state['global_step'], 'loss': state['best_validation_loss']})
    return str(folder)


def restore(folder, optimizer, scheduler):
    if any(digest(folder / name) != value for name, value in read(folder / 'checksums.json').items()):
        raise ValueError('Checkpoint checksum mismatch')
    tensors = torch.load(folder / 'optimizer.pt', map_location='cpu', weights_only=True)
    optimizer.load_state_dict(tensors['optimizer'])
    scheduler.load_state_dict(tensors['scheduler'])
    torch.set_rng_state(tensors['torch_rng'])
    torch.cuda.set_rng_state(tensors['cuda_rng'])
    return read(folder / 'state.json')


def run(args):
    from bitsandbytes.optim import AdamW8bit
    from torch.utils.tensorboard import SummaryWriter
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    rows, snapshot = load_rows(args.data_dir)
    field_eval = tokenizer = metric_contract = None
    if args.field_metrics:
        import evaluation as field_eval
        from transformers import AutoTokenizer
        if args.evaluation_contract is None:
            raise ValueError('--evaluation-contract is required with --field-metrics')
        metric_contract = read(args.evaluation_contract)
        if metric_contract['dataset_sha256'] != snapshot['dataset_sha256']:
            raise ValueError('Field metric contract does not match frozen data')
        for split in rows.values():
            for row in split:
                fields = metric_contract['examples'][row['id']]['scored_fields']
                records = json.loads(row['messages'][-1]['content'])['records']
                if len(fields) != len(records) or any(set(f) - set(r) for f, r in zip(fields, records)):
                    raise ValueError('Field metric supervision does not match target')
        tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
    before = gpu()
    if before['used_mib'] > 512 or before['utilization_percent'] > 5:
        raise RuntimeError('GPU is busy; existing jobs will not be stopped: ' + str(before))
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.manual_seed(args.seed)
    torch.cuda.set_per_process_memory_fraction(.94)
    torch.cuda.reset_peak_memory_stats()
    selection = sorted(rows['train'], key=lambda r: (-r['combined_tokens'], r['id']))[:2]
    selection += [r for r in rows['train'] if r['id'] in args.smoke_include_id and r['id'] not in {x['id'] for x in selection}]
    if args.smoke and set(args.smoke_include_id) - {r['id'] for r in rows['train']}:
        raise ValueError('Unknown smoke inclusion ID')
    train = selection if args.smoke else rows['train']
    accumulation = 1 if args.smoke else args.gradient_accumulation
    max_steps = args.max_steps or (2 if args.smoke else math.ceil(len(train) / accumulation) * args.epochs)
    if args.smoke and max_steps > len(train):
        raise ValueError('Smoke selection exhausted; include another smoke ID')
    configuration = {'model': 'Qwen/Qwen3.5-9B', 'revision': 'c202236235762e1c871ad0ccb60c8ee5ba337b9a',
        'model_dir': str(args.model_dir), 'dataset_snapshot_sha256': digest(args.data_dir / 'dataset_snapshot.json'),
        'data_files_sha256': snapshot['dataset_sha256'], 'mode': 'smoke' if args.smoke else 'full',
        'seed': args.seed, 'learning_rate': args.learning_rate, 'weight_decay': 0.,
        'gradient_accumulation': accumulation, 'microbatch_size': 1, 'lora_rank': 16,
        'lora_alpha': 32, 'lora_dropout': 0., 'target_modules': 'all-linear',
        'quantization': 'NF4/double quantization', 'compute_dtype': 'BF16; norms/adapters FP32',
        'gradient_checkpointing': True, 'target_only_logits': True, 'cpu_offload': False,
        'loss': 'Token-weighted cross entropy on original labels != -100; prompt and field masks unchanged',
        'smoke_train_ids': [r['id'] for r in train] if args.smoke else None,
        'full_scheduler_steps': None if args.smoke else max_steps,
        'field_metrics': {'contract_sha256': digest(args.evaluation_contract),
            'code_sha256': digest(Path(__file__).with_name('evaluation.py')),
            'max_new_tokens': args.generation_max_new_tokens,
            'schedule': 'validation baseline and each epoch; training at final step'} if args.field_metrics else None,
        'script_sha256': digest(__file__), 'packages': {p: importlib.metadata.version(p)
            for p in ('torch', 'transformers', 'peft', 'bitsandbytes', 'fla-core', 'tensorboard')}}
    if args.resume:
        prior = read(args.resume / 'state.json')['configuration']
        if prior != configuration:
            raise ValueError('Resume configuration or data differs from checkpoint')
    elif (output / 'run_configuration.json').exists():
        raise ValueError('Run directory already exists; choose a fresh output or resume its checkpoint')
    source_snapshot = output / 'runner.py'
    if source_snapshot.exists():
        if digest(source_snapshot) != configuration['script_sha256']:
            raise ValueError('Run source snapshot differs; use its original runner.py for resume')
    else:
        source_snapshot.write_bytes(Path(__file__).read_bytes())
        source_snapshot.chmod(0o600)
    if args.field_metrics:
        evaluation_snapshot = output / 'evaluation.py'
        evaluation_source = Path(__file__).with_name('evaluation.py').read_bytes()
        if evaluation_snapshot.exists() and evaluation_snapshot.read_bytes() != evaluation_source:
            raise ValueError('Evaluation source snapshot differs')
        evaluation_snapshot.write_bytes(evaluation_source)
        evaluation_snapshot.chmod(0o600)
    save(output / 'run_configuration.json', configuration)
    stop, samples = threading.Event(), []
    def monitor():
        while not stop.is_set():
            try: samples.append(gpu())
            except Exception: pass
            stop.wait(.5)
    watcher = threading.Thread(target=monitor, daemon=True); watcher.start()
    writer = SummaryWriter(str(output / 'tensorboard'), flush_secs=2)
    charts = {'Loss': {'Training and validation': ['Multiline', ['train/loss', 'validation/loss']]}}
    if args.field_metrics:
        charts['Validation fields'] = {category: ['Multiline',
            [f'validation_fields/{category}/{metric}' for metric in ('precision', 'recall', 'f1')]]
            for category in sorted({r['category'] for r in rows['validation']})}
    writer.add_custom_scalars(charts)
    def generated(split, step):
        return field_eval.generate_metrics(model, rows[split], tokenizer, metric_contract,
            output / 'generated_predictions', writer, step, split, args.generation_max_new_tokens, save)
    report = {'status': 'starting', 'mode': configuration['mode'], 'gpu_before': before, 'steps': [],
        'validation_backpropagation': False, 'email_content_logged': False, 'started_at': time.time(),
        'resume_from': str(args.resume) if args.resume else None}
    started = time.monotonic(); model = optimizer = scheduler = trainable = loss = None
    state = {'global_step': 0, 'epoch': 0, 'next_row': 0, 'seen_train_rows': 0,
             'best_validation_loss': None, 'last_validation_loss': None}
    try:
        print('LOAD_MODEL', flush=True)
        model = load_model(args.model_dir, args.resume)
        trainable = [p for p in model.parameters() if p.requires_grad]
        report['trainable_parameters'] = sum(p.numel() for p in trainable)
        vocab = model.config.text_config.vocab_size
        if max(max(r['input_ids']) for values in rows.values() for r in values) >= vocab:
            raise ValueError('Tokenizer IDs exceed model vocabulary')
        optimizer = AdamW8bit(trainable, lr=args.learning_rate, weight_decay=0.)
        warmup = 0 if args.smoke else max(1, math.ceil(max_steps * .05))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=(lambda step: 1.) if args.smoke else
            (lambda step: step / max(1, warmup) if step < warmup else max(0., (max_steps-step) / max(1, max_steps-warmup))))
        if args.resume:
            restored = restore(args.resume, optimizer, scheduler)
            state = restored['state']
            measured = evaluate(model, rows['validation'], 'cuda', writer, state['global_step'], 'resume_check')
            report['resume_validation_loss_delta'] = abs(measured - state['last_validation_loss'])
            if report['resume_validation_loss_delta'] > 1e-4:
                raise RuntimeError('Cold-resume validation loss differs from saved checkpoint')
            report['optimizer_resume_verified'] = True
            if args.field_metrics and (state['next_row'] == len(train) or state['global_step'] == max_steps):
                report['resumed_field_metrics'] = generated('validation', state['global_step'])
        else:
            baseline = evaluate(model, rows['validation'], 'cuda', writer, 0, 'untuned_baseline')
            state.update(best_validation_loss=baseline, last_validation_loss=baseline)
            report['untuned_validation_loss'] = baseline
            print('BASELINE_VALIDATION', baseline, flush=True)
            if args.field_metrics:
                report['untuned_field_metrics'] = generated('validation', 0)
        while state['global_step'] < max_steps:
            group = training_group(train, state, accumulation, args.seed, shuffle=not args.smoke)
            if not args.smoke and state['epoch'] >= args.epochs:
                break
            if not group:
                raise ValueError('Smoke selection exhausted; include another smoke ID')
            if gpu()['temperature_c'] >= 85:
                raise RuntimeError('Temperature guard')
            model.train(); optimizer.zero_grad(set_to_none=True)
            denominator = sum(r['_supervised'] for r in group)
            total_loss, begin = 0., time.monotonic()
            for row in group:
                print('TRAIN_FORWARD', state['global_step'] + 1, row['id'], row['combined_tokens'], flush=True)
                loss, count = causal_loss(model, row, 'cuda')
                total_loss += float(loss.detach())
                (loss / denominator).backward(); loss = None
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.)
            if not torch.isfinite(grad_norm) or grad_norm <= 0:
                raise RuntimeError('Invalid/nonfinite adapter gradient')
            learning_rate = optimizer.param_groups[0]['lr']
            optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
            state['global_step'] += 1; state['next_row'] += len(group); state['seen_train_rows'] += len(group)
            torch.cuda.synchronize()
            event = {'step': state['global_step'], 'train_loss': total_loss / denominator,
                'gradient_norm': float(grad_norm), 'learning_rate': learning_rate,
                'train_examples': len(group), 'supervised_tokens': denominator,
                'seconds': time.monotonic() - begin, 'gpu': gpu()}
            for tag, value in [('train/loss', event['train_loss']), ('train/learning_rate', learning_rate),
                               ('train/gradient_norm', float(grad_norm)), ('system/vram_used_mib', event['gpu']['used_mib'])]:
                writer.add_scalar(tag, value, state['global_step'])
            if args.smoke or state['global_step'] % args.eval_every == 0 or state['next_row'] == len(train) or state['global_step'] == max_steps:
                value = evaluate(model, rows['validation'], 'cuda', writer, state['global_step'])
                state['last_validation_loss'] = value
                if value < state['best_validation_loss']:
                    state['best_validation_loss'] = value
                event['validation_loss'] = value
                event['checkpoint'] = checkpoint(output, model, optimizer, scheduler, state, configuration)
            if args.field_metrics and (state['next_row'] == len(train) or state['global_step'] == max_steps):
                event['field_metrics'] = generated('validation', state['global_step'])
            writer.flush(); report['steps'].append(event)
            print('STEP_COMPLETE', json.dumps(event), flush=True)
            save(output / ('resume_report.json' if args.resume else 'report.json'), {**report, 'state': state})
        if args.field_metrics and state['global_step'] == max_steps:
            report['final_train_field_metrics'] = generated('train', state['global_step'])
        report['status'] = 'smoke_passed' if args.smoke else 'completed'
    except BaseException as error:
        report.update(status='cuda_out_of_memory' if isinstance(error, torch.OutOfMemoryError) else 'failed',
            error=type(error).__name__ + ': ' + str(error))
        traceback.print_exc()
    finally:
        report.update(state=state, elapsed_seconds=time.monotonic() - started,
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
        loss = optimizer = scheduler = model = trainable = None
        gc.collect(); torch.cuda.empty_cache()
        stop.set(); watcher.join(timeout=2)
        report.update(peak_device_used_mib=max((s['used_mib'] for s in samples), default=before['used_mib']),
            peak_temperature_c=max((s['temperature_c'] for s in samples), default=before['temperature_c']))
        writer.close()
        save(output / ('resume_report.json' if args.resume else 'report.json'), report)
        print('RESULT', json.dumps(report), flush=True)
    return report['status'] in ('smoke_passed', 'completed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, default=CACHE / 'qlora_9k_probe/model')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--smoke-include-id', action='append', default=[])
    parser.add_argument('--max-steps', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--gradient-accumulation', type=int, default=4)
    parser.add_argument('--learning-rate', type=float, default=2e-5)
    parser.add_argument('--eval-every', type=int, default=10)
    parser.add_argument('--field-metrics', action='store_true')
    parser.add_argument('--evaluation-contract', type=Path)
    parser.add_argument('--generation-max-new-tokens', type=int, default=1024)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.gradient_accumulation < 1 or args.eval_every < 1:
        parser.error('epochs, accumulation and eval interval must be positive')
    raise SystemExit(0 if run(args) else 1)
