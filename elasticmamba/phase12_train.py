"""Frozen Phase12 matched training, wider-row baselines and time-budget snapshots."""
import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from .phase10_native import Models
from .phase5_evaluation import emit
from .phase7_native import sync
from .phase7_native_language import sha256
from .phase9_eval import read_fixture
from .phase9_native import Schedule, pack


def train(models, args, fixture, history, tok, layout):
    torch.manual_seed(args.seed)
    model, bases = models.build(layout, train=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    sampler = Schedule(fixture, history['language_train'], tok, args.seed, args.pad)
    counts, curve = Counter(), []
    schedule = hashlib.sha256()
    teacher_s = 0.
    sync(args.device)
    torch.cuda.reset_peak_memory_stats() if args.device == 'cuda' else None
    started = time.perf_counter()
    reference = args.output / f'B-native96-{args.seed}-2732-training.json'
    budget = json.loads(reference.read_text())['wall_s'] if reference.exists() and layout != 'native96' else None
    budget_saved = False
    tag = f'B-{layout}-{args.seed}'

    def save(step, label=None):
        path = args.output / f'{tag}-{label or step}.pt'
        if path.exists():
            raise FileExistsError(path)
        torch.save({k: v.detach().cpu() for k, v in model.named_parameters()}, path)
        emit(path.with_name(path.stem+'-training.json'), {
            'recipe': 'B', 'layout': layout, 'seed': args.seed, 'step': step,
            'counts': dict(counts), 'teacher_s': teacher_s,
            'wall_s': time.perf_counter()-started,
            'trainable_parameters': sum(v.numel() for v in model.parameters()),
            'peak_training_bytes': torch.cuda.max_memory_allocated() if args.device == 'cuda' else None,
            'curve': curve, 'schedule_sha256': schedule.hexdigest(),
            'checkpoint_sha256': sha256(path), 'time_budget_reference_s': budget,
            'time_budget_note': 'process wall including teacher/CPU/contention; not exclusive GPU compute',
        })

    for step in range(1, args.steps+1):
        tasks, width = sampler.sample('B', step)
        ids, pos, labels, valid = pack(tasks, width, args.device)
        for item in tasks:
            counts[item.label] += len(item.target)
            counts['actual_input_tokens'] += len(item.history)+len(item.suffix)+len(item.target)-1
        counts['supervised'] += sum(len(item.target) for item in tasks)
        counts['padded_teacher_tokens'] += ids.numel()
        counts['teacher_forwards'] += 1
        schedule.update(repr(tasks).encode())
        sync(args.device)
        tick = time.perf_counter()
        with torch.no_grad():
            teacher = models.teacher(ids, positions=pos).log_softmax(-1)
        sync(args.device)
        teacher_s += time.perf_counter()-tick
        logits = model(ids, positions=pos, bases=bases)
        ce = F.cross_entropy(logits[valid], labels[valid])
        kl = F.kl_div(logits.log_softmax(-1), teacher, reduction='none', log_target=True).sum(-1)
        loss = .75*ce + .25*kl[valid].mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step % 128 == 0 or step == args.steps:
            curve.append([step, float(loss.detach())])
            print(tag, step, curve[-1][-1], flush=True)
        del teacher, logits, ce, kl, loss
        sync(args.device)
        if budget is not None and not budget_saved and time.perf_counter()-started >= budget:
            save(step, 'native-time-budget')
            budget_saved = True
        if step in (84, 680, 1366, args.steps):
            save(step)
    if budget is not None and not budget_saved:
        emit(args.output / f'{tag}-time-budget-not-reached.json', {
            'status': 'UNTESTED: fixed target budget ended before native process-wall budget',
            'reference_s': budget, 'last_step': args.steps,
        })
    del model, bases, optimizer
    gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'basis', 'tokenizer', 'fixture', 'history', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    for key in ('order', 'plans', 'ghost'):
        parser.add_argument('--'+key, type=Path)
    parser.add_argument('--seed', type=int, default=12101)
    parser.add_argument('--steps', type=int, default=2732)
    parser.add_argument('--pad', type=int, default=288)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--layouts', nargs='+', default=['native96','bass96','full96','bass96e128','full128'])
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)
    models = Models(args)
    tok = Tokenizer.from_file(str(args.tokenizer))
    for layout in args.layouts:
        train(models, args, read_fixture(args.fixture), read_fixture(args.history), tok, layout)


if __name__ == '__main__':
    main()
