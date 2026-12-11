"""Same-objective CUDA probe of history recomputation versus state branching."""
import argparse
import gc
from pathlib import Path
import statistics
import subprocess
import time

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .phase5_evaluation import emit
from .phase9_eval import read_fixture
from .phase9_future import fork_sequence_scores
from .phase9_future import _gradient_metrics
from .phase10_native import Models
from .phase5_reference import rms


def checkpointed_forward(model, ids, positions):
    """Checkpoint each residual block, preserving the ordinary fixed-rank objective."""
    hidden = model.embedding[ids]
    for layer in model.layers:
        def block(value, current=layer):
            return value + current(value)
        hidden = checkpoint(block, hidden, use_reentrant=False)
    hidden = rms(hidden, model.final_gamma)
    index = torch.arange(len(hidden), device=ids.device)
    if positions.ndim == 2:
        index = index[:, None]
    return F.linear(hidden[index, positions], model.embedding)


def context_count():
    row = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
                         capture_output=True, text=True, timeout=8)
    return len(row.stdout.splitlines()) if row.returncode == 0 else None


def examples(old, length, batch, branches):
    eligible = [row for row in old["language_train"] if len(row) >= length + 40 * branches]
    if len(eligible) < batch:
        raise ValueError("not enough independent long training documents")
    history = torch.tensor([row[:length] for row in eligible[:batch]], device="cuda")
    future = torch.tensor([[row[length+40*i:length+40*i+40] for i in range(branches)]
                           for row in eligible[:batch]], device="cuda")
    return history, future[..., :-1], future[..., -4:]


def trial(models, history, suffix, target, mode):
    model, _ = models.build("native96", train=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    batch, branches, _ = suffix.shape
    positions = (suffix.shape[-1] - 4 + torch.arange(4, device="cuda")).expand(batch, branches, -1)
    # Exactly the same positions, including equal loss weight on every future.
    ids = torch.cat((history[:, None].expand(-1, branches, -1), suffix), dim=-1).flatten(0, 1)
    teacher_start = time.perf_counter()
    with torch.no_grad():
        teacher = torch.stack([models.teacher(ids.view(batch, branches, -1)[:, i],
                               positions=history.shape[-1] + positions[:, i]).float().log_softmax(-1)
                               for i in range(branches)], dim=1)
    torch.cuda.synchronize()
    teacher_s = time.perf_counter() - teacher_start
    first_gradients = None

    def record_gradients():
        nonlocal first_gradients
        if first_gradients is None:
            first_gradients = [p.grad.detach().cpu().clone() if p.grad is not None else torch.zeros_like(p, device='cpu')
                               for p in model.parameters()]

    def step():
        optimizer.zero_grad(set_to_none=True)
        if mode in ("gradient_accumulation", "checkpoint_accumulation"):
            total = 0.
            for i in range(branches):
                current_ids = ids.view(batch, branches, -1)[:, i]
                current_positions = history.shape[-1] + positions[:, i]
                output = (checkpointed_forward(model, current_ids, current_positions)
                          if mode == 'checkpoint_accumulation' else model(current_ids, positions=current_positions))
                ce = F.cross_entropy(output.flatten(0, 1), target[:, i].flatten())
                kd = F.kl_div(output.log_softmax(-1), teacher[:, i], log_target=True,
                              reduction="none").sum(-1).mean()
                loss = (.75 * ce + .25 * kd) / branches
                loss.backward()
                total += float(loss.detach())
            record_gradients()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            return total
        if mode == "checkpoint":
            output = checkpoint(lambda x: model(x, positions=(history.shape[-1] + positions).flatten(0, 1)),
                                ids, use_reentrant=False).unflatten(0, (batch, branches))
        elif mode == 'layer_checkpoint':
            output = checkpointed_forward(model, ids, (history.shape[-1] + positions).flatten(0, 1)).unflatten(0, (batch, branches))
        elif mode == "shared_history":
            output = fork_sequence_scores(model, history, suffix, positions)
        else:
            output = model(ids, positions=(history.shape[-1] + positions).flatten(0, 1)).unflatten(0, (batch, branches))
        ce = F.cross_entropy(output.flatten(0, 2), target.flatten())
        kd = F.kl_div(output.log_softmax(-1), teacher, log_target=True, reduction="none").sum(-1).mean()
        loss = .75 * ce + .25 * kd
        loss.backward()
        record_gradients()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        return float(loss.detach())

    warmup_loss = step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before_contexts = context_count()
    times, losses = [], []
    for _ in range(3):
        start = time.perf_counter()
        losses.append(step())
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    result = {"teacher_s_cached_once": teacher_s, "update_s": times, "median_update_s": statistics.median(times),
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
              "warmup_loss": warmup_loss, "losses": losses}
    after_contexts = context_count()
    result['cuda_contexts_before_after_timed_updates'] = [before_contexts, after_contexts]
    result['no_contention_at_boundaries'] = before_contexts == after_contexts == 1
    return result, [v.detach().cpu() for v in model.parameters()], first_gradients


def attempt(models, data, mode):
    try:
        return trial(models, *data, mode)
    except torch.cuda.OutOfMemoryError:
        return {"oom": True, "cuda_contexts_on_oom": context_count()}, None, None
    finally:
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "basis", "history", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("ghost", "order", "plans"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--history-lengths", nargs='+', type=int, default=(256, 1024, 2048))
    parser.add_argument("--branches", nargs='+', type=int, default=(2, 4, 8, 16))
    parser.add_argument('--modes', nargs='+',
                        choices=('gradient_accumulation', 'shared_history', 'checkpoint', 'independent',
                                 'layer_checkpoint', 'checkpoint_accumulation'),
                        default=('gradient_accumulation', 'shared_history', 'checkpoint', 'independent'))
    args = parser.parse_args()
    if args.modes[0] != 'gradient_accumulation' or len(set(args.modes)) != len(args.modes):
        parser.error('use gradient_accumulation first as the reference and do not repeat modes')
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    old = read_fixture(args.history)
    models = Models(args)
    results = []
    for length in args.history_lengths:
        for branches in args.branches:
            row = {"history": length, "branches": branches, "documents_per_batch": 1}
            data = examples(old, length, 1, branches)
            reference = None
            reference_gradients = None
            for mode in args.modes:
                result, params, gradients = attempt(models, data, mode)
                if params is not None:
                    if reference is None:
                        reference = params
                        reference_gradients = gradients
                    result['first_unclipped_gradient_comparison'] = _gradient_metrics(gradients, reference_gradients)
                    result["max_parameter_diff_to_accumulation"] = max(float((a-b).abs().max())
                                                                       for a,b in zip(params, reference))
                    result["optimizer_update_close"] = all(torch.allclose(a,b,atol=.002,rtol=.0002)
                                                           for a,b in zip(params, reference))
                row[mode] = result
                results.append({**row, "last_mode": mode})
                emit(args.output, results)
                del params, gradients
            del reference
            del reference_gradients


if __name__ == "__main__":
    main()
