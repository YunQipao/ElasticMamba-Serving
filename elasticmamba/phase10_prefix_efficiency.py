"""Same-objective CUDA probe of history recomputation versus state branching."""
import argparse
import gc
from pathlib import Path
import statistics
import time

import torch
from torch.nn import functional as F

from .phase5_evaluation import emit
from .phase9_eval import read_fixture
from .phase9_future import fork_sequence_scores
from .phase10_native import Models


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
        teacher = models.teacher(ids, positions=(history.shape[-1] + positions).flatten(0, 1)).float()
        teacher = teacher.unflatten(0, (batch, branches)).log_softmax(-1)
    torch.cuda.synchronize()
    teacher_s = time.perf_counter() - teacher_start

    def step():
        optimizer.zero_grad(set_to_none=True)
        if mode == "shared_history":
            output = fork_sequence_scores(model, history, suffix, positions)
        else:
            output = model(ids, positions=(history.shape[-1] + positions).flatten(0, 1)).unflatten(0, (batch, branches))
        ce = F.cross_entropy(output.flatten(0, 2), target.flatten())
        kd = F.kl_div(output.log_softmax(-1), teacher, log_target=True, reduction="none").sum(-1).mean()
        loss = .75 * ce + .25 * kd
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        return float(loss.detach())

    warmup_loss = step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times, losses = [], []
    for _ in range(3):
        start = time.perf_counter()
        losses.append(step())
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    result = {"teacher_s_cached_once": teacher_s, "update_s": times, "median_update_s": statistics.median(times),
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
              "warmup_loss": warmup_loss, "losses": losses}
    return result, [v.detach().cpu() for v in model.parameters()]


def attempt(models, data, mode):
    try:
        return trial(models, *data, mode)
    except torch.cuda.OutOfMemoryError:
        return {"oom": True}, None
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
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    old = read_fixture(args.history)
    models = Models(args)
    results = []
    for length in (256, 1024):
        for branches in (2, 4, 8, 16):
            for batch in ((1, 2, 4) if length == 1024 else (1,)):
                row = {"history": length, "branches": branches, "documents_per_batch": batch,
                       "effective_futures_per_batch": batch * branches}
                try:
                    data = examples(old, length, batch, branches)
                except ValueError as error:
                    results.append({**row, "untested": str(error)})
                    emit(args.output, results)
                    continue
                modes = ("independent", "shared_history")
                first, a = attempt(models, data, modes[0])
                second, b = attempt(models, data, modes[1])
                if a is not None and b is not None:
                    row["max_weight_diff"] = max(float((x-y).abs().max()) for x, y in zip(a, b))
                    row["optimizer_update_close"] = all(torch.allclose(x, y, atol=.002, rtol=.0002) for x, y in zip(a, b))
                    row["max_loss_diff"] = max(abs(x-y) for x,y in zip(first["losses"], second["losses"]))
                row.update(zip(modes, (first, second)))
                results.append(row)
                emit(args.output, results)
                del a, b


if __name__ == "__main__":
    main()
