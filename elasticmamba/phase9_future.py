"""Differentiate several future tasks through one native Mamba2 history."""

import argparse
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .phase7_cache import Cache, cached_forward


def _gather_suffix(model, tokens, positions, cache=None, *, bases=None):
    # The inherited gather indexes [batch, time]. A [position, batch]
    # index broadcasts against its batch index, then we restore batch first.
    logits, state = cached_forward(model, tokens, cache, positions=positions.T, bases=bases)
    return logits.transpose(0, 1), state


def _broadcast_cache(cache, futures, detach):
    def broadcast(tensor):
        tensor = tensor.detach() if detach else tensor
        if tensor.shape[0] == 1:
            return tensor.expand(futures, *tensor.shape[1:])
        return tensor.repeat_interleave(futures, dim=0)

    return [Cache(broadcast(layer.conv), broadcast(layer.state)) for layer in cache]


def _fork_sequence(model, prefix, suffixes, positions, bases, detach):
    _, history = cached_forward(model, prefix, bases=bases)
    batch, futures, length = suffixes.shape
    logits, final = _gather_suffix(
        model, suffixes.reshape(batch * futures, length), positions.flatten(0, 1),
        _broadcast_cache(history, futures, detach), bases=bases)
    return logits.unflatten(0, (batch, futures)), history, final


def fork_sequence_scores(model, prefix, suffixes, positions, *, bases=None, mask=None, detach=False):
    """Return [documents, futures, target positions, vocabulary] logits.

    Prefix is [documents, history length]. Suffixes are [documents,
    futures, suffix length] and right padded. Positions are relative to each
    suffix. Masked positions are mapped to zero and must be ignored by the loss.
    A batch must have equal true prefix lengths, since prefix padding is causal.
    """
    if prefix.ndim != 2 or suffixes.ndim != 3 or positions.ndim != 3:
        raise ValueError("expected prefix [B,H], suffixes [B,F,T], positions [B,F,K]")
    if prefix.shape[0] != suffixes.shape[0] or suffixes.shape[:2] != positions.shape[:2]:
        raise ValueError("prefix, suffix, and positions disagree on grouping")
    if mask is not None:
        if mask.shape != positions.shape:
            raise ValueError("target mask and positions disagree")
        positions = positions.masked_fill(~mask, 0)
    logits, _, _ = _fork_sequence(model, prefix, suffixes, positions, bases, detach)
    return logits


def future_losses(logits, teacher_logits, targets, mask):
    """Return one token-mean CE and teacher KL for each document and future."""
    student = logits.log_softmax(-1)
    teacher = teacher_logits.detach().log_softmax(-1)
    target_index = targets.masked_fill(~mask, 0).unsqueeze(-1)
    ce = -student.gather(-1, target_index).squeeze(-1)
    kl = F.kl_div(student, teacher, log_target=True, reduction="none").sum(-1)
    denominator = mask.sum(-1).clamp_min(1)
    return ((ce * mask).sum(-1) / denominator, (kl * mask).sum(-1) / denominator)


def robust_future_kd(losses, temperature=.5, weights=None):
    """Smooth worst-future KL, averaged over documents.

    Weights may contain positive target counts with the same shape as losses.
    They are normalized within each document.
    """
    if losses.ndim != 2 or losses.shape[-1] < 2 or temperature <= 0:
        raise ValueError("expected [documents, futures] and a positive temperature")
    scaled = losses / temperature
    if weights is None:
        mixed = torch.logsumexp(scaled, -1) - math.log(losses.shape[-1])
    else:
        if weights.shape != losses.shape:
            raise ValueError("weights and future losses disagree")
        log_weights = weights.to(losses).log()
        mixed = torch.logsumexp(scaled + log_weights, -1) - torch.logsumexp(log_weights, -1)
    return temperature * mixed.mean()


def _fixture(tokenizer, device):
    text = (
        "The morning shift placed the brass lantern beside the west gate. "
        "A note on the dock named Harper as the inspector. The green ferry "
        "was late, and its rope was tied to a stone bollard. Before noon "
        "someone moved the spare lantern to the dry storeroom behind the "
        "office. Rain began just as the inspector set out for the harbor."
    )
    futures = (
        ("\nQuestion: Who was the inspector?\nAnswer:", " Harper"),
        ("\nContinue the account:", " They walked carefully in the rain."),
        ("\nQuote the phrase naming the lantern's original location:", " beside the west gate"),
    )
    tokens = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
    prefix = torch.tensor([tokens(text)], device=device)
    input_rows, pos_rows, label_rows = [], [], []
    for query, target in futures:
        cue, answer = tokens(query), tokens(target)
        input_rows.append(cue + answer[:-1])
        pos_rows.append(list(range(len(cue) - 1, len(cue) + len(answer) - 1)))
        label_rows.append(answer)
    suffix_lengths = [len(row) for row in input_rows]
    answer_lengths = [len(row) for row in label_rows]
    suffix, target = max(suffix_lengths), max(answer_lengths)

    def padded(rows, width, fill):
        return torch.tensor([[row + [fill] * (width - len(row)) for row in rows]], device=device)

    mask = torch.arange(target, device=device)[None, None, :] < torch.tensor(answer_lengths, device=device)[None, :, None]
    return (prefix, padded(input_rows, suffix, 0), padded(pos_rows, target, -1),
            padded(label_rows, target, -1), mask, suffix_lengths, answer_lengths)


def _gradient_metrics(first, second):
    error2, reference2, max_abs, close = 0., 0., 0., True
    for a, b in zip(first, second):
        a, b = a.detach().cpu(), b.detach().cpu()
        delta = a.double() - b.double()
        error2 += delta.square().sum().item()
        reference2 += b.double().square().sum().item()
        max_abs = max(max_abs, delta.abs().max().item())
        close = close and bool(torch.allclose(a, b, atol=.002, rtol=.0002))
    return {"max_abs": max_abs, "relative_l2": math.sqrt(error2 / (reference2 or 1.)), "allclose": close}


def _diagnostic(model, full, data, device):
    from .checkpoint_gate import fp32_distance, passes
    from .phase7_native import sync

    prefix, suffixes, positions, targets, mask, suffix_lengths, answer_lengths = data
    _, futures, length = suffixes.shape
    positions = positions.masked_fill(~mask, 0)
    token_weights = mask.sum(-1)
    normalized = token_weights / token_weights.sum(-1, keepdim=True)
    full_sequence = torch.cat((prefix.expand(futures, -1), suffixes.reshape(futures, length)), dim=1)
    whole_positions = positions[0] + prefix.shape[-1]
    with torch.no_grad():
        reference_teacher = full(full_sequence, positions=whole_positions).unsqueeze(0)

    parameters = tuple(model.parameters())

    def independent():
        return model(full_sequence, positions=whole_positions).unsqueeze(0)

    def shared(detach=False):
        return fork_sequence_scores(model, prefix, suffixes, positions, detach=detach)

    def run(forward, robust=False):
        sync(device)
        start = time.perf_counter()
        logits = forward()
        ce, kl = future_losses(logits, reference_teacher, targets, mask)
        term = robust_future_kd(kl, weights=token_weights) if robust else (kl * normalized).sum(-1).mean()
        total = .75 * (ce * normalized).sum(-1).mean() + .25 * term
        grads = torch.autograd.grad(total, parameters)
        sync(device)
        row = {"loss": float(total.detach()), "ce_per_future": ce.detach().cpu().tolist()[0],
               "kl_per_future": kl.detach().cpu().tolist()[0], "loss_and_grad_s": time.perf_counter() - start}
        return logits.detach(), grads, row

    plain, ordinary_grad, ordinary = run(independent)
    fork, fork_grad, mean_objective = run(shared)
    detached, detached_grad, detach_control = run(lambda: shared(detach=True))
    _, robust_grad, robust = run(shared, robust=True)
    lr = .001
    independent_update = tuple(p.detach().add(g, alpha=-lr) for p, g in zip(parameters, ordinary_grad))
    fork_update = tuple(p.detach().add(g, alpha=-lr) for p, g in zip(parameters, fork_grad))
    with torch.no_grad():
        _, _, branched_final = _fork_sequence(model, prefix, suffixes, positions, None, False)
        _, whole_final = cached_forward(model, full_sequence)
        conv_delta = _gradient_metrics((x.conv for x in branched_final), (x.conv for x in whole_final))
        ssm_delta = _gradient_metrics((x.state for x in branched_final), (x.state for x in whole_final))
        reordered = fork_sequence_scores(model, prefix, suffixes.flip(1), positions.flip(1)).flip(1)
        _, history = cached_forward(model, prefix)
        before = [(x.conv._version, x.state._version) for x in history]
        _, contaminated = _gather_suffix(model, suffixes[:, 0], positions[:, 0], history)
        isolated, _ = _gather_suffix(model, suffixes[:, 1], positions[:, 1], history)
        leaked, _ = _gather_suffix(model, suffixes[:, 1], positions[:, 1], contaminated)
        unchanged = before == [(x.conv._version, x.state._version) for x in history]
        other_prefix = prefix.flip(-1)
        batched = fork_sequence_scores(model, torch.cat((prefix, other_prefix)),
                                      suffixes.expand(2, -1, -1), positions.expand(2, -1, -1))
        separate = torch.cat((fork, fork_sequence_scores(model, other_prefix, suffixes, positions)))

    example = torch.tensor([[.03, .25, .90]], requires_grad=True, device=device)
    derivative, = torch.autograd.grad(robust_future_kd(example, weights=token_weights), example)
    analytic = torch.softmax(example.detach() / .5 + token_weights.log(), dim=-1)

    def distance(a, b):
        return fp32_distance(a[mask].cpu(), b[mask].cpu())

    metrics = {
        "full_vs_shared_logits": distance(plain, fork),
        "full_vs_shared_adapter_gradients": _gradient_metrics(fork_grad, ordinary_grad),
        "full_vs_shared_one_sgd_weight_update": _gradient_metrics(fork_update, independent_update),
        "full_vs_shared_conv_cache": conv_delta,
        "full_vs_shared_ssm_cache": ssm_delta,
        "reordered_vs_original_logits": distance(reordered, fork),
        "batched_vs_separate_documents_logits": fp32_distance(
            batched[mask.expand(2, -1, -1)].cpu(), separate[mask.expand(2, -1, -1)].cpu()),
        "detach_control_logits": distance(detached, fork),
        "detach_control_gradients": _gradient_metrics(detached_grad, fork_grad),
        "wrong_history_control_logits": fp32_distance(leaked[mask[:, 1]].cpu(), isolated[mask[:, 1]].cpu()),
        "robust_objective_gradients": _gradient_metrics(robust_grad, fork_grad),
        "robust_analytic_derivative": fp32_distance(derivative.cpu(), analytic.cpu()),
        "robust_vs_mean_analytic_derivative": fp32_distance(derivative.cpu(), normalized.cpu()),
    }
    return {
        "dtype": str(model.embedding.dtype),
        "state_rank": model.layers[0].rank, "layers": len(model.layers),
        "history_tokens": prefix.shape[-1], "suffix_tokens": suffix_lengths,
        "target_tokens": answer_lengths, "full_forward_input_positions": full_sequence.numel(),
        "shared_forward_input_positions": prefix.numel() + suffixes.numel(),
        "prefix_conv_bytes": sum(x.conv.nbytes for x in history),
        "prefix_ssm_bytes": sum(x.state.nbytes for x in history),
        "trainable": sum(x.numel() for x in parameters), "history_inputs_unchanged": unchanged,
        "independent": ordinary, "shared": mean_objective, "detached": detach_control,
        "robust": robust, "metrics": metrics,
        "equivalence_pass": unchanged and all(passes(v) for k, v in metrics.items()
                                               if k.startswith(("full_vs_shared", "reordered", "batched_vs_separate"))),
        "controls_pass": passes(metrics["detach_control_logits"])
                         and not passes(metrics["detach_control_gradients"])
                         and not passes(metrics["wrong_history_control_logits"])
                         and passes(metrics["robust_analytic_derivative"])
                         and not passes(metrics["robust_vs_mean_analytic_derivative"]),
    }


def main():
    from tokenizers import Tokenizer

    from .phase5_evaluation import emit
    from .phase5_reference import ReferenceMamba, checkpoint
    from .phase7_native import adapt
    from .phase7_native_language import sha256
    from .phase8_native import order_for

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "tokenizer", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    order = parser.add_mutually_exclusive_group(required=True)
    order.add_argument("--ghost", type=Path)
    order.add_argument("--bass-order", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    weights, count = checkpoint(args.model, args.device)
    full = ReferenceMamba(weights, count)
    student = ReferenceMamba(weights, count, [order[:112] for order in order_for(args.ghost, args.bass_order)])
    adapt(student)
    result = _diagnostic(student, full, _fixture(tokenizer, args.device), args.device)
    result.update({"model": args.model.name, "device": args.device, "torch": str(torch.__version__),
                   "model_sha256": sha256(args.model / "pytorch_model.bin"),
                   "tokenizer_sha256": sha256(args.tokenizer),
                   "order_sha256": sha256(args.ghost or args.bass_order)})
    emit(args.output, result)
    if not result["equivalence_pass"] or not result["controls_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
