"""Global residual-coordinate change and physical Mamba2 width slicing."""
import copy

import torch
from torch import nn
from torch.nn import functional as F


class TiedFinalNorm(nn.Module):
    """RMS followed by the projected final scale. Its matrix is charged at runtime."""

    def __init__(self, projected_gamma, eps):
        super().__init__()
        self.register_buffer("matrix", projected_gamma.contiguous())
        self.eps = eps

    @property
    def weight(self):
        return self.matrix

    def forward(self, x):
        return F.rms_norm(x, (self.matrix.shape[0],), eps=self.eps) @ self.matrix


def reassigned(module, value, name="weight"):
    setattr(module, name, nn.Parameter(value.contiguous()))


def slice_residual(base, q, *, tied, diagonal=False, bad_final=False, offline_fp64=False):
    """Weights use row-vector hidden convention. The inner SSM is unchanged."""
    model = copy.deepcopy(base)
    orig_dtype = q.dtype
    if offline_fp64:
        q = q.double()

    def rotated(x):
        return x.to(q.dtype)

    def store(module, value, name="weight"):
        reassigned(module, value.to(orig_dtype), name)
    old_width, new_width = q.shape
    scale = (old_width / new_width) ** .5
    backbone = model.backbone
    embedding = rotated(base.backbone.embedding.weight)
    store(backbone.embedding,embedding @ q)
    backbone.embedding.embedding_dim = new_width
    model.lm_head.in_features = new_width
    for dst, src in zip(backbone.layers, base.backbone.layers, strict=True):
        gamma = rotated(src.norm.weight)
        scale_norm = dst.norm
        scale_norm.eps *= scale ** 2
        store(scale_norm, torch.ones(new_width, device=q.device, dtype=q.dtype))
        inp = src.mixer.in_proj
        out = src.mixer.out_proj
        store(dst.mixer.in_proj, (rotated(inp.weight) * gamma) @ q * scale)
        dst.mixer.in_proj.in_features = new_width
        store(dst.mixer.out_proj, q.T @ rotated(out.weight))
        dst.mixer.out_proj.out_features = new_width
        if out.bias is not None:
            store(dst.mixer.out_proj, q.T @ rotated(out.bias), "bias")
    gamma = rotated(base.backbone.norm_f.weight)
    eps = base.backbone.norm_f.eps * scale ** 2
    if tied:
        model.lm_head.weight = backbone.embedding.weight
        matrix = q.T @ (q * gamma[:, None]) * scale
        if diagonal or bad_final:
            backbone.norm_f.eps = eps
            store(backbone.norm_f, matrix.diag())
        else:
            backbone.fused_add_norm = False
            backbone.norm_f = TiedFinalNorm(matrix.to(orig_dtype), eps)
    else:
        backbone.norm_f.eps = eps
        store(backbone.norm_f, torch.ones(new_width, device=q.device, dtype=q.dtype))
        store(model.lm_head, (rotated(base.lm_head.weight) * gamma) @ q * scale)
    return model


def residual_bases(model, docs):
    width = model.backbone.embedding.embedding_dim
    gram = torch.zeros(width, width, device="cuda", dtype=torch.float64)
    magnitude = torch.zeros(width, device="cuda", dtype=torch.float64)

    def accumulate(module, args, kwargs):
        x = args[0].detach()
        if len(args) > 1 and args[1] is not None:
            x = x + args[1]
        values = x.flatten(0, -2).double()
        gram.add_(values.T @ values)
        magnitude.add_(values.abs().sum(0))

    hooks = [block.register_forward_pre_hook(accumulate, with_kwargs=True) for block in model.backbone.layers]
    try:
        for _, tokens in docs:
            model(tokens.cuda()[None], num_last_tokens=1)
    finally:
        for hook in hooks:
            hook.remove()
    return torch.linalg.eigh(gram)[1].flip(1).float(), torch.argsort(magnitude, descending=True)
