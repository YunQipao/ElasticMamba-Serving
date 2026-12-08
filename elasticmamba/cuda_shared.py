"""A shared prefix view implementation for fixed-tier Mamba2 requests."""
import torch
from torch import nn
from torch.nn import functional as F

from .cuda_screen import build_native
from .reference import Order


class SegmentedProjection(nn.Module):
    """Project separate contiguous families from views of one reordered weight."""

    def __init__(self, storage, slices):
        super().__init__()
        self.segments = nn.ParameterList([nn.Parameter(storage[sl], requires_grad=False) for sl in slices])

    def forward(self, x):
        output = torch.cat([F.linear(x, w) for w in self.segments], dim=-1)
        width = output.size(-1)
        if width % 8:
            output = F.pad(output, (0, -width % 8))[..., :width]
        return output


def build_shared(reordered_full, source, target):
    """Share the large matrices and park small compact Conv weights per tier."""
    identity = Order((tuple(range(source.heads)),), (tuple(range(source.state_dim)),))
    variant = build_native(reordered_full, source, target,
                           [identity] * len(reordered_full.backbone.layers))
    variant.backbone.embedding = reordered_full.backbone.embedding
    variant.backbone.norm_f = reordered_full.backbone.norm_f
    variant.lm_head = reordered_full.lm_head
    width, dim = source.width, source.state_dim
    narrow, rank = target.width, target.state_dim
    slices = [slice(0, narrow), slice(width, width + narrow),
              slice(2*width, 2*width + rank), slice(2*width + dim, 2*width + dim + rank),
              slice(2*width + 2*dim, 2*width + 2*dim + target.heads)]
    for block, full in zip(variant.backbone.layers, reordered_full.backbone.layers):
        block.norm = full.norm
        m, f = block.mixer, full.mixer
        m.in_proj = SegmentedProjection(f.in_proj.weight, slices)
        m.out_proj.weight = nn.Parameter(f.out_proj.weight[:, :narrow], requires_grad=False)
        m.norm.weight = nn.Parameter(f.norm.weight[:narrow], requires_grad=False)
        for key in ("A_log", "D", "dt_bias"):
            setattr(m, key, nn.Parameter(getattr(f, key)[:target.heads], requires_grad=False))
    return variant


def unique_weight_bytes(*models):
    sizes = {}
    for model in models:
        for p in model.parameters():
            storage = p.untyped_storage()
            sizes[storage.data_ptr()] = storage.nbytes()
    return sum(sizes.values())
