"""FP32 reference for grouped Mamba2 without the optional parallel MLP."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Layout:
    heads: int
    head_dim: int
    groups: int
    state_dim: int

    def __post_init__(self):
        dims = (self.heads, self.head_dim, self.groups, self.state_dim)
        if any(type(dim) is not int or dim < 1 for dim in dims):
            raise ValueError("layout dimensions must be positive integers")
        if self.heads % self.groups:
            raise ValueError("each group must own the same number of heads")

    @property
    def width(self):
        return self.heads * self.head_dim

    @property
    def bc_width(self):
        return self.groups * self.state_dim


@dataclass(frozen=True)
class Order:
    """One order for all tiers. Each group owns its own contiguous prefix."""
    heads: tuple
    coordinates: tuple

    def indices(self, source, target):
        if (source.groups, source.head_dim) != (target.groups, target.head_dim):
            raise ValueError("prefix preserves group and head dimensions")
        if target.heads > source.heads or target.state_dim > source.state_dim:
            raise ValueError("target exceeds source")
        per_group = source.heads // source.groups
        keep = target.heads // target.groups
        if len(self.heads) != source.groups or len(self.coordinates) != source.groups:
            raise ValueError("expected one order per group")
        head_indices, state_indices = [], []
        for group, (heads, coordinates) in enumerate(zip(self.heads, self.coordinates)):
            if sorted(heads) != list(range(per_group)):
                raise ValueError("invalid within-group head permutation")
            if sorted(coordinates) != list(range(source.state_dim)):
                raise ValueError("invalid within-group state permutation")
            head_indices.extend(group * per_group + h for h in heads[:keep])
            state_indices.extend(group * source.state_dim + k for k in coordinates[:target.state_dim])
        return np.array(head_indices), np.array(state_indices)


def order_from_scores(head_scores, state_scores):
    """Stable descending order from independently calibrated group-wise scores."""
    def order(scores):
        scores = np.asarray(scores)
        if scores.ndim != 2 or not np.all(np.isfinite(scores)):
            raise ValueError("expected finite scores in [group, unit] order")
        return tuple(tuple(row) for row in np.argsort(-scores.astype(np.float64), axis=1, kind="stable"))
    return Order(order(head_scores), order(state_scores))


@dataclass(frozen=True)
class Weights:
    input_proj: np.ndarray
    conv: np.ndarray
    conv_bias: np.ndarray
    log_a: np.ndarray
    dt_bias: np.ndarray
    skip: np.ndarray
    norm: np.ndarray
    output_proj: np.ndarray
    gate_first: bool = True
    norm_groups: int = 1


def silu(x):
    return x * np.exp(-np.logaddexp(0., -x))


def build(weights, source, target, order):
    """Build a physical tier. Conv and B/C projection rows move together."""
    heads, coordinates = order.indices(source, target)
    channels = (heads[:, None] * source.head_dim + np.arange(source.head_dim)).ravel()
    width, bc = source.width, source.bc_width
    projection = np.concatenate((channels, width + channels, 2 * width + coordinates,
                                 2 * width + bc + coordinates, 2 * width + 2 * bc + heads))
    conv = np.concatenate((channels, width + coordinates, width + bc + coordinates))
    if weights.norm_groups not in (1, source.groups):
        raise ValueError("RMSNorm groups must be global or aligned with B/C groups")
    return Weights(weights.input_proj[projection], weights.conv[conv], weights.conv_bias[conv],
                   weights.log_a[heads], weights.dt_bias[heads], weights.skip[heads],
                   weights.norm[channels], weights.output_proj[:, channels],
                   weights.gate_first, weights.norm_groups)


@dataclass(frozen=True)
class Subspace:
    """Paired write/read bases, applied after the depthwise Conv activation."""
    write: np.ndarray
    read: np.ndarray


def build_subspace(weights, source, target, order, basis):
    """Use a fixed dual basis and retain the first target.state_dim columns."""
    full_shape = (source.groups, source.state_dim, source.state_dim)
    for matrix in (basis.write, basis.read):
        if matrix.shape != full_shape or matrix.dtype != np.float32 or not np.isfinite(matrix).all():
            raise ValueError("expected full FP32 bases in natural Conv coordinate order")
    product = np.einsum("gnk,gmk->gnm", basis.write, basis.read)
    if not np.allclose(product, np.eye(source.state_dim), rtol=2e-5, atol=2e-5):
        raise ValueError("write and read bases must be dual")
    order.indices(source, target)
    coord = tuple(tuple(range(source.state_dim)) for _ in range(source.groups))
    conv_layout = Layout(target.heads, target.head_dim, target.groups, source.state_dim)
    reordered = build(weights, source, conv_layout, Order(order.heads, coord))
    prefix = Subspace(basis.write[..., :target.state_dim].copy(), basis.read[..., :target.state_dim].copy())
    return Tier(target, reordered, prefix)


@dataclass
class Cache:
    conv: np.ndarray
    ssm: np.ndarray


class Request:
    """Bind a request to one model and layout, carrying fresh state by default."""

    def __init__(self, tier, batch, history=None):
        self._tier = tier
        layout, weights = tier.layout, tier.weights
        if batch < 1:
            raise ValueError("batch must be positive")
        conv_shape = (batch, weights.conv.shape[0], weights.conv.shape[1])
        ssm_shape = (batch, layout.heads, layout.head_dim, layout.state_dim)
        if history is None:
            self.cache = Cache(np.zeros(conv_shape, np.float32), np.zeros(ssm_shape, np.float32))
        else:
            if history._tier is not tier or history.cache.conv.shape != conv_shape:
                raise ValueError("history requires the same tier identity and batch, or explicit replay")
            self.cache = Cache(history.cache.conv.copy(), history.cache.ssm.copy())

    def decode(self, x):
        layout, w = self._tier.layout, self._tier.weights
        batch = self.cache.ssm.shape[0]
        if x.shape != (batch, w.input_proj.shape[1]) or x.dtype != np.float32:
            raise ValueError("expected FP32 input [batch, d_model]")
        subspace = self._tier.subspace
        conv_dim = subspace.write.shape[1] if subspace is not None else layout.state_dim
        width, bc = layout.width, layout.groups * conv_dim
        proj = np.einsum("bd,fd->bf", x, w.input_proj)
        gate, preconv, dt = np.split(proj, [width, 2 * width + 2 * bc], axis=-1)
        self.cache.conv[..., :-1] = self.cache.conv[..., 1:]
        self.cache.conv[..., -1] = preconv
        conv = silu(np.sum(self.cache.conv * w.conv, axis=-1) + w.conv_bias)
        stream, b, c = np.split(conv, [width, width + bc], axis=-1)
        stream = stream.reshape(batch, layout.heads, layout.head_dim)
        b = b.reshape(batch, layout.groups, conv_dim)
        c = c.reshape(batch, layout.groups, conv_dim)
        if subspace is not None:
            b = np.einsum("bgn,gnk->bgk", b, subspace.write)
            c = np.einsum("bgn,gnk->bgk", c, subspace.read)
        b = np.repeat(b, layout.heads // layout.groups, axis=1)
        c = np.repeat(c, layout.heads // layout.groups, axis=1)
        dt = np.logaddexp(0., dt + w.dt_bias)
        self.cache.ssm *= np.exp(-dt * np.exp(w.log_a))[..., None, None]
        self.cache.ssm += ((dt[..., None] * stream)[..., None] * b[:, :, None, :])
        y = (np.einsum("bhpn,bhn->bhp", self.cache.ssm, c) + stream * w.skip[:, None])
        y = y.reshape(batch, width)
        if w.gate_first:
            y = y * silu(gate)
        groups = y.reshape(batch, w.norm_groups, -1)
        y = (groups / np.sqrt(np.mean(groups ** 2, axis=-1, keepdims=True) + 1e-5)).reshape(batch, width)
        y = y * w.norm
        if not w.gate_first:
            y = y * silu(gate)
        return np.einsum("bd,fd->bf", y, w.output_proj)

    def prefill(self, x):
        w = self._tier.weights
        batch = self.cache.ssm.shape[0]
        if x.ndim != 3 or x.shape[0] != batch or x.shape[-1] != w.input_proj.shape[1] or x.dtype != np.float32:
            raise ValueError("expected FP32 input [batch, tokens, d_model]")
        if not x.shape[1]:
            return np.empty((batch, 0, w.output_proj.shape[0]), np.float32)
        return np.stack([self.decode(token) for token in x.transpose(1, 0, 2)], axis=1)


@dataclass(frozen=True, eq=False)
class Tier:
    layout: Layout
    weights: Weights
    subspace: Subspace = None

    def start(self, batch, history=None):
        return Request(self, batch, history)
