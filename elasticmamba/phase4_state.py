"""One frozen block-orthogonal state basis with physical rank prefixes."""
import copy

import torch
from causal_conv1d import causal_conv1d_fn

from .phase3_runtime import JointProjection


class GroupedProjection(JointProjection):
    @property
    def rank(self):
        return self.basis.shape[0] * self.columns

    def project_pairs(self, values):
        groups, width, _ = self.basis.shape
        vectors = values.contiguous().view(-1, groups, width).transpose(0, 1)
        result = torch.bmm(vectors, self.basis[..., :self.columns])
        return result.transpose(0, 1).contiguous().view(-1, self.rank)

    def forward(self, x, inference_params=None, **kwargs):
        if inference_params is None:
            raise ValueError("GroupedProjection requires a fixed physical cache layout")
        return super().forward(x, inference_params=inference_params, **kwargs)


def grouped_model(base, bases, rank):
    memo = {id(x): x for x in (*base.parameters(), *base.buffers())}
    model = copy.deepcopy(base, memo)
    for layer, block in zip(model.backbone.layers, bases, strict=True):
        if rank % len(block):
            raise ValueError("rank must be one common integer prefix length per block")
        new = GroupedProjection(layer.mixer, block)
        new.columns = rank // len(block)
        new.register_buffer("fixed_decay", -layer.mixer.A_log.detach().float().exp())
        layer.mixer = new
    return model


def block_basis(write, read, size):
    result = []
    for p, q in zip(write, read, strict=True):
        blocks = []
        for start in range(0, len(p), size):
            loc = slice(start, start+size)
            a, u = torch.linalg.eigh(p[loc, loc])
            root = (u * a.clamp_min(1e-9).sqrt()) @ u.T
            c, v = torch.linalg.eigh(root @ q[loc, loc] @ root)
            z = root @ v[:, torch.argsort(c, descending=True)]
            blocks.append(torch.linalg.qr(z).Q.float())
        result.append(torch.stack(blocks))
    return result


def gather_statistics(model, docs, prompts):
    """Same teacher and source. Future read covariance uses query-tail C only."""
    layers = model.backbone.layers
    n = layers[0].mixer.d_state
    tables = {name: [torch.zeros((n, n), device="cuda", dtype=torch.float64) for _ in layers]
              for name in ("write", "read", "query")}
    counts = dict.fromkeys(tables, 0)
    role = "language"

    def make_hook(i, mixer):
        def hook(module, inputs, raw):
            w = mixer.d_ssm
            stem = raw[..., w:2*w+2*n]
            values = causal_conv1d_fn(stem.transpose(1, 2), mixer.conv1d.weight[:, 0],
                                      mixer.conv1d.bias, activation=mixer.activation).transpose(1, 2)
            _, b, c = values.split([w, n, n], dim=-1)
            if role == "language":
                dt = torch.nn.functional.softplus(raw[..., -mixer.nheads:] + mixer.dt_bias)
                b = b * dt.mean(-1, keepdim=True)
                for name, tensor in (("write", b), ("read", c)):
                    v = tensor.flatten(0, -2).double()
                    tables[name][i].addmm_(v.T, v)
                    if i == 0:
                        counts[name] += len(v)
            else:
                v = c[:, -4:].flatten(0, -2).double()
                tables["query"][i].addmm_(v.T, v)
                if i == 0:
                    counts["query"] += len(v)
        return hook

    hooks = [block.mixer.in_proj.register_forward_hook(make_hook(i, block.mixer))
             for i, block in enumerate(layers)]
    try:
        for _, ids in docs:
            model(ids.cuda()[None], num_last_tokens=1)
        role = "query"
        for _, ids, _, _ in prompts:
            model(ids.cuda()[None], num_last_tokens=1)
    finally:
        for hook in hooks:
            hook.remove()
    values = {name: [matrix / counts[name] for matrix in matrices] for name, matrices in tables.items()}
    query = [0.5*q + 0.5*r * q.trace()/r.trace().clamp_min(1e-9)
             for q, r in zip(values["read"], values["query"])]
    return values["write"], values["read"], query, counts
