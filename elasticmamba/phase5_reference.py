"""FP32 reference Mamba2 for the published 130M/370M one-group checkpoints."""
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def rms(x, weight, eps=1e-5):
    return x * (x.square().mean(-1, keepdim=True) + eps).rsqrt() * weight


def recurrence(x, b, c, log_a, state=None, chunk=64):
    # x: batch,time,head,channel. B,C share one state group.
    batch, length, heads, channels = x.shape
    rank = b.shape[-1]
    if state is None:
        state = x.new_zeros(batch, heads, channels, rank)
    outputs = []
    for start in range(0, length, chunk):
        sl = slice(start, start+chunk)
        values = x[:, sl].transpose(1, 2)
        write, read = b[:, sl], c[:, sl]
        log_decay = log_a[:, sl].transpose(1, 2).cumsum(-1)
        size = write.size(1)
        causal = torch.ones(size, size, device=x.device, dtype=torch.bool).tril()
        difference = log_decay[..., :, None] - log_decay[..., None, :]
        transfer = difference.masked_fill(~causal, -torch.inf).exp()
        match = read @ write.transpose(-2, -1)
        output = (transfer * match[:, None]) @ values
        output = output + torch.einsum("bhpn,btn->bhtp", state, read) * log_decay.exp()[..., None]
        factor = (log_decay[..., -1:] - log_decay).exp()
        state = state * log_decay[..., -1:].exp()[..., None] + (
            (values * factor[..., None]).transpose(-2, -1) @ write[:, None])
        outputs.append(output.transpose(1, 2))
    return torch.cat(outputs, 1), state


@dataclass
class Trace:
    x: torch.Tensor
    b: torch.Tensor
    c: torch.Tensor
    log_a: torch.Tensor
    u: torch.Tensor
    z: torch.Tensor


class Layer(nn.Module):
    def __init__(self, weights, prefix, order=None):
        super().__init__()
        def get(key):
            return weights[prefix + key]
        w_in = get("mixer.in_proj.weight")
        w_conv = get("mixer.conv1d.weight")
        bias = get("mixer.conv1d.bias")
        self.width = get("mixer.out_proj.weight").size(1)
        self.heads = get("mixer.A_log").numel()
        self.head_dim = self.width // self.heads
        self.rank = (w_conv.size(0)-self.width)//2
        if order is not None:
            order = torch.as_tensor(order, device=w_in.device)
            full = self.rank
            width = self.width
            channels = torch.cat((torch.arange(width, device=w_in.device), width+order, width+full+order))
            rows = torch.cat((torch.arange(width, device=w_in.device), width+channels,
                              torch.arange(2*width+2*full, w_in.size(0), device=w_in.device)))
            w_in, w_conv, bias = w_in[rows], w_conv[channels], bias[channels]
            self.rank = len(order)
        self.register_buffer("w_in", w_in)
        self.register_buffer("w_conv", w_conv)
        self.register_buffer("conv_bias", bias)
        for name, key in (
            ("gamma", "norm.weight"), ("w_out", "mixer.out_proj.weight"),
            ("gate_gamma", "mixer.norm.weight"), ("a", "mixer.A_log"),
            ("d", "mixer.D"), ("dt_bias", "mixer.dt_bias"),
        ):
            self.register_buffer(name, get(key))
        self.adapted = nn.ParameterDict()

    def adapt_bc(self):
        for name, start in (
            ("w_in", 2*self.width), ("w_conv", self.width), ("conv_bias", self.width),
        ):
            self.adapted[name] = nn.Parameter(getattr(self, name)[start:start+2*self.rank].clone())

    def adapt_lora(self, rank=8):
        for key in ("w_in", "w_out"):
            value=getattr(self,key)
            self.adapted[f"{key}_a"]=nn.Parameter(
                torch.empty((rank,value.size(1)),device=value.device).uniform_(
                    -value.size(1)**-.5,value.size(1)**-.5))
            self.adapted[f"{key}_b"]=nn.Parameter(
                torch.zeros((value.size(0),rank),device=value.device))

    @torch.no_grad()
    def merge_bc(self):
        if not self.adapted or any(key not in ("w_in", "w_conv", "conv_bias") for key in self.adapted):
            raise ValueError("expected an unmerged B/C adapter")
        for name,start in (("w_in",2*self.width),("w_conv",self.width),("conv_bias",self.width)):
            setattr(self,name,self.effective(name,start).detach())
        self.adapted.clear()

    def projection(self,x,name,weight):
        out=F.linear(x,weight)
        if f"{name}_a" in self.adapted:
            return out+2*F.linear(F.linear(x,self.adapted[f"{name}_a"]),self.adapted[f"{name}_b"])
        return out

    def effective(self, name, start):
        base = getattr(self, name)
        if name not in self.adapted:
            return base
        return torch.cat((base[:start], self.adapted[name], base[start+2*self.rank:]))

    def forward(self, hidden, *, basis=None, observe=None, intervention=None):
        w, n, h = self.width, self.rank, self.heads
        raw = self.projection(rms(hidden, self.gamma), "w_in", self.effective("w_in", 2*w))
        z, raw_bc, dt = raw.split((w, w+2*n, h), dim=-1)
        conv = self.effective("w_conv", w)
        values = F.conv1d(raw_bc.transpose(1, 2), conv, self.effective("conv_bias", w),
                          padding=conv.size(-1)-1, groups=w+2*n)
        values = F.silu(values[..., :hidden.size(1)].transpose(1, 2))
        u, b, c = values.split((w,n,n), dim=-1)
        if basis is not None:
            b, c = b @ basis, c @ basis
        dt = F.softplus(dt + self.dt_bias)
        log_a = -dt * self.a.exp()
        u = u.unflatten(-1, (h, self.head_dim))
        trace = Trace(u*dt[..., None], b, c, log_a, u, z)
        if observe is not None:
            observe(trace)
        y, _ = recurrence(trace.x, b, c, log_a)
        if intervention is not None:
            y = y + intervention(trace)
        y = (y + u * self.d.reshape(1,1,h,-1)).flatten(-2)
        return self.projection(rms(y * F.silu(z), self.gate_gamma), "w_out", self.w_out)


class ReferenceMamba(nn.Module):
    def __init__(self, state, count, orders=None):
        super().__init__()
        self.register_buffer("embedding", state["backbone.embedding.weight"])
        self.register_buffer("final_gamma", state["backbone.norm_f.weight"])
        self.layers = nn.ModuleList([
            Layer(state, f"backbone.layers.{i}.", None if orders is None else orders[i])
            for i in range(count)
        ])

    def forward(self, tokens, *, bases=None, observed=None, intervene=None, positions=None, choices=None):
        hidden = self.embedding[tokens]
        for index, layer in enumerate(self.layers):
            observation = None if observed is None else observed.get(index)
            intervention = None if intervene is None else intervene.get(index)
            hidden = hidden + layer(hidden, basis=None if bases is None else bases[index],
                                    observe=observation, intervention=intervention)
        hidden = rms(hidden, self.final_gamma)
        if positions is not None:
            index = torch.arange(len(hidden), device=tokens.device)
            if positions.ndim == 2:
                index = index[:, None]
            hidden = hidden[index, positions]
        if choices is not None:
            notation = "bqd,bcd->bqc" if hidden.ndim == 3 else "bd,bcd->bc"
            return torch.einsum(notation, hidden, self.embedding[choices])
        return F.linear(hidden, self.embedding)


def checkpoint(directory: Path, device="cpu"):
    import json
    config = json.loads((directory / "config.json").read_text())
    weights = torch.load(directory / "pytorch_model.bin", weights_only=True, map_location="cpu")
    return {key: value.float().to(device) for key, value in weights.items()}, config["n_layer"]
