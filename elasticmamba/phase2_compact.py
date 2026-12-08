"""Fixed-rank compact BASS/SPAR serving with post-Conv B/C projection."""
import copy

import torch
from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
from mamba_ssm.ops.triton.selective_state_update import selective_state_update
from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined

from .cuda_state_quality import SubspacePrefill


class CompactSubspace(SubspacePrefill):
    """The convolution keeps native history while persistent SSM cache has physical rank."""

    @property
    def rank(self):
        return self.basis.shape[-1]

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        m = self.mixer
        conv, _ = m.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)
        state = conv.new_zeros(batch_size, m.nheads, m.headdim, self.rank)
        return conv, state

    def forward(self, x, inference_params=None, **kwargs):
        if inference_params is None:
            return super().forward(x, **kwargs)
        m = self.mixer
        conv, state = inference_params.key_value_memory_dict[m.layer_idx]
        w, n = m.d_ssm, m.d_state
        z, raw, dt = m.in_proj(x).split([w, w + 2*n, m.nheads], dim=-1)
        step = inference_params.seqlen_offset > 0
        if step:
            if x.shape[1] != 1:
                raise ValueError("a compact state session accepts one decode token per call")
            values = causal_conv1d_update(raw[:, 0].contiguous(), conv, m.conv1d.weight[:, 0],
                                          m.conv1d.bias, m.activation).unsqueeze(1)
        else:
            values = causal_conv1d_fn(raw.transpose(1, 2), m.conv1d.weight[:, 0],
                                      m.conv1d.bias, activation=m.activation).transpose(1, 2)
            history = torch.nn.functional.pad(raw.transpose(1, 2), (max(0, m.d_conv-x.shape[1]), 0))
            conv.copy_(history[..., -m.d_conv:])
        stream, b, c = values.split([w, n, n], -1)
        stream = stream.reshape(*x.shape[:2], m.nheads, m.headdim).contiguous()
        b = (b @ self.basis).unsqueeze(-2).contiguous()
        c = (c @ self.basis).unsqueeze(-2).contiguous()
        A = -m.A_log.float().exp()
        if step:
            y = selective_state_update(
                state, stream[:, 0], dt[:, 0, :, None].expand(-1, -1, m.headdim),
                A[:, None, None].expand(-1, m.headdim, self.rank), b[:, 0], c[:, 0],
                m.D[:, None].expand(-1, m.headdim),
                dt_bias=m.dt_bias[:, None].expand(-1, m.headdim), dt_softplus=True).unsqueeze(1)
        else:
            y, end = mamba_chunk_scan_combined(
                stream, dt.contiguous(), A, b, c, chunk_size=m.chunk_size, D=m.D,
                dt_bias=m.dt_bias, dt_softplus=True, return_final_states=True)
            state.copy_(end)
        return m.out_proj(m.norm(y.flatten(-2), z))


def build_compact(base, bases, ranks, *, share_weights=False):
    tensors = (*base.parameters(), *base.buffers()) if share_weights else ()
    model = copy.deepcopy(base, {id(tensor): tensor for tensor in tensors})
    for layer, q, rank in zip(model.backbone.layers, bases, ranks, strict=True):
        layer.mixer = CompactSubspace(layer.mixer, q[:, :rank].contiguous().cuda())
    return model
