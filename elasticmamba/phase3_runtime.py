"""Exact compact rotation with one post-convolution projection per layer."""
import torch
from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
from mamba_ssm.ops.triton.selective_state_update import selective_state_update
from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined

from .phase2_compact import CompactSubspace, build_compact


class JointProjection(CompactSubspace):
    def project_pairs(self, values):
        return values.contiguous().view(-1, values.shape[-1] // 2) @ self.basis

    def project_bc(self, values, shape):
        pairs = self.project_pairs(values)
        return tuple(part.contiguous() for part in pairs.view(*shape, 2, self.rank).split(1, dim=-2))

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
                raise ValueError("decode requires one token")
            values = causal_conv1d_update(raw[:, 0].contiguous(), conv, m.conv1d.weight[:, 0],
                                          m.conv1d.bias, m.activation).unsqueeze(1)
        else:
            raw = raw.transpose(1, 2)
            values = causal_conv1d_fn(raw, m.conv1d.weight[:, 0], m.conv1d.bias,
                                      activation=m.activation).transpose(1, 2)
            history = torch.nn.functional.pad(raw, (max(0, m.d_conv-x.shape[1]), 0))
            conv.copy_(history[..., -m.d_conv:])
        stream = values[..., :w].reshape(*x.shape[:2], m.nheads, m.headdim).contiguous()
        # B and C share the same Q. Their rows may be batched only after SiLU.
        b, c = self.project_bc(values[..., w:], x.shape[:2])
        A = self.fixed_decay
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


def build_joint(base, basis, ranks):
    model = build_compact(base, basis, ranks, share_weights=True)
    for block in model.backbone.layers:
        mixer = block.mixer
        optimized = JointProjection(mixer.mixer, mixer.basis)
        optimized.register_buffer("fixed_decay", -mixer.mixer.A_log.detach().float().exp())
        block.mixer = optimized
    return model
