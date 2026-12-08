"""One kernel for the two blocked projections and their final contiguous layout."""
import torch
import triton
import triton.language as tl

from .phase4_state import GroupedProjection, grouped_model


@triton.jit
def _project(Values, Bases, B, C, M: tl.constexpr, T: tl.constexpr,
             S_BATCH: tl.constexpr, S_TIME: tl.constexpr, S_COL: tl.constexpr,
             G: tl.constexpr, K: tl.constexpr, J: tl.constexpr,
             J_TILE: tl.constexpr, M_TILE: tl.constexpr):
    row = tl.program_id(0) * M_TILE + tl.arange(0, M_TILE)
    block = tl.program_id(1)
    k = tl.arange(0, K)
    j = tl.arange(0, J_TILE)
    source = (row // T) * S_BATCH + (row % T) * S_TIME
    off = (block % G * K + k) * S_COL
    v_b = tl.load(Values + source[:, None] + off[None, :], row[:, None] < M, other=0.)
    v_c = tl.load(Values + source[:, None] + off[None, :] + G*K*S_COL, row[:, None] < M, other=0.)
    q = tl.load(Bases + block*K*K + k[:, None]*K + j[None, :], j[None,:] < J, other=0.)
    b = tl.sum(v_b[:, :, None] * q[None, :, :], 1)
    c = tl.sum(v_c[:, :, None] * q[None, :, :], 1)
    output = row[:, None] * (G*J) + block*J + j[None, :]
    mask = (row[:, None] < M) & (j[None, :] < J)
    tl.store(B + output, b, mask)
    tl.store(C + output, c, mask)


class FusedGroupedProjection(GroupedProjection):
    def project_bc(self, values, shape):
        b = values.new_empty((*shape, 1, self.rank))
        c = torch.empty_like(b)
        groups, k, _ = self.basis.shape
        batch, time = shape
        tile = 4
        _project[(triton.cdiv(batch*time,tile), groups)](
            values,self.basis,b,c,batch*time,time,*values.stride(),groups,k,self.columns,
            triton.next_power_of_2(self.columns),tile,num_warps=4)
        return b,c


def fused_model(base, basis, rank):
    model = grouped_model(base,basis,rank)
    for block in model.backbone.layers:
        m = block.mixer
        optimized = FusedGroupedProjection(m.mixer,m.basis)
        optimized.columns = m.columns
        optimized.register_buffer("fixed_decay",m.fixed_decay)
        block.mixer = optimized
    return model
