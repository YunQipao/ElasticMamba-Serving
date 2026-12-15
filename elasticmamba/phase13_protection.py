"""Retrieval floor adaptation for the rotated comparator, with physical byte accounting."""
import time
import torch
from .phase10_allocation import spectral_ranks
from .phase13_position import fixed
from .phase13_transfer import setup, save, evaluate
from .phase13_transport_train import load, read_fixture, fit, validation, sha256


@torch.no_grad()
def protect(a, m, q):
    tick = time.monotonic()
    bank = [[fixed(a.tok, task, i, seed=135251, style='train') for i in range(16)]
            for task in ('color', 'number')]
    def accuracy(bases):
        rows = [r for items in bank for r in evaluate(m, bases, items, ['A','B'], a.device)]
        return sum(r['logp']['A'][0] > r['logp']['A'][1] and
                   r['logp']['B'][0] < r['logp']['B'][1] for r in rows)
    base = accuracy(q)
    sensitivity = [base-accuracy(q[:i]+[qi[:, :32].contiguous()]+q[i+1:]) for i, qi in enumerate(q)]
    keep = sorted(range(len(q)), key=lambda i: -sensitivity[i])[:6]
    b = a.builder
    width = m.layers[0].width
    target = b.cache_elements([64]*len(q), 'native')
    extra = b.cache_elements([64]*len(q), 'bass') - target
    assert extra % width == 0
    spectra = torch.load(a.basis, weights_only=True, map_location='cpu')['singular_values_dt']
    free = [i for i in range(len(q)) if i not in keep]
    ranks = [64]*len(q)
    for i, rank in zip(free, spectral_ranks([spectra[i] for i in free], 64*len(free)-extra//width, floor=16)):
        ranks[i] = rank
    assert b.cache_elements(ranks,'bass') == target
    bases = [x[row,:rank].contiguous() for x,row,rank in zip(b.bases,b.order,ranks)]
    return bases, dict(probe_hits=base, sensitivity=sensitivity, keep=keep, ranks=ranks,
                       active_bytes=4*target, calibration_seconds=time.monotonic()-tick)


def main():
    start=time.monotonic()
    a=setup()
    history=read_fixture(a.history)
    m,q=load(a.builder,a.layout,a.saved)
    q,info=protect(a,m,q)
    print(info,flush=True)
    teacher_path=a.saved.parent/'P10-full64-11101-ordinary-2732.pt'
    teacher,_=load(a.builder,'full64',teacher_path,True)
    info.update(fit(a,m,q,teacher,history),teacher_sha=sha256(teacher_path))
    for layer in m.layers:
        layer.merge_bc()
    save(a,start,dict(arm=a.arm,**validation(m,q,a,history),**info))


if __name__=='__main__':
    main()
