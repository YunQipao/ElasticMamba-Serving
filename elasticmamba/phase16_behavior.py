"""Recency controls with seen foils, crossed load and total history length."""
import time
import torch
from .phase15_binding import setup, save, load, encode, family, CachedTokenizer, score, greedy


def panel(tok, field, i, seed):
    count, length = (2, 6)[i % 2], (112, 192)[(i//2) % 2]
    r = family(tok, field, i, seed, 'base', count, 0, 1)
    filler = encode(tok, ' The clerk reviewed another page of the report.'*40)
    v, keys = r['v'], r['key']
    rows = []
    for h in r['h']:
        tail = h + filler[:length-len(h)]
        assert len(tail) == length
        for query in r['q']:
            rows.append((tail+query, v[:2]))
    # Two real alternatives, swap the last two entries in the order, no unseen foils.
    last, prev = r['order'][-1], r['order'][-2]
    for mode in ('content', 'identity', 'copy'):
        vals = v if mode != 'identity' else [z[:len(v[0])] for z in keys]
        assert len(vals[0]) == len(v[0])
        head = encode(tok, '\nLast '+('name' if mode == 'identity' else 'value')+':')
        for flip in (0, 1):
            order = r['order'][:-2] + ([last, prev] if flip else [prev, last])
            hist = sum((r['start']+keys[j]+r['end']+v[j]+encode(tok,'.') for j in order), [])
            extra = head + vals[order[-1]] if mode == 'copy' else []
            if seed in (161103,161104,161201):
                # Read the current section. A foil with identical role in the old section is real.
                head = encode(tok, '\nCurrent '+('employee' if mode=='identity' else 'value')+':')
                old = encode(tok, '\nPrevious '+('employee' if mode=='identity' else 'value')+':')
                lead = old+vals[order[-2]]+head+vals[order[-1]]
                hist = lead + sum((r['start']+keys[j]+r['end']+v[j]+encode(tok,'.')
                                   for j in order[:-2]), [])
                extra = head + vals[order[-1]] if mode=='copy' else []
            assert len(hist)+len(extra) <= length
            rows.append((filler[:length-len(hist)-len(extra)]+hist+extra+head, [vals[last],vals[prev]]))
    return rows


@torch.inference_mode()
def main():
    a=setup()
    t=time.monotonic()
    m,q=load(a)
    tok=CachedTokenizer(a.tok)
    dev=a.mode.startswith(("dev","fix"))
    seed=161101 if dev else 161201
    if a.mode.startswith("fix"):seed=161104
    if a.mode=="fix0":seed=161103
    n=128 if dev else int(a.mode[1:].split('b')[0])
    if a.mode=="fix0":n=32
    bits=int(a.mode.split('b')[-1]) if 'b' in a.mode else 0
    if bits:
        for l in m.layers:
            w=l.w_out
            scale=w.abs().amax(-1,keepdim=True).clamp_min(1e-10)/(2**(bits-1)-1)
            w.copy_((w/scale).round()*scale)
    rows=[]
    for field in ('color','number'):
        for j in range(0,n,8):
            items=sum((panel(tok,field,i,seed) for i in range(j,j+8)),[])
            s=score(m,q,items,a.device,32)
            g=greedy(m,q,items,a.device,24) if not dev and j<32 else []
            rows.append(dict(field=field,i=j,s=s,g=g))
            if j%32==0: print(field,j,flush=True)
    save(a,t,dict(rows=rows,seed=seed,bits=bits,n=n))


if __name__=='__main__':
    main()
