"""Low-cost fixed-rank query visibility check, with no autograd."""
import argparse
from pathlib import Path
from time import perf_counter

import torch
from tokenizers import Tokenizer

from .phase5_evaluation import emit
from .phase5_reference import ReferenceMamba, checkpoint
from .phase7_cache import cached_forward
from .phase7_query import clock, compact
from .phase7_visible_energy import coordinate_energy
from .phase8_data import encode, synthetic


def calibration(model,tok,device,eye,rank):
    totals = [eye.new_zeros(128) for _ in model.layers]
    for f in synthetic(tok,"calibration",18):
        trace = {}
        tokens = torch.tensor(f.contexts["narrative"],device=device)[None]
        cached_forward(model,tokens,capture_trace=trace)
        for i,(x,_,_,_) in trace.items():
            state = x.new_zeros(1,model.layers[i].heads,model.layers[i].head_dim,128)
            totals[i] += coordinate_energy(state,trace[i])
    return [eye[:,z.topk(rank).indices].contiguous() for z in totals]


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("model","tokenizer","bass","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--device",default="mps")
    p.add_argument("--families",type=int,default=204)
    a=p.parse_args()
    torch.set_num_threads(4)
    tok=Tokenizer.from_file(str(a.tokenizer))
    weights,n=checkpoint(a.model,a.device)
    model=ReferenceMamba(weights,n)
    eye=torch.eye(128,device=a.device)
    rank=112
    t=perf_counter()
    ghost=calibration(model,tok,a.device,eye,rank)
    ghost_s=perf_counter()-t
    bass=[z[:,:rank].to(a.device).contiguous() for z in
          torch.load(a.bass,map_location="cpu",weights_only=True)["q_dt"]]
    rows=[]
    for i,f in enumerate(synthetic(tok,"compression",a.families)):
        far=bool(i%2)
        prefix=torch.tensor(f.contexts["fixed"],device=a.device)[None]
        suffix_text=encode(tok," The intake staff temporarily filed the papers. "*5) if far else ()
        suffix=torch.tensor(suffix_text+f.queries[4],device=a.device)[None]
        options=torch.tensor(f.choices,device=a.device)
        start=clock(a.device)
        _,history=cached_forward(model,prefix)
        prefix_s=clock(a.device)-start
        trace={}
        start=clock(a.device)
        full,_=cached_forward(model,suffix,history,choices=options,capture_trace=trace)
        probe_s=clock(a.device)-start
        record={"family":f.key,"domain":f.domain,"far":far,"history_s":prefix_s,"probe_s":probe_s,
                "full":int(full.argmax())==f.golds[0],"methods":{}}
        for name in ("fixed-GHOST","fixed-BASS","query-tail","visible-energy"):
            start=clock(a.device)
            if name=="fixed-GHOST":
                maps=ghost
            elif name=="fixed-BASS":
                maps=bass
            elif name=="query-tail":
                maps=[]
                for _,_,c,_ in trace.values():
                    z=c[0,-4:]
                    maps.append(torch.linalg.eigh((z.T@z).cpu()).eigenvectors[:,-rank:].to(a.device).contiguous())
            else:
                maps=[eye[:,coordinate_energy(h.state,trace[j]).topk(rank).indices].contiguous()
                      for j,h in enumerate(history)]
            select=clock(a.device)-start
            start=clock(a.device)
            small=compact(history,maps)
            map_s=clock(a.device)-start
            start=clock(a.device)
            result,_=cached_forward(model,suffix,small,choices=options,bases=maps)
            replay=clock(a.device)-start
            record["methods"][name]={"correct":int(result.argmax())==f.golds[0],"selection_s":select,
                "mapping_s":map_s,"replay_s":replay,"extra_probe_s":probe_s if "fixed" not in name else 0.,
                "basis_bytes":sum(q.nbytes for q in maps),
                "cache_bytes":sum(x.conv.nbytes+x.state.nbytes for x in small)}
        # Query-first is diagnostic. It gives both branches an early copy of the
        # same question, then uses the same fixed-BASS boundary and final suffix.
        if i%4==0:
            start=clock(a.device)
            qfirst=torch.cat((torch.tensor(f.queries[4],device=a.device)[None],prefix),1)
            _,alt=cached_forward(model,qfirst)
            r,_=cached_forward(model,suffix,alt,choices=options)
            c,_=cached_forward(model,suffix,compact(alt,bass),choices=options,bases=bass)
            record["query_first"]={"full":int(r.argmax())==f.golds[0],"bass":int(c.argmax())==f.golds[0],
                                   "diagnostic_elapsed_s":clock(a.device)-start}
        rows.append(record)
        if (i+1)%24==0:
            emit(a.output/"scores.json",rows)
            print(i+1,flush=True)
    emit(a.output/"scores.json",rows)
    emit(a.output/"metadata.json",{"rank":rank,"families":len(rows),"ghost_calibration_s":ghost_s,
         "ghost_calibration_families":18,"ghost_scope":"last four per-mode energies, common frozen model, no sequential recalibration",
         "bass_scope":"historical frozen uniform basis"})


if __name__=="__main__":
    main()
