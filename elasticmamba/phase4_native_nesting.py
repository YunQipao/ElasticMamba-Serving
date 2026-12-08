"""Probe shared learned directions at native 96/112/128 state capacities."""
import argparse
import json
import sys
from pathlib import Path

import torch

from .cuda_packed import packed_bytes, packed_variant
from .cuda_screen import benchmark, build_native, compare_values, hash_file, request
from .phase2_state import emit, prepare
from .phase3_profile import model_for
from .phase4_data import SEEDS, memory_bank, new_documents
from .phase4_screen import score
from .pilot_data import tokenizer_from
from .reference import Layout, Order


def embed_native_student(full, student):
    """Replace overlapping weights, retaining the original untrained complement."""
    old = student.backbone.layers[0].mixer.d_state
    new = full.backbone.layers[0].mixer.d_state
    for dl, sl in zip(full.backbone.layers,student.backbone.layers,strict=True):
        dest, source=dl.mixer, sl.mixer
        w=source.d_ssm
        for weight, offset in (("in_proj",2*w),("conv1d",w)):
            to_module, from_module = getattr(dest,weight),getattr(source,weight)
            for attr in ("weight","bias"):
                tgt, src = getattr(to_module,attr),getattr(from_module,attr)
                if tgt is None:
                    continue
                tgt[:offset+old].copy_(src[:offset+old])
                tgt[offset+new:offset+new+old].copy_(src[offset+old:offset+2*old])
                tgt[offset+2*new:].copy_(src[offset+2*old:])
        dest.out_proj.weight.copy_(source.out_proj.weight)
        if dest.out_proj.bias is not None:
            dest.out_proj.bias.copy_(source.out_proj.bias)
        dest.norm.weight.copy_(source.norm.weight)
        for key in ("A_log","dt_bias","D"):
            getattr(dest,key).copy_(getattr(source,key))
    return full


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("model","ghost","tokenizer","books","bank","student","output"):
        p.add_argument(f"--{key}",type=Path,required=True)
    p.add_argument("--packed-source",type=Path)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    base,shape=prepare(a.model)
    wide=model_for(base,shape,None,{},a.ghost,None,"Ghost128")
    student=model_for(base,shape,None,{},a.ghost,None,"Ghost112")
    student.load_state_dict(torch.load(a.student,map_location="cpu",weights_only=True))
    m=student.backbone.layers[0].mixer
    size=Layout(m.nheads,m.headdim,1,m.d_state)
    order=Order((tuple(range(size.heads)),),(tuple(range(size.state_dim)),))
    narrow=Layout(size.heads,size.head_dim,1,96)
    projected=build_native(student,size,narrow,[order]*len(student.backbone.layers))
    original96=model_for(base,shape,None,{},a.ghost,None,"Ghost96")
    tok=tokenizer_from(a.tokenizer)
    docs,sources=new_documents(tok,a.books,json.loads(a.bank.read_text())["books"],SEEDS["confirmation"])
    pairs=list(memory_bank(tok,"confirmation",256))
    emit(a.output,"metadata",{"source":hash_file(a.student),"documents":sources,"seed":SEEDS["confirmation"],
         "families":256,"scope":"fixed prefix reuse and original complement; independent of training"})
    embed_native_student(wide,student)
    for name, model in (("Full",base),("Untrained96",original96),("Learned96",projected),("Overlay128",wide)):
        emit(a.output,name,score(model,docs,pairs))
    if a.packed_source:
        sys.path.insert(0,str(a.packed_source))
        from phase3b0r_packed import PackedMixer
        packed=packed_variant(student,PackedMixer)
        full=packed_variant(base,PackedMixer)
        probe=torch.arange(17,device="cuda")[None]
        gate=compare_values(request(packed,probe,12),request(student,probe,12))
        row={"gate":gate,"cases":{},"packed_student_weight_bytes":packed_bytes(packed),
             "packed_full_weight_bytes":packed_bytes(full)}
        if gate["pass"]:
            for batch in (1,16):
                ids=torch.arange(256,device="cuda")[None].expand(batch,-1).contiguous()
                row["cases"][str(batch)]={"student":benchmark(packed,ids,128,3),
                                         "full":benchmark(full,ids,128,3)}
        emit(a.output,"packed-student",row)


if __name__=="__main__":
    main()
