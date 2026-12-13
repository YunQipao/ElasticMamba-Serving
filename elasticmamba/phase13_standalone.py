"""Verify a merged interpolation runs after every construction parent is released."""
import argparse,gc,weakref
from pathlib import Path
import torch
from .phase10_native import Models
from .phase13_interpolation import merge_gate
from .phase7_cache import cached_forward
from .checkpoint_gate import fp32_distance,passes
from .phase7_native_language import sha256
from .phase5_evaluation import emit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','basis','order','checkpoint','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',default='cuda');a=p.parse_args();a.ghost=a.plans=None
    if a.output.exists():raise FileExistsError(a.output)
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if a.device.startswith('cuda'):torch.cuda.set_per_process_memory_fraction(.55)
    builder=Models(a);model,bases=builder.build('native96',train=True);values=torch.load(a.checkpoint,weights_only=True,map_location=a.device)
    assert set(values)==set(dict(model.named_parameters()));model.load_state_dict(values,strict=False);del values
    gate=merge_gate(model,bases,a.device);assert bases is None and not list(model.parameters())
    tokens=torch.tensor([[1,17,23,31,19]],device=a.device)
    with torch.inference_mode():before,before_cache=cached_forward(model,tokens)
    parent=weakref.ref(builder);teacher=weakref.ref(builder.teacher);del builder;gc.collect()
    assert parent() is None and teacher() is None,'construction parent still retained'
    if a.device.startswith('cuda'):torch.cuda.empty_cache()
    with torch.inference_mode():after,after_cache=cached_forward(model,tokens)
    metrics={'logits':fp32_distance(after,before),'conv':[fp32_distance(x.conv,y.conv) for x,y in zip(after_cache,before_cache)],'ssm':[fp32_distance(x.state,y.state) for x,y in zip(after_cache,before_cache)]}
    assert passes(metrics['logits']) and all(passes(v) for key in ('conv','ssm') for v in metrics[key])
    storage={}
    for value in model.buffers():
        s=value.untyped_storage();storage[(str(value.device),s.data_ptr())]=s.nbytes()
    emit(a.output,{'checkpoint_sha256':sha256(a.checkpoint),'order_sha256':sha256(a.order),'layout':'native96','merge_gate':gate,'parents_released':parent() is None and teacher() is None,'single_runtime_model':True,'unique_weight_storage_bytes':sum(storage.values()),'retained_adapter_parameters':0,'online_basis_bytes':0,'conv_bytes':sum(c.conv.numel()*c.conv.element_size() for c in after_cache),'ssm_bytes':sum(c.state.numel()*c.state.element_size() for c in after_cache),'release_consistency':metrics,'scope':'Standalone single-model inference after weak-reference-verified construction-parent release. Numerical proof only, not Packed/Graph performance or whole-process minimal loading.'})

if __name__=='__main__':main()
