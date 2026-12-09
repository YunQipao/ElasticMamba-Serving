"""Measure live reference cache and merged storage on a specific checkpoint."""
import argparse
from pathlib import Path

import torch

from .phase5_evaluation import emit
from .phase5_reference import ReferenceMamba, checkpoint
from .phase7_cache import cached_forward
from .phase7_native_language import sha256
from .phase8_native import allocate_parameters, order_for


def unique_size(tensors):
    seen = {}
    for value in tensors:
        storage = value.untyped_storage()
        seen[storage.data_ptr()] = storage.nbytes()
    return sum(seen.values())


@torch.inference_mode()
def merge(model):
    for layer in model.layers:
        if "w_out_a" in layer.adapted:
            a,b = layer.adapted["w_out_a"],layer.adapted["w_out_b"]
            layer.w_out = layer.w_out + 2*(b@a)
            del layer.adapted["w_out_a"]
            del layer.adapted["w_out_b"]
        layer.merge_bc()
        for k in ("a","dt_bias","gate_gamma"):
            if k in layer._parameters:
                value = layer._parameters.pop(k).detach()
                layer.register_buffer(k,value)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--adapter",type=Path)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--ghost",type=Path)
    group.add_argument("--bass-order",type=Path)
    p.add_argument("--extent",default="bc",choices=("bc","retention","output"))
    a=p.parse_args()
    torch.set_num_threads(4)
    weights,n=checkpoint(a.model)
    rows={}
    for rank in (128,112):
        model=ReferenceMamba(weights,n,None if rank==128 else [x[:112] for x in order_for(a.ghost,a.bass_order)])
        train_bytes=0
        check=None
        selected=a.adapter if rank==112 else None
        if selected:
            allocate_parameters(model,a.extent)
            params=torch.load(selected,weights_only=True,map_location="cpu")
            assert set(params)==set(dict(model.named_parameters()))
            model.load_state_dict(params,strict=False)
            train_bytes=unique_size(model.parameters())
            x=torch.tensor([[12,117,948,31,872,6]])
            first=model(x)
            merge(model)
            second=model(x)
            check=float((first-second).abs().max())
            torch.testing.assert_close(first,second,atol=.002,rtol=.0002)
        ids=torch.tensor([[12,117,948,31,872,6]])
        _,state=cached_forward(model,ids)
        rows[str(rank)]={"state_bytes":unique_size(x.state for x in state),
                         "conv_bytes":unique_size(x.conv for x in state),
                         "unique_weight_bytes":unique_size(model.buffers()),
                         "train_parameter_bytes":train_bytes,"merged_adapter_bytes":unique_size(model.parameters()),
                         "adapter_sha256":sha256(selected) if selected else None,
                         "merge_max_abs":check,"cache_scope":"FP32 reference, K-1 preceding Conv activations"}
    emit(a.output,rows)


if __name__=="__main__":
    main()
