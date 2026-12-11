"""Checkpoint-bound article QA evaluation, with an explicit common scoring batch."""
import argparse
import gc
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .phase10_native import Models
from .phase5_evaluation import emit
from .phase7_cache import cached_forward
from .phase7_native_language import sha256
from .phase8_native import score as historical_score
from .phase9_eval import read_fixture, evaluate
from .phase9_native import size


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('model','basis','tokenizer','benchmark','history','output'):
        p.add_argument('--'+key,type=Path,required=True)
    for key in ('order','plans','ghost'):
        p.add_argument('--'+key,type=Path)
    p.add_argument('--evaluate',nargs='+',required=True)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--open-limit',type=int,default=320)
    p.add_argument('--old-metrics',action='store_true')
    p.add_argument('--device',default='cuda')
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    tok=Tokenizer.from_file(str(args.tokenizer))
    fixture=read_fixture(args.benchmark)
    models=Models(args)
    args.output.mkdir(parents=True,exist_ok=True)
    for spec in args.evaluate:
        name,layout,saved=spec.split(':',2)
        output=args.output/(name+'-quality.json')
        if output.exists():raise FileExistsError(output)
        model,bases=models.build(layout,train=bool(saved))
        digest=None;adapter=0
        if saved:
            values=torch.load(saved,weights_only=True,map_location=args.device)
            if set(values)!=set(dict(model.named_parameters())):raise ValueError('checkpoint keys do not match layout')
            model.load_state_dict(values,strict=False);digest=sha256(Path(saved));adapter=size(model.parameters())
            for layer in model.layers:layer.merge_bc()
            del values
        _,cache=cached_forward(model,torch.tensor([[1,7,14,22]],device=args.device),bases=bases)
        storage={'conv_bytes':size(c.conv for c in cache),'ssm_bytes':size(c.state for c in cache),
                 'unique_weights_bytes':size(model.buffers()),'adapter_bytes_before_merge':adapter,
                 'retained_adapter_bytes':size(model.parameters()),'online_basis_bytes':size(bases) if bases else 0}
        rows=evaluate(model,fixture,tok,args.device,bases=bases,splits=('blind',),open_limit=args.open_limit,batch=args.batch)
        if args.old_metrics:rows['historical']=historical_score(model,read_fixture(args.history),args.device,bases=bases)
        emit(output,{'name':name,'layout':layout,'checkpoint_sha256':digest,'fp32_reference_layout':storage,
                     'fixture_sha256':sha256(args.benchmark),'basis_sha256':sha256(args.basis),
                     'tokenizer_sha256':sha256(args.tokenizer),'order_sha256':sha256(args.order) if args.order else None,'scoring_batch':args.batch,'scores':rows})
        print('quality_done',name,flush=True)
        del model,bases,cache
        gc.collect()


if __name__=='__main__':main()
