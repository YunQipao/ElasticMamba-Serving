"""Loader for the standard ReplaySSM Triton path, not its Blackwell low_precision kernels.

Run as python -m elasticmamba.phase17_replay RAW_DIRECTORY OUTPUT_FILE.
Raw files are from Johnny-Liou/ReplaySSM 73a9592e9d8a2268620e8883a82f5cec7442ed36.
"""
from pathlib import Path
from hashlib import sha256


def materialize(folder,output):
    def read(name,digest):
        data=(folder/('ReplaySSM_'+name+'.py')).read_bytes()
        assert sha256(data).hexdigest()==digest
        return data.decode()
    raw=read('selective_state_update_replayssm_output_only','4608a9f54cd66c8b72efc8ad1ae97ac2900a206d032a062fdcac19aa3768fe3e')
    helpers=read('mamba_ssm','a4515ec7895b40ed878cf380445034b25faa61fbaa799d96c49217bbdfd7e400')
    config=read('replayssm_config','e6e0799895c55a1bd91d007e5789bf5d2714a62cee47fe6fe3597509bd144097')
    config=config.replace('from vllm.platforms import current_platform','current_platform=None').replace('from vllm.triton_utils import triton','import triton')
    header=raw[:raw.index('from vllm')]+'import triton.language as tl\nNULL_BLOCK_ID=-1\nTRITON3=True\n'
    funcs=helpers[helpers.index('if TRITON3:'):]
    out=header+config+'\n'+funcs[:funcs.index('@triton.heuristics')]+raw[raw.index('@triton.heuristics'):]
    output.write_text(out.replace('torch.accelerator.device_index','torch.cuda.device'))


if __name__=='__main__':
    import sys
    materialize(*map(Path,sys.argv[1:]))
