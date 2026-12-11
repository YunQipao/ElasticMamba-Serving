"""Official quantized Full reference: quality and actual cache dtype accounting."""
import argparse
from collections import Counter
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .phase5_evaluation import emit
from .phase7_native_language import sha256
from .phase8_native import score as historical_score
from .phase9_eval import evaluate, read_fixture


def cache_ledger(cache):
    result = {'conv': Counter(), 'ssm': Counter()}
    for conv, state in cache.values():
        for key, tensor in (('conv', conv), ('ssm', state)):
            result[key][str(tensor.dtype)] += tensor.untyped_storage().nbytes()
    return {key: dict(value) for key, value in result.items()}


class Positioned:
    def __init__(self, model):
        self.model = model

    def __call__(self, ids, positions=None, choices=None, bases=None):
        if bases is not None:
            raise ValueError('official quantized reference has no project-specific basis')
        # Official quantized embedding kernels expect a contiguous token buffer.
        logits = self.model(ids.contiguous(), num_last_tokens=0).logits.float()
        if positions is not None:
            rows = torch.arange(ids.size(0), device=ids.device)
            logits = logits[rows, positions] if positions.ndim == 1 else logits[rows[:, None], positions]
        if choices is not None:
            logits = logits.gather(-1, choices)
        if not torch.isfinite(logits).all():
            raise ValueError('nonfinite official quantized logits')
        return logits


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'tokenizer', 'history', 'benchmark', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    from quamba.quamba_mixer_seq import QuambaLMHeadModel
    from mamba_ssm.utils.generation import InferenceParams
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    model = QuambaLMHeadModel.from_pretrained(str(args.model), device='cuda').eval()
    unique, weights = set(), Counter()
    for tensor in (*model.parameters(), *model.buffers()):
        storage = tensor.untyped_storage()
        if storage.data_ptr() not in unique:
            unique.add(storage.data_ptr())
            weights[str(tensor.dtype)] += storage.nbytes()
    graph_cache = model.allocate_inference_cache(1, 136)
    graph_ledger = cache_ledger(graph_cache)
    del graph_cache
    context = InferenceParams(max_seqlen=136, max_batch_size=1)
    ids = torch.arange(1, 129, device='cuda')[None]
    logits = model(ids, inference_params=context, num_last_tokens=1).logits
    if not torch.isfinite(logits).all():
        raise ValueError('nonfinite official cached prefill')
    eager_ledger = cache_ledger(context.key_value_memory_dict)
    for i in range(8):
        context.seqlen_offset = 128+i
        logits = model(logits[:, -1].argmax(-1)[:, None], inference_params=context,
                       num_last_tokens=1).logits
        if not torch.isfinite(logits).all():
            raise ValueError('nonfinite official cached decode')
    ledger = {'checkpoint_sha256': sha256(args.model/'pytorch_model.bin'),
              'weights_by_dtype_bytes': dict(weights), 'graph_allocation_api': graph_ledger,
              'eager_after_prefill': eager_ledger,
              'eager_after_8_decode': cache_ledger(context.key_value_memory_dict),
              'torch': str(torch.__version__), 'cuda_runtime': torch.version.cuda,
              'scope': 'official pretrained W8A8 Full; no matched recovery; graph API allocation is not a completed graph execution; quantized approximate model, not FP32 equivalence'}
    emit(args.output/'ledger.json', ledger)
    del context, logits
    torch.cuda.empty_cache()
    positioned = Positioned(model)
    # Ensure the positioned interface returns exactly the official causal logits.
    sample = torch.tensor([[1, 2, 3, 4]], device='cuda')
    direct = model(sample, num_last_tokens=0).logits.float()
    selected = positioned(sample, positions=torch.tensor([[1, 3]], device='cuda'))
    torch.testing.assert_close(selected, direct[:, [1, 3]], atol=0, rtol=0)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    result = evaluate(positioned, args.benchmark, tokenizer, 'cuda', splits=('blind',),
                      open_limit=128, batch=4)
    result['historical'] = historical_score(positioned, read_fixture(args.history), 'cuda')
    emit(args.output/'official-w8a8-quality.json', {'name': 'official-w8a8', 'layout': 'quantized-full',
         'checkpoint_sha256': ledger['checkpoint_sha256'], 'scores': result})


if __name__ == '__main__':
    main()
