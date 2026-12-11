"""Bounded official embedding stride diagnostic and corrected language-only replay."""
import argparse
from pathlib import Path

import torch

from .phase5_evaluation import emit
from .phase7_native_language import sha256
from .phase8_native import score
from .phase9_eval import read_fixture
from .phase11_quant_reference import Positioned


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'history', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--mode', choices=('embedding', 'language'), required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.mode == 'embedding':
        from quamba.qEmbedding import W8O16Embedding
        raw = torch.load(args.model/'pytorch_model.bin', weights_only=True, map_location='cpu')
        weight = raw['backbone.embedding.weight']
        scales = raw['backbone.embedding.scales']
        layer = W8O16Embedding(*weight.shape, device='cuda')
        layer.load_state_dict({'weight': weight, 'scales': scales})
        del raw, weight, scales
        ids = torch.arange(1, 19, device='cuda').view(3, 6)[:, :-1]
        strided = layer(ids)
        contiguous = layer(ids.contiguous())
        expected = layer.weight[ids].half()*layer.scales[ids][..., None]
        row = {'mode': 'embedding', 'shape': list(ids.shape), 'strides': list(ids.stride()),
               'tokens_changed_by_contiguous_input': int((strided != contiguous).any(-1).sum()),
               'strided_vs_contiguous_max_abs': float((strided-contiguous).abs().max()),
               'contiguous_vs_indexed_dequant_max_abs': float((contiguous-expected).abs().max()),
               'contiguous_matches_indexed_dequant': bool(torch.allclose(contiguous, expected, atol=.002, rtol=.0002)),
               'scope': 'official embedding kernel interface only; no model-quality conclusion from strided inputs'}
    else:
        from quamba.quamba_mixer_seq import QuambaLMHeadModel
        model = QuambaLMHeadModel.from_pretrained(str(args.model), device='cuda').eval()
        data = read_fixture(args.history)
        data['prompts'] = {}
        historical = score(Positioned(model), data, 'cuda')
        row = {'mode': 'language', 'checkpoint_sha256': sha256(args.model/'pytorch_model.bin'),
               'historical': historical, 'interface': 'contiguous token tensor at the official embedding boundary',
               'scope': 'corrects language-only strided input; original positioned QA/LAMBADA already use contiguous tensors; raw first result retained'}
    emit(args.output, row)


if __name__ == '__main__':
    main()
