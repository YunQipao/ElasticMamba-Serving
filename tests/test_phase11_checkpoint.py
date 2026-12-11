"""A frozen-input SSM gradient check, including a deliberately broken path."""
import unittest

import torch
from torch.nn import functional as F

from elasticmamba.checkpoint_gate import passes
from elasticmamba.phase5_reference import ReferenceMamba
from elasticmamba.phase9_future import _gradient_metrics
from elasticmamba.phase11_shared import checkpointed_forward


def model():
    rng = torch.Generator().manual_seed(111147)
    random = lambda *shape: .2*torch.randn(*shape, generator=rng)
    d, width, heads, rank = 8, 16, 2, 4
    weights = {'backbone.embedding.weight': random(23, d), 'backbone.norm_f.weight': torch.ones(d)}
    for index in range(2):
        prefix = f'backbone.layers.{index}.'
        weights[prefix+'norm.weight'] = torch.ones(d)
        for key, value in {
            'in_proj.weight': random(2*width+2*rank+heads, d),
            'conv1d.weight': random(width+2*rank, 1, 4),
            'conv1d.bias': random(width+2*rank),
            'out_proj.weight': random(d, width), 'norm.weight': torch.ones(width),
            'A_log': torch.zeros(heads), 'D': torch.ones(heads), 'dt_bias': torch.zeros(heads),
        }.items():
            weights[prefix+'mixer.'+key] = value
    result = ReferenceMamba(weights, 2)
    for layer in result.layers:
        layer.adapt_bc()
    return result


def evaluate(checkpointed, detach=False):
    current = model()
    if detach:
        current.layers[0].register_forward_hook(lambda module, arguments, output: output.detach())
    ids = torch.tensor([[1, 4, 8, 2, 9, 3, 6], [2, 7, 1, 5, 4, 6, 9]])
    positions = torch.tensor([[4, 6], [4, 6]])
    logits = (checkpointed_forward(current, ids, positions) if checkpointed
              else current(ids, positions=positions))
    teacher = torch.randn(logits.shape, generator=torch.Generator().manual_seed(111153)).log_softmax(-1)
    target = torch.tensor([[3, 4], [5, 6]])
    loss = .75*F.cross_entropy(logits.flatten(0, 1), target.flatten()) + .25*F.kl_div(
        logits.log_softmax(-1), teacher, log_target=True, reduction='none').sum(-1).mean()
    loss.backward()
    gradients = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
                 for p in current.parameters()]
    return logits.detach(), gradients


class CheckpointGradientTest(unittest.TestCase):
    def test_layer_checkpoint_preserves_ssm_gradients(self):
        expected, gradients = evaluate(False)
        actual, candidate = evaluate(True)
        torch.testing.assert_close(actual, expected, atol=.002, rtol=.0002)
        self.assertGreater(sum(g.square().sum().item() for g in gradients), 1e-8)
        self.assertTrue(passes(_gradient_metrics(candidate, gradients)))

    def test_detached_block_fails_relative_gradient_gate(self):
        _, gradients = evaluate(False)
        _, broken = evaluate(True, detach=True)
        self.assertFalse(passes(_gradient_metrics(broken, gradients)))


if __name__ == '__main__':
    unittest.main()
