"""Matched recovery with bounded, independently generated capability replay."""
import argparse
import gc
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from .phase8_data import examples, synthetic
from .phase9_eval import read_fixture
from .phase9_native import Schedule, Task, train
from .phase10_native import Models


class ReplaySchedule(Schedule):
    def __init__(self, fixture, language, tok, seed, pad):
        super().__init__(fixture, language, tok, seed, pad)
        self.replay = []
        for i, family in enumerate(synthetic(tok, 'train', 768)):
            for prompt in examples(tok, family, 'narrative' if i % 2 else 'table'):
                ids = list(prompt.ids) + [prompt.choices[prompt.gold]]
                if 129 <= len(ids) <= 288:
                    self.replay.append(Task(ids[:-128], [], ids[-128:], 'retention:synthetic_sequence'))
        if not self.replay:
            raise ValueError('empty replay bank')

    def sample(self, recipe, step, grouped=False, omit=None):
        base = 'B' if recipe in ('P05', 'P10') else recipe
        tasks, width = super().sample(base, step, grouped, omit)
        if step % 4 == 0:
            return tasks, width
        rng = np.random.default_rng(self.seed + 711_000 + step)
        draws = [(rng.random(), int(rng.integers(len(self.replay)))) for _ in tasks]
        probability = {'P05': .05, 'P10': .10}.get(recipe, 0.)
        for i, (value, index) in enumerate(draws):
            if value < probability:
                tasks[i] = self.replay[index]
        # The P10 union determines the same tensor/teacher envelope for all arms.
        return tasks, 288 if any(value < .10 for value, _ in draws) else width



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'tokenizer', 'fixture', 'history', 'output', 'basis'):
        parser.add_argument('--'+key, type=Path, required=True)
    for key in ('ghost', 'order', 'plans'):
        parser.add_argument('--'+key, type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--pad', type=int, default=288)
    parser.add_argument('--runs', nargs='+', required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(args.tokenizer))
    models = Models(args)
    for record in args.runs:
        recipe, layout, seed, steps, objective = record.split(':')
        train(models, layout, read_fixture(args.fixture), read_fixture(args.history), tok,
              args, recipe, int(seed), int(steps), objective, sampler_cls=ReplaySchedule)
        gc.collect()


if __name__ == '__main__':
    main()
