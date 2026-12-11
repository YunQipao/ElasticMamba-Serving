"""Narrow compatibility for Mamba releases predating the determinism utility.

The upstream wrapper returns the input list in ordinary non-deterministic mode.
This fallback supports only that branch, without altering any kernel arithmetic.
"""
import os

import torch


def legacy_autotune_configs(configs):
    deterministic = os.environ.get('MAMBA_DETERMINISTIC')
    enabled = deterministic[0] == '1' if deterministic else torch.are_deterministic_algorithms_enabled()
    if configs and enabled:
        raise RuntimeError('The legacy compatibility wrapper does not implement deterministic autotuning')
    return configs
