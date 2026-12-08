"""Whole-model CPU request entry point for a physical Mamba2 tier plan."""
from dataclasses import dataclass

import torch
import torch.nn.functional as F


def rms(x, scale):
    return F.rms_norm(x, (x.shape[-1],), scale, eps=1e-5)


@dataclass(frozen=True, eq=False)
class LanguageModel:
    tiers: tuple
    prenorm: tuple
    embedding: torch.Tensor
    final_norm: torch.Tensor

    def __post_init__(self):
        if not self.tiers or len(self.tiers) != len(self.prenorm):
            raise ValueError("each layer needs a tier and a residual normalization")

    def start(self, batch, history=None):
        return LanguageRequest(self, batch, history)


class LanguageRequest:
    def __init__(self, model, batch, history):
        self._model = model
        self.batch = batch
        if history is not None and (history._model is not model or history.batch != batch):
            raise ValueError("history requires the same model and tier plan, or explicit replay")
        previous = history.layers if history is not None else (None,) * len(model.tiers)
        self.layers = tuple(tier.start(batch, earlier) for tier, earlier in zip(model.tiers, previous))

    def _embed(self, tokens):
        if not torch.is_tensor(tokens) or tokens.device.type != "cpu" or tokens.dtype != torch.long:
            raise ValueError("expected a CPU tensor of integer token IDs")
        if tokens.numel() and (tokens.min() < 0 or tokens.max() >= len(self._model.embedding)):
            raise ValueError("token IDs outside the vocabulary")
        return self._model.embedding[tokens]

    @torch.inference_mode()
    def prefill(self, tokens):
        if tokens.ndim != 2 or tokens.shape[0] != self.batch:
            raise ValueError("expected token IDs [batch, length]")
        residual = self._embed(tokens)
        for layer, weight in zip(self.layers, self._model.prenorm):
            x = rms(residual, weight).numpy()
            residual = residual + torch.from_numpy(layer.prefill(x))
        return F.linear(rms(residual, self._model.final_norm), self._model.embedding)

    @torch.inference_mode()
    def decode(self, tokens):
        if tokens.ndim != 1 or tokens.shape[0] != self.batch:
            raise ValueError("expected one token ID per request")
        residual = self._embed(tokens)
        for layer, weight in zip(self.layers, self._model.prenorm):
            x = rms(residual, weight).numpy()
            residual = residual + torch.from_numpy(layer.decode(x))
        return F.linear(rms(residual, self._model.final_norm), self._model.embedding)

    def cache_bytes(self):
        return (sum(layer.cache.conv.nbytes for layer in self.layers),
                sum(layer.cache.ssm.nbytes for layer in self.layers))
