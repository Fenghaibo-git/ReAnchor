"""Qwen3 block diffusion with an explicit training/inference contract."""

from .contract import BDContract

__all__ = ["BDContract", "Qwen3BDInference", "GenerationResult"]


def __getattr__(name):
    if name in {"Qwen3BDInference", "GenerationResult"}:
        from . import engine

        return getattr(engine, name)
    raise AttributeError(name)
