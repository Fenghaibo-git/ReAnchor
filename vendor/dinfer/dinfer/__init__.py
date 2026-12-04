"""Minimal Qwen3 inference subset from dInfer."""
from .decoding.qwen3_bd import Qwen3BlockDiffusionLLM

def __getattr__(name):
    if name == "Qwen3BDInference":
        from .qwen3_bd.engine import Qwen3BDInference
        return Qwen3BDInference
    raise AttributeError(name)
