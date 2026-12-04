"""Launch with torchrun; the orchestrator supplies a fully resolved config."""
from reanchor.paths import runtime_environment

runtime_environment()

from reanchor.training.config import ReAnchorArguments
from reanchor.training.trainer import ReAnchorTrainer
from veomni.arguments import parse_args

if __name__ == "__main__":
    ReAnchorTrainer(parse_args(ReAnchorArguments)).train()

