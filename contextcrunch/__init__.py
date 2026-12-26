"""ContextCrunch — drop old context without breaking the tool-call protocol."""
__version__ = "0.1.0"

from .crunch import Block, CrunchResult, build_blocks, crunch, estimate_tokens

__all__ = ["Block", "CrunchResult", "build_blocks", "crunch", "estimate_tokens"]

