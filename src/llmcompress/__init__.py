"""Experimental LLM compression research toolkit.

All APIs are pre-freeze research interfaces until cross-model evidence is
recorded in the research registries.
"""

from .accounting import ByteAccount, EffectiveBits
from .inspection import inspect_path

__all__ = ["ByteAccount", "EffectiveBits", "inspect_path"]
__version__ = "0.1.0a0"
