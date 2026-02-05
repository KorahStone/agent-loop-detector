"""
Agent Loop Detector - Detect and debug loops in AI agent execution.

A lightweight library that helps developers identify when their AI agents
get stuck in loops, with full execution tracing for debugging.
"""

from .detector import LoopDetector, LoopDetectedError
from .tracer import Tracer, Span
from .similarity import SimilarityChecker

__version__ = "0.1.0"
__all__ = [
    "LoopDetector",
    "LoopDetectedError", 
    "Tracer",
    "Span",
    "SimilarityChecker",
]
