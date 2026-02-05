"""
Loop detection for AI agent outputs.

Detects when an agent is producing repetitive or looping outputs.
"""

from typing import List, Optional, Callable, Any
from dataclasses import dataclass, field
from datetime import datetime
from functools import wraps

from .similarity import SimilarityChecker


class LoopDetectedError(Exception):
    """Raised when a loop is detected in agent output."""
    
    def __init__(self, message: str, outputs: List[str], similarity_scores: List[float]):
        super().__init__(message)
        self.outputs = outputs
        self.similarity_scores = similarity_scores


@dataclass
class LoopEvent:
    """Record of a detected loop."""
    timestamp: datetime
    outputs: List[str]
    similarity_scores: List[float]
    consecutive_count: int


@dataclass 
class DetectorStats:
    """Statistics about loop detection."""
    total_outputs: int = 0
    loops_detected: int = 0
    max_consecutive_similar: int = 0
    events: List[LoopEvent] = field(default_factory=list)


class LoopDetector:
    """
    Detect loops in AI agent output.
    
    Monitors a sliding window of recent outputs and alerts when
    outputs become too similar (indicating the agent is stuck in a loop).
    
    Example:
        detector = LoopDetector(similarity_threshold=0.85, max_consecutive=3)
        
        for response in agent_responses:
            loop_info = detector.check(response)
            if loop_info:
                print(f"Loop detected! {loop_info}")
                break
    """
    
    def __init__(
        self,
        similarity_threshold: float = 0.85,
        window_size: int = 10,
        max_consecutive: int = 3,
        algorithm: str = 'jaccard',
        on_loop: Optional[Callable[['LoopEvent'], Any]] = None,
        raise_on_loop: bool = False,
    ):
        """
        Initialize the loop detector.
        
        Args:
            similarity_threshold: How similar outputs need to be (0-1) to count as "same"
            window_size: How many recent outputs to keep in memory
            max_consecutive: How many consecutive similar outputs trigger a loop alert
            algorithm: Similarity algorithm ('jaccard', 'cosine', 'levenshtein', 'combined')
            on_loop: Callback function when loop is detected
            raise_on_loop: If True, raise LoopDetectedError when loop detected
        """
        self.similarity_threshold = similarity_threshold
        self.window_size = window_size
        self.max_consecutive = max_consecutive
        self.raise_on_loop = raise_on_loop
        self.on_loop = on_loop
        
        self.similarity_checker = SimilarityChecker(algorithm)
        self.outputs: List[str] = []
        self.consecutive_similar: int = 0
        self.stats = DetectorStats()
    
    def _extract_text(self, output: Any) -> str:
        """Extract text content from various output formats."""
        if isinstance(output, str):
            return output
        
        # Handle common LLM response formats
        if hasattr(output, 'content'):
            return str(output.content)
        if hasattr(output, 'text'):
            return str(output.text)
        if hasattr(output, 'message'):
            msg = output.message
            if hasattr(msg, 'content'):
                return str(msg.content)
            return str(msg)
        
        # Handle dict-like responses
        if isinstance(output, dict):
            for key in ['content', 'text', 'message', 'response', 'output']:
                if key in output:
                    return self._extract_text(output[key])
        
        # Fallback to string conversion
        return str(output)
    
    def check(self, output: Any) -> Optional[LoopEvent]:
        """
        Check an output for loop behavior.
        
        Args:
            output: The agent output to check (string or LLM response object)
            
        Returns:
            LoopEvent if a loop is detected, None otherwise
            
        Raises:
            LoopDetectedError: If raise_on_loop=True and loop is detected
        """
        text = self._extract_text(output)
        self.stats.total_outputs += 1
        
        # Check similarity with recent outputs
        similarity_scores = []
        is_similar_to_recent = False
        
        if self.outputs:
            # Compare with most recent output
            recent_similarity = self.similarity_checker.similarity(text, self.outputs[-1])
            similarity_scores.append(recent_similarity)
            
            if recent_similarity >= self.similarity_threshold:
                is_similar_to_recent = True
                self.consecutive_similar += 1
            else:
                self.consecutive_similar = 1  # Reset to 1 (this output counts)
        else:
            # First output
            self.consecutive_similar = 1
        
        # Also check against older outputs in window for pattern detection
        for old_output in self.outputs[:-1]:
            sim = self.similarity_checker.similarity(text, old_output)
            similarity_scores.append(sim)
        
        # Update window
        self.outputs.append(text)
        if len(self.outputs) > self.window_size:
            self.outputs.pop(0)
        
        # Track max consecutive
        self.stats.max_consecutive_similar = max(
            self.stats.max_consecutive_similar, 
            self.consecutive_similar
        )
        
        # Check if loop threshold exceeded (consecutive_similar includes current)
        if self.consecutive_similar >= self.max_consecutive:
            event = LoopEvent(
                timestamp=datetime.now(),
                outputs=self.outputs[-self.max_consecutive:],
                similarity_scores=similarity_scores[:self.max_consecutive],
                consecutive_count=self.consecutive_similar,
            )
            
            self.stats.loops_detected += 1
            self.stats.events.append(event)
            
            # Reset counter to allow continued monitoring
            self.consecutive_similar = 0
            
            # Trigger callback
            if self.on_loop:
                self.on_loop(event)
            
            # Optionally raise
            if self.raise_on_loop:
                raise LoopDetectedError(
                    f"Loop detected: {self.consecutive_similar} consecutive similar outputs",
                    outputs=event.outputs,
                    similarity_scores=event.similarity_scores,
                )
            
            return event
        
        return None
    
    def reset(self):
        """Reset the detector state."""
        self.outputs = []
        self.consecutive_similar = 0
        # Note: stats are preserved across reset
    
    def watch(self, func: Callable) -> Callable:
        """
        Decorator to automatically check function outputs for loops.
        
        Example:
            @detector.watch
            def call_llm(prompt):
                return openai.chat.completions.create(...)
        """
        @wraps(func)
        def wrapper(*args, **kwargs):
            result = func(*args, **kwargs)
            self.check(result)
            return result
        return wrapper
    
    def get_stats(self) -> DetectorStats:
        """Get detection statistics."""
        return self.stats
    
    def get_recent_outputs(self) -> List[str]:
        """Get the recent outputs in the window."""
        return self.outputs.copy()
