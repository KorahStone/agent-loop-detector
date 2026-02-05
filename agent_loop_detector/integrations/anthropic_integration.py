"""
Anthropic integration for loop detection and tracing.

Provides a wrapper around Anthropic's messages API.
"""

from typing import Optional, Any, Dict, List
from functools import wraps
import time

try:
    import anthropic
    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False
    anthropic = None

from ..detector import LoopDetector
from ..tracer import Tracer


class AnthropicWrapper:
    """
    Wrapper around Anthropic client with automatic loop detection and tracing.
    
    Example:
        from agent_loop_detector.integrations import AnthropicWrapper
        
        wrapper = AnthropicWrapper()
        
        # Use like normal Anthropic client
        response = wrapper.messages_create(
            model="claude-3-opus-20240229",
            messages=[{"role": "user", "content": "Hello!"}]
        )
        
        # Check for loops
        if wrapper.loop_detected:
            print("Warning: Loop detected!")
    """
    
    def __init__(
        self,
        client: Optional[Any] = None,
        detector: Optional[LoopDetector] = None,
        tracer: Optional[Tracer] = None,
        auto_trace: bool = True,
    ):
        """
        Initialize the Anthropic wrapper.
        
        Args:
            client: Optional Anthropic client instance. If not provided, creates one.
            detector: Optional LoopDetector. If not provided, creates one.
            tracer: Optional Tracer. If not provided, creates one.
            auto_trace: Whether to automatically trace all calls.
        """
        if not HAS_ANTHROPIC:
            raise ImportError("anthropic package not installed. Run: pip install anthropic")
        
        self.client = client or anthropic.Anthropic()
        self.detector = detector or LoopDetector()
        self.tracer = tracer or Tracer(detector=self.detector)
        self.auto_trace = auto_trace
        self.loop_detected = False
        self._last_loop_event = None
    
    def messages_create(
        self,
        messages: List[Dict[str, Any]],
        model: str = "claude-3-opus-20240229",
        max_tokens: int = 1024,
        **kwargs
    ) -> Any:
        """
        Create a message with loop detection.
        
        Args:
            messages: List of message dicts
            model: Model to use
            max_tokens: Maximum tokens in response
            **kwargs: Additional arguments passed to Anthropic
            
        Returns:
            Anthropic Message response
        """
        start_time = time.time()
        
        response = self.client.messages.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            **kwargs
        )
        
        latency_ms = (time.time() - start_time) * 1000
        
        # Extract token counts if available
        tokens_in = None
        tokens_out = None
        if hasattr(response, 'usage') and response.usage:
            tokens_in = response.usage.input_tokens
            tokens_out = response.usage.output_tokens
        
        # Log to tracer
        if self.auto_trace:
            loop_event = self.tracer.log_llm_call(
                prompt=messages,
                response=response,
                model=model,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                latency_ms=latency_ms,
            )
            
            if loop_event:
                self.loop_detected = True
                self._last_loop_event = loop_event
        
        return response
    
    def get_content(self, response: Any) -> str:
        """Extract text content from a response."""
        if hasattr(response, 'content') and response.content:
            # Anthropic returns a list of content blocks
            texts = []
            for block in response.content:
                if hasattr(block, 'text'):
                    texts.append(block.text)
            return "\n".join(texts)
        return str(response)


def wrap_anthropic(
    client: Any,
    detector: Optional[LoopDetector] = None,
) -> 'AnthropicWrapper':
    """
    Convenience function to wrap an existing Anthropic client.
    
    Args:
        client: Anthropic client instance
        detector: Optional LoopDetector
        
    Returns:
        AnthropicWrapper instance
    """
    return AnthropicWrapper(client=client, detector=detector)
