"""
OpenAI integration for loop detection and tracing.

Provides a wrapper around OpenAI's chat completions API.
"""

from typing import Optional, Any, Dict, List
from functools import wraps
import time

try:
    import openai
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False
    openai = None

from ..detector import LoopDetector
from ..tracer import Tracer


class OpenAIWrapper:
    """
    Wrapper around OpenAI client with automatic loop detection and tracing.
    
    Example:
        from agent_loop_detector.integrations import OpenAIWrapper
        
        wrapper = OpenAIWrapper()
        
        # Use like normal OpenAI client
        response = wrapper.chat_completion(
            model="gpt-4",
            messages=[{"role": "user", "content": "Hello!"}]
        )
        
        # Check for loops
        if wrapper.loop_detected:
            print("Warning: Loop detected!")
        
        # Get trace
        wrapper.tracer.print_summary()
    """
    
    def __init__(
        self,
        client: Optional[Any] = None,
        detector: Optional[LoopDetector] = None,
        tracer: Optional[Tracer] = None,
        auto_trace: bool = True,
    ):
        """
        Initialize the OpenAI wrapper.
        
        Args:
            client: Optional OpenAI client instance. If not provided, creates one.
            detector: Optional LoopDetector. If not provided, creates one.
            tracer: Optional Tracer. If not provided, creates one.
            auto_trace: Whether to automatically trace all calls.
        """
        if not HAS_OPENAI:
            raise ImportError("openai package not installed. Run: pip install openai")
        
        self.client = client or openai.OpenAI()
        self.detector = detector or LoopDetector()
        self.tracer = tracer or Tracer(detector=self.detector)
        self.auto_trace = auto_trace
        self.loop_detected = False
        self._last_loop_event = None
    
    def chat_completion(
        self,
        messages: List[Dict[str, str]],
        model: str = "gpt-4",
        **kwargs
    ) -> Any:
        """
        Create a chat completion with loop detection.
        
        Args:
            messages: List of message dicts
            model: Model to use
            **kwargs: Additional arguments passed to OpenAI
            
        Returns:
            OpenAI ChatCompletion response
        """
        start_time = time.time()
        
        response = self.client.chat.completions.create(
            model=model,
            messages=messages,
            **kwargs
        )
        
        latency_ms = (time.time() - start_time) * 1000
        
        # Extract token counts if available
        tokens_in = None
        tokens_out = None
        if hasattr(response, 'usage') and response.usage:
            tokens_in = response.usage.prompt_tokens
            tokens_out = response.usage.completion_tokens
        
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
        if hasattr(response, 'choices') and response.choices:
            return response.choices[0].message.content or ""
        return str(response)


def wrap_openai(
    client: Any,
    detector: Optional[LoopDetector] = None,
) -> 'OpenAIWrapper':
    """
    Convenience function to wrap an existing OpenAI client.
    
    Args:
        client: OpenAI client instance
        detector: Optional LoopDetector
        
    Returns:
        OpenAIWrapper instance
    """
    return OpenAIWrapper(client=client, detector=detector)
