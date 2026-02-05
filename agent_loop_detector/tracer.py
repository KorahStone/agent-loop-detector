"""
Execution tracing for AI agents.

Provides observability into agent execution for debugging.
"""

from typing import List, Optional, Dict, Any, Union
from dataclasses import dataclass, field
from datetime import datetime
from contextlib import contextmanager
import json
import uuid

from .detector import LoopDetector


@dataclass
class LLMCall:
    """Record of an LLM API call."""
    timestamp: datetime
    prompt: Any
    response: Any
    model: Optional[str] = None
    tokens_in: Optional[int] = None
    tokens_out: Optional[int] = None
    latency_ms: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolCall:
    """Record of a tool/function call."""
    timestamp: datetime
    tool_name: str
    arguments: Dict[str, Any]
    result: Any
    success: bool = True
    error: Optional[str] = None
    latency_ms: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Span:
    """
    A span represents a unit of work in the agent execution.
    
    Spans can be nested to represent hierarchical execution.
    """
    id: str
    name: str
    start_time: datetime
    end_time: Optional[datetime] = None
    parent_id: Optional[str] = None
    llm_calls: List[LLMCall] = field(default_factory=list)
    tool_calls: List[ToolCall] = field(default_factory=list)
    children: List['Span'] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    
    @property
    def duration_ms(self) -> Optional[float]:
        """Get span duration in milliseconds."""
        if self.end_time is None:
            return None
        delta = self.end_time - self.start_time
        return delta.total_seconds() * 1000
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert span to dictionary for serialization."""
        return {
            'id': self.id,
            'name': self.name,
            'start_time': self.start_time.isoformat(),
            'end_time': self.end_time.isoformat() if self.end_time else None,
            'duration_ms': self.duration_ms,
            'parent_id': self.parent_id,
            'llm_calls': [
                {
                    'timestamp': call.timestamp.isoformat(),
                    'prompt': _safe_serialize(call.prompt),
                    'response': _safe_serialize(call.response),
                    'model': call.model,
                    'tokens_in': call.tokens_in,
                    'tokens_out': call.tokens_out,
                    'latency_ms': call.latency_ms,
                    'metadata': call.metadata,
                }
                for call in self.llm_calls
            ],
            'tool_calls': [
                {
                    'timestamp': call.timestamp.isoformat(),
                    'tool_name': call.tool_name,
                    'arguments': _safe_serialize(call.arguments),
                    'result': _safe_serialize(call.result),
                    'success': call.success,
                    'error': call.error,
                    'latency_ms': call.latency_ms,
                    'metadata': call.metadata,
                }
                for call in self.tool_calls
            ],
            'children': [child.to_dict() for child in self.children],
            'metadata': self.metadata,
            'error': self.error,
        }


def _safe_serialize(obj: Any) -> Any:
    """Safely serialize an object for JSON."""
    if obj is None:
        return None
    if isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, (list, tuple)):
        return [_safe_serialize(item) for item in obj]
    if isinstance(obj, dict):
        return {str(k): _safe_serialize(v) for k, v in obj.items()}
    
    # Try to get content from common LLM response objects
    if hasattr(obj, 'model_dump'):
        try:
            return obj.model_dump()
        except:
            pass
    if hasattr(obj, 'to_dict'):
        try:
            return obj.to_dict()
        except:
            pass
    if hasattr(obj, '__dict__'):
        try:
            return {k: _safe_serialize(v) for k, v in obj.__dict__.items() 
                   if not k.startswith('_')}
        except:
            pass
    
    return str(obj)


class Tracer:
    """
    Trace AI agent execution for debugging and observability.
    
    Example:
        tracer = Tracer()
        
        with tracer.span("agent_turn") as span:
            response = call_llm(prompt)
            tracer.log_llm_call(prompt, response)
            
            if response.tool_calls:
                with tracer.span("tool_execution"):
                    result = execute_tool(response.tool_calls[0])
                    tracer.log_tool_call("search", {"query": "..."}, result)
        
        tracer.export("trace.json")
    """
    
    def __init__(
        self,
        detector: Optional[LoopDetector] = None,
        auto_detect_loops: bool = True,
    ):
        """
        Initialize the tracer.
        
        Args:
            detector: Optional LoopDetector for automatic loop detection
            auto_detect_loops: If True and no detector provided, create one
        """
        self.root_spans: List[Span] = []
        self._span_stack: List[Span] = []
        self._all_spans: Dict[str, Span] = {}
        
        if detector:
            self.detector = detector
        elif auto_detect_loops:
            self.detector = LoopDetector()
        else:
            self.detector = None
    
    @property
    def current_span(self) -> Optional[Span]:
        """Get the current active span."""
        return self._span_stack[-1] if self._span_stack else None
    
    @contextmanager
    def span(self, name: str, metadata: Optional[Dict[str, Any]] = None):
        """
        Create a new span for tracing a unit of work.
        
        Args:
            name: Name of the span
            metadata: Optional metadata to attach
            
        Yields:
            The created Span object
        """
        span_id = str(uuid.uuid4())[:8]
        parent = self.current_span
        
        new_span = Span(
            id=span_id,
            name=name,
            start_time=datetime.now(),
            parent_id=parent.id if parent else None,
            metadata=metadata or {},
        )
        
        self._all_spans[span_id] = new_span
        
        if parent:
            parent.children.append(new_span)
        else:
            self.root_spans.append(new_span)
        
        self._span_stack.append(new_span)
        
        try:
            yield new_span
        except Exception as e:
            new_span.error = str(e)
            raise
        finally:
            new_span.end_time = datetime.now()
            self._span_stack.pop()
    
    def log_llm_call(
        self,
        prompt: Any,
        response: Any,
        model: Optional[str] = None,
        tokens_in: Optional[int] = None,
        tokens_out: Optional[int] = None,
        latency_ms: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[Any]:
        """
        Log an LLM API call.
        
        Args:
            prompt: The input prompt
            response: The LLM response
            model: Model name/ID
            tokens_in: Input token count
            tokens_out: Output token count
            latency_ms: Call latency in milliseconds
            metadata: Additional metadata
            
        Returns:
            LoopEvent if a loop was detected, None otherwise
        """
        call = LLMCall(
            timestamp=datetime.now(),
            prompt=prompt,
            response=response,
            model=model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=latency_ms,
            metadata=metadata or {},
        )
        
        if self.current_span:
            self.current_span.llm_calls.append(call)
        
        # Check for loops
        if self.detector:
            return self.detector.check(response)
        
        return None
    
    def log_tool_call(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        result: Any,
        success: bool = True,
        error: Optional[str] = None,
        latency_ms: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """
        Log a tool/function call.
        
        Args:
            tool_name: Name of the tool
            arguments: Tool arguments
            result: Tool execution result
            success: Whether the call succeeded
            error: Error message if failed
            latency_ms: Call latency in milliseconds
            metadata: Additional metadata
        """
        call = ToolCall(
            timestamp=datetime.now(),
            tool_name=tool_name,
            arguments=arguments,
            result=result,
            success=success,
            error=error,
            latency_ms=latency_ms,
            metadata=metadata or {},
        )
        
        if self.current_span:
            self.current_span.tool_calls.append(call)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert trace to dictionary."""
        return {
            'version': '1.0',
            'created_at': datetime.now().isoformat(),
            'spans': [span.to_dict() for span in self.root_spans],
            'loop_detection': {
                'enabled': self.detector is not None,
                'stats': {
                    'total_outputs': self.detector.stats.total_outputs,
                    'loops_detected': self.detector.stats.loops_detected,
                    'max_consecutive_similar': self.detector.stats.max_consecutive_similar,
                } if self.detector else None,
            }
        }
    
    def export(self, filepath: str):
        """
        Export trace to a JSON file.
        
        Args:
            filepath: Path to write the JSON file
        """
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    def print_summary(self, verbose: bool = False):
        """
        Print a summary of the trace to console.
        
        Args:
            verbose: If True, print detailed information
        """
        print("\n" + "=" * 60)
        print("AGENT EXECUTION TRACE")
        print("=" * 60)
        
        total_llm_calls = 0
        total_tool_calls = 0
        total_duration = 0
        
        def print_span(span: Span, depth: int = 0):
            nonlocal total_llm_calls, total_tool_calls, total_duration
            
            indent = "  " * depth
            duration_str = f"{span.duration_ms:.1f}ms" if span.duration_ms else "..."
            
            status = "✓" if not span.error else "✗"
            print(f"{indent}{status} {span.name} ({duration_str})")
            
            if span.duration_ms:
                total_duration += span.duration_ms
            
            if verbose:
                for call in span.llm_calls:
                    total_llm_calls += 1
                    model_str = f" [{call.model}]" if call.model else ""
                    tokens_str = ""
                    if call.tokens_in or call.tokens_out:
                        tokens_str = f" ({call.tokens_in or '?'}→{call.tokens_out or '?'} tokens)"
                    print(f"{indent}  📤 LLM call{model_str}{tokens_str}")
                
                for call in span.tool_calls:
                    total_tool_calls += 1
                    status = "✓" if call.success else "✗"
                    print(f"{indent}  🔧 {status} {call.tool_name}({list(call.arguments.keys())})")
            else:
                total_llm_calls += len(span.llm_calls)
                total_tool_calls += len(span.tool_calls)
            
            for child in span.children:
                print_span(child, depth + 1)
        
        for span in self.root_spans:
            print_span(span)
        
        print("-" * 60)
        print(f"Total: {len(self.root_spans)} root spans, "
              f"{total_llm_calls} LLM calls, "
              f"{total_tool_calls} tool calls")
        
        if self.detector:
            stats = self.detector.get_stats()
            if stats.loops_detected > 0:
                print(f"⚠️  Loops detected: {stats.loops_detected}")
            print(f"Max consecutive similar outputs: {stats.max_consecutive_similar}")
        
        print("=" * 60 + "\n")
