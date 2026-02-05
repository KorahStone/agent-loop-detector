"""Tests for execution tracer."""

import pytest
import json
import tempfile
from pathlib import Path

from agent_loop_detector.tracer import Tracer, Span, LLMCall, ToolCall


class TestTracer:
    def test_create_span(self):
        tracer = Tracer(auto_detect_loops=False)
        
        with tracer.span("test_span") as span:
            assert span.name == "test_span"
            assert tracer.current_span == span
        
        assert span.end_time is not None
        assert span.duration_ms >= 0
    
    def test_nested_spans(self):
        tracer = Tracer(auto_detect_loops=False)
        
        with tracer.span("parent") as parent:
            with tracer.span("child") as child:
                assert child.parent_id == parent.id
                assert tracer.current_span == child
            
            assert tracer.current_span == parent
        
        assert len(parent.children) == 1
        assert parent.children[0] == child
    
    def test_log_llm_call(self):
        tracer = Tracer(auto_detect_loops=False)
        
        with tracer.span("agent_turn"):
            tracer.log_llm_call(
                prompt="Hello",
                response="Hi there!",
                model="gpt-4",
                tokens_in=10,
                tokens_out=5,
                latency_ms=100,
            )
        
        span = tracer.root_spans[0]
        assert len(span.llm_calls) == 1
        assert span.llm_calls[0].model == "gpt-4"
        assert span.llm_calls[0].tokens_in == 10
    
    def test_log_tool_call(self):
        tracer = Tracer(auto_detect_loops=False)
        
        with tracer.span("tool_execution"):
            tracer.log_tool_call(
                tool_name="search",
                arguments={"query": "test"},
                result={"results": []},
                success=True,
                latency_ms=50,
            )
        
        span = tracer.root_spans[0]
        assert len(span.tool_calls) == 1
        assert span.tool_calls[0].tool_name == "search"
        assert span.tool_calls[0].success is True
    
    def test_to_dict(self):
        tracer = Tracer(auto_detect_loops=False)
        
        with tracer.span("test"):
            tracer.log_llm_call("prompt", "response")
        
        data = tracer.to_dict()
        
        assert "version" in data
        assert "spans" in data
        assert len(data["spans"]) == 1
        assert data["spans"][0]["name"] == "test"
    
    def test_export_to_file(self):
        tracer = Tracer(auto_detect_loops=False)
        
        with tracer.span("test"):
            pass
        
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "trace.json"
            tracer.export(str(filepath))
            
            assert filepath.exists()
            
            with open(filepath) as f:
                data = json.load(f)
            
            assert data["spans"][0]["name"] == "test"
    
    def test_span_error_handling(self):
        tracer = Tracer(auto_detect_loops=False)
        
        with pytest.raises(ValueError):
            with tracer.span("failing") as span:
                raise ValueError("test error")
        
        assert span.error == "test error"
    
    def test_loop_detection_integration(self):
        tracer = Tracer(auto_detect_loops=True)
        tracer.detector.max_consecutive = 2
        
        with tracer.span("agent"):
            tracer.log_llm_call("p1", "stuck response")
            loop_event = tracer.log_llm_call("p2", "stuck response")
        
        assert loop_event is not None
        assert tracer.detector.stats.loops_detected == 1


class TestSpan:
    def test_duration_calculation(self):
        from datetime import datetime, timedelta
        
        span = Span(
            id="test",
            name="test",
            start_time=datetime.now(),
        )
        span.end_time = span.start_time + timedelta(milliseconds=100)
        
        assert span.duration_ms == pytest.approx(100, rel=1)
    
    def test_to_dict(self):
        from datetime import datetime
        
        span = Span(
            id="test",
            name="test_span",
            start_time=datetime.now(),
            metadata={"key": "value"},
        )
        span.end_time = datetime.now()
        
        data = span.to_dict()
        
        assert data["id"] == "test"
        assert data["name"] == "test_span"
        assert data["metadata"] == {"key": "value"}
        assert "start_time" in data
        assert "end_time" in data
