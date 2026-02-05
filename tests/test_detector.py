"""Tests for loop detector."""

import pytest
from agent_loop_detector.detector import (
    LoopDetector,
    LoopDetectedError,
    LoopEvent,
)


class TestLoopDetector:
    def test_no_loop_with_different_outputs(self):
        detector = LoopDetector(max_consecutive=3)
        
        assert detector.check("output 1") is None
        assert detector.check("output 2") is None
        assert detector.check("output 3") is None
        assert detector.check("output 4") is None
    
    def test_detects_identical_loop(self):
        detector = LoopDetector(
            similarity_threshold=0.9,
            max_consecutive=3
        )
        
        detector.check("I am stuck")
        detector.check("I am stuck")
        event = detector.check("I am stuck")
        
        assert event is not None
        assert isinstance(event, LoopEvent)
        assert event.consecutive_count == 3
    
    def test_detects_similar_loop(self):
        detector = LoopDetector(
            similarity_threshold=0.7,
            max_consecutive=3
        )
        
        detector.check("I cannot help with that request")
        detector.check("I cannot help with that particular request")
        event = detector.check("I cannot help with that specific request")
        
        assert event is not None
    
    def test_resets_on_different_output(self):
        detector = LoopDetector(max_consecutive=3)
        
        detector.check("same output")
        detector.check("same output")
        detector.check("different output")  # Resets counter
        detector.check("same output")
        result = detector.check("same output")
        
        # Should not trigger because we broke the streak
        assert result is None
    
    def test_raise_on_loop(self):
        detector = LoopDetector(
            max_consecutive=2,
            raise_on_loop=True
        )
        
        detector.check("stuck")
        
        with pytest.raises(LoopDetectedError) as exc_info:
            detector.check("stuck")
        
        assert "Loop detected" in str(exc_info.value)
        assert len(exc_info.value.outputs) == 2
    
    def test_callback_on_loop(self):
        events = []
        
        def on_loop(event):
            events.append(event)
        
        detector = LoopDetector(
            max_consecutive=2,
            on_loop=on_loop
        )
        
        detector.check("stuck")
        detector.check("stuck")
        
        assert len(events) == 1
        assert events[0].consecutive_count == 2
    
    def test_window_size(self):
        detector = LoopDetector(window_size=3)
        
        detector.check("a")
        detector.check("b")
        detector.check("c")
        detector.check("d")
        
        # Only last 3 should be in window
        assert len(detector.get_recent_outputs()) == 3
        assert detector.get_recent_outputs() == ["b", "c", "d"]
    
    def test_stats_tracking(self):
        detector = LoopDetector(max_consecutive=2)
        
        detector.check("a")
        detector.check("a")  # Loop detected
        detector.check("b")
        detector.check("c")
        
        stats = detector.get_stats()
        assert stats.total_outputs == 4
        assert stats.loops_detected == 1
        assert stats.max_consecutive_similar == 2
    
    def test_reset(self):
        detector = LoopDetector()
        
        detector.check("a")
        detector.check("a")
        
        detector.reset()
        
        assert detector.get_recent_outputs() == []
        # After reset, consecutive_similar is 0 until next check
        assert detector.consecutive_similar == 0
    
    def test_watch_decorator(self):
        detector = LoopDetector(max_consecutive=2)
        
        @detector.watch
        def get_response():
            return "stuck in a loop"
        
        get_response()
        get_response()  # Should trigger loop detection
        
        stats = detector.get_stats()
        assert stats.loops_detected == 1
    
    def test_extracts_text_from_dict(self):
        detector = LoopDetector(max_consecutive=2)
        
        detector.check({"content": "response text"})
        detector.check({"content": "response text"})
        
        stats = detector.get_stats()
        assert stats.loops_detected == 1
    
    def test_extracts_text_from_object(self):
        class MockResponse:
            def __init__(self, content):
                self.content = content
        
        detector = LoopDetector(max_consecutive=2)
        
        detector.check(MockResponse("response"))
        detector.check(MockResponse("response"))
        
        stats = detector.get_stats()
        assert stats.loops_detected == 1
