#!/usr/bin/env python3
"""
Basic usage example for agent-loop-detector.

This example shows how to use the LoopDetector to identify
when an AI agent is producing repetitive outputs.
"""

from agent_loop_detector import LoopDetector, LoopDetectedError


def main():
    # Create a detector with custom settings
    detector = LoopDetector(
        similarity_threshold=0.85,  # 85% similarity = "same"
        max_consecutive=3,          # 3 in a row = loop
        algorithm='jaccard',        # Fast text comparison
    )
    
    # Simulate agent outputs
    agent_outputs = [
        "I can help you with that task. Let me search for information.",
        "Based on my search, here are the results...",
        "I apologize, but I cannot help with that request.",
        "I'm sorry, but I cannot assist with that request.",  # Similar to above
        "I apologize, I am unable to help with that request.", # Similar again
    ]
    
    print("Checking agent outputs for loops...\n")
    
    for i, output in enumerate(agent_outputs, 1):
        print(f"Output {i}: {output[:50]}...")
        
        loop_event = detector.check(output)
        
        if loop_event:
            print(f"\n⚠️  LOOP DETECTED after output {i}!")
            print(f"   Consecutive similar outputs: {loop_event.consecutive_count}")
            print(f"   Similarity scores: {[f'{s:.2f}' for s in loop_event.similarity_scores]}")
            break
    
    # Print statistics
    stats = detector.get_stats()
    print(f"\nStatistics:")
    print(f"  Total outputs checked: {stats.total_outputs}")
    print(f"  Loops detected: {stats.loops_detected}")
    print(f"  Max consecutive similar: {stats.max_consecutive_similar}")


def example_with_callback():
    """Example using a callback for loop detection."""
    
    def on_loop_detected(event):
        print(f"🚨 Loop callback triggered!")
        print(f"   Time: {event.timestamp}")
        print(f"   Count: {event.consecutive_count}")
    
    detector = LoopDetector(
        max_consecutive=2,
        on_loop=on_loop_detected,
    )
    
    # This will trigger the callback
    detector.check("I am stuck")
    detector.check("I am stuck")


def example_with_exception():
    """Example that raises an exception on loop."""
    
    detector = LoopDetector(
        max_consecutive=2,
        raise_on_loop=True,
    )
    
    try:
        detector.check("Repeating response")
        detector.check("Repeating response")  # This raises
    except LoopDetectedError as e:
        print(f"Caught loop exception: {e}")
        print(f"Problematic outputs: {e.outputs}")


if __name__ == "__main__":
    print("=" * 60)
    print("Basic Loop Detection")
    print("=" * 60)
    main()
    
    print("\n" + "=" * 60)
    print("Callback Example")
    print("=" * 60)
    example_with_callback()
    
    print("\n" + "=" * 60)
    print("Exception Example")
    print("=" * 60)
    example_with_exception()
