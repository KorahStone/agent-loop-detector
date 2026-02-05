#!/usr/bin/env python3
"""
Execution tracing example for agent-loop-detector.

This example shows how to use the Tracer to get full
observability into agent execution.
"""

import time
import random
from agent_loop_detector import Tracer, LoopDetector


def simulate_llm_call(prompt: str) -> dict:
    """Simulate an LLM API call."""
    time.sleep(random.uniform(0.1, 0.3))  # Simulate latency
    
    responses = [
        "I'll help you with that. Let me search for information.",
        "Based on my analysis, here's what I found...",
        "I've completed the task. Here are the results.",
    ]
    return {
        "content": random.choice(responses),
        "tokens_in": random.randint(50, 200),
        "tokens_out": random.randint(20, 150),
    }


def simulate_tool_call(tool_name: str, args: dict) -> dict:
    """Simulate a tool execution."""
    time.sleep(random.uniform(0.05, 0.15))
    
    return {
        "success": True,
        "result": f"Tool {tool_name} executed with {args}",
    }


def main():
    # Create tracer with loop detection
    detector = LoopDetector(max_consecutive=3)
    tracer = Tracer(detector=detector)
    
    print("Running simulated agent with tracing...\n")
    
    # Simulate a multi-turn agent execution
    with tracer.span("agent_session", metadata={"task": "research"}):
        
        # Turn 1: Planning
        with tracer.span("turn_1_planning"):
            start = time.time()
            response = simulate_llm_call("Plan how to approach this task")
            latency = (time.time() - start) * 1000
            
            tracer.log_llm_call(
                prompt="Plan how to approach this task",
                response=response["content"],
                model="gpt-4",
                tokens_in=response["tokens_in"],
                tokens_out=response["tokens_out"],
                latency_ms=latency,
            )
        
        # Turn 2: Tool use
        with tracer.span("turn_2_execution"):
            start = time.time()
            response = simulate_llm_call("Execute the plan")
            latency = (time.time() - start) * 1000
            
            tracer.log_llm_call(
                prompt="Execute the plan",
                response=response["content"],
                model="gpt-4",
                tokens_in=response["tokens_in"],
                tokens_out=response["tokens_out"],
                latency_ms=latency,
            )
            
            # Simulate tool calls
            with tracer.span("tool_calls"):
                for tool in ["search", "calculate", "format"]:
                    start = time.time()
                    result = simulate_tool_call(tool, {"query": "test"})
                    latency = (time.time() - start) * 1000
                    
                    tracer.log_tool_call(
                        tool_name=tool,
                        arguments={"query": "test"},
                        result=result["result"],
                        success=result["success"],
                        latency_ms=latency,
                    )
        
        # Turn 3: Summary
        with tracer.span("turn_3_summary"):
            start = time.time()
            response = simulate_llm_call("Summarize the results")
            latency = (time.time() - start) * 1000
            
            tracer.log_llm_call(
                prompt="Summarize the results",
                response=response["content"],
                model="gpt-4",
                tokens_in=response["tokens_in"],
                tokens_out=response["tokens_out"],
                latency_ms=latency,
            )
    
    # Print summary to console
    tracer.print_summary(verbose=True)
    
    # Export to JSON
    tracer.export("trace_output.json")
    print("Trace exported to trace_output.json")


def example_with_error():
    """Example showing error handling in traces."""
    tracer = Tracer(auto_detect_loops=False)
    
    print("\nRunning example with simulated error...\n")
    
    try:
        with tracer.span("failing_operation"):
            with tracer.span("setup"):
                time.sleep(0.1)
            
            with tracer.span("dangerous_step"):
                raise ValueError("Something went wrong!")
    except ValueError:
        pass  # Expected
    
    tracer.print_summary()


if __name__ == "__main__":
    main()
    example_with_error()
