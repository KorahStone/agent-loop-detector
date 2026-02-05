# Agent Loop Detector - Implementation Plan

## Problem Statement

From research on AI agent developer pain points:
- "The LLM's looping problem, when the model gets stuck in a loop before calling tools, is quite frustrating"
- "Debugging how data is passed between steps is the most helpful use of my time"
- Orchestration issues take 87+ hours to resolve on Stack Overflow

**Core problem:** AI agents get stuck in loops, and developers have no easy way to detect and debug this.

## Solution: `agent-loop-detector`

A lightweight Python library that:
1. **Detects loops** - Identifies when an agent is repeating similar outputs
2. **Provides observability** - Logs the chain of reasoning/tool calls
3. **Framework agnostic** - Works with any LLM/agent framework
4. **Simple API** - Wrap your LLM calls with minimal code changes

## Target Users
- Developers building agents with LangChain, AutoGPT, CrewAI, etc.
- Anyone debugging agent behavior
- Teams needing observability into agent execution

## Technical Design

### Core Components

```
agent_loop_detector/
├── __init__.py           # Main exports
├── detector.py           # Loop detection logic
├── tracer.py             # Execution tracing
├── similarity.py         # Text similarity for loop detection
├── exporters/
│   ├── __init__.py
│   ├── json_exporter.py  # Export traces to JSON
│   └── console.py        # Pretty-print traces
└── integrations/
    ├── __init__.py
    ├── openai.py         # OpenAI wrapper
    └── anthropic.py      # Anthropic wrapper
```

### API Design

```python
from agent_loop_detector import LoopDetector, Tracer

# Basic usage - detect loops
detector = LoopDetector(
    similarity_threshold=0.85,  # How similar outputs need to be
    window_size=5,              # How many recent outputs to check
    max_consecutive=3           # Max consecutive similar outputs before alerting
)

# Wrap your LLM call
@detector.watch
def call_llm(prompt):
    return openai.chat.completions.create(...)

# Or use the tracer for full observability
tracer = Tracer(detector=detector)

with tracer.span("agent_turn"):
    response = call_llm(prompt)
    tracer.log_llm_call(prompt, response)
    
    if response.tool_calls:
        with tracer.span("tool_execution"):
            result = execute_tool(response.tool_calls[0])
            tracer.log_tool_call(tool_name, args, result)

# Export trace
tracer.export("trace.json")
tracer.print_summary()
```

### Loop Detection Algorithm

1. **Semantic similarity** - Use sentence embeddings (or simpler: Jaccard similarity) to compare outputs
2. **Sliding window** - Keep last N outputs, check for repetition
3. **Configurable thresholds** - Users set what counts as "too similar"
4. **Callbacks** - On loop detection, trigger user-defined handlers (log, raise, break)

### Features

**v1.0 (This build):**
- [x] Loop detection with configurable thresholds
- [x] Simple text similarity (no ML dependencies for v1)
- [x] Execution tracing with spans
- [x] JSON export
- [x] Console pretty-printer
- [x] OpenAI integration helper
- [x] Anthropic integration helper
- [x] Comprehensive README with examples

**Future (v2+):**
- Semantic similarity with embeddings
- LangChain integration
- Web UI for trace visualization
- Metrics/alerting integrations

## Dependencies

Minimal for v1:
- Python 3.8+
- No required dependencies (optional: openai, anthropic for integrations)

## Testing Plan

1. Unit tests for detector logic
2. Unit tests for tracer
3. Integration tests with mock LLM responses
4. Example scripts that demonstrate real usage

## Timeline

Single overnight build:
1. Core detector logic (1h)
2. Tracer implementation (1h)
3. Exporters (30m)
4. Integration helpers (30m)
5. Tests (1h)
6. README and examples (30m)
7. Package setup and publish (30m)

## Success Criteria

- Works with any LLM provider
- Detects obvious loops (same output repeated)
- Detects subtle loops (semantically similar outputs)
- Clean, documented API
- Published to GitHub with clear README
- Announced on X

## Why This Will Help

1. **Solves real pain** - Loop detection is a top frustration
2. **Framework agnostic** - Not tied to LangChain or any specific tool
3. **Lightweight** - No heavy dependencies
4. **Easy adoption** - Wrap existing code with minimal changes
5. **Observability** - Helps debug even non-loop issues
