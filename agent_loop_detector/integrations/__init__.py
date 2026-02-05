"""
Integrations with popular LLM providers.

These are optional helpers - the core library works with any LLM.
"""

try:
    from .openai_integration import OpenAIWrapper, wrap_openai
except ImportError:
    OpenAIWrapper = None
    wrap_openai = None

try:
    from .anthropic_integration import AnthropicWrapper, wrap_anthropic
except ImportError:
    AnthropicWrapper = None
    wrap_anthropic = None

__all__ = [
    "OpenAIWrapper",
    "wrap_openai",
    "AnthropicWrapper", 
    "wrap_anthropic",
]
