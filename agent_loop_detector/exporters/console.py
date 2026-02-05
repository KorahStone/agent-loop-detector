"""Console exporter for traces with colored output."""

from typing import Dict, Any, List, Optional
from datetime import datetime


# ANSI color codes
class Colors:
    RESET = '\033[0m'
    BOLD = '\033[1m'
    DIM = '\033[2m'
    
    RED = '\033[91m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    MAGENTA = '\033[95m'
    CYAN = '\033[96m'
    WHITE = '\033[97m'


class ConsoleExporter:
    """Export traces to console with colored output."""
    
    def __init__(self, use_colors: bool = True, verbose: bool = False):
        """
        Initialize the console exporter.
        
        Args:
            use_colors: Whether to use ANSI colors
            verbose: Whether to show detailed information
        """
        self.use_colors = use_colors
        self.verbose = verbose
    
    def _color(self, text: str, color: str) -> str:
        """Apply color to text if colors are enabled."""
        if self.use_colors:
            return f"{color}{text}{Colors.RESET}"
        return text
    
    def export(self, trace_data: Dict[str, Any]):
        """
        Print trace data to console.
        
        Args:
            trace_data: The trace data dictionary
        """
        print()
        print(self._color("=" * 70, Colors.CYAN))
        print(self._color("  AGENT EXECUTION TRACE", Colors.BOLD + Colors.CYAN))
        print(self._color("=" * 70, Colors.CYAN))
        print()
        
        if 'created_at' in trace_data:
            print(f"  Created: {trace_data['created_at']}")
        
        total_stats = {
            'spans': 0,
            'llm_calls': 0,
            'tool_calls': 0,
            'duration_ms': 0,
            'errors': 0,
        }
        
        for span in trace_data.get('spans', []):
            self._print_span(span, depth=0, stats=total_stats)
        
        # Summary
        print()
        print(self._color("-" * 70, Colors.DIM))
        print()
        print(self._color("  SUMMARY", Colors.BOLD))
        print(f"  • Spans: {total_stats['spans']}")
        print(f"  • LLM calls: {total_stats['llm_calls']}")
        print(f"  • Tool calls: {total_stats['tool_calls']}")
        
        if total_stats['duration_ms'] > 0:
            duration_s = total_stats['duration_ms'] / 1000
            print(f"  • Total duration: {duration_s:.2f}s")
        
        if total_stats['errors'] > 0:
            print(self._color(f"  • Errors: {total_stats['errors']}", Colors.RED))
        
        # Loop detection stats
        loop_info = trace_data.get('loop_detection', {})
        if loop_info.get('enabled'):
            stats = loop_info.get('stats', {})
            print()
            print(self._color("  LOOP DETECTION", Colors.BOLD))
            print(f"  • Outputs checked: {stats.get('total_outputs', 0)}")
            print(f"  • Loops detected: {stats.get('loops_detected', 0)}")
            print(f"  • Max consecutive similar: {stats.get('max_consecutive_similar', 0)}")
            
            if stats.get('loops_detected', 0) > 0:
                print(self._color("  ⚠️  WARNING: Loops were detected!", Colors.YELLOW))
        
        print()
        print(self._color("=" * 70, Colors.CYAN))
        print()
    
    def _print_span(self, span: Dict[str, Any], depth: int, stats: Dict[str, int]):
        """Print a single span and its children."""
        stats['spans'] += 1
        
        indent = "  " + "│  " * depth
        
        # Span header
        duration_str = ""
        if span.get('duration_ms'):
            stats['duration_ms'] += span['duration_ms']
            if span['duration_ms'] < 1000:
                duration_str = f"{span['duration_ms']:.0f}ms"
            else:
                duration_str = f"{span['duration_ms']/1000:.2f}s"
        
        has_error = span.get('error') is not None
        if has_error:
            stats['errors'] += 1
            status = self._color("✗", Colors.RED)
        else:
            status = self._color("✓", Colors.GREEN)
        
        name = self._color(span['name'], Colors.BOLD)
        print(f"{indent}├── {status} {name}" + 
              (f" {self._color(f'({duration_str})', Colors.DIM)}" if duration_str else ""))
        
        if has_error:
            print(f"{indent}│   {self._color(f'Error: {span[\"error\"]}', Colors.RED)}")
        
        # LLM calls
        for call in span.get('llm_calls', []):
            stats['llm_calls'] += 1
            if self.verbose:
                model = call.get('model', 'unknown')
                tokens = ""
                if call.get('tokens_in') or call.get('tokens_out'):
                    tokens = f" [{call.get('tokens_in', '?')}→{call.get('tokens_out', '?')} tokens]"
                print(f"{indent}│   {self._color('📤 LLM', Colors.BLUE)} {model}{tokens}")
        
        # Tool calls
        for call in span.get('tool_calls', []):
            stats['tool_calls'] += 1
            if self.verbose:
                tool_status = self._color("✓", Colors.GREEN) if call.get('success', True) else self._color("✗", Colors.RED)
                print(f"{indent}│   {self._color('🔧', Colors.MAGENTA)} {tool_status} {call['tool_name']}")
        
        # Children
        for child in span.get('children', []):
            self._print_span(child, depth + 1, stats)
