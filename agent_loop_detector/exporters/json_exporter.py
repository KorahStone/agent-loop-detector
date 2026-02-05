"""JSON exporter for traces."""

import json
from typing import Any, Dict, Optional
from pathlib import Path


class JSONExporter:
    """Export traces to JSON format."""
    
    def __init__(self, pretty: bool = True, indent: int = 2):
        """
        Initialize the JSON exporter.
        
        Args:
            pretty: Whether to pretty-print the JSON
            indent: Indentation level for pretty printing
        """
        self.pretty = pretty
        self.indent = indent if pretty else None
    
    def export(self, trace_data: Dict[str, Any], filepath: str):
        """
        Export trace data to a JSON file.
        
        Args:
            trace_data: The trace data dictionary
            filepath: Path to write the file
        """
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'w') as f:
            json.dump(trace_data, f, indent=self.indent)
    
    def to_string(self, trace_data: Dict[str, Any]) -> str:
        """
        Convert trace data to a JSON string.
        
        Args:
            trace_data: The trace data dictionary
            
        Returns:
            JSON string
        """
        return json.dumps(trace_data, indent=self.indent)
