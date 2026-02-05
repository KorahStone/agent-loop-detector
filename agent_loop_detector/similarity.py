"""
Text similarity utilities for loop detection.

Provides multiple similarity algorithms with no external dependencies.
"""

from typing import Set, List, Optional
import re
from collections import Counter


def tokenize(text: str) -> List[str]:
    """Simple word tokenization."""
    # Lowercase and split on non-alphanumeric
    return re.findall(r'\b\w+\b', text.lower())


def jaccard_similarity(text1: str, text2: str) -> float:
    """
    Calculate Jaccard similarity between two texts.
    
    Returns a value between 0 (completely different) and 1 (identical).
    """
    tokens1 = set(tokenize(text1))
    tokens2 = set(tokenize(text2))
    
    if not tokens1 and not tokens2:
        return 1.0  # Both empty = identical
    if not tokens1 or not tokens2:
        return 0.0  # One empty, one not = different
    
    intersection = tokens1 & tokens2
    union = tokens1 | tokens2
    
    return len(intersection) / len(union)


def cosine_similarity(text1: str, text2: str) -> float:
    """
    Calculate cosine similarity between two texts using term frequency.
    
    Returns a value between 0 (completely different) and 1 (identical).
    """
    tokens1 = tokenize(text1)
    tokens2 = tokenize(text2)
    
    if not tokens1 and not tokens2:
        return 1.0
    if not tokens1 or not tokens2:
        return 0.0
    
    # Build term frequency vectors
    counter1 = Counter(tokens1)
    counter2 = Counter(tokens2)
    
    # Get all unique terms
    all_terms = set(counter1.keys()) | set(counter2.keys())
    
    # Calculate dot product and magnitudes
    dot_product = sum(counter1.get(term, 0) * counter2.get(term, 0) for term in all_terms)
    magnitude1 = sum(v ** 2 for v in counter1.values()) ** 0.5
    magnitude2 = sum(v ** 2 for v in counter2.values()) ** 0.5
    
    if magnitude1 == 0 or magnitude2 == 0:
        return 0.0
    
    return dot_product / (magnitude1 * magnitude2)


def levenshtein_ratio(text1: str, text2: str) -> float:
    """
    Calculate normalized Levenshtein similarity.
    
    Returns a value between 0 (completely different) and 1 (identical).
    """
    if text1 == text2:
        return 1.0
    
    len1, len2 = len(text1), len(text2)
    if len1 == 0 or len2 == 0:
        return 0.0 if len1 != len2 else 1.0
    
    # Create distance matrix
    distances = [[0] * (len2 + 1) for _ in range(len1 + 1)]
    
    for i in range(len1 + 1):
        distances[i][0] = i
    for j in range(len2 + 1):
        distances[0][j] = j
    
    for i in range(1, len1 + 1):
        for j in range(1, len2 + 1):
            cost = 0 if text1[i - 1] == text2[j - 1] else 1
            distances[i][j] = min(
                distances[i - 1][j] + 1,      # deletion
                distances[i][j - 1] + 1,      # insertion
                distances[i - 1][j - 1] + cost  # substitution
            )
    
    max_len = max(len1, len2)
    return 1 - (distances[len1][len2] / max_len)


class SimilarityChecker:
    """
    Check text similarity using configurable algorithms.
    
    Supports: 'jaccard', 'cosine', 'levenshtein', 'combined'
    """
    
    ALGORITHMS = {
        'jaccard': jaccard_similarity,
        'cosine': cosine_similarity,
        'levenshtein': levenshtein_ratio,
    }
    
    def __init__(self, algorithm: str = 'jaccard'):
        """
        Initialize the similarity checker.
        
        Args:
            algorithm: One of 'jaccard', 'cosine', 'levenshtein', or 'combined'
        """
        self.algorithm = algorithm
        if algorithm not in self.ALGORITHMS and algorithm != 'combined':
            raise ValueError(f"Unknown algorithm: {algorithm}. "
                           f"Choose from: {list(self.ALGORITHMS.keys())} or 'combined'")
    
    def similarity(self, text1: str, text2: str) -> float:
        """
        Calculate similarity between two texts.
        
        Returns a value between 0 and 1.
        """
        if self.algorithm == 'combined':
            # Average of jaccard and cosine (both good for semantic similarity)
            return (jaccard_similarity(text1, text2) + cosine_similarity(text1, text2)) / 2
        
        return self.ALGORITHMS[self.algorithm](text1, text2)
    
    def is_similar(self, text1: str, text2: str, threshold: float = 0.85) -> bool:
        """
        Check if two texts are similar above a threshold.
        """
        return self.similarity(text1, text2) >= threshold
