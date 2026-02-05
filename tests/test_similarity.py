"""Tests for similarity functions."""

import pytest
from agent_loop_detector.similarity import (
    jaccard_similarity,
    cosine_similarity,
    levenshtein_ratio,
    SimilarityChecker,
    tokenize,
)


class TestTokenize:
    def test_basic_tokenization(self):
        assert tokenize("Hello World") == ["hello", "world"]
    
    def test_punctuation_removed(self):
        assert tokenize("Hello, World!") == ["hello", "world"]
    
    def test_empty_string(self):
        assert tokenize("") == []
    
    def test_numbers_included(self):
        assert tokenize("Test 123") == ["test", "123"]


class TestJaccardSimilarity:
    def test_identical_texts(self):
        assert jaccard_similarity("hello world", "hello world") == 1.0
    
    def test_completely_different(self):
        assert jaccard_similarity("hello world", "foo bar") == 0.0
    
    def test_partial_overlap(self):
        # "hello" overlaps, "world" vs "there"
        # intersection = {"hello"}, union = {"hello", "world", "there"}
        result = jaccard_similarity("hello world", "hello there")
        assert result == pytest.approx(1/3, rel=0.01)
    
    def test_empty_strings(self):
        assert jaccard_similarity("", "") == 1.0
    
    def test_one_empty(self):
        assert jaccard_similarity("hello", "") == 0.0


class TestCosineSimilarity:
    def test_identical_texts(self):
        assert cosine_similarity("hello world", "hello world") == pytest.approx(1.0, rel=1e-6)
    
    def test_completely_different(self):
        assert cosine_similarity("hello world", "foo bar") == 0.0
    
    def test_partial_overlap(self):
        result = cosine_similarity("hello world", "hello there")
        assert 0 < result < 1
    
    def test_repeated_words(self):
        # "hello hello" vs "hello" should have high similarity
        result = cosine_similarity("hello hello", "hello")
        assert result > 0.7


class TestLevenshteinRatio:
    def test_identical_texts(self):
        assert levenshtein_ratio("hello", "hello") == 1.0
    
    def test_completely_different(self):
        result = levenshtein_ratio("hello", "world")
        assert result < 0.5
    
    def test_one_char_difference(self):
        result = levenshtein_ratio("hello", "hallo")
        assert result == pytest.approx(0.8, rel=0.01)
    
    def test_empty_strings(self):
        assert levenshtein_ratio("", "") == 1.0


class TestSimilarityChecker:
    def test_jaccard_algorithm(self):
        checker = SimilarityChecker(algorithm='jaccard')
        assert checker.similarity("hello world", "hello world") == 1.0
    
    def test_cosine_algorithm(self):
        checker = SimilarityChecker(algorithm='cosine')
        assert checker.similarity("hello world", "hello world") == pytest.approx(1.0, rel=1e-6)
    
    def test_levenshtein_algorithm(self):
        checker = SimilarityChecker(algorithm='levenshtein')
        assert checker.similarity("hello", "hello") == 1.0
    
    def test_combined_algorithm(self):
        checker = SimilarityChecker(algorithm='combined')
        result = checker.similarity("hello world", "hello world")
        assert result == pytest.approx(1.0, rel=1e-6)
    
    def test_invalid_algorithm(self):
        with pytest.raises(ValueError):
            SimilarityChecker(algorithm='invalid')
    
    def test_is_similar_true(self):
        checker = SimilarityChecker()
        assert checker.is_similar("hello world", "hello world", threshold=0.9)
    
    def test_is_similar_false(self):
        checker = SimilarityChecker()
        assert not checker.is_similar("hello", "goodbye", threshold=0.9)
