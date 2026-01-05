"""
Text Preprocessing Module
Handles text cleaning, tokenization, and preparation for voice-to-text input

Designed specifically for voice-to-text outputs which may contain:
- Speech recognition errors
- Filler words ("um", "uh", "like")
- Repetitions
- Variable punctuation
"""

import re
import string
from typing import List, Dict, Tuple
import warnings
import nltk


def clean_text(
    text: str,
    lowercase: bool = True,
    remove_punctuation: bool = True,
    remove_numbers: bool = False,
    remove_fillers: bool = True
) -> str:
    """
    Clean raw text from voice-to-text system
    
    Args:
        text (str): Raw text from speech recognition
        lowercase (bool): Convert to lowercase (default: True)
        remove_punctuation (bool): Remove punctuation marks (default: True)
        remove_numbers (bool): Remove numeric characters (default: False)
        remove_fillers (bool): Remove filler words from speech (default: True)
        
    Returns:
        str: Cleaned text
        
    Example:
        >>> text = "Um, the dog is, like, running fast!!"
        >>> clean_text(text)
        'the dog is running fast'
    """
    # Original text for reference
    original_text = text
    
    # Step 1: Basic cleaning
    text = text.strip()
    
    # Step 2: Normalize whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Step 3: Remove filler words common in speech
    if remove_fillers:
        filler_words = [
            r'\bum\b', r'\buh\b', r'\blike\b', r'\byou know\b',
            r'\bI mean\b', r'\bbasically\b', r'\bactually\b',
            r'\bkind of\b', r'\bsort of\b'
        ]
        for filler in filler_words:
            text = re.sub(filler, '', text, flags=re.IGNORECASE)
    
    # Step 4: Remove repeated words (common in speech)
    # Example: "the the dog" -> "the dog"
    text = re.sub(r'\b(\w+)( \1\b)+', r'\1', text)
    
    # Step 5: Convert to lowercase
    if lowercase:
        text = text.lower()
    
    # Step 6: Remove punctuation
    if remove_punctuation:
        # Keep hyphens in compound words
        text = re.sub(r'[^\w\s\-]', '', text)
        # Remove standalone hyphens
        text = re.sub(r'\s-\s', ' ', text)
    
    # Step 7: Remove numbers (optional)
    if remove_numbers:
        text = re.sub(r'\d+', '', text)
    
    # Step 8: Clean up extra spaces again
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Warn if text was significantly changed
    if len(text) < len(original_text) * 0.5:
        warnings.warn(
            f"Text significantly shortened during cleaning: "
            f"'{original_text}' -> '{text}'"
        )
    
    return text


def tokenize_text(
    text: str,
    method: str = 'simple'
) -> List[str]:
    """
    Tokenize text into words
    
    Args:
        text (str): Input text to tokenize
        method (str): Tokenization method
                     'simple' - whitespace splitting (default)
                     'advanced' - preserve compound words and contractions
                     'nltk' - NLTK word tokenization
        
    Returns:
        List[str]: List of word tokens
        
    Example:
        >>> tokenize_text("the dog is running")
        ['the', 'dog', 'is', 'running']
    """
    if method == 'simple':
        # Simple whitespace tokenization
        tokens = text.strip().split()
        
    elif method == 'advanced':
        # Preserve compound words and contractions
        # Split on whitespace but keep hyphens
        tokens = re.findall(r'\b[\w\-]+\b', text)
        
    elif method == 'nltk':
        # NLTK word tokenization
        tokens = nltk.word_tokenize(text)
        
    else:
        raise ValueError(f"Unknown tokenization method: {method}")
    
    return [t for t in tokens if t]  # Remove empty strings


def truncate_text(
    tokens: List[str],
    max_length: int = 20,
    strategy: str = 'first'
) -> List[str]:
    """
    Truncate token list to maximum length
    
    Args:
        tokens (List[str]): List of word tokens
        max_length (int): Maximum number of tokens (default: 20)
        strategy (str): Truncation strategy
                       'first' - keep first N tokens (default)
                       'last' - keep last N tokens
                       'important' - keep important words (nouns, verbs, adjectives)
        
    Returns:
        List[str]: Truncated token list
        
    Example:
        >>> tokens = ["a", "black", "dog", "jumping", "to", "catch", "frisbee"]
        >>> truncate_text(tokens, max_length=5)
        ['a', 'black', 'dog', 'jumping', 'to']
    """
    if len(tokens) <= max_length:
        return tokens
    
    if strategy == 'first':
        return tokens[:max_length]
    
    elif strategy == 'last':
        return tokens[-max_length:]
    
    elif strategy == 'important':
        # Keep important words (simple heuristic: longer words are often more important)
        # Always keep first word (often article pointing to subject)
        if len(tokens) == 0:
            return []
        
        # Keep first word
        important = [tokens[0]]
        
        # Sort remaining by length, keep longest
        remaining = sorted(
            tokens[1:],
            key=lambda x: len(x),
            reverse=True
        )[:max_length-1]
        
        # Sort back to original order
        remaining_indices = [tokens.index(w) for w in remaining]
        remaining_sorted = [w for _, w in sorted(zip(remaining_indices, remaining))]
        
        important.extend(remaining_sorted)
        return important
    
    else:
        raise ValueError(f"Unknown truncation strategy: {strategy}")


def preprocess_text(
    text: str,
    max_length: int = 20,
    clean: bool = True,
    lowercase: bool = True,
    remove_punctuation: bool = True,
    remove_fillers: bool = True,
    truncation_strategy: str = 'first'
) -> Tuple[str, List[str], Dict]:
    """
    Complete preprocessing pipeline for voice-to-text input
    
    This is the main function to use for preprocessing text before
    passing to the LinguisticFeatureExtractor.
    
    Args:
        text (str): Raw text from speech recognition
        max_length (int): Maximum number of tokens (default: 20)
        clean (bool): Apply cleaning (default: True)
        lowercase (bool): Convert to lowercase (default: True)
        remove_punctuation (bool): Remove punctuation (default: True)
        remove_fillers (bool): Remove filler words (default: True)
        truncation_strategy (str): How to truncate if too long (default: 'first')
        
    Returns:
        processed_text (str): Cleaned text string
        tokens (List[str]): List of word tokens
        metadata (Dict): Processing metadata
        
    Example:
        >>> text = "Um, the black dog is, like, jumping to catch the frisbee!"
        >>> processed, tokens, meta = preprocess_text(text, max_length=8)
        >>> print(processed)
        'the black dog is jumping to catch the'
        >>> print(tokens)
        ['the', 'black', 'dog', 'is', 'jumping', 'to', 'catch', 'the']
        >>> print(meta)
        {'original_length': 11, 'processed_length': 8, 'truncated': True}
    """
    original_text = text
    original_length = len(text.split())
    
    # Step 1: Clean text
    if clean:
        text = clean_text(
            text,
            lowercase=lowercase,
            remove_punctuation=remove_punctuation,
            remove_fillers=remove_fillers
        )
    
    # Step 2: Tokenize
    tokens = tokenize_text(text, method='simple')
    
    # Step 3: Truncate if necessary
    was_truncated = len(tokens) > max_length
    if was_truncated:
        tokens = truncate_text(tokens, max_length, strategy=truncation_strategy)
        warnings.warn(
            f"Text truncated from {len(text.split())} to {max_length} tokens"
        )
    
    # Step 4: Reconstruct text from tokens
    processed_text = ' '.join(tokens)
    
    # Step 5: Create metadata
    metadata = {
        'original_text': original_text,
        'original_length': original_length,
        'processed_length': len(tokens),
        'truncated': was_truncated,
        'tokens': tokens
    }
    
    return processed_text, tokens, metadata


def normalize_spatial_terms(text: str) -> str:
    """
    Normalize spatial relationship terms for consistency
    
    Args:
        text (str): Input text
        
    Returns:
        str: Text with normalized spatial terms
        
    Example:
        >>> normalize_spatial_terms("on the left side")
        'on the left'
    """
    # Normalize spatial prepositions
    spatial_mappings = {
        r'\bon the left side\b': 'on the left',
        r'\bon the right side\b': 'on the right',
        r'\bin the center\b': 'in the middle',
        r'\bat the top\b': 'on top',
        r'\bat the bottom\b': 'at bottom',
    }
    
    for pattern, replacement in spatial_mappings.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    
    return text


def extract_color_terms(tokens: List[str]) -> List[str]:
    """
    Extract color terms from token list (useful for debugging)
    
    Args:
        tokens (List[str]): List of tokens
        
    Returns:
        List[str]: Color terms found
    """
    color_terms = [
        'black', 'white', 'red', 'blue', 'green', 'yellow',
        'orange', 'purple', 'pink', 'brown', 'gray', 'grey',
        'dark', 'light', 'bright'
    ]
    
    return [t for t in tokens if t.lower() in color_terms]


def extract_spatial_terms(tokens: List[str]) -> List[str]:
    """
    Extract spatial relationship terms from token list
    
    Args:
        tokens (List[str]): List of tokens
        
    Returns:
        List[str]: Spatial terms found
    """
    spatial_terms = [
        'left', 'right', 'top', 'bottom', 'middle', 'center',
        'front', 'back', 'above', 'below', 'next', 'near',
        'between', 'behind', 'under', 'over', 'beside'
    ]
    
    return [t for t in tokens if t.lower() in spatial_terms]


def validate_text(text: str, min_length: int = 1, max_length: int = 50) -> bool:
    """
    Validate that text is suitable for processing
    
    Args:
        text (str): Input text
        min_length (int): Minimum number of words (default: 1)
        max_length (int): Maximum number of words (default: 50)
        
    Returns:
        bool: True if text is valid
    """
    if not text or not isinstance(text, str):
        return False
    
    tokens = text.strip().split()
    
    if len(tokens) < min_length:
        return False
    
    if len(tokens) > max_length:
        warnings.warn(f"Text exceeds maximum length: {len(tokens)} > {max_length}")
    
    return True


# Example usage
if __name__ == "__main__":
    print("=" * 60)
    print("Text Preprocessing Examples")
    print("=" * 60)
    
    # Example 1: Clean voice-to-text with fillers
    text1 = "Um, the black dog is, like, jumping to catch the frisbee"
    print(f"\nExample 1: Voice with fillers")
    print(f"Original: {text1}")
    
    processed, tokens, meta = preprocess_text(text1, max_length=20)
    print(f"Processed: {processed}")
    print(f"Tokens: {tokens}")
    print(f"Metadata: {meta}")
    
    # Example 2: Text with spatial terms
    text2 = "The person wearing a blue shirt on the left side"
    print(f"\n\nExample 2: Spatial relationships")
    print(f"Original: {text2}")
    
    text2_normalized = normalize_spatial_terms(text2)
    processed, tokens, meta = preprocess_text(text2_normalized, max_length=20)
    print(f"Normalized: {text2_normalized}")
    print(f"Processed: {processed}")
    print(f"Spatial terms: {extract_spatial_terms(tokens)}")
    print(f"Color terms: {extract_color_terms(tokens)}")
    
    # Example 3: Long text requiring truncation
    text3 = "A very long description with many words that will need to be truncated because it exceeds the maximum length"
    print(f"\n\nExample 3: Long text truncation")
    print(f"Original: {text3}")
    print(f"Original length: {len(text3.split())} words")
    
    processed, tokens, meta = preprocess_text(text3, max_length=10)
    print(f"Processed: {processed}")
    print(f"Truncated: {meta['truncated']}")
    print(f"Final length: {meta['processed_length']} words")
    
    # Example 4: Repeated words (speech error)
    text4 = "The the dog is is running fast"
    print(f"\n\nExample 4: Speech errors (repetitions)")
    print(f"Original: {text4}")
    
    processed, tokens, meta = preprocess_text(text4)
    print(f"Processed: {processed}")
