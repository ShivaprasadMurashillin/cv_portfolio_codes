"""
Text Processing Module for CV Semantic Segmentation
Based on "Text-Vision Relationship Alignment for Referring Image Segmentation" (Pu et al., 2024)

Pipeline: Voice → Text → Semantic Components → Visual Segmentation

Components:
- LinguisticFeatureExtractor: ELMo + Bi-LSTM for contextualized features (or BERT alternative)
- SemanticExtractionParser (SEP): Semantic embedding-based component parsing
- ComponentPredictionParser (CPP): Attention-based component prediction
- TextProcessor: Complete pipeline orchestration
"""

import warnings

# Lazy imports to avoid loading heavy dependencies unless needed
LinguisticFeatureExtractor = None
USING_ALLENNLP = None

def _get_feature_extractor_class():
    """Lazy load feature extractor to avoid loading transformers/allennlp on import"""
    global LinguisticFeatureExtractor, USING_ALLENNLP
    if LinguisticFeatureExtractor is not None:
        return LinguisticFeatureExtractor
    
    # Try to import AllenNLP-based feature extractor first
    try:
        from .feature_extractor import LinguisticFeatureExtractor as FE
        LinguisticFeatureExtractor = FE
        USING_ALLENNLP = True
    except (ImportError, Exception) as e:
        # Fall back to Transformers-based alternative
        warnings.warn(
            f"AllenNLP not available ({e}). Using Transformers alternative. "
            "This is normal for Python 3.12+ or newer PyTorch versions."
        )
        from .feature_extractor_alt import LinguisticFeatureExtractorAlt as FE
        LinguisticFeatureExtractor = FE
        USING_ALLENNLP = False
    
    return LinguisticFeatureExtractor

# Import lightweight components immediately
from .preprocessing import preprocess_text, clean_text, tokenize_text

# Import lightweight components immediately
from .preprocessing import preprocess_text, clean_text, tokenize_text

__version__ = "1.0.0"
__author__ = "CV Team"

# Lazy load heavy components only when needed
def _lazy_import_semantic_parser():
    from .semantic_parser import SemanticExtractionParser, ComponentPredictionParser, create_semantic_parser
    return SemanticExtractionParser, ComponentPredictionParser, create_semantic_parser

def _lazy_import_text_processor():
    from .text_processor import TextProcessor, RobustTextProcessor, create_text_processor
    return TextProcessor, RobustTextProcessor, create_text_processor

__all__ = [
    'preprocess_text',
    'clean_text',
    'tokenize_text',
]


def get_feature_extractor():
    """Get the appropriate feature extractor instance"""
    FE = _get_feature_extractor_class()
    return FE()
