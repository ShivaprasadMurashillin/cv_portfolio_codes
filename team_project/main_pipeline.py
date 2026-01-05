"""
CV Pipeline: Image Segmentation Pipeline
Flow: Text Input → Text Preprocessing → CLIPSeg Segmentation
"""

import os
import sys
import warnings

# Configure matplotlib BEFORE importing pyplot to ensure popups show on Windows
import matplotlib
matplotlib.use('TkAgg')

import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image
import tkinter as tk
from tkinter import filedialog
from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation
import spacy
import json
from datetime import datetime

# Import our modules
from text_processing.preprocessing import preprocess_text

# Suppress warnings
warnings.filterwarnings("ignore")

# Default Configuration
DEFAULT_CONFIG = {
    'max_image_size': 1024,
    'adaptive_threshold': True,
    'threshold_percentile': 0.35,
    'min_mask_area': 0.01,  # Minimum 1% of image
    'morphology_kernel': 3,
    'visualization': {
        'overlay_color': [0, 255, 0],  # Green [B, G, R]
        'overlay_alpha': 0.5,
        'save_results': True,
        'show_confidence': True,
        'multi_object_colors': [
            [0, 255, 0],    # Green
            [255, 0, 0],    # Blue
            [0, 0, 255],    # Red
            [0, 255, 255],  # Cyan
            [255, 0, 255],  # Magenta
            [255, 255, 0],  # Yellow
            [128, 0, 255],  # Purple
            [0, 128, 255],  # Orange
            [255, 128, 0],  # Cyan-Blue
            [128, 255, 0],  # Lime
        ]
    }
}


class CVPipeline:
    """Complete pipeline for image segmentation"""
    
    def __init__(self, config=None):
        """
        Initialize the CV pipeline
        
        Args:
            config: Configuration dictionary (optional)
        """
        print("="*60)
        print("Initializing Computer Vision Pipeline")
        print("="*60)
        
        # Load configuration
        self.config = config or DEFAULT_CONFIG.copy()
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        print(f"Max image size: {self.config['max_image_size']}px")
        print(f"Adaptive threshold: {self.config['adaptive_threshold']}")
        
        # Load CLIPSeg model
        print("\n1. Loading CLIPSeg model...")
        self.clipseg_processor = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")
        self.clipseg_model = CLIPSegForImageSegmentation.from_pretrained("CIDAS/clipseg-rd64-refined")
        self.clipseg_model.to(self.device)
        self.clipseg_model.eval()
        print("   [OK] CLIPSeg model loaded")
        
        # Load CLIP for semantic validation
        print("\n2. Loading CLIP for semantic validation...")
        from transformers import CLIPProcessor, CLIPModel
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.clip_model.to(self.device)
        self.clip_model.eval()
        print("   [OK] CLIP model loaded for validation")
        
        # Spacy model will be loaded lazily on first use (to save startup time)
        self.nlp = None
        print("\n3. Spacy NLP model (lazy-loading on first use - saves ~3-5 seconds)")
        
        print("\n" + "="*60)
        print("Pipeline Ready!")
        print("="*60 + "\n")
        
        # Initialize metrics tracking
        self.metrics = {
            'nlp': {},
            'vision': {},
            'overall': {}
        }
    
    def _get_nlp_model(self):
        """Lazy-load Spacy model on first use to save startup time"""
        if self.nlp is None:
            print("\n3. Loading Spacy NLP model (first use)...")
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except OSError:
                print("   Downloading Spacy model...")
                from spacy.cli import download
                download("en_core_web_sm")
                self.nlp = spacy.load("en_core_web_sm")
            print("   [OK] Spacy model loaded")
        return self.nlp
    
    def select_image(self):
        """Open file dialog to select an image"""
        print("\n[EMOJI] Opening file dialog... Please select an image.")
        root = tk.Tk()
        root.withdraw()
        root.attributes('-topmost', True)
        root.update()
        
        file_path = filedialog.askopenfilename(
            title="Select an Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp")]
        )
        root.destroy()
        
        if not file_path:
            print("[X] No file selected. Exiting.")
            sys.exit()
        
        print(f"[OK] Image selected: {os.path.basename(file_path)}")
        return file_path
    
    def _validate_image(self, image_path):
        """Validate image file before processing"""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tiff'}
        ext = os.path.splitext(image_path)[1].lower()
        if ext not in valid_extensions:
            raise ValueError(f"Unsupported image format: {ext}. Supported: {', '.join(valid_extensions)}")
        
        # Try to open and verify image
        try:
            with Image.open(image_path) as img:
                img.verify()
            
            # Re-open to get info (verify() closes the file)
            with Image.open(image_path) as img:
                print(f"   [OK] Image valid: {img.size[0]}x{img.size[1]} ({img.mode})")
            return True
        except Exception as e:
            raise ValueError(f"Invalid or corrupted image: {e}")
    
    def _get_text_prompt(self):
        """Get text input directly from user"""
        print("\n" + "="*60)
        print("STEP 1: Text Input")
        print("="*60)
        
        text_input = input("\nEnter what you want to segment: ").strip()
        
        if not text_input:
            print("[X] No text provided. Using default prompt.")
            text_input = "the object"
        
        print("\n" + "-"*60)
        print(f"Input: {text_input}")
        print("-"*60)
        
        return text_input
    
    def get_user_input(self):
        """Get text input directly from user"""
        return self._get_text_prompt()
    
    def extract_keywords(self, transcription, ground_truth_keywords=None):
        """Context-aware keyword extraction - understands sentence intent
        
        Examples of correct behavior:
        1. "Highlight plant and bed in the room" → targets: [plant, bed]
        2. "A bed beside the sofa" → target: [bed] (sofa is just location context)
        3. "Show me the dog" → target: [dog]
        4. "Cat on the table" → target: [cat] (table is location, not target)
        5. "Person holding a phone" → target: [person] (subject is main focus)
        """
        print("\n" + "="*60)
        print("STEP 2: Context-Aware NLP Extraction")
        print("="*60)
        
        print(f"\nOriginal text: {transcription}")
        
        # Step 1: Check for explicit directives (highest priority)
        directive_targets = self._extract_directive_targets(transcription)
        
        if directive_targets:
            targets = directive_targets['targets']
            extraction_method = 'explicit_directive'
            confidence = 0.95
            print(f"\n[DIRECTIVE] Explicit command detected: {directive_targets['directive']}")
            print(f"[TARGET] Targets: {targets}")
        else:
            # Step 2: Understand sentence structure and intent
            targets = self._extract_intent_based_targets(transcription)
            extraction_method = 'intent_based'
            confidence = 0.80
        
        # Create result params
        params = {
            'targets': targets,
            'extraction_method': extraction_method,
            'confidence': confidence,
            'is_multi': len(targets) > 1
        }
        
        print("\n" + "-"*60)
        print(f"TARGETS FOR SEGMENTATION ({len(targets)}):")
        for i, target in enumerate(targets, 1):
            print(f"  {i}. {target}")
        print("-"*60)
        
        # Interactive: Ask user for expected targets
        print("\n[EVALUATION] For NLP accuracy, please verify the extracted targets.")
        user_input = input("What targets did you expect? (comma-separated, or press Enter to skip): ").strip()
        
        if user_input:
            expected_targets = [t.strip() for t in user_input.split(',')]
            accuracy = self._calculate_keyword_accuracy(targets, expected_targets)
            
            self.metrics['nlp']['keyword_accuracy'] = accuracy
            self.metrics['nlp']['ground_truth_keywords'] = expected_targets
            
            print(f"\n[NLP METRICS]")
            print(f"  Expected Targets : {', '.join(expected_targets)}")
            print(f"  Extracted Targets: {', '.join(targets)}")
            print(f"  Keyword Accuracy : {accuracy:.2%}")
            
            # Show what was missed or extra
            expected_set = set(t.lower() for t in expected_targets)
            extracted_set = set(t.lower() for t in targets)
            missed = expected_set - extracted_set
            extra = extracted_set - expected_set
            
            if missed:
                print(f"  Missed           : {', '.join(missed)}")
            if extra:
                print(f"  Extra            : {', '.join(extra)}")
        
        return targets, params
    
    def _calculate_keyword_accuracy(self, extracted, ground_truth):
        """Calculate keyword matching accuracy
        
        Returns:
            Accuracy as ratio of correctly extracted keywords
        """
        if not ground_truth:
            return 1.0
        
        # Normalize for comparison
        extracted_lower = [k.lower().strip() for k in extracted]
        ground_truth_lower = [k.lower().strip() for k in ground_truth]
        
        # Count matches
        matches = sum(1 for gt in ground_truth_lower if gt in extracted_lower)
        
        # Accuracy = matches / total expected
        accuracy = matches / len(ground_truth_lower) if ground_truth_lower else 0.0
        
        return accuracy
    
    def _extract_directive_targets(self, text):
        """Extract targets from explicit directives like 'highlight', 'show', 'segment', etc.
        
        Examples:
        - "Highlight plant and bed" → ["plant", "bed"]
        - "Highlight, bed and sofa" → ["bed", "sofa"] (comma after directive is ignored)
        - "Show me the dog" → ["dog"]
        - "Segment the cat and mouse" → ["cat", "mouse"]
        """
        import re
        
        # Directive keywords that indicate segmentation intent
        directive_keywords = [
            'highlight', 'show', 'segment', 'find', 'detect', 'locate',
            'mark', 'identify', 'point out', 'display'
        ]
        
        # Build pattern: (highlight|show|segment) [optional comma] (the)? <targets>
        # Handle comma right after directive: "highlight, bed and sofa"
        directive_pattern = r'\b(' + '|'.join(directive_keywords) + r')\s*,?\s*(?:me\s+)?(?:the\s+)?(.+?)(?:\s+in\s+(?:the\s+)?(?:room|image|picture|photo))?(?:\.|$)'
        
        match = re.search(directive_pattern, text, re.IGNORECASE)
        
        if match:
            directive = match.group(1)
            targets_str = match.group(2).strip()
            
            # Parse targets: split by 'and', commas, etc.
            targets = self._parse_target_list(targets_str)
            
            # CRITICAL: Filter out directive keywords from targets
            # In case parsing accidentally included them
            directive_keywords_lower = [kw.lower() for kw in directive_keywords]
            targets = [t for t in targets if t.lower() not in directive_keywords_lower]
            
            if targets:
                return {
                    'directive': directive,
                    'targets': targets
                }
        
        return None
    
    def _parse_target_list(self, targets_str):
        """Parse a string containing one or more targets
        
        Examples:
        - "plant and bed" → ["plant", "bed"]
        - "cat, dog, bird" → ["cat", "dog", "bird"]
        - "bed and sofa" → ["bed", "sofa"]
        - "the sofa" → ["sofa"]
        """
        import re
        
        # Reserved words that should NEVER be targets
        reserved_words = [
            'highlight', 'show', 'segment', 'find', 'detect', 'locate',
            'mark', 'identify', 'display', 'point', 'out', 'me', 'the',
            'in', 'room', 'image', 'picture', 'photo'
        ]
        # Reserved words that should NEVER be targets
        reserved_words = [
            'highlight', 'show', 'segment', 'find', 'detect', 'locate',
            'mark', 'identify', 'display', 'point', 'out', 'me', 'the',
            'in', 'room', 'image', 'picture', 'photo'
        ]
        
        # Split by 'and', commas, 'or'
        separators = r'\s+(?:and|or)\s+|,\s*'
        parts = re.split(separators, targets_str, flags=re.IGNORECASE)
        
        targets = []
        for part in parts:
            # Clean: remove articles, possessives, and location words
            part = part.strip()
            part = re.sub(r'^(?:a|an|the|my|your|their|his|her)\s+', '', part, flags=re.IGNORECASE)
            part = re.sub(r'\s+(?:in|on|at|near|beside|next to|above|below).*$', '', part, flags=re.IGNORECASE)
            part = part.strip()
            
            # Filter out reserved words (directive keywords should NEVER be targets)
            if part and len(part) > 1 and part.lower() not in reserved_words:
                targets.append(part)
        
        return targets
    
    def _extract_intent_based_targets(self, text):
        """Extract targets based on sentence intent and structure
        
        Understands:
        - "Bed and lamp" → targets: bed, lamp (coordinated subjects)
        - "A bed beside the sofa" → target: bed (subject is the focus)
        - "The dog near the tree" → target: dog (subject, not location context)
        - "Cat on the table" → target: cat (subject is main object)
        - "Person holding a phone" → target: person (subject doing action)
        """
        print("\n[INTENT] Analyzing sentence structure...")
        
        doc = self._get_nlp_model()(text)
        targets = []
        
        # Find the main subject (what the sentence is about)
        main_subject = None
        for token in doc:
            if token.dep_ in ["nsubj", "nsubjpass"]:  # Subject
                main_subject = token
                break
        
        # If no explicit subject, use ROOT if it's a noun
        if not main_subject:
            root = [t for t in doc if t.dep_ == "ROOT"]
            if root and root[0].pos_ in ["NOUN", "PROPN"]:
                main_subject = root[0]
        
        # Extract the main subject as target
        if main_subject:
            subject_phrase = self._get_clean_noun_phrase(main_subject, doc)
            if subject_phrase:
                targets.append(subject_phrase)
                print(f"   Main subject: '{subject_phrase}'")
            
            # Check for coordinated subjects (e.g., "bed and lamp")
            # Look for tokens connected via 'conj' (conjunction)
            for token in doc:
                if token.dep_ == "conj" and token.head == main_subject:
                    # This is a coordinated noun (connected with "and", "or", etc.)
                    conj_phrase = self._get_clean_noun_phrase(token, doc)
                    if conj_phrase and conj_phrase not in targets:
                        targets.append(conj_phrase)
                        print(f"   Coordinated subject: '{conj_phrase}' (via '{token.head.text} {token._.conj_type if hasattr(token._, 'conj_type') else 'and'} {token.text}')")
        
        # Check for direct objects ONLY if they are the focus (not location/context)
        # E.g., "Show the dog" → dog is direct object and should be target
        # But "bed beside sofa" → sofa is just location context, NOT target
        for token in doc:
            if token.dep_ == "dobj":  # Direct object
                # Check if this is part of an action directive (show, find, etc.)
                if token.head.lemma_ in ['show', 'highlight', 'find', 'segment', 'detect', 'display']:
                    obj_phrase = self._get_clean_noun_phrase(token, doc)
                    if obj_phrase and obj_phrase not in targets:
                        targets.append(obj_phrase)
                        print(f"   Direct object (action target): '{obj_phrase}'")
                    
                    # Also check for coordinated direct objects
                    for conj_token in doc:
                        if conj_token.dep_ == "conj" and conj_token.head == token:
                            conj_obj_phrase = self._get_clean_noun_phrase(conj_token, doc)
                            if conj_obj_phrase and conj_obj_phrase not in targets:
                                targets.append(conj_obj_phrase)
                                print(f"   Coordinated object: '{conj_obj_phrase}'")
        
        # Fallback: if no targets found, try to get the most prominent noun
        if not targets:
            print("   No clear subject found, using prominent noun...")
            for chunk in doc.noun_chunks:
                # Skip location prepositions (beside, near, on, etc.)
                if chunk.root.head.dep_ not in ["prep", "pobj"]:
                    phrase = self._get_clean_noun_phrase(chunk.root, doc)
                    if phrase:
                        targets.append(phrase)
                        print(f"   Prominent noun: '{phrase}'")
                        break
        
        # If still no targets, use fallback
        if not targets:
            targets = ["object"]
            print("   [FALLBACK] No clear target, using 'object'")
        
        return targets
    
    def _get_clean_noun_phrase(self, token, doc):
        """Get a clean noun phrase from a token, including modifiers but excluding articles"""
        import re
        
        # Get the noun chunk this token belongs to
        for chunk in doc.noun_chunks:
            if token in chunk:
                phrase = chunk.text.strip()
                # Remove articles and determiners
                phrase = re.sub(r'^(?:a|an|the|this|that|these|those)\s+', '', phrase, flags=re.IGNORECASE)
                # Remove possessives
                phrase = re.sub(r'^(?:my|your|his|her|their|its)\s+', '', phrase, flags=re.IGNORECASE)
                return phrase.strip()
        
        # If not in a chunk, just return the token text
        return token.text.strip()
    
    def _extract_noun_phrases(self, text):
        """Extract noun phrases using spaCy with confidence scoring"""
        doc = self._get_nlp_model()(text)
        noun_phrases = []
        
        # Get noun chunks (more reliable than manual extraction)
        for chunk in doc.noun_chunks:
            phrase = chunk.text.strip()
            
            # Calculate confidence based on phrase properties
            confidence = 0.5
            
            # Multi-word phrases are usually better
            if len(chunk) > 1:
                confidence += 0.2
            
            # Contains adjectives (descriptive)
            if any(token.pos_ == "ADJ" for token in chunk):
                confidence += 0.15
            
            # Root is a noun
            if chunk.root.pos_ in ["NOUN", "PROPN"]:
                confidence += 0.15
            
            confidence = min(confidence, 0.95)
            noun_phrases.append((phrase, confidence))
        
        return sorted(noun_phrases, key=lambda x: x[1], reverse=True)
    
    def _parse_multiple_targets(self, text):
        """Parse text to extract multiple target objects
        
        Handles formats:
        - Single: "dog"
        - With 'and': "cat and dog"
        - With comma: "cat, dog, bird"
        - With 'or': "cat or dog" (treats as multiple)
        """
        import re
        
        # Remove highlight directive if present
        text_clean = re.sub(r'\bhighlight\s+(?:the\s+)?', '', text, flags=re.IGNORECASE)
        
        # Split by 'and', ',', 'or', or '&'
        separators = r'\s+(?:and|or)\s+|,\s*|&'
        targets = re.split(separators, text_clean, flags=re.IGNORECASE)
        
        # Clean and filter - remove articles and unwanted prefixes
        cleaned = []
        for t in targets:
            t = t.strip()
            # Remove leading articles and common words
            t = re.sub(r'^\s*(a|an|the|just|show\s+me|show|me|there|in)\s+', '', t, flags=re.IGNORECASE)
            t = re.sub(r'\s+(in\s+the|in\s+a|in|the|photo|picture|image).*$', '', t, flags=re.IGNORECASE)
            t = t.strip()
            
            if t and len(t) > 1:
                cleaned.append(t)
        
        return cleaned if cleaned else None
    
    def _extract_highlight_directive(self, text):
        """Extract explicit highlight directive from text (supports multiple objects)
        
        Examples:
        - "Highlight cat" → ["cat"]
        - "Highlight cat and dog" → ["cat", "dog"]
        - "Highlight cat, dog, bird" → ["cat", "dog", "bird"]
        """
        import re
        
        # Pattern to match "highlight X" or "highlight the X"
        pattern = r'\bhighlight\s+(?:the\s+)?([a-zA-Z\s,&and]+?)(?:\.|$)'
        match = re.search(pattern, text, re.IGNORECASE)
        
        if match:
            targets_str = match.group(1).strip()
            
            # Split by 'and', 'or', ',', or '&'
            targets = re.split(r'\s+(?:and|or)\s+|,\s*|&', targets_str, flags=re.IGNORECASE)
            
            # Clean: remove articles and extra words
            cleaned = []
            for t in targets:
                t = t.strip()
                # Remove leading articles
                t = re.sub(r'^(a|an|the|just|and|or)\s+', '', t, flags=re.IGNORECASE)
                # Remove trailing articles
                t = re.sub(r'\s+(and|or|in|the).*$', '', t, flags=re.IGNORECASE)
                t = t.strip()
                
                if t and len(t) > 1:
                    cleaned.append(t)
            
            return cleaned if cleaned else None
        
        return None
    
    def _extract_detailed_params(self, text):
        """Extract subject, object, and relationship using Spacy NLP"""
        doc = self._get_nlp_model()(text)
        raw_sub, raw_obj, raw_rel = "", "", ""
        safe_sub, safe_obj, safe_rel = "", "", ""

        try:
            root_token = [token for token in doc if token.dep_ == "ROOT"][0]
        except IndexError:
            return {'safe_sub': "", 'safe_obj': "", 'safe_rel': ""}

        # Extract relationship (verb)
        if root_token.pos_ in ["VERB", "AUX"]:
            raw_rel = root_token.text
            safe_rel = root_token.lemma_
            for child in root_token.children:
                if child.dep_ == "prep": 
                    raw_rel += " " + child.text
        else:
            for child in root_token.children:
                if child.dep_ in ["acl", "relcl"]: 
                    raw_rel = child.text
                    safe_rel = child.lemma_
                    for subchild in child.children:
                        if subchild.dep_ == "prep":
                            raw_rel += " " + subchild.text
                            for pobj in subchild.children:
                                if pobj.dep_ == "pobj":
                                    raw_obj = self._get_precise_span(pobj, mode="raw")
                                    safe_obj = self._get_precise_span(pobj, mode="safe")

        # Extract subject
        subj_token = None
        for token in doc:
            if token.dep_ == "nsubj":
                subj_token = token
                break
        if not subj_token and root_token.pos_ in ["NOUN", "PROPN"]:
            subj_token = root_token

        if subj_token:
            raw_sub = self._get_precise_span(subj_token, mode="raw")
            safe_sub = self._get_precise_span(subj_token, mode="safe")

        # Extract object if not already found
        if not safe_obj:
            for token in doc:
                if token.dep_ in ["dobj", "pobj"] and token != subj_token:
                    raw_obj = self._get_precise_span(token, mode="raw")
                    safe_obj = self._get_precise_span(token, mode="safe")

        print("\nKEYWORD EXTRACTION:")
        print(f"  Subject      : {raw_sub}")
        print(f"  Object       : {raw_obj}")
        print(f"  Relationship : {raw_rel}")
        print("\nSAFE keyword phrases:")
        print(f"  Safe Subject : {safe_sub}")
        print(f"  Safe Object  : {safe_obj}")
        print(f"  Safe Relation: {safe_rel}")

        return {'safe_sub': safe_sub, 'safe_obj': safe_obj, 'safe_rel': safe_rel, 'target': ""}
    
    def _get_precise_span(self, token, mode="safe"):
        """Get precise span of tokens from subtree"""
        collected_tokens = []
        for node in token.subtree:
            if self._is_path_clean(node, token):
                if mode == "safe" and node.pos_ in ["DET", "PUNCT"]: 
                    continue 
                collected_tokens.append(node)
        collected_tokens.sort(key=lambda x: x.i)
        return " ".join([t.text for t in collected_tokens])

    def _is_path_clean(self, node, root):
        """Check if path from node to root is clean (no embedded clauses)"""
        current = node
        while current != root:
            if current == root: 
                return True
            if current.dep_ in ["acl", "relcl", "prep", "advcl"]: 
                return False
            if current.head == current: 
                break
            current = current.head
        return True
    
    def calculate_iou(self, pred_mask, gt_mask):
        """Calculate Intersection over Union (IoU)
        
        Args:
            pred_mask: Predicted binary mask
            gt_mask: Ground truth binary mask
        
        Returns:
            IoU score (0-1)
        """
        # Ensure boolean masks
        pred_mask = pred_mask.astype(bool)
        gt_mask = gt_mask.astype(bool)
        
        # Calculate intersection and union
        intersection = np.logical_and(pred_mask, gt_mask)
        union = np.logical_or(pred_mask, gt_mask)
        
        union_sum = np.sum(union)
        if union_sum == 0:
            return 0.0
        
        iou = np.sum(intersection) / union_sum
        return float(iou)
    
    def _display_metrics(self):
        """Display comprehensive evaluation metrics"""
        print("\n" + "="*60)
        print("METRICS SUMMARY")
        print("="*60)
        
        if self.metrics.get('overall'):
            overall = self.metrics['overall']
            print(f"\nTotal Execution Time: {overall.get('total_time', 0):.2f} seconds")
            
            if 'breakdown' in overall:
                print("\nTime Breakdown:")
                for component, time_taken in overall['breakdown'].items():
                    if time_taken > 0:
                        print(f"  - {component}: {time_taken:.2f}s")
        
        if self.metrics.get('vision'):
            vision = self.metrics['vision']
            print(f"\nVision Metrics:")
            print(f"  - Max Confidence: {vision.get('max_confidence', 0):.3f}")
            print(f"  - Area Coverage: {vision.get('area_percentage', 0):.2f}%")
        
        if self.metrics.get('nlp'):
            nlp = self.metrics['nlp']
            print(f"\nNLP Metrics:")
            print(f"  - Processing Time: {nlp.get('processing_time', 0):.2f}s")
            print(f"  - Keyword Accuracy: {nlp.get('keyword_accuracy', 0):.2%}")
        
        print("\n" + "="*60)
    
    def validate_target_relevance(self, image_path, targets, threshold=0.05):
        """Validate if targets are semantically relevant to the image using CLIP
        
        Args:
            image_path: Path to image
            targets: List of target words
            threshold: Minimum similarity score (default 0.05 - very permissive for better recall)
        
        Returns:
            dict: {target: (is_relevant, score)} for each target
        """
        print("\n" + "="*60)
        print("SEMANTIC VALIDATION: Checking target relevance")
        print("="*60)
        
        try:
            # Load image
            image = Image.open(image_path).convert("RGB")
            
            results = {}
            
            for target in targets:
                # Create multiple text prompts for better comparison
                text_prompts = [
                    f"a photo containing {target}",
                    f"a photo with {target} in it",
                    f"a picture of {target}",
                    f"image with {target}",
                    f"a scene without any {target}",
                    f"nothing related to {target}"
                ]
                
                # Process inputs
                inputs = self.clip_processor(
                    text=text_prompts,
                    images=image,
                    return_tensors="pt",
                    padding=True
                ).to(self.device)
                
                # Get similarity scores
                with torch.no_grad():
                    outputs = self.clip_model(**inputs)
                    logits_per_image = outputs.logits_per_image
                    probs = logits_per_image.softmax(dim=1).cpu().numpy()[0]
                
                # Average positive prompts (first 4) vs negative prompts (last 2)
                positive_score = np.mean(probs[:4])
                negative_score = np.mean(probs[4:])
                
                # Calculate confidence as the difference
                confidence_score = float(positive_score)
                confidence_diff = float(positive_score - negative_score)
                
                # More permissive: accept if positive > negative OR positive > threshold
                # This avoids rejecting valid objects that might have low absolute scores
                is_relevant = (confidence_diff > -0.05) or (positive_score > threshold)
                
                results[target] = (is_relevant, confidence_score)
                
                status = "[OK]" if is_relevant else "[X]"
                print(f"{status} '{target}': {confidence_score:.2%} (pos: {positive_score:.2%}, neg: {negative_score:.2%}, diff: {confidence_diff:+.2%})")
                
                # Add debug info for borderline cases
                if not is_relevant and confidence_score > 0.10:
                    print(f"    [DEBUG] Borderline case - might be in image but with low visibility")
            
            print("="*60)
            return results
            
        except Exception as e:
            print(f"[WARNING] Validation failed: {e}. Proceeding without validation.")
            import traceback
            traceback.print_exc()
            # Return all targets as relevant if validation fails
            return {target: (True, 1.0) for target in targets}
    
    def segment_image(self, image_path, targets):
        """Segment image for one or multiple targets with adaptive thresholding
        
        Args:
            image_path: Path to image
            targets: Single target string or list of target strings
        
        Returns:
            image_np: Original image as numpy array
            masks_dict: Dict with {target: binary_mask}
            stats_dict: Dict with {target: statistics}
        """
        # Convert single target to list
        if isinstance(targets, str):
            targets = [targets]
        
        print("\n" + "="*60)
        print(f"STEP 3: Image Segmentation ({len(targets)} target(s))")
        print("="*60)
        
        # Validate image first
        try:
            self._validate_image(image_path)
        except (FileNotFoundError, ValueError) as e:
            print(f"[X] Image validation failed: {e}")
            raise
        
        print(f"\nProcessing segmentation for {len(targets)} target(s):")
        for i, target in enumerate(targets, 1):
            print(f"  {i}. '{target}'")
        
        try:
            # Load image
            image = Image.open(image_path).convert("RGB")
            original_size = image.size
            
            # Resize if too large
            max_size = self.config.get('max_image_size', 1024)
            if max(original_size) > max_size:
                scale = max_size / max(original_size)
                new_size = (int(original_size[0] * scale), int(original_size[1] * scale))
                image = image.resize(new_size, Image.Resampling.LANCZOS)
                print(f"   [CONFIG] Resized image: {original_size} -> {new_size}")
            
            image_np = np.array(image)
            current_size = image.size
            
            # Dictionary to store results for each target
            masks_dict = {}
            stats_dict = {}
            
            # Segment for each target
            for target in targets:
                print(f"\n   Segmenting '{target}'...")
                
                # Prepare inputs for CLIPSeg
                text_inputs = [target]
                inputs = self.clipseg_processor(
                    text=text_inputs,
                    images=[image],
                    padding="max_length",
                    return_tensors="pt"
                ).to(self.device)
                
                # Get segmentation
                with torch.no_grad():
                    outputs = self.clipseg_model(**inputs)
                
                # Process output
                logits = outputs.logits
                prob_map = torch.sigmoid(logits).squeeze().cpu().numpy()
                
                # Resize to current image size
                prob_map_resized = cv2.resize(prob_map, current_size)
                
                # Adaptive thresholding - improved for better separation
                mask_mean = np.mean(prob_map_resized)
                mask_std = np.std(prob_map_resized)
                mask_max = np.max(prob_map_resized)
                
                # Debug: Show probability map statistics
                print(f"      [DEBUG] Prob map - Max: {mask_max:.3f}, Mean: {mask_mean:.3f}, Std: {mask_std:.3f}")
                
                if self.config.get('adaptive_threshold', True):
                    if mask_std > 0.15:
                        # For high variance, use adaptive threshold
                        threshold = mask_mean + 0.5 * mask_std  # Reduced from 0.7 for better recall
                    else:
                        # For low variance, use lower base threshold
                        threshold = self.config.get('threshold_percentile', 0.35)  # Reduced from 0.45
                    
                    # More permissive bounds to capture subtle objects
                    # Lower minimum threshold especially for low-confidence objects
                    if mask_max < 0.5:
                        # Very low confidence overall - use more permissive threshold
                        threshold = max(0.15, min(0.45, threshold))
                        print(f"      [INFO] Low confidence detected, using permissive threshold")
                    else:
                        threshold = max(0.25, min(0.70, threshold))  # Lowered from 0.35-0.75
                else:
                    threshold = self.config.get('threshold_percentile', 0.35)
                
                print(f"      [DEBUG] Using threshold: {threshold:.3f}")
                
                # Create binary mask
                binary_mask = (prob_map_resized > threshold).astype(np.uint8)
                
                # Apply morphological operations - more aggressive for better separation
                kernel_size = max(5, self.config.get('morphology_kernel', 5))  # Use larger kernel for cleaner edges
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
                
                # Multiple opening passes to remove small artifacts and noise
                binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel, iterations=2)
                binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
                
                # Additional small kernel operation to smooth edges
                small_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, small_kernel, iterations=1)
                
                # Keep masks at current segmentation size (matches returned image_np)
                # Do NOT resize back to original size as image_np is the resized version
                # if current_size != original_size:
                #     binary_mask = cv2.resize(binary_mask.astype(np.float32), original_size)
                #     binary_mask = (binary_mask > 0.5).astype(np.uint8)
                #     prob_map_resized = cv2.resize(prob_map_resized, original_size)
                
                # Calculate statistics
                area_pixels = np.sum(binary_mask)
                total_pixels = binary_mask.size
                area_percentage = (area_pixels / total_pixels) * 100
                
                # Check if mask is too small
                min_area = self.config.get('min_mask_area', 0.01) * total_pixels
                if area_pixels < min_area:
                    print(f"      [WARNING]️ Small mask ({area_pixels} pixels), retrying...")
                    threshold = max(0.15, mask_mean - 0.3 * mask_std)
                    binary_mask = (prob_map_resized > threshold).astype(np.uint8)
                    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
                    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
                    area_pixels = np.sum(binary_mask)
                    area_percentage = (area_pixels / total_pixels) * 100
                
                if area_percentage > 85:
                    print(f"      [WARNING]️ Large area ({area_percentage:.1f}%), may be inaccurate")
                
                # Store mask and stats
                masks_dict[target] = binary_mask.astype(bool)
                
                stats = {
                    'max_confidence': float(np.max(prob_map_resized)),
                    'mean_confidence': float(mask_mean),
                    'std_confidence': float(mask_std),
                    'threshold_used': float(threshold),
                    'area_pixels': int(area_pixels),
                    'area_percentage': float(area_percentage),
                    'image_size': original_size
                }
                
                stats_dict[target] = stats
                
                print(f"      [OK] Confidence: {stats['max_confidence']:.3f}")
                print(f"      [OK] Coverage: {stats['area_percentage']:.2f}%")
            
            # Store per-target vision metrics
            if 'vision' not in self.metrics:
                self.metrics['vision'] = {}
            
            self.metrics['vision']['targets'] = {}
            for target in targets:
                self.metrics['vision']['targets'][target] = {
                    'confidence': stats_dict[target]['max_confidence'],
                    'mean_confidence': stats_dict[target]['mean_confidence'],
                    'area_percentage': stats_dict[target]['area_percentage'],
                    'area_pixels': stats_dict[target]['area_pixels']
                }
            
            # Calculate overall vision metrics
            all_confidences = [stats_dict[t]['max_confidence'] for t in targets]
            self.metrics['vision']['overall_confidence'] = np.mean(all_confidences)
            self.metrics['vision']['min_confidence'] = np.min(all_confidences)
            self.metrics['vision']['max_confidence'] = np.max(all_confidences)
            
            total_area = sum(stats_dict[t]['area_percentage'] for t in targets)
            self.metrics['vision']['total_area_covered'] = total_area
            
            # Post-processing: Reduce overlaps between masks (for multi-object)
            if len(targets) > 1:
                print("\n[POST-PROCESS] Reducing mask overlaps...")
                # Sort targets by confidence (highest first) to prioritize higher confidence objects
                sorted_targets = sorted(targets, key=lambda t: stats_dict[t]['max_confidence'], reverse=True)
                processed_targets = set()
                
                for i, target in enumerate(sorted_targets):
                    if target in processed_targets:
                        continue
                    
                    # Remove pixels that belong to higher-confidence objects
                    for other_target in sorted_targets[:i]:
                        overlap = masks_dict[target] & masks_dict[other_target]
                        overlap_count = np.sum(overlap)
                        
                        if overlap_count > 0:
                            # Remove overlapping pixels from this mask
                            masks_dict[target] = masks_dict[target] & ~overlap
                            overlap_percentage = (overlap_count / np.sum(masks_dict[target] | overlap)) * 100
                            if overlap_percentage > 5:
                                print(f"   [OVERLAP] Reduced {target} overlap with {other_target}: {overlap_percentage:.1f}%")
                    
                    # Recalculate stats for this target after overlap reduction
                    binary_mask = masks_dict[target].astype(np.uint8)
                    area_pixels = np.sum(binary_mask)
                    area_percentage = (area_pixels / binary_mask.size) * 100
                    
                    if area_pixels > 0:
                        stats_dict[target]['area_pixels'] = int(area_pixels)
                        stats_dict[target]['area_percentage'] = float(area_percentage)
                    
                    processed_targets.add(target)
            
            print("\n" + "-"*60)
            print(f"SEGMENTATION COMPLETE ({len(targets)} object(s))")
            print("-"*60)
            
            # Interactive: Ask user to draw ground truth for IoU calculation
            print("\n[EVALUATION] For IoU (Intersection over Union) calculation:")
            user_response = input("Would you like to draw ground truth boundaries for each target? (y/n): ").strip().lower()
            
            if user_response == 'y':
                # Ask for annotation method
                print("\nSelect annotation method:")
                print("  1. Polygon (Click points that connect - RECOMMENDED)")
                print("  2. Rectangle (Draw bounding box)")
                print("  3. Interactive Mask (Left click: draw, Right click: finish polygon)")
                method = input("Choose method (1, 2, or 3): ").strip()
                
                # Import modules if needed
                use_polygon = False
                use_draw_mask = False
                
                if method == "1":
                    try:
                        from polygon_ground_truth import PolygonGroundTruth
                        use_polygon = True
                    except ImportError:
                        print("  [WARNING] Polygon module not found, falling back to rectangle method")
                        use_polygon = False
                elif method == "3":
                    try:
                        from draw_mask import draw_mask
                        use_draw_mask = True
                    except ImportError:
                        print("  [WARNING] draw_mask module not found, falling back to rectangle method")
                        use_draw_mask = False
                
                if use_polygon:
                    print("\nPolygon Mode - Instructions:")
                    print("  • Click on image to add points")
                    print("  • Points connect automatically with lines")
                    print("  • ENTER to complete polygon")
                    print("  • 'z' to undo, 'c' to clear, ESC to cancel\n")
                elif use_draw_mask:
                    print("\nInteractive Mask Mode - Instructions:")
                    print("  • LEFT CLICK: draw polygon points (region boundary)")
                    print("  • RIGHT CLICK: finish current polygon")
                    print("  • ENTER: submit all drawn regions for this object")
                    print("  • ESC: cancel and exit without saving mask\n")
                else:
                    print("\nRectangle Mode - Instructions:")
                    print("  • Click and drag to draw a rectangle")
                    print("  • Press SPACE or ENTER to confirm")
                    print("  • Press C to cancel\n")
                
                ground_truth_masks = {}
                
                for target in targets:
                    print(f"\n[{target.upper()}] Draw the boundary for '{target}'...")
                    
                    # Create a copy of the image for display
                    display_img = image_np.copy()
                    
                    try:
                        if use_polygon:
                            # POLYGON MODE
                            gt = PolygonGroundTruth(image_path, target_name=target)
                            gt_mask = gt.draw_ground_truth_polygon()
                            
                            if gt_mask is None:
                                print(f"   Skipped ground truth for '{target}'")
                                continue
                                
                        elif use_draw_mask:
                            # INTERACTIVE MASK MODE
                            print(f"\n[{target.upper()}] Draw the region for '{target}'...")
                            
                            # Save a temporary image for the user to draw on
                            temp_img_path = f"temp_gt_{target}.png"
                            Image.fromarray(image_np).save(temp_img_path)
                            
                            # Call the draw_mask function
                            draw_mask(temp_img_path)
                            
                            # Load the saved mask
                            mask = cv2.imread('mask.png', cv2.IMREAD_GRAYSCALE)
                            if mask is None or np.sum(mask) == 0:
                                print(f"   Skipped ground truth for '{target}' (no mask drawn)")
                                continue
                            gt_mask = (mask > 0)
                            
                        else:
                            # RECTANGLE MODE (original)
                            cv2.namedWindow(f"Draw Ground Truth: {target}", cv2.WINDOW_NORMAL)
                            roi = cv2.selectROI(f"Draw Ground Truth: {target}", display_img, fromCenter=False, showCrosshair=True)
                            cv2.destroyAllWindows()
                            
                            # Check if user cancelled (all zeros)
                            if roi == (0, 0, 0, 0):
                                print(f"   Skipped ground truth for '{target}'")
                                continue
                            
                            # Create ground truth mask from ROI
                            h, w = image_np.shape[:2]
                            gt_mask = np.zeros((h, w), dtype=bool)
                            
                            x, y, rw, rh = int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3])
                            gt_mask[y:y+rh, x:x+rw] = True
                        
                        # IMPORTANT: Resize ground truth mask to match prediction mask size
                        # This is necessary because image might be resized during segmentation
                        pred_mask = masks_dict[target]
                        
                        if gt_mask.shape != pred_mask.shape:
                            # Resize ground truth mask to match prediction mask
                            gt_mask_resized = cv2.resize(
                                gt_mask.astype(np.uint8), 
                                (pred_mask.shape[1], pred_mask.shape[0])
                            ).astype(bool)
                            gt_mask = gt_mask_resized
                            print(f"   [INFO] Resized GT mask from {gt_mask.shape} to {pred_mask.shape}")
                        
                        ground_truth_masks[target] = gt_mask
                        
                        # Calculate IoU
                        iou = self.calculate_iou(pred_mask, gt_mask)
                        
                        # Store IoU in metrics
                        self.metrics['vision']['targets'][target]['iou'] = iou
                        stats_dict[target]['iou'] = iou
                        
                        print(f"   [IoU] '{target}': {iou:.3f}")
                        
                    except Exception as e:
                        print(f"   Error drawing ground truth for '{target}': {e}")
                        cv2.destroyAllWindows()
                    finally:
                        # Clean up temp files if they exist
                        if 'temp_img_path' in locals() and os.path.exists(temp_img_path):
                            os.remove(temp_img_path)
                        if os.path.exists('mask.png'):
                            os.remove('mask.png')
                
                # Calculate overall IoU metrics if any ground truth was provided
                targets_with_iou = [t for t in targets if 'iou' in self.metrics['vision']['targets'][t]]
                
                if targets_with_iou:
                    # Method 1: Mean IoU (mIoU) - Simple average
                    ious = [self.metrics['vision']['targets'][t]['iou'] for t in targets_with_iou]
                    mean_iou = np.mean(ious)
                    
                    # Method 2: Weighted IoU - Weighted by ground truth area
                    total_gt_area = 0
                    weighted_iou_sum = 0
                    
                    for target in targets_with_iou:
                        iou = self.metrics['vision']['targets'][target]['iou']
                        gt_area = np.sum(ground_truth_masks[target])
                        weighted_iou_sum += iou * gt_area
                        total_gt_area += gt_area
                    
                    weighted_iou = weighted_iou_sum / total_gt_area if total_gt_area > 0 else 0
                    
                    # Method 3: Global Overall IoU - Combine all masks and calculate IoU once
                    # This treats the entire segmentation as a single binary task
                    combined_pred_mask = np.zeros_like(list(masks_dict.values())[0], dtype=bool)
                    combined_gt_mask = np.zeros_like(list(masks_dict.values())[0], dtype=bool)
                    
                    for target in targets_with_iou:
                        combined_pred_mask = combined_pred_mask | masks_dict[target]
                        combined_gt_mask = combined_gt_mask | ground_truth_masks[target]
                    
                    global_iou = self.calculate_iou(combined_pred_mask, combined_gt_mask)
                    
                    # Store all metrics
                    self.metrics['vision']['mean_iou'] = mean_iou
                    self.metrics['vision']['weighted_iou'] = weighted_iou
                    self.metrics['vision']['global_iou'] = global_iou
                    self.metrics['vision']['num_targets_evaluated'] = len(targets_with_iou)
                    
                    print(f"\n" + "="*70)
                    print(f"VISION METRICS - IoU (Intersection over Union)")
                    print("="*70)
                    print(f"\n1. GLOBAL IoU (Most Important - Overall Segmentation Quality)")
                    print(f"   Value: {global_iou:.3f}")
    
                    
                    print(f"\n2. Mean IoU (mIoU)")
                    print(f"   Value: {mean_iou:.3f}")
                    
                    
                    print(f"\n3. Weighted IoU")
                    print(f"   Value: {weighted_iou:.3f}")
                    
                    
                    print(f"\nTargets Evaluated: {len(targets_with_iou)}/{len(targets)}")
                    print("="*70)
                    
                    # Show per-target breakdown
                    if len(targets_with_iou) > 1:
                        print(f"\nPer-Target Breakdown:")
                        print("-"*70)
                        for target in targets_with_iou:
                            iou = self.metrics['vision']['targets'][target]['iou']
                            gt_area = np.sum(ground_truth_masks[target])
                            print(f"  {target:15}: IoU = {iou:.3f} (Ground truth area: {gt_area:,} pixels)")
                        print("-"*70)
            
            return image_np, masks_dict, stats_dict
            
        except Exception as e:
            print(f"\n[X] Segmentation error: {e}")
            raise
    
    def visualize_results(self, image_path, image_np, masks_dict, stats_dict, targets, is_multi=False):
        """Enhanced visualization with multi-object support
        
        Args:
            image_path: Path to original image
            image_np: Image as numpy array
            masks_dict: Dictionary {target: binary_mask}
            stats_dict: Dictionary {target: statistics}
            targets: List of target names or single target string
            is_multi: Whether multiple objects
        """
        print("\n" + "="*60)
        print("STEP 4: Enhanced Visualization")
        print("="*60)
        
        # Ensure targets is a list
        if isinstance(targets, str):
            targets = [targets]
            is_multi = False
        
        try:
            if is_multi and len(targets) > 1:
                self._visualize_multi_objects(image_path, image_np, masks_dict, stats_dict, targets)
            else:
                self._visualize_single_object(image_path, image_np, masks_dict, stats_dict, targets[0])
            
            print("\n[OK] Visualization complete")
            
        except Exception as e:
            print(f"[X] Visualization error: {e}")
    
    def _visualize_single_object(self, image_path, image_np, masks_dict, stats_dict, target):
        """Visualize single object segmentation (6 panels)"""
        binary_mask = masks_dict[target]
        stats = stats_dict[target]
        
        # Create figure with 6 subplots
        fig = plt.figure(figsize=(16, 10))
        
        # 1. Original Image
        ax1 = plt.subplot(2, 3, 1)
        ax1.imshow(image_np)
        ax1.set_title(f"Original Image\n{os.path.basename(image_path)}", fontsize=12, fontweight='bold')
        ax1.axis('off')
        
        # 2. Binary Mask
        ax2 = plt.subplot(2, 3, 2)
        ax2.imshow(binary_mask, cmap='gray')
        ax2.set_title(f"Binary Mask\nArea: {stats['area_percentage']:.2f}%", fontsize=12, fontweight='bold')
        ax2.axis('off')
        
        # 3. Overlay
        ax3 = plt.subplot(2, 3, 3)
        overlay = image_np.copy().astype(np.float32)
        
        color = self.config['visualization'].get('overlay_color', [0, 255, 0])
        alpha = self.config['visualization'].get('overlay_alpha', 0.5)
        
        for c in range(3):
            overlay[:, :, c] = np.where(
                binary_mask,
                overlay[:, :, c] * (1 - alpha) + color[c] * alpha,
                overlay[:, :, c]
            )
        
        ax3.imshow(overlay.astype(np.uint8))
        ax3.set_title(f"Segmentation Overlay\nTarget: '{target}'", fontsize=12, fontweight='bold')
        ax3.axis('off')
        
        # 4. Contours
        ax4 = plt.subplot(2, 3, 4)
        contours_img = image_np.copy()
        
        contours, _ = cv2.findContours(
            binary_mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        cv2.drawContours(contours_img, contours, -1, (255, 0, 0), 2)
        
        ax4.imshow(contours_img)
        ax4.set_title(f"Object Contours\n{len(contours)} region(s) detected", fontsize=12, fontweight='bold')
        ax4.axis('off')
        
        # 5. Statistics
        ax5 = plt.subplot(2, 3, 5)
        ax5.axis('off')
        
        info_text = [
            "[STATS] STATISTICS",
            "=" * 32,
            f"[TARGET] Target: {target}",
            f"[EMOJI] Max Confidence: {stats['max_confidence']:.3f}",
            f"[STATS] Mean Confidence: {stats['mean_confidence']:.3f}",
            f"⚖️ Threshold: {stats['threshold_used']:.3f}",
            f"[EMOJI] Area: {stats['area_pixels']:,} pixels",
            f"[EMOJI] Coverage: {stats['area_percentage']:.2f}%",
            f"[EMOJI] Image Size: {stats['image_size'][0]}x{stats['image_size'][1]}",
        ]
        
        ax5.text(0, 1, '\n'.join(info_text), 
                transform=ax5.transAxes,
                fontsize=10,
                verticalalignment='top',
                family='monospace',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        # 6. Quality
        ax6 = plt.subplot(2, 3, 6)
        ax6.axis('off')
        
        quality_score = stats['max_confidence']
        if stats['area_percentage'] > 85:
            quality_score *= 0.7
        if stats['area_percentage'] < 1:
            quality_score *= 0.5
        
        quality_text = [
            "[TARGET] QUALITY",
            "=" * 32,
            f"Score: {quality_score:.1%}",
            "",
        ]
        
        if quality_score > 0.7:
            quality_text.extend(["[OK] Excellent", "Confident results"])
        elif quality_score > 0.5:
            quality_text.extend(["[OK] Good", "Generally accurate"])
        else:
            quality_text.extend(["[WARNING]️ Moderate", "Review results"])
        
        ax6.text(0, 1, '\n'.join(quality_text), 
                transform=ax6.transAxes,
                fontsize=10,
                verticalalignment='top',
                family='monospace',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        
        plt.suptitle("Image Segmentation Results (Single Object)", 
                    fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()
        plt.show()
    
    def _visualize_multi_objects(self, image_path, image_np, masks_dict, stats_dict, targets):
        """Visualize multiple object segmentation with different colors for each object"""
        try:
            # Get colors for each object
            colors = self.config['visualization'].get('multi_object_colors', [
                [0, 255, 0], [255, 0, 0], [0, 0, 255], [0, 255, 255],
                [255, 0, 255], [255, 255, 0], [128, 0, 255], [0, 128, 255]
            ])
            
            num_objects = len(targets)
            # Calculate grid: we need 3 fixed panels (original, combined, legend) + 1 per object
            total_panels = 3 + num_objects
            num_cols = 3
            num_rows = (total_panels + num_cols - 1) // num_cols
            
            fig = plt.figure(figsize=(15, 5 * num_rows))
            
            panel_num = 1
            
            # Panel 1: Original image
            ax = plt.subplot(num_rows, num_cols, panel_num)
            panel_num += 1
            ax.imshow(image_np)
            ax.set_title(f"Original Image\n{os.path.basename(image_path)}", fontsize=11, fontweight='bold')
            ax.axis('off')
            
            # Panel 2: Combined overlay
            ax = plt.subplot(num_rows, num_cols, panel_num)
            panel_num += 1
            combined_overlay = image_np.copy().astype(np.float32)
            
            alpha = self.config['visualization'].get('overlay_alpha', 0.5)
            
            for i, target in enumerate(targets):
                mask = masks_dict[target]
                color = colors[i % len(colors)]
                
                for c in range(3):
                    combined_overlay[:, :, c] = np.where(
                        mask,
                        combined_overlay[:, :, c] * (1 - alpha) + color[c] * alpha,
                        combined_overlay[:, :, c]
                    )
            
            ax.imshow(combined_overlay.astype(np.uint8))
            ax.set_title(f"Combined Segmentation\n({num_objects} objects)", fontsize=11, fontweight='bold')
            ax.axis('off')
            
            # Panel 3: Legend with colors
            ax = plt.subplot(num_rows, num_cols, panel_num)
            panel_num += 1
            ax.axis('off')
            
            legend_text = ["[TARGET] LEGEND", "=" * 25]
            for i, target in enumerate(targets):
                stats = stats_dict[target]
                legend_text.append(f"{i+1}. {target}")
                legend_text.append(f"   Conf: {stats['max_confidence']:.3f}")
                legend_text.append(f"   Area: {stats['area_percentage']:.2f}%")
                legend_text.append("")
            
            ax.text(0, 1, '\n'.join(legend_text),
                    transform=ax.transAxes,
                    fontsize=9,
                    verticalalignment='top',
                    family='monospace',
                    bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
            
            # Individual panels for each object
            for idx, target in enumerate(targets):
                ax = plt.subplot(num_rows, num_cols, panel_num)
                panel_num += 1
                
                mask = masks_dict[target]
                stats = stats_dict[target]
                color = colors[idx % len(colors)]
                
                # Create overlay with object-specific color
                overlay = image_np.copy().astype(np.float32)
                for c in range(3):
                    overlay[:, :, c] = np.where(
                        mask,
                        overlay[:, :, c] * (1 - alpha) + color[c] * alpha,
                        overlay[:, :, c]
                    )
                
                ax.imshow(overlay.astype(np.uint8))
                ax.set_title(f"{idx+1}. {target}\nC:{stats['max_confidence']:.3f} A:{stats['area_percentage']:.2f}%", 
                            fontsize=10, fontweight='bold')
                ax.axis('off')
            
            plt.suptitle(f"Multi-Object Segmentation ({num_objects} objects)", 
                        fontsize=16, fontweight='bold', y=0.995)
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            print(f"[X] Visualization error: {e}")
    
    def save_results(self, image_path, image_np, masks_dict, stats_dict, targets, params):
        """Save segmentation results to disk with metadata (supports multi-object)
        
        Args:
            image_path: Path to original image
            image_np: Original image as numpy array
            masks_dict: Dict of {target: binary_mask} or single mask for backwards compat
            stats_dict: Dict of {target: stats} or single stats dict
            targets: List of target objects or single target string
            params: Extraction parameters dict
        """
        try:
            # Normalize inputs to handle both single and multi-object
            if isinstance(targets, str):
                targets = [targets]
            
            # Create output directory with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            targets_str = "_".join(targets).replace(" ", "_")[:30]
            output_dir = f"segmentation_results_{targets_str}_{timestamp}"
            os.makedirs(output_dir, exist_ok=True)
            
            # Save original image (use the image_np from segmentation to ensure dimensions match)
            original_img = Image.fromarray(image_np.astype(np.uint8))
            original_img.save(f"{output_dir}/01_original_image.jpg", quality=95)
            
            # Handle masks and stats for each target
            is_multi = len(targets) > 1
            overlay_alpha = self.config['visualization'].get('overlay_alpha', 0.5)
            colors = self.config['visualization'].get('multi_object_colors', 
                                                      [[0, 255, 0], [255, 0, 0], [0, 0, 255], [0, 255, 255], [255, 0, 255]])
            
            combined_overlay = image_np.copy().astype(np.float32)
            saved_files = ['01_original_image.jpg']
            
            # Save masks for each target
            for idx, target in enumerate(targets):
                # Get mask and stats for this target
                if is_multi and isinstance(masks_dict, dict):
                    binary_mask = masks_dict.get(target, np.zeros_like(image_np[:, :, 0]))
                    stats = stats_dict.get(target, {})
                else:
                    # Single object fallback
                    binary_mask = masks_dict if isinstance(masks_dict, np.ndarray) else \
                                 masks_dict.get(target, np.zeros_like(image_np[:, :, 0]))
                    stats = stats_dict if not isinstance(stats_dict, dict) or 'max_confidence' in stats_dict else \
                           stats_dict.get(target, {})
                
                # Save binary mask
                mask_idx = f"{idx + 2:02d}"
                mask_img = Image.fromarray((binary_mask.astype(np.uint8) * 255))
                mask_file = f"{mask_idx}_mask_{target}.png"
                mask_img.save(f"{output_dir}/{mask_file}")
                saved_files.append(mask_file)
                
                # Add to combined overlay with target color
                color = colors[idx % len(colors)]
                for c in range(3):
                    combined_overlay[:, :, c] = np.where(
                        binary_mask,
                        combined_overlay[:, :, c] * (1 - overlay_alpha) + color[c] * overlay_alpha,
                        combined_overlay[:, :, c]
                    )
            
            # Save combined overlay
            overlay_img = Image.fromarray(combined_overlay.astype(np.uint8))
            overlay_img.save(f"{output_dir}/03_combined_overlay.jpg", quality=95)
            saved_files.insert(3, '03_combined_overlay.jpg')
            
            # Build targets description
            targets_desc = ", ".join(targets)
            is_multi_str = "Yes" if is_multi else "No"
            
            # Save metadata as JSON
            metadata = {
                'pipeline': 'Computer Vision Image Segmentation',
                'timestamp': timestamp,
                'image_file': os.path.basename(image_path),
                'targets': targets,
                'is_multi_object': is_multi,
                'num_targets': len(targets),
                'extraction': {
                    'method': params.get('extraction_method', 'N/A'),
                    'confidence': params.get('confidence', 0)
                },
                'segmentation_stats_per_target': stats_dict,
                'config': self.config
            }
            
            with open(f"{output_dir}/metadata.json", 'w') as f:
                json.dump(metadata, f, indent=2, default=str)
            
            saved_files.append('metadata.json')
            
            # Save summary text file
            summary_lines = [
                "IMAGE SEGMENTATION RESULTS",
                "==========================\n",
                f"Image: {os.path.basename(image_path)}",
                f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
                "COMMAND & TARGETS",
                "-----------------",
                f"Targets: {targets_desc}",
                f"Multi-Object: {is_multi_str}",
                f"Number of Targets: {len(targets)}",
                f"Extraction Method: {params.get('extraction_method', 'N/A')}",
                f"Extraction Confidence: {params.get('confidence', 0):.0%}\n",
                "SEGMENTATION RESULTS",
                "--------------------"
            ]
            
            # Add per-target stats
            if is_multi:
                for target in targets:
                    stats = stats_dict.get(target, {})
                    summary_lines.extend([
                        f"\nTarget: {target}",
                        f"  Max Confidence: {stats.get('max_confidence', 'N/A'):.3f}",
                        f"  Mean Confidence: {stats.get('mean_confidence', 'N/A'):.3f}",
                        f"  Threshold Used: {stats.get('threshold_used', 'N/A'):.3f}",
                        f"  Area: {stats.get('area_pixels', 0):,} pixels ({stats.get('area_percentage', 0):.2f}%)"
                    ])
            else:
                stats = stats_dict if isinstance(stats_dict, dict) and 'max_confidence' in stats_dict else \
                       next(iter(stats_dict.values()), {})
                summary_lines.extend([
                    f"Max Confidence: {stats.get('max_confidence', 'N/A'):.3f}",
                    f"Mean Confidence: {stats.get('mean_confidence', 'N/A'):.3f}",
                    f"Std Confidence: {stats.get('std_confidence', 'N/A'):.3f}",
                    f"Threshold Used: {stats.get('threshold_used', 'N/A'):.3f}",
                    f"Area: {stats.get('area_pixels', 0):,} pixels ({stats.get('area_percentage', 0):.2f}%)"
                ])
            
            summary_lines.extend([
                "",
                "FILES SAVED",
                "-----------"
            ])
            
            for idx, fname in enumerate(saved_files, 1):
                summary_lines.append(f"{idx}. {fname}")
            
            summary_lines.extend([
                "",
                "Pipeline: Computer Vision Image Segmentation"
            ])
            
            summary = "\n".join(summary_lines)
            
            with open(f"{output_dir}/summary.txt", 'w') as f:
                f.write(summary)
            
            saved_files.append('summary.txt')
            
            print(f"\n[SAVE] Results saved to: {output_dir}/")
            for fname in saved_files:
                print(f"   [OK] {fname}")
            
            return output_dir
            
        except Exception as e:
            print(f"[WARNING]️ Could not save results: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def run(self, image_path=None):
        """
        Run the complete pipeline (supports multi-object segmentation)
        
        Args:
            image_path: Path to image (if None, will prompt for selection)
        """
        start_time = datetime.now()
        
        try:
            # Select image if not provided
            if image_path is None:
                image_path = self.select_image()
            else:
                print(f"\nUsing image: {image_path}")
            
            # Step 1: Get text input from user
            transcription = self.get_user_input()
            
            # Check if transcription is valid
            if not transcription or len(transcription.strip()) < 2:
                print("\n[X] No valid input detected. Please try again.")
                return
            
            # Step 2: Extract targets (now returns list for multi-object support)
            targets, params = self.extract_keywords(transcription)
            
            # Ensure targets is a list
            if isinstance(targets, str):
                targets = [targets]
            
            is_multi = len(targets) > 1
            targets_desc = ", ".join(targets)
            print(f"\n[TARGET] Detected targets: {targets_desc}")
            print(f"[STATS] Multi-object mode: {'Yes' if is_multi else 'No'}")
            
            # Step 2.5: Validate target relevance
            validation_results = self.validate_target_relevance(image_path, targets)
            
            # Filter out irrelevant targets
            valid_targets = []
            invalid_targets = []
            borderline_targets = []  # For targets that are questionable
            
            for target in targets:
                is_relevant, score = validation_results.get(target, (True, 1.0))
                if is_relevant:
                    valid_targets.append(target)
                    # Flag borderline cases
                    if score < 0.25:
                        borderline_targets.append((target, score))
                else:
                    invalid_targets.append((target, score))
            
            # Report borderline targets (might have low segmentation quality)
            if borderline_targets:
                print("\n" + "="*60)
                print("[INFO] BORDERLINE TARGETS (Low Confidence)")
                print("="*60)
                for target, score in borderline_targets:
                    print(f"[WARNING] '{target}' has low confidence ({score:.2%})")
                    print(f"         Segmentation may not be accurate. Object might be:")
                    print(f"         - Small or partially visible")
                    print(f"         - Occluded or in background")
                    print(f"         - Using unusual terminology")
                print("\nProceeding anyway, but results may vary.")
                print("="*60)
            
            # Report invalid targets
            if invalid_targets:
                print("\n" + "="*60)
                print("[WARNING] IRRELEVANT TARGETS DETECTED")
                print("="*60)
                for target, score in invalid_targets:
                    print(f"[X] '{target}' is likely NOT in this image (confidence: {score:.2%})")
                    print(f"    Suggestion: Check if you meant a different word or object")
                print("\nThese targets will be FLAGGED as low-confidence.")
                print("="*60)
            
            # Check if we have any valid targets left
            if not valid_targets:
                # Ask user if they want to continue anyway
                print("\n[!] No targets passed strict validation.")
                print("[!] This might be a false negative - the target could still be in the image.")
                user_choice = input("\nDo you want to try segmenting anyway? (yes/no): ").strip().lower()
                
                if user_choice in ['yes', 'y']:
                    # Use all original targets
                    valid_targets = targets
                    print(f"\n[OK] Proceeding with all targets: {', '.join(targets)}\n")
                else:
                    print("\n[X] Segmentation cancelled.")
                    print("[HELP] Try describing objects that are clearly visible in the image.")
                    print("       Examples: person, dog, car, tree, building, etc.")
                    return
            
            # Update targets to use (either valid ones or all if user chose to continue)
            targets = valid_targets
            is_multi = len(targets) > 1
            targets_desc = ", ".join(targets)
            
            if invalid_targets and valid_targets != targets:
                print(f"\n[OK] Proceeding with valid targets only: {targets_desc}\n")
            
            # Step 3: Segment image (now returns masks_dict and stats_dict for multi-object)
            image_np, masks_dict, stats_dict = self.segment_image(image_path, targets)
            
            # Step 4: Visualize with is_multi flag
            self.visualize_results(
                image_path, 
                image_np, 
                masks_dict, 
                stats_dict,
                targets,
                is_multi=is_multi
            )
            
            # Step 5: Save results if enabled
            if self.config['visualization'].get('save_results', True):
                output_dir = self.save_results(
                    image_path, 
                    image_np, 
                    masks_dict, 
                    stats_dict,
                    targets, 
                    params
                )
            else:
                output_dir = None
            
            # Calculate execution time
            end_time = datetime.now()
            execution_time = (end_time - start_time).total_seconds()
            
            # Store overall metrics
            self.metrics['overall']['total_time'] = execution_time
            self.metrics['overall']['breakdown'] = {
                'NLP': self.metrics.get('nlp', {}).get('processing_time', 0),
                'Vision': self.metrics.get('vision', {}).get('processing_time', 0),
            }
            
            # Summary
            print("\n" + "="*60)
            print("PIPELINE EXECUTION SUMMARY")
            print("="*60)
            print(f"[OK] Input: {transcription}")
            print(f"[OK] Targets: {targets_desc}")
            print(f"[OK] Multi-object: {is_multi}")
            print(f"[OK] Extraction method: {params.get('extraction_method', 'N/A')}")
            print(f"[OK] Extraction confidence: {params.get('confidence', 0):.0%}")
            
            # Show per-target stats
            if is_multi:
                print(f"\nSegmentation Results (per target):")
                for target in targets:
                    stats = stats_dict.get(target, {})
                    print(f"  {target.capitalize()}:")
                    print(f"    - Confidence: {stats.get('max_confidence', 0):.3f}")
                    print(f"    - Coverage: {stats.get('area_percentage', 0):.2f}%")
            else:
                stats = stats_dict.get(targets[0], stats_dict) if isinstance(stats_dict, dict) else stats_dict
                print(f"\n[OK] Segmentation completed")
                print(f"  - Max confidence: {stats.get('max_confidence', 'N/A'):.3f}")
                print(f"  - Coverage: {stats.get('area_percentage', 'N/A'):.2f}%")
            
            if output_dir:
                print(f"\n[OK] Results saved to: {output_dir}")
            print(f"⏱️ Execution time: {execution_time:.2f} seconds")
            print("="*60 + "\n")
            
            # Display comprehensive metrics at the END
            self._display_metrics()
            
        except KeyboardInterrupt:
            print("\n\nPipeline interrupted by user.")
        except Exception as e:
            print(f"\n[X] Error occurred: {e}")
            import traceback
            traceback.print_exc()


def main():
    """Main entry point"""
    print("\n" + "="*60)
    print("Computer Vision Image Segmentation Pipeline")
    print("="*60)
    print("This pipeline will:")
    print("  1. Ask for text input describing what to segment")
    print("  2. Extract targets using NLP")
    print("  3. Segment the image based on targets using CLIPSeg")
    print("="*60 + "\n")
    
    # Initialize pipeline
    pipeline = CVPipeline()
    
    # Run pipeline
    pipeline.run()


if __name__ == "__main__":
    main()
