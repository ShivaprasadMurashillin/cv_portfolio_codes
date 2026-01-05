"""
Rule-based semantic component extractor using linguistic patterns.

This module provides a fallback parser that uses dependency parsing and POS tagging
to extract subject, object, and relationship components with high accuracy, even
without training the neural model.

Author: GitHub Copilot
Date: November 13, 2025
"""

import spacy
from typing import Dict, List, Tuple, Optional
import numpy as np


class RuleBasedParser:
    """
    Rule-based parser using spaCy for accurate component extraction.
    
    This parser uses linguistic rules and dependency parsing to identify:
    - Subject: Main noun/noun phrase (typically the entity being described)
    - Object: Target noun/noun phrase (what's being referred to)
    - Relationship: Verbs, prepositions, and modifiers connecting subject to object
    
    Examples:
        "child playing with toy"
        - Subject: child
        - Object: toy
        - Relationship: playing with
        
        "red car parked on street"
        - Subject: car
        - Object: street
        - Relationship: parked on
    """
    
    # Directive/command verbs that should be filtered out
    DIRECTIVE_VERBS = {'highlight', 'show', 'focus', 'select', 'find', 'display', 'indicate', 'mark', 'point'}
    
    def __init__(self, model_name: str = "en_core_web_sm"):
        """
        Initialize the rule-based parser.
        
        Args:
            model_name: spaCy model name to use
        """
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            print(f"⚠️  spaCy model '{model_name}' not found. Installing...")
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", model_name])
            self.nlp = spacy.load(model_name)
    
    def _extract_directive_target(self, text: str) -> Optional[List[str]]:
        """
        Extract the target entity specified by a directive.
        E.g., 'highlight grass' -> ['grass']
             'show the cow' -> ['the', 'cow']
             'show me it' -> resolves 'it' to the last noun
             'show me that' -> resolves 'that' to the last noun (when standalone)
             'show that cow' -> ['that', 'cow'] (keeps determiner)
             'highlight that cow' -> ['that', 'cow']
        """
        words = text.split()
        
        for i, word in enumerate(words):
            word_lower = word.lower().strip(',.!?;:')
            
            if word_lower in self.DIRECTIVE_VERBS:
                # Found a directive - extract the following noun phrase
                target_words = []
                j = i + 1
                
                # Skip filler words like 'me'
                while j < len(words) and words[j].lower() in ['me', 'us']:
                    j += 1
                
                if j >= len(words):
                    break
                
                next_word = words[j].lower().strip(',.!?;:')
                
                # Check if it's a standalone pronoun (needs resolution)
                # "it" is always standalone
                # "this/that" are standalone ONLY if not followed by any word
                is_standalone_pronoun = False
                if next_word == 'it':
                    is_standalone_pronoun = True
                elif next_word in ['that', 'this']:
                    # Check if there are words after this pronoun
                    if j + 1 >= len(words):
                        # No more words - it's a standalone pronoun
                        is_standalone_pronoun = True
                    else:
                        # There are words after - check if next is a noun
                        next_next_word = words[j + 1].strip(',.!?;:')
                        doc = self.nlp(next_next_word)
                        # Only treat as standalone if NOT followed by a noun/determiner
                        if doc and doc[0].pos_ in ['NOUN', 'PROPN', 'DET']:
                            # "that cow" or "this person" - collect the noun phrase
                            is_standalone_pronoun = False
                        else:
                            # "that" or "this" without following noun - standalone
                            is_standalone_pronoun = True

                
                # Handle standalone pronouns - resolve to the last mentioned noun
                if is_standalone_pronoun:
                    # Find all nouns before the directive
                    candidate_nouns = []
                    
                    for k in range(i - 1, -1, -1):
                        test_word = words[k].strip(',.!?;:')
                        if not test_word:
                            continue
                        doc = self.nlp(test_word)
                        if doc and doc[0].pos_ in ['NOUN', 'PROPN']:
                            # Found a noun - get its full phrase
                            noun_phrase = []
                            # Look back for determiners/adjectives
                            m = k - 1
                            while m >= 0:
                                prev_word = words[m].strip(',.!?;:')
                                if not prev_word:
                                    m -= 1
                                    continue
                                test_doc = self.nlp(prev_word)
                                if test_doc and test_doc[0].pos_ in ['DET', 'ADJ']:
                                    noun_phrase.insert(0, prev_word)
                                    m -= 1
                                else:
                                    break
                            # Add the noun
                            noun_phrase.append(test_word)
                            candidate_nouns.append((k, noun_phrase))
                    
                    if not candidate_nouns:
                        return None
                    
                    # Smart coreference resolution:
                    # 1. Check if there's a "there is/are" pattern - use the noun right after it
                    for k in range(len(words) - 1):
                        if words[k].lower() == 'there' and k + 1 < len(words) and words[k + 1].lower().strip(',.!?;:') in ['is', 'are', 'was', 'were']:
                            # Find the first noun after "there is" (before the directive)
                            for pos, phrase in reversed(candidate_nouns):  # Reverse to go in forward order
                                if pos > k + 1 and pos < i:  # Noun after "there is" but before directive
                                    return phrase
                    
                    # 2. For complex sentences with nested prepositional phrases:
                    #    "The box on the shelf in the room..., find it" -> "it" = "box" (first/primary noun)
                    #    Use spaCy to identify the root/primary noun phrase
                    text_before_directive = ' '.join([w.strip(',.!?;:') for w in words[:i]])
                    doc_before = self.nlp(text_before_directive)
                    
                    # Find the root noun or first noun that's not in a prepositional phrase
                    primary_noun = None
                    for token in doc_before:
                        if token.pos_ in ['NOUN', 'PROPN']:
                            # Check if this noun is the root or a subject
                            # OR if it's the first noun (not inside a prepositional phrase)
                            if token.dep_ in ['ROOT', 'nsubj', 'nsubjpass']:
                                primary_noun = token
                                break
                            # If no root/subject found, use the first noun
                            if primary_noun is None:
                                primary_noun = token
                    
                    # If we found a primary noun via spaCy, extract its full noun phrase
                    if primary_noun:
                        # Get the complete noun phrase using spaCy's subtree
                        primary_phrase = []
                        
                        # Get left children (determiners, adjectives, compounds)
                        left_children = []
                        for child in primary_noun.lefts:
                            if child.dep_ in ['det', 'amod', 'compound', 'nummod']:
                                left_children.append(child)
                        
                        # Sort by position
                        left_children.sort(key=lambda x: x.i)
                        primary_phrase.extend([child.text for child in left_children])
                        
                        # Add the main noun
                        primary_phrase.append(primary_noun.text)
                        
                        return primary_phrase
                    
                    # 3. Fallback: return the most recent noun
                    return candidate_nouns[0][1]
                
                # Not a standalone pronoun - collect the noun phrase including determiners
                while j < len(words):
                    next_word_clean = words[j].strip(',.!?;:')
                    next_word_lower = next_word_clean.lower()
                    
                    # Stop at certain words
                    if next_word_lower in self.DIRECTIVE_VERBS or next_word_lower in ['and', 'or', 'but']:
                        break
                    
                    # Parse to check if it's part of a noun phrase
                    doc = self.nlp(' '.join([w.strip(',.!?;:') for w in words[j:min(j+3, len(words))]]))
                    if doc and doc[0].pos_ in ['DET', 'ADJ', 'NOUN', 'PROPN']:
                        target_words.append(next_word_clean)
                        j += 1
                    else:
                        break
                
                if target_words:
                    return target_words
                # If no words collected but we have a determiner+noun, handle it
                # This catches cases like "highlight that grass"
                if not target_words and j < len(words):
                    # Collect everything after the directive as the target
                    remaining = [w.strip(',.!?;:') for w in words[i+1:]]
                    # Filter out directive verbs and empty strings
                    remaining = [w for w in remaining if w and w.lower() not in self.DIRECTIVE_VERBS]
                    if remaining:
                        return remaining
        
        return None
    
    def _remove_directives(self, text: str) -> str:
        """
        Remove directive/command words from the text.
        E.g., 'highlight that cycle' -> 'that cycle'
        """
        words = text.split()
        filtered_words = []
        skip_next = False
        
        for i, word in enumerate(words):
            word_lower = word.lower().strip(',.!?;:')
            
            # Skip directive verbs
            if word_lower in self.DIRECTIVE_VERBS:
                # Check if next word is 'that', 'the', 'this' - if so, skip directive only
                if i + 1 < len(words) and words[i + 1].lower() in ['that', 'the', 'this', 'a', 'an']:
                    continue
                # Otherwise skip directive and next word
                else:
                    skip_next = True
                    continue
            
            if skip_next:
                skip_next = False
                continue
            
            filtered_words.append(word)
        
        return ' '.join(filtered_words)
    
    def _is_passive_voice(self, doc) -> bool:
        """
        Detect if sentence is in passive voice.
        Passive voice indicators:
        - nsubjpass dependency (passive nominal subject)
        - auxpass dependency (passive auxiliary)
        - "by" preposition introducing the agent
        
        Examples:
        - "grass is eaten by the cow" -> passive
        - "the cow eats grass" -> active
        """
        for token in doc:
            # Check for passive subject marker
            if token.dep_ == 'nsubjpass':
                return True
            # Check for passive auxiliary (e.g., "is eaten")
            if token.dep_ == 'auxpass':
                return True
        return False
    
    def _extract_agent_from_passive(self, doc) -> Optional[List[str]]:
        """
        Extract the agent (doer) from a passive voice sentence.
        In "grass is eaten by the cow", the agent is "the cow"
        
        Returns the noun phrase introduced by "by"
        """
        for i, token in enumerate(doc):
            # Look for "by" preposition (agent introducer in passive)
            if token.text.lower() == 'by' and token.pos_ == 'ADP':
                # The object of "by" is the agent
                for child in token.children:
                    if child.dep_ == 'pobj' and child.pos_ in ['NOUN', 'PROPN']:
                        return self._get_noun_phrase(child)
        return None
    
    def parse(self, text: str) -> Dict[str, List[str]]:
        """
        Parse text into semantic components using GRAMMATICAL roles.
        
        Args:
            text: Input text to parse
            
        Returns:
            Dictionary with keys 'subject', 'object', 'relationship', 'target'
            
        Grammar Rules:
        - Subject: The noun in subject position (nsubj, nsubjpass)
        - Object: Direct object (dobj), prepositional object (pobj), or agent (by phrase in passive)
        - Relationship: The verb and connecting words
        - Target: What to highlight (explicit directive, or defaults to subject if not specified)
        
        Examples:
        "The cow eats grass"
          Subject: the cow → (default target if no directive)
          Verb: eats
          Object: grass
          
        "Grass is eaten by the cow, highlight that cow"
          Subject: grass
          Verb: is eaten by
          Object: the cow
          Target: that cow (explicit directive)
        """
        # Check if there's a directive specifying a target entity
        directive_target = self._extract_directive_target(text)
        
        # Remove directive/command verbs from text
        text_cleaned = self._remove_directives(text)
        doc = self.nlp(text_cleaned)
        
        # Extract components using grammatical roles
        subject_words = self._extract_subject(doc)
        object_words = self._extract_object(doc)
        relationship_words = self._extract_relationship(doc)
        
        # Determine target: explicit directive, or default to subject
        if directive_target:
            target_words = directive_target
        else:
            # No explicit directive: use subject as the default target
            target_words = subject_words if subject_words else []
        
        return {
            'subject': subject_words,
            'object': object_words,
            'relationship': relationship_words,
            'target': target_words  # What to highlight
        }
    
    def _extract_subject(self, doc) -> List[str]:
        """Extract subject (main noun phrase, typically first)"""
        subject_words = []
        subject_token = None
        
        # First, try to find the main ROOT noun (e.g., "car" in "the car which is parked")
        root = [token for token in doc if token.dep_ == 'ROOT'][0] if any(t.dep_ == 'ROOT' for t in doc) else doc[0]
        
        # Handle existential constructions: "there is a cycle"
        # In this case, look for the noun after "is/are/was/were"
        if any(t.text.lower() == 'there' and t.dep_ == 'expl' for t in doc):
            # Find the noun that's the attribute or subject
            for token in doc:
                if token.dep_ in ['attr', 'nsubj'] and token.pos_ in ['NOUN', 'PROPN']:
                    subject_words = self._get_noun_phrase(token)
                    subject_token = token
                    break
        
        # Handle locative inversions: "near the car is a bike"
        # Pattern: [PREP] [NOUN1] [VERB/AUX] [NOUN2] -> subject is NOUN2
        # Check this BEFORE the ROOT noun check to prioritize locative patterns
        if not subject_words and root.pos_ in ['VERB', 'AUX']:
            # Check if first token is a preposition
            if len(doc) > 0 and doc[0].pos_ == 'ADP':
                # Find the attribute or subject after the verb
                for token in doc:
                    if token.i > root.i and token.dep_ in ['attr', 'nsubj'] and token.pos_ in ['NOUN', 'PROPN']:
                        subject_words = self._get_noun_phrase(token)
                        subject_token = token
                        break
        
        # Handle spatial relationships: "behind the car there is a cycle"
        # Look for prepositional objects that come first
        if not subject_words:
            prep_objects = []
            for token in doc:
                if token.dep_ == 'pobj' and token.pos_ in ['NOUN', 'PROPN']:
                    prep_objects.append((token.i, token))  # Store position
            
            # If we have prepositional objects, check if one comes after "there is"
            if prep_objects and any(t.text.lower() == 'there' for t in doc):
                # Find position of "there"
                there_pos = next((t.i for t in doc if t.text.lower() == 'there'), -1)
                # Look for noun after "there is/are"
                for token in doc:
                    if token.i > there_pos and token.pos_ in ['NOUN', 'PROPN'] and token.dep_ in ['attr', 'nsubj']:
                        subject_words = self._get_noun_phrase(token)
                        subject_token = token
                        break
        
        if not subject_words and root.pos_ in ['NOUN', 'PROPN']:
            # ROOT is a noun - this is likely the subject
            subject_words = self._get_noun_phrase(root)
            subject_token = root
        
        if not subject_words:
            # Look for nominal subject (but skip relative pronouns like "which")
            for token in doc:
                if token.dep_ in ['nsubj', 'nsubjpass']:
                    # Skip relative pronouns - look for what they refer to
                    if token.pos_ == 'PRON' and token.text.lower() in ['which', 'that', 'who', 'whom']:
                        # Find the head noun that this pronoun refers to
                        if token.head.dep_ == 'relcl':
                            # The head of the relative clause is what we want
                            ref_token = token.head.head
                            if ref_token.pos_ in ['NOUN', 'PROPN']:
                                subject_words = self._get_noun_phrase(ref_token)
                                subject_token = ref_token
                                break
                    else:
                        # Normal subject
                        subject_words = self._get_noun_phrase(token)
                        subject_token = token
                        break
            
            # Look for compound noun before the root verb (e.g., "child playing")
            if not subject_words and root.pos_ == 'VERB':
                for child in root.children:
                    if child.dep_ == 'compound' and child.pos_ in ['NOUN', 'PROPN']:
                        subject_words = [child.text]
                        subject_token = child
                        break
        
        # Fallback: use first noun chunk
        if not subject_words and list(doc.noun_chunks):
            first_chunk = list(doc.noun_chunks)[0]
            subject_words = [token.text for token in first_chunk]
            subject_token = first_chunk.root
        
        # Fallback: use first noun with modifiers
        if not subject_words:
            for token in doc:
                if token.pos_ in ['NOUN', 'PROPN']:
                    subject_words = self._get_noun_phrase(token)
                    subject_token = token
                    break
        
        # Store subject token for later reference
        self._subject_token = subject_token
        return subject_words
    
    def _extract_object(self, doc, target_is_subject: bool = False, target_words: Optional[List[str]] = None) -> List[str]:
        """Extract object (target noun phrase, typically last or after preposition)"""
        object_words = []
        object_token = None
        
        # If directive specified the subject, find the other main entity as object
        if target_is_subject and target_words:
            target_text = ' '.join(target_words).lower()
            # Look for the first noun that's NOT the target
            for token in doc:
                if token.pos_ in ['NOUN', 'PROPN']:
                    token_phrase = ' '.join(self._get_noun_phrase(token)).lower()
                    if token_phrase != target_text and target_text not in token_phrase:
                        object_words = self._get_noun_phrase(token)
                        object_token = token
                        break
            return object_words
        
        # For locative inversions: "near the car is a bike" -> object is "car"
        root = [token for token in doc if token.dep_ == 'ROOT'][0] if any(t.dep_ == 'ROOT' for t in doc) else doc[0]
        if root.pos_ == 'VERB' and len(doc) > 0 and doc[0].pos_ == 'ADP':
            # Find the prepositional object (comes before the verb)
            for token in doc:
                if token.i < root.i and token.dep_ == 'pobj' and token.pos_ in ['NOUN', 'PROPN']:
                    if not hasattr(self, '_subject_token') or token != self._subject_token:
                        object_words = self._get_noun_phrase(token)
                        object_token = token
                        break
        
        # For spatial relationships with "there", the object is often what comes before "there is"
        # E.g., "behind the car there is a cycle" -> object is "car", subject is "cycle"
        if not object_words and any(t.text.lower() == 'there' and t.dep_ == 'expl' for t in doc):
            there_pos = next((t.i for t in doc if t.text.lower() == 'there'), -1)
            # Find preposition objects that come before "there"
            for token in doc:
                if token.i < there_pos and token.dep_ == 'pobj' and token.pos_ in ['NOUN', 'PROPN']:
                    if not hasattr(self, '_subject_token') or token != self._subject_token:
                        object_words = self._get_noun_phrase(token)
                        object_token = token
                        break
        
        # Look for direct object FIRST (highest priority)
        if not object_words:
            for token in doc:
                if token.dep_ == 'dobj' and token.pos_ in ['NOUN', 'PROPN']:
                    # Skip if it's the same as subject
                    if not hasattr(self, '_subject_token') or token != self._subject_token:
                        object_words = self._get_noun_phrase(token)
                        object_token = token
                        break
        
        # If no direct object, look for prepositional object or attribute
        if not object_words:
            for token in doc:
                if token.dep_ in ['pobj', 'attr']:
                    # Skip relative pronouns
                    if token.pos_ == 'PRON' and token.text.lower() in ['which', 'that', 'who', 'whom']:
                        continue
                    # Make sure it's not the same as subject
                    if not hasattr(self, '_subject_token') or token != self._subject_token:
                        object_words = self._get_noun_phrase(token)
                        object_token = token
        
        # Fallback: use last noun chunk (if different from subject and not a pronoun)
        if not object_words:
            noun_chunks = list(doc.noun_chunks)
            if len(noun_chunks) > 1:
                last_chunk = noun_chunks[-1]
                # Make sure it's not the subject and not a relative pronoun
                if (not hasattr(self, '_subject_token') or last_chunk.root != self._subject_token) and \
                   not (last_chunk.root.pos_ == 'PRON' and last_chunk.root.text.lower() in ['which', 'that', 'who', 'whom']):
                    object_words = [token.text for token in last_chunk]
                    object_token = last_chunk.root
            elif len(noun_chunks) == 1 and len(doc) > 2:
                # Single noun chunk but multi-word - might have implied object
                # Look for last noun that's different from subject
                for token in reversed(doc):
                    if token.pos_ in ['NOUN', 'PROPN']:
                        if not hasattr(self, '_subject_token') or token != self._subject_token:
                            object_words = [token.text]
                            object_token = token
                            break
        
        return object_words
    
    def _extract_relationship(self, doc) -> List[str]:
        """Extract relationship (verbs, prepositions, connecting words)
        
        Priority: Main verb > aux verbs > particles
        Skip: Relative clause verbs, modifying verbs, unrelated prepositions
        """
        relationship_words = []
        
        # Find the ROOT verb (main clause verb)
        root = [token for token in doc if token.dep_ == 'ROOT'][0] if any(t.dep_ == 'ROOT' for t in doc) else None
        
        # Collect main verb and auxiliaries ONLY
        if root and root.pos_ == 'VERB':
            # Get auxiliary verbs that come before root
            for token in doc:
                if token.pos_ == 'AUX' and token.i < root.i:
                    # Only include if it's directly related to the root
                    if token.head == root or token.head.head == root:
                        relationship_words.append(token.text)
            
            # Add the main verb
            relationship_words.append(root.text)
            
            # Include verb particles (e.g., "jump over" -> add "over")
            for child in root.children:
                if child.dep_ == 'prt' and child.pos_ in ['ADP', 'PART']:
                    relationship_words.append(child.text)
        else:
            # No root verb - collect verbs that are not in relative clauses
            for token in doc:
                if token.pos_ == 'VERB':
                    # Skip verbs in relative clauses
                    if token.dep_ == 'relcl':
                        continue
                    # Skip verbs modifying other verbs
                    if token.dep_ in ['acl', 'amod']:
                        continue
                    relationship_words.append(token.text)
        
        return relationship_words
    
    def _get_noun_phrase(self, token) -> List[str]:
        """
        Get the full noun phrase for a given noun token.
        Includes determiners, adjectives, compounds, etc.
        """
        phrase = []
        
        # Get left children (modifiers before the noun)
        left_children = []
        for child in token.lefts:
            if child.dep_ in ['det', 'amod', 'compound', 'nummod']:
                left_children.append(child)
        
        # Sort by position
        left_children.sort(key=lambda x: x.i)
        phrase.extend([child.text for child in left_children])
        
        # Add the main noun
        phrase.append(token.text)
        
        # Get right children (modifiers after the noun)
        for child in token.rights:
            if child.dep_ in ['amod', 'compound']:
                phrase.append(child.text)
        
        return phrase
    
    def parse_with_confidence(self, text: str) -> Tuple[Dict[str, List[str]], Dict[str, float]]:
        """
        Parse text and return confidence scores.
        
        Args:
            text: Input text
            
        Returns:
            Tuple of (components dict, confidence dict)
        """
        components = self.parse(text)
        
        # Calculate confidence based on how many words we found
        total_words = len(text.split())
        component_words = (
            len(components['subject']) +
            len(components['object']) +
            len(components['relationship']) +
            len(components['target'])
        )
        
        # Higher coverage = higher confidence
        coverage = min(component_words / max(total_words, 1), 1.0)
        
        # Individual confidences based on whether we found anything
        confidence = {
            'subject': 0.9 if components['subject'] else 0.1,
            'object': 0.9 if components['object'] else 0.1,
            'relationship': 0.8 if components['relationship'] else 0.2,
            'target': 0.95 if components['target'] else 0.0,  # High confidence when found (explicit)
            'overall': coverage * 0.85  # Rule-based is pretty reliable
        }
        
        return components, confidence


def create_rule_based_parser() -> RuleBasedParser:
    """Factory function to create a rule-based parser."""
    return RuleBasedParser()


# Example usage
if __name__ == "__main__":
    parser = RuleBasedParser()
    
    test_sentences = [
        "child playing with toy",
        "a black dog jumping over fence",
        "person wearing blue shirt",
        "red car parked on street",
        "woman holding umbrella",
        "cat sitting on couch"
    ]
    
    print("=" * 70)
    print("Rule-Based Semantic Parser - Test Examples")
    print("=" * 70)
    
    for sentence in test_sentences:
        components, confidence = parser.parse_with_confidence(sentence)
        
        print(f"\n📝 Input: {sentence}")
        print("-" * 70)
        print(f"👤 Subject      : {' '.join(components['subject']) if components['subject'] else '(none)'}")
        print(f"🎯 Object       : {' '.join(components['object']) if components['object'] else '(none)'}")
        print(f"🔗 Relationship : {' '.join(components['relationship']) if components['relationship'] else '(none)'}")
        print(f"📊 Confidence   : {confidence['overall']:.2%}")
    
    print("\n" + "=" * 70)
