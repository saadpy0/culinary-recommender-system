"""
Entity Extraction Module for Chennai Culinary Recommender System.

This module handles extraction of dishes and ambience mentions from
restaurant reviews using NLP techniques.
"""

import re
import pandas as pd
import numpy as np
from typing import List, Dict, Set, Tuple, Optional
import spacy
from collections import Counter, defaultdict

import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from config.settings import DISH_CATEGORIES, AMBIENCE_KEYWORDS


class EntityExtractor:
    """
    Extracts dishes and ambience mentions from restaurant reviews.
    
    This class provides methods to:
    - Extract dish mentions using pattern matching and NLP
    - Identify ambience-related keywords
    - Build custom entity recognition for culinary domain
    - Generate entity frequency analysis
    """
    
    def __init__(self, spacy_model: str = "en_core_web_sm"):
        """
        Initialize the EntityExtractor.
        
        Args:
            spacy_model: Name of the spaCy model to load
        """
        self.nlp = spacy.load(spacy_model)
        
        # Chennai-specific dish patterns
        self.dish_patterns = {
            # South Indian dishes
            'dosa': r'\b(dosa|masala\s+dosa|rava\s+dosa|onion\s+dosa|paper\s+dosa)\b',
            'idli': r'\b(idli|steamed\s+idli|mini\s+idli)\b',
            'vada': r'\b(vada|medu\s+vada|sambar\s+vada)\b',
            'biryani': r'\b(biryani|chicken\s+biryani|mutton\s+biryani|vegetable\s+biryani|dum\s+biryani)\b',
            'sambar': r'\b(sambar|sambhar)\b',
            'rasam': r'\b(rasam|mulligatawny)\b',
            'uttapam': r'\b(uttapam|onion\s+uttapam|tomato\s+uttapam)\b',
            
            # North Indian dishes
            'butter_chicken': r'\b(butter\s+chicken|murgh\s+makhani)\b',
            'paneer_butter_masala': r'\b(paneer\s+butter\s+masala|paneer\s+makhani)\b',
            'chicken_65': r'\b(chicken\s+65|chicken65)\b',
            'mutton_varuval': r'\b(mutton\s+varuval|mutton\s+curry)\b',
            
            # Seafood
            'fish_curry': r'\b(fish\s+curry|meen\s+curry)\b',
            'prawn_curry': r'\b(prawn\s+curry|shrimp\s+curry)\b',
            
            # Desserts
            'payasam': r'\b(payasam|kheer)\b',
            'halwa': r'\b(halwa|halva)\b',
            
            # Beverages
            'filter_coffee': r'\b(filter\s+coffee|kaapi|south\s+indian\s+coffee)\b',
            'tea': r'\b(tea|chai|masala\s+chai)\b',
            
            # Generic categories
            'appetizers': r'\b(appetizer|starter|snack)\b',
            'main_course': r'\b(main\s+course|entree|thali)\b',
            'desserts': r'\b(dessert|sweet|ice\s+cream)\b',
            'beverages': r'\b(beverage|drink|juice|smoothie)\b'
        }
        
        # Ambience patterns
        self.ambience_patterns = {
            'casual': r'\b(casual|informal|laid\s+back|relaxed)\b',
            'fine_dining': r'\b(fine\s+dining|elegant|sophisticated|upscale)\b',
            'family_friendly': r'\b(family\s+friendly|kid\s+friendly|children|family)\b',
            'romantic': r'\b(romantic|intimate|cozy|candlelit)\b',
            'outdoor': r'\b(outdoor|al\s+fresco|garden|terrace|rooftop)\b',
            'quiet': r'\b(quiet|peaceful|serene|tranquil)\b',
            'lively': r'\b(lively|bustling|energetic|vibrant)\b',
            'traditional': r'\b(traditional|authentic|heritage|classic)\b',
            'modern': r'\b(modern|contemporary|trendy|hip)\b',
            'air_conditioned': r'\b(air\s+conditioned|ac|cool)\b',
            'beach_view': r'\b(beach\s+view|sea\s+view|ocean\s+view)\b'
        }
        
        # Build comprehensive dish and ambience vocabularies
        self.dish_vocabulary = self._build_dish_vocabulary()
        self.ambience_vocabulary = self._build_ambience_vocabulary()
    
    def _build_dish_vocabulary(self) -> Set[str]:
        """Build comprehensive dish vocabulary."""
        vocabulary = set()
        
        # Add patterns from dish_patterns
        for pattern in self.dish_patterns.values():
            # Extract words from regex patterns
            words = re.findall(r'\b\w+\b', pattern)
            vocabulary.update(words)
        
        # Add Chennai-specific dishes
        chennai_dishes = [
            'biryani', 'dosa', 'idli', 'vada', 'sambar', 'rasam', 'uttapam',
            'chettinad', 'filter', 'coffee', 'payasam', 'halwa', 'thali',
            'curry', 'chicken', 'mutton', 'fish', 'prawn', 'paneer',
            'butter', 'masala', 'varuval', 'meen', 'kaapi'
        ]
        vocabulary.update(chennai_dishes)
        
        return vocabulary
    
    def _build_ambience_vocabulary(self) -> Set[str]:
        """Build comprehensive ambience vocabulary."""
        vocabulary = set()
        
        # Add patterns from ambience_patterns
        for pattern in self.ambience_patterns.values():
            words = re.findall(r'\b\w+\b', pattern)
            vocabulary.update(words)
        
        # Add AMBIENCE_KEYWORDS from settings
        vocabulary.update(AMBIENCE_KEYWORDS)
        
        return vocabulary
    
    def extract_dishes(self, text: str) -> List[Dict[str, any]]:
        """
        Extract dish mentions from text.
        
        Args:
            text: Input text to analyze
            
        Returns:
            List of dictionaries containing dish information
        """
        if not text or text.strip() == "":
            return []
        
        dishes = []
        text_lower = text.lower()
        
        # Pattern-based extraction
        for dish_type, pattern in self.dish_patterns.items():
            matches = re.finditer(pattern, text_lower, re.IGNORECASE)
            for match in matches:
                dish_info = {
                    'dish_type': dish_type,
                    'mention': match.group(),
                    'start_pos': match.start(),
                    'end_pos': match.end(),
                    'confidence': 'high'
                }
                dishes.append(dish_info)
        
        # spaCy-based extraction for additional dishes
        doc = self.nlp(text)
        for token in doc:
            if token.text.lower() in self.dish_vocabulary:
                # Check if this token is already captured by patterns
                if not any(d['start_pos'] <= token.idx <= d['end_pos'] for d in dishes):
                    dish_info = {
                        'dish_type': 'general',
                        'mention': token.text,
                        'start_pos': token.idx,
                        'end_pos': token.idx + len(token.text),
                        'confidence': 'medium'
                    }
                    dishes.append(dish_info)
        
        return dishes
    
    def extract_ambience(self, text: str) -> List[Dict[str, any]]:
        """
        Extract ambience mentions from text.
        
        Args:
            text: Input text to analyze
            
        Returns:
            List of dictionaries containing ambience information
        """
        if not text or text.strip() == "":
            return []
        
        ambience_mentions = []
        text_lower = text.lower()
        
        # Pattern-based extraction
        for ambience_type, pattern in self.ambience_patterns.items():
            matches = re.finditer(pattern, text_lower, re.IGNORECASE)
            for match in matches:
                ambience_info = {
                    'ambience_type': ambience_type,
                    'mention': match.group(),
                    'start_pos': match.start(),
                    'end_pos': match.end(),
                    'confidence': 'high'
                }
                ambience_mentions.append(ambience_info)
        
        # spaCy-based extraction for additional ambience terms
        doc = self.nlp(text)
        for token in doc:
            if token.text.lower() in self.ambience_vocabulary:
                # Check if this token is already captured by patterns
                if not any(a['start_pos'] <= token.idx <= a['end_pos'] for a in ambience_mentions):
                    ambience_info = {
                        'ambience_type': 'general',
                        'mention': token.text,
                        'start_pos': token.idx,
                        'end_pos': token.idx + len(token.text),
                        'confidence': 'medium'
                    }
                    ambience_mentions.append(ambience_info)
        
        return ambience_mentions
    
    def extract_entities(self, text: str) -> Dict[str, any]:
        """
        Extract both dishes and ambience from text.
        
        Args:
            text: Input text to analyze
            
        Returns:
            Dictionary containing dishes and ambience mentions
        """
        dishes = self.extract_dishes(text)
        ambience = self.extract_ambience(text)
        
        return {
            'dishes': dishes,
            'ambience': ambience,
            'dish_count': len(dishes),
            'ambience_count': len(ambience)
        }
    
    def extract_entities_from_dataset(self, df: pd.DataFrame, text_column: str = 'review_text') -> pd.DataFrame:
        """
        Extract entities from entire dataset.
        
        Args:
            df: DataFrame containing reviews
            text_column: Name of the column containing review text
            
        Returns:
            DataFrame with extracted entities
        """
        print(f"Extracting entities from {len(df)} reviews...")
        
        # Initialize new columns
        df['extracted_dishes'] = ''
        df['extracted_ambience'] = ''
        df['dish_count'] = 0
        df['ambience_count'] = 0
        df['dish_mentions'] = ''
        df['ambience_mentions'] = ''
        
        # Process each review
        for idx, row in df.iterrows():
            if idx % 50 == 0:
                print(f"Processed {idx}/{len(df)} reviews...")
            
            entities = self.extract_entities(row[text_column])
            
            # Extract dish mentions
            dish_mentions = [d['mention'] for d in entities['dishes']]
            df.at[idx, 'extracted_dishes'] = ', '.join(dish_mentions)
            df.at[idx, 'dish_count'] = entities['dish_count']
            df.at[idx, 'dish_mentions'] = dish_mentions
            
            # Extract ambience mentions
            ambience_mentions = [a['mention'] for a in entities['ambience']]
            df.at[idx, 'extracted_ambience'] = ', '.join(ambience_mentions)
            df.at[idx, 'ambience_count'] = entities['ambience_count']
            df.at[idx, 'ambience_mentions'] = ambience_mentions
        
        print("Entity extraction completed!")
        return df
    
    def get_entity_statistics(self, df: pd.DataFrame) -> Dict[str, any]:
        """
        Get statistics about extracted entities.
        
        Args:
            df: DataFrame with extracted entities
            
        Returns:
            Dictionary of entity statistics
        """
        # Dish statistics
        all_dishes = []
        for dishes in df['dish_mentions']:
            if isinstance(dishes, list):
                all_dishes.extend(dishes)
        
        dish_counts = Counter(all_dishes)
        
        # Ambience statistics
        all_ambience = []
        for ambience in df['ambience_mentions']:
            if isinstance(ambience, list):
                all_ambience.extend(ambience)
        
        ambience_counts = Counter(all_ambience)
        
        stats = {
            'total_reviews': len(df),
            'reviews_with_dishes': len(df[df['dish_count'] > 0]),
            'reviews_with_ambience': len(df[df['ambience_count'] > 0]),
            'total_dish_mentions': len(all_dishes),
            'total_ambience_mentions': len(all_ambience),
            'unique_dishes': len(dish_counts),
            'unique_ambience': len(ambience_counts),
            'avg_dishes_per_review': round(len(all_dishes) / len(df), 2),
            'avg_ambience_per_review': round(len(all_ambience) / len(df), 2),
            'top_dishes': dish_counts.most_common(10),
            'top_ambience': ambience_counts.most_common(10)
        }
        
        return stats


if __name__ == "__main__":
    # Test the entity extractor
    extractor = EntityExtractor()
    
    # Sample test text
    test_text = "Amazing biryani and dosa! The casual atmosphere was perfect for family dinner."
    
    # Test entity extraction
    entities = extractor.extract_entities(test_text)
    print("Extracted entities:", entities) 