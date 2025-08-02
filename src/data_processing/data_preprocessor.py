"""
Data Preprocessing Module for Chennai Culinary Recommender System.

This module handles text cleaning, normalization, and preparation
for NLP analysis of restaurant reviews.
"""

import re
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import WordNetLemmatizer
import spacy
from textblob import TextBlob

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')


class DataPreprocessor:
    """
    Handles preprocessing of restaurant review data for NLP analysis.
    
    This class provides methods to:
    - Clean and normalize text data
    - Remove noise and irrelevant content
    - Tokenize and lemmatize text
    - Extract basic text features
    - Prepare data for entity recognition and sentiment analysis
    """
    
    def __init__(self, spacy_model: str = "en_core_web_sm"):
        """
        Initialize the DataPreprocessor.
        
        Args:
            spacy_model: Name of the spaCy model to load
        """
        self.nlp = spacy.load(spacy_model)
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
        # Chennai-specific stop words and noise patterns
        self.chennai_specific_stops = {
            'chennai', 'madras', 'tamil', 'nadu', 'india', 'restaurant',
            'hotel', 'place', 'food', 'eat', 'dining', 'meal'
        }
        
        # Common noise patterns in reviews
        self.noise_patterns = [
            r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+',
            r'@\w+',
            r'#\w+',
            r'\d+',
            r'[^\w\s]',
            r'\s+'
        ]
        
        # Emoji patterns (basic)
        self.emoji_pattern = re.compile(
            "["
            "\U0001F600-\U0001F64F"  # emoticons
            "\U0001F300-\U0001F5FF"  # symbols & pictographs
            "\U0001F680-\U0001F6FF"  # transport & map symbols
            "\U0001F1E0-\U0001F1FF"  # flags (iOS)
            "\U00002702-\U000027B0"
            "\U000024C2-\U0001F251"
            "]+", flags=re.UNICODE
        )
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text data.
        
        Args:
            text: Raw text to clean
            
        Returns:
            Cleaned text
        """
        if pd.isna(text) or text == "":
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove emojis
        text = self.emoji_pattern.sub(r'', text)
        
        # Remove URLs, mentions, hashtags
        for pattern in self.noise_patterns[:-2]:  # Exclude punctuation and whitespace
            text = re.sub(pattern, ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def remove_stopwords(self, tokens: List[str], include_chennai_stops: bool = True) -> List[str]:
        """
        Remove stop words from tokenized text.
        
        Args:
            tokens: List of tokens
            include_chennai_stops: Whether to include Chennai-specific stop words
            
        Returns:
            List of tokens with stop words removed
        """
        if include_chennai_stops:
            all_stops = self.stop_words.union(self.chennai_specific_stops)
        else:
            all_stops = self.stop_words
        
        return [token for token in tokens if token not in all_stops]
    
    def lemmatize_tokens(self, tokens: List[str]) -> List[str]:
        """
        Lemmatize tokens to their base form.
        
        Args:
            tokens: List of tokens
            
        Returns:
            List of lemmatized tokens
        """
        return [self.lemmatizer.lemmatize(token) for token in tokens]
    
    def extract_basic_features(self, text: str) -> Dict[str, any]:
        """
        Extract basic text features for analysis.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary of basic features
        """
        if not text or text.strip() == "":
            return {
                'word_count': 0,
                'char_count': 0,
                'sentence_count': 0,
                'avg_word_length': 0,
                'unique_words': 0,
                'lexical_diversity': 0
            }
        
        # Tokenize
        sentences = sent_tokenize(text)
        words = word_tokenize(text.lower())
        
        # Calculate features
        word_count = len(words)
        char_count = len(text)
        sentence_count = len(sentences)
        avg_word_length = char_count / word_count if word_count > 0 else 0
        unique_words = len(set(words))
        lexical_diversity = unique_words / word_count if word_count > 0 else 0
        
        return {
            'word_count': word_count,
            'char_count': char_count,
            'sentence_count': sentence_count,
            'avg_word_length': round(avg_word_length, 2),
            'unique_words': unique_words,
            'lexical_diversity': round(lexical_diversity, 3)
        }
    
    def preprocess_review(self, review_text: str, remove_stops: bool = True) -> Dict[str, any]:
        """
        Complete preprocessing pipeline for a single review.
        
        Args:
            review_text: Raw review text
            remove_stops: Whether to remove stop words
            
        Returns:
            Dictionary containing processed text and features
        """
        # Clean text
        cleaned_text = self.clean_text(review_text)
        
        # Extract basic features
        basic_features = self.extract_basic_features(cleaned_text)
        
        # Tokenize
        tokens = word_tokenize(cleaned_text)
        
        # Remove stop words if requested
        if remove_stops:
            tokens = self.remove_stopwords(tokens)
        
        # Lemmatize
        lemmatized_tokens = self.lemmatize_tokens(tokens)
        
        # Create processed text
        processed_text = ' '.join(lemmatized_tokens)
        
        return {
            'original_text': review_text,
            'cleaned_text': cleaned_text,
            'processed_text': processed_text,
            'tokens': lemmatized_tokens,
            'features': basic_features
        }
    
    def preprocess_dataset(self, df: pd.DataFrame, text_column: str = 'review_text') -> pd.DataFrame:
        """
        Preprocess entire dataset of reviews.
        
        Args:
            df: DataFrame containing reviews
            text_column: Name of the column containing review text
            
        Returns:
            DataFrame with preprocessing results
        """
        print(f"Preprocessing {len(df)} reviews...")
        
        # Initialize new columns
        df['cleaned_text'] = ''
        df['processed_text'] = ''
        df['word_count'] = 0
        df['char_count'] = 0
        df['sentence_count'] = 0
        df['avg_word_length'] = 0.0
        df['unique_words'] = 0
        df['lexical_diversity'] = 0.0
        
        # Process each review
        for idx, row in df.iterrows():
            if idx % 100 == 0:
                print(f"Processed {idx}/{len(df)} reviews...")
            
            processed = self.preprocess_review(row[text_column])
            
            # Update DataFrame
            df.at[idx, 'cleaned_text'] = processed['cleaned_text']
            df.at[idx, 'processed_text'] = processed['processed_text']
            
            # Update features
            features = processed['features']
            df.at[idx, 'word_count'] = features['word_count']
            df.at[idx, 'char_count'] = features['char_count']
            df.at[idx, 'sentence_count'] = features['sentence_count']
            df.at[idx, 'avg_word_length'] = features['avg_word_length']
            df.at[idx, 'unique_words'] = features['unique_words']
            df.at[idx, 'lexical_diversity'] = features['lexical_diversity']
        
        print("Preprocessing completed!")
        return df
    
    def get_text_statistics(self, df: pd.DataFrame, text_column: str = 'processed_text') -> Dict[str, any]:
        """
        Get statistics about the processed text data.
        
        Args:
            df: DataFrame with processed text
            text_column: Name of the column containing processed text
            
        Returns:
            Dictionary of text statistics
        """
        # Filter out empty texts
        non_empty_texts = df[df[text_column].str.len() > 0][text_column]
        
        if len(non_empty_texts) == 0:
            return {"error": "No non-empty texts found"}
        
        # Calculate statistics
        all_words = ' '.join(non_empty_texts).split()
        unique_words = set(all_words)
        
        stats = {
            'total_reviews': len(df),
            'non_empty_reviews': len(non_empty_texts),
            'total_words': len(all_words),
            'unique_words': len(unique_words),
            'avg_words_per_review': round(len(all_words) / len(non_empty_texts), 2),
            'avg_review_length': round(non_empty_texts.str.len().mean(), 2),
            'vocabulary_size': len(unique_words),
            'most_common_words': self._get_most_common_words(all_words, top_n=20)
        }
        
        return stats
    
    def _get_most_common_words(self, words: List[str], top_n: int = 20) -> List[Tuple[str, int]]:
        """
        Get the most common words in the dataset.
        
        Args:
            words: List of all words
            top_n: Number of top words to return
            
        Returns:
            List of (word, count) tuples
        """
        from collections import Counter
        word_counts = Counter(words)
        return word_counts.most_common(top_n)


if __name__ == "__main__":
    # Test the preprocessor
    preprocessor = DataPreprocessor()
    
    # Sample test text
    test_text = "Amazing biryani! The taste was authentic and the casual atmosphere made it perfect for family dinner. #Chennai #Food"
    
    # Test preprocessing
    result = preprocessor.preprocess_review(test_text)
    print("Original:", result['original_text'])
    print("Cleaned:", result['cleaned_text'])
    print("Processed:", result['processed_text'])
    print("Features:", result['features']) 