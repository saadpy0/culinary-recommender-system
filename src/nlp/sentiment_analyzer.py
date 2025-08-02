"""
Sentiment Analysis Module for Chennai Culinary Recommender System.

This module handles sentiment analysis of restaurant reviews using
multiple approaches including TextBlob and custom rule-based analysis.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from textblob import TextBlob
import spacy
from collections import defaultdict
import re


class SentimentAnalyzer:
    """
    Analyzes sentiment of restaurant reviews.
    
    This class provides methods to:
    - Perform sentiment analysis using TextBlob
    - Implement custom rule-based sentiment analysis
    - Extract sentiment features for recommendation engine
    - Handle domain-specific sentiment patterns
    """
    
    def __init__(self, spacy_model: str = "en_core_web_sm"):
        """
        Initialize the SentimentAnalyzer.
        
        Args:
            spacy_model: Name of the spaCy model to load
        """
        self.nlp = spacy.load(spacy_model)
        
        # Restaurant-specific sentiment words
        self.positive_words = {
            'amazing', 'delicious', 'excellent', 'fantastic', 'great', 'good',
            'wonderful', 'outstanding', 'perfect', 'superb', 'tasty', 'yummy',
            'authentic', 'fresh', 'hot', 'spicy', 'flavorful', 'mouthwatering',
            'heavenly', 'divine', 'scrumptious', 'appetizing', 'satisfying',
            'best', 'favorite', 'love', 'enjoy', 'recommend', 'must-try'
        }
        
        self.negative_words = {
            'bad', 'terrible', 'awful', 'horrible', 'disgusting', 'inedible',
            'cold', 'stale', 'bland', 'tasteless', 'overcooked', 'undercooked',
            'burnt', 'raw', 'spoiled', 'rotten', 'mediocre', 'average',
            'disappointing', 'waste', 'avoid', 'never', 'worst', 'hate'
        }
        
        # Ambience-specific sentiment words
        self.ambience_positive = {
            'cozy', 'romantic', 'elegant', 'beautiful', 'clean', 'comfortable',
            'welcoming', 'friendly', 'attentive', 'professional', 'quick',
            'efficient', 'polite', 'helpful', 'warm', 'inviting'
        }
        
        self.ambience_negative = {
            'dirty', 'noisy', 'crowded', 'uncomfortable', 'cold', 'slow',
            'rude', 'unfriendly', 'expensive', 'overpriced', 'small',
            'cramped', 'hot', 'stuffy', 'smelly', 'messy'
        }
        
        # Negation words
        self.negation_words = {
            'not', 'no', 'never', 'none', 'neither', 'nor', 'hardly',
            'barely', 'scarcely', 'doesn\'t', 'isn\'t', 'wasn\'t',
            'wouldn\'t', 'couldn\'t', 'shouldn\'t', 'don\'t', 'didn\'t'
        }
        
        # Intensity modifiers
        self.intensifiers = {
            'very': 2.0, 'really': 2.0, 'extremely': 3.0, 'absolutely': 3.0,
            'incredibly': 3.0, 'amazingly': 3.0, 'exceptionally': 3.0,
            'slightly': 0.5, 'somewhat': 0.7, 'kind of': 0.6, 'sort of': 0.6
        }
    
    def analyze_sentiment_textblob(self, text: str) -> Dict[str, any]:
        """
        Analyze sentiment using TextBlob.
        
        Args:
            text: Input text to analyze
            
        Returns:
            Dictionary containing sentiment analysis results
        """
        if not text or text.strip() == "":
            return {
                'polarity': 0.0,
                'subjectivity': 0.0,
                'sentiment': 'neutral',
                'confidence': 0.0
            }
        
        blob = TextBlob(text)
        
        # Get polarity and subjectivity
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity
        
        # Determine sentiment category
        if polarity > 0.1:
            sentiment = 'positive'
        elif polarity < -0.1:
            sentiment = 'negative'
        else:
            sentiment = 'neutral'
        
        # Calculate confidence based on subjectivity
        confidence = abs(polarity) * (1 - subjectivity)
        
        return {
            'polarity': round(polarity, 3),
            'subjectivity': round(subjectivity, 3),
            'sentiment': sentiment,
            'confidence': round(confidence, 3)
        }
    
    def analyze_sentiment_custom(self, text: str) -> Dict[str, any]:
        """
        Analyze sentiment using custom rule-based approach.
        
        Args:
            text: Input text to analyze
            
        Returns:
            Dictionary containing sentiment analysis results
        """
        if not text or text.strip() == "":
            return {
                'score': 0.0,
                'sentiment': 'neutral',
                'positive_count': 0,
                'negative_count': 0,
                'ambience_score': 0.0,
                'food_score': 0.0
            }
        
        text_lower = text.lower()
        words = text_lower.split()
        
        # Initialize counters
        positive_score = 0
        negative_score = 0
        ambience_score = 0
        food_score = 0
        negation_count = 0
        
        # Analyze each word
        for i, word in enumerate(words):
            # Check for negations
            if word in self.negation_words:
                negation_count += 1
                continue
            
            # Check for intensifiers
            intensity = 1.0
            if word in self.intensifiers:
                intensity = self.intensifiers[word]
                continue
            
            # Check positive words
            if word in self.positive_words:
                score = 1.0 * intensity
                positive_score += score
                
                # Check if it's ambience-related
                if word in self.ambience_positive:
                    ambience_score += score
                else:
                    food_score += score
            
            # Check negative words
            elif word in self.negative_words:
                score = -1.0 * intensity
                negative_score += score
                
                # Check if it's ambience-related
                if word in self.ambience_negative:
                    ambience_score += score
                else:
                    food_score += score
        
        # Apply negation effects
        if negation_count > 0:
            positive_score *= -1
            negative_score *= -1
            ambience_score *= -1
            food_score *= -1
        
        # Calculate overall score
        total_score = positive_score + negative_score
        
        # Determine sentiment
        if total_score > 0.5:
            sentiment = 'positive'
        elif total_score < -0.5:
            sentiment = 'negative'
        else:
            sentiment = 'neutral'
        
        return {
            'score': round(total_score, 3),
            'sentiment': sentiment,
            'positive_count': int(positive_score),
            'negative_count': int(abs(negative_score)),
            'ambience_score': round(ambience_score, 3),
            'food_score': round(food_score, 3)
        }
    
    def analyze_sentiment(self, text: str, method: str = 'combined') -> Dict[str, any]:
        """
        Analyze sentiment using specified method.
        
        Args:
            text: Input text to analyze
            method: Method to use ('textblob', 'custom', or 'combined')
            
        Returns:
            Dictionary containing sentiment analysis results
        """
        if method == 'textblob':
            return self.analyze_sentiment_textblob(text)
        elif method == 'custom':
            return self.analyze_sentiment_custom(text)
        elif method == 'combined':
            # Combine both approaches
            textblob_result = self.analyze_sentiment_textblob(text)
            custom_result = self.analyze_sentiment_custom(text)
            
            # Weighted combination
            combined_polarity = (textblob_result['polarity'] * 0.6 + 
                               custom_result['score'] * 0.4)
            
            # Determine final sentiment
            if combined_polarity > 0.1:
                final_sentiment = 'positive'
            elif combined_polarity < -0.1:
                final_sentiment = 'negative'
            else:
                final_sentiment = 'neutral'
            
            return {
                'polarity': round(combined_polarity, 3),
                'sentiment': final_sentiment,
                'textblob_polarity': textblob_result['polarity'],
                'custom_score': custom_result['score'],
                'subjectivity': textblob_result['subjectivity'],
                'ambience_score': custom_result['ambience_score'],
                'food_score': custom_result['food_score'],
                'confidence': textblob_result['confidence']
            }
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def analyze_sentiment_dataset(self, df: pd.DataFrame, text_column: str = 'review_text', 
                                 method: str = 'combined') -> pd.DataFrame:
        """
        Analyze sentiment for entire dataset.
        
        Args:
            df: DataFrame containing reviews
            text_column: Name of the column containing review text
            method: Sentiment analysis method to use
            
        Returns:
            DataFrame with sentiment analysis results
        """
        print(f"Analyzing sentiment for {len(df)} reviews using {method} method...")
        
        # Initialize new columns
        df['sentiment_polarity'] = 0.0
        df['sentiment_category'] = 'neutral'
        df['sentiment_confidence'] = 0.0
        df['ambience_sentiment'] = 0.0
        df['food_sentiment'] = 0.0
        
        # Process each review
        for idx, row in df.iterrows():
            if idx % 50 == 0:
                print(f"Processed {idx}/{len(df)} reviews...")
            
            sentiment_result = self.analyze_sentiment(row[text_column], method)
            
            # Update DataFrame
            df.at[idx, 'sentiment_polarity'] = sentiment_result.get('polarity', 0.0)
            df.at[idx, 'sentiment_category'] = sentiment_result.get('sentiment', 'neutral')
            df.at[idx, 'sentiment_confidence'] = sentiment_result.get('confidence', 0.0)
            df.at[idx, 'ambience_sentiment'] = sentiment_result.get('ambience_score', 0.0)
            df.at[idx, 'food_sentiment'] = sentiment_result.get('food_score', 0.0)
        
        print("Sentiment analysis completed!")
        return df
    
    def get_sentiment_statistics(self, df: pd.DataFrame) -> Dict[str, any]:
        """
        Get statistics about sentiment analysis results.
        
        Args:
            df: DataFrame with sentiment analysis results
            
        Returns:
            Dictionary of sentiment statistics
        """
        # Basic sentiment distribution
        sentiment_counts = df['sentiment_category'].value_counts()
        
        # Polarity statistics
        polarity_stats = {
            'mean': df['sentiment_polarity'].mean(),
            'std': df['sentiment_polarity'].std(),
            'min': df['sentiment_polarity'].min(),
            'max': df['sentiment_polarity'].max(),
            'median': df['sentiment_polarity'].median()
        }
        
        # Ambience vs Food sentiment
        ambience_stats = {
            'mean': df['ambience_sentiment'].mean(),
            'std': df['ambience_sentiment'].std()
        }
        
        food_stats = {
            'mean': df['food_sentiment'].mean(),
            'std': df['food_sentiment'].std()
        }
        
        # Confidence statistics
        confidence_stats = {
            'mean': df['sentiment_confidence'].mean(),
            'std': df['sentiment_confidence'].std()
        }
        
        stats = {
            'total_reviews': len(df),
            'sentiment_distribution': sentiment_counts.to_dict(),
            'polarity_statistics': polarity_stats,
            'ambience_sentiment': ambience_stats,
            'food_sentiment': food_stats,
            'confidence_statistics': confidence_stats,
            'positive_percentage': round(len(df[df['sentiment_category'] == 'positive']) / len(df) * 100, 2),
            'negative_percentage': round(len(df[df['sentiment_category'] == 'negative']) / len(df) * 100, 2),
            'neutral_percentage': round(len(df[df['sentiment_category'] == 'neutral']) / len(df) * 100, 2)
        }
        
        return stats
    
    def extract_sentiment_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract sentiment features for recommendation engine.
        
        Args:
            df: DataFrame with sentiment analysis results
            
        Returns:
            DataFrame with extracted sentiment features
        """
        # Create sentiment features
        df['sentiment_score'] = df['sentiment_polarity'].apply(
            lambda x: 1 if x > 0.1 else (-1 if x < -0.1 else 0)
        )
        
        df['positive_sentiment'] = (df['sentiment_category'] == 'positive').astype(int)
        df['negative_sentiment'] = (df['sentiment_category'] == 'negative').astype(int)
        df['neutral_sentiment'] = (df['sentiment_category'] == 'neutral').astype(int)
        
        # Normalize sentiment scores
        df['normalized_polarity'] = (df['sentiment_polarity'] - df['sentiment_polarity'].min()) / \
                                   (df['sentiment_polarity'].max() - df['sentiment_polarity'].min())
        
        # Create interaction features
        df['sentiment_dish_interaction'] = df['sentiment_polarity'] * df['dish_count']
        df['sentiment_ambience_interaction'] = df['sentiment_polarity'] * df['ambience_count']
        
        return df


if __name__ == "__main__":
    # Test the sentiment analyzer
    analyzer = SentimentAnalyzer()
    
    # Sample test texts
    test_texts = [
        "Amazing biryani! The taste was authentic and the casual atmosphere was perfect.",
        "Terrible food, cold and tasteless. The service was also very slow.",
        "The dosa was okay, nothing special but not bad either."
    ]
    
    # Test sentiment analysis
    for text in test_texts:
        print(f"\nText: {text}")
        result = analyzer.analyze_sentiment(text, 'combined')
        print(f"Sentiment: {result}") 