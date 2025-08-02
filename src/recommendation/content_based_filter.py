"""
Content-Based Filtering Recommendation System for Chennai Culinary Recommender.

This module implements content-based filtering to recommend restaurants
based on user preferences for dishes and ambience extracted from reviews.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
import pickle
from pathlib import Path
import json


class ContentBasedFilter:
    """
    Content-based filtering recommendation system.
    
    This class provides methods to:
    - Build restaurant profiles from processed review data
    - Calculate similarity between user preferences and restaurants
    - Generate personalized restaurant recommendations
    - Handle dish and ambience-based filtering
    """
    
    def __init__(self):
        """Initialize the ContentBasedFilter."""
        self.restaurant_profiles = None
        self.similarity_matrix = None
        self.feature_names = None
        self.scaler = StandardScaler()
        self.is_trained = False
        
    def build_restaurant_profiles(self, reviews_df: pd.DataFrame, 
                                 restaurants_df: pd.DataFrame) -> pd.DataFrame:
        """
        Build restaurant profiles from processed review data.
        
        Args:
            reviews_df: DataFrame with processed reviews and extracted features
            restaurants_df: DataFrame with restaurant information
            
        Returns:
            DataFrame with restaurant profiles
        """
        print("🏗️ Building restaurant profiles...")
        
        # Group reviews by restaurant
        restaurant_features = reviews_df.groupby('restaurant_id').agg({
            # Dish features
            'has_biryani': 'mean',
            'has_dosa': 'mean', 
            'has_idli': 'mean',
            'has_south_indian': 'mean',
            'dish_count': 'mean',
            'weighted_dish_score': 'mean',
            
            # Ambience features
            'has_casual': 'mean',
            'has_fine_dining': 'mean',
            'has_family': 'mean',
            'has_romantic': 'mean',
            'ambience_count': 'mean',
            'weighted_ambience_score': 'mean',
            
            # Sentiment features
            'sentiment_polarity': 'mean',
            'sentiment_confidence': 'mean',
            'ambience_sentiment': 'mean',
            'food_sentiment': 'mean',
            
            # Review quality features
            'review_length_score': 'mean',
            'review_complexity': 'mean',
            'entity_density': 'mean',
            
            # Text features
            'word_count': 'mean',
            'lexical_diversity': 'mean'
        }).reset_index()
        
        # Merge with restaurant information
        restaurant_profiles = restaurant_features.merge(
            restaurants_df[['restaurant_id', 'name', 'cuisine', 'location', 'rating', 'price_range']], 
            on='restaurant_id', 
            how='left'
        )
        
        # Create text-based features for TF-IDF
        restaurant_profiles['dish_text'] = reviews_df.groupby('restaurant_id')['extracted_dishes'].apply(
            lambda x: ' '.join([str(item) for item in x if pd.notna(item) and str(item).strip()])
        ).reset_index(drop=True)
        
        restaurant_profiles['ambience_text'] = reviews_df.groupby('restaurant_id')['extracted_ambience'].apply(
            lambda x: ' '.join([str(item) for item in x if pd.notna(item) and str(item).strip()])
        ).reset_index(drop=True)
        
        # Combine all text features
        restaurant_profiles['combined_text'] = (
            restaurant_profiles['dish_text'] + ' ' + 
            restaurant_profiles['ambience_text'] + ' ' + 
            restaurant_profiles['cuisine'].fillna('') + ' ' +
            restaurant_profiles['location'].fillna('')
        )
        
        self.restaurant_profiles = restaurant_profiles
        print(f"✅ Built profiles for {len(restaurant_profiles)} restaurants")
        
        return restaurant_profiles
    
    def create_tfidf_features(self, text_column: str = 'combined_text') -> np.ndarray:
        """
        Create TF-IDF features from text data.
        
        Args:
            text_column: Name of the column containing text data
            
        Returns:
            TF-IDF feature matrix
        """
        if self.restaurant_profiles is None:
            raise ValueError("Restaurant profiles must be built first")
        
        # Create TF-IDF vectorizer
        tfidf = TfidfVectorizer(
            max_features=100,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.8
        )
        
        # Fit and transform
        tfidf_features = tfidf.fit_transform(self.restaurant_profiles[text_column])
        self.feature_names = tfidf.get_feature_names_out()
        
        return tfidf_features.toarray()
    
    def create_numerical_features(self) -> np.ndarray:
        """
        Create numerical features for similarity calculation.
        
        Returns:
            Numerical feature matrix
        """
        if self.restaurant_profiles is None:
            raise ValueError("Restaurant profiles must be built first")
        
        # Select numerical features
        numerical_features = [
            'has_biryani', 'has_dosa', 'has_idli', 'has_south_indian',
            'has_casual', 'has_fine_dining', 'has_family', 'has_romantic',
            'sentiment_polarity', 'ambience_sentiment', 'food_sentiment',
            'dish_count', 'ambience_count', 'weighted_dish_score', 'weighted_ambience_score',
            'review_length_score', 'review_complexity', 'entity_density',
            'rating'
        ]
        
        # Filter available features
        available_features = [f for f in numerical_features if f in self.restaurant_profiles.columns]
        
        # Create feature matrix
        feature_matrix = self.restaurant_profiles[available_features].fillna(0)
        
        # Scale features
        scaled_features = self.scaler.fit_transform(feature_matrix)
        
        return scaled_features
    
    def build_similarity_matrix(self) -> np.ndarray:
        """
        Build similarity matrix between restaurants.
        
        Returns:
            Similarity matrix
        """
        print("🔍 Building similarity matrix...")
        
        # Create TF-IDF features
        tfidf_features = self.create_tfidf_features()
        
        # Create numerical features
        numerical_features = self.create_numerical_features()
        
        # Combine features (weighted combination)
        combined_features = np.hstack([
            tfidf_features * 0.4,  # Text features weight
            numerical_features * 0.6  # Numerical features weight
        ])
        
        # Calculate cosine similarity
        self.similarity_matrix = cosine_similarity(combined_features)
        
        print(f"✅ Built similarity matrix: {self.similarity_matrix.shape}")
        return self.similarity_matrix
    
    def create_user_profile(self, preferences: Dict[str, any]) -> np.ndarray:
        """
        Create user profile from preferences.
        
        Args:
            preferences: Dictionary containing user preferences
            
        Returns:
            User profile vector
        """
        # Initialize user profile with zeros
        user_profile = np.zeros(len(self.restaurant_profiles))
        
        # Extract preferences
        preferred_dishes = preferences.get('dishes', [])
        preferred_ambience = preferences.get('ambience', [])
        preferred_cuisine = preferences.get('cuisine', '')
        preferred_location = preferences.get('location', '')
        
        # Score restaurants based on preferences
        for idx, restaurant in self.restaurant_profiles.iterrows():
            score = 0
            
            # Dish matching
            for dish in preferred_dishes:
                if dish.lower() in restaurant['dish_text'].lower():
                    score += 2.0
                if dish.lower() in restaurant['combined_text'].lower():
                    score += 1.0
            
            # Ambience matching
            for ambience in preferred_ambience:
                if ambience.lower() in restaurant['ambience_text'].lower():
                    score += 2.0
                if ambience.lower() in restaurant['combined_text'].lower():
                    score += 1.0
            
            # Cuisine matching
            if preferred_cuisine and preferred_cuisine.lower() in restaurant['cuisine'].lower():
                score += 1.5
            
            # Location matching
            if preferred_location and preferred_location.lower() in restaurant['location'].lower():
                score += 1.0
            
            # Rating preference
            min_rating = preferences.get('min_rating', 0)
            if restaurant['rating'] >= min_rating:
                score += restaurant['rating'] * 0.5
            
            user_profile[idx] = score
        
        return user_profile
    
    def get_recommendations(self, preferences: Dict[str, any], 
                           n_recommendations: int = 10) -> List[Dict[str, any]]:
        """
        Get restaurant recommendations based on user preferences.
        
        Args:
            preferences: Dictionary containing user preferences
            n_recommendations: Number of recommendations to return
            
        Returns:
            List of recommended restaurants with scores
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making recommendations")
        
        # Create user profile
        user_profile = self.create_user_profile(preferences)
        
        # Calculate similarity with user profile
        user_similarities = cosine_similarity([user_profile], self.similarity_matrix)[0]
        
        # Get top recommendations
        top_indices = np.argsort(user_similarities)[::-1][:n_recommendations]
        
        recommendations = []
        for idx in top_indices:
            restaurant = self.restaurant_profiles.iloc[idx]
            recommendation = {
                'restaurant_id': restaurant['restaurant_id'],
                'name': restaurant['name'],
                'cuisine': restaurant['cuisine'],
                'location': restaurant['location'],
                'rating': restaurant['rating'],
                'price_range': restaurant['price_range'],
                'similarity_score': user_similarities[idx],
                'dish_features': {
                    'has_biryani': restaurant['has_biryani'],
                    'has_dosa': restaurant['has_dosa'],
                    'has_idli': restaurant['has_idli'],
                    'has_south_indian': restaurant['has_south_indian']
                },
                'ambience_features': {
                    'has_casual': restaurant['has_casual'],
                    'has_fine_dining': restaurant['has_fine_dining'],
                    'has_family': restaurant['has_family'],
                    'has_romantic': restaurant['has_romantic']
                },
                'sentiment_score': restaurant['sentiment_polarity']
            }
            recommendations.append(recommendation)
        
        return recommendations
    
    def train(self, reviews_df: pd.DataFrame, restaurants_df: pd.DataFrame) -> None:
        """
        Train the recommendation model.
        
        Args:
            reviews_df: DataFrame with processed reviews
            restaurants_df: DataFrame with restaurant information
        """
        print("🎯 Training Content-Based Filtering Model")
        print("=" * 50)
        
        # Build restaurant profiles
        self.build_restaurant_profiles(reviews_df, restaurants_df)
        
        # Build similarity matrix
        self.build_similarity_matrix()
        
        # Mark as trained
        self.is_trained = True
        
        print("✅ Content-based filtering model trained successfully!")
    
    def save_model(self, path: Path) -> None:
        """
        Save the trained model to disk.
        
        Args:
            path: Path to save the model
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        path.mkdir(parents=True, exist_ok=True)
        
        # Save model components
        with open(path / "content_filter.pkl", 'wb') as f:
            pickle.dump(self, f)
        
        # Save restaurant profiles
        self.restaurant_profiles.to_csv(path / "restaurant_profiles.csv", index=False)
        
        # Save similarity matrix
        np.save(path / "similarity_matrix.npy", self.similarity_matrix)
        
        print(f"✅ Model saved to: {path}")
    
    def load_model(self, path: Path) -> None:
        """
        Load a trained model from disk.
        
        Args:
            path: Path to load the model from
        """
        # Load model
        with open(path / "content_filter.pkl", 'rb') as f:
            loaded_model = pickle.load(f)
        
        # Copy attributes
        self.restaurant_profiles = loaded_model.restaurant_profiles
        self.similarity_matrix = loaded_model.similarity_matrix
        self.feature_names = loaded_model.feature_names
        self.scaler = loaded_model.scaler
        self.is_trained = loaded_model.is_trained
        
        print(f"✅ Model loaded from: {path}")


if __name__ == "__main__":
    # Test the content-based filter
    from src.data_processing.data_collector import DataCollector
    from src.nlp.pipeline import NLPPipeline
    
    # Generate and process data
    collector = DataCollector()
    restaurants_df, reviews_df = collector.prepare_sample_data(num_restaurants=20, num_reviews=100)
    
    # Process reviews
    pipeline = NLPPipeline()
    processed_reviews = pipeline.run_pipeline(reviews_df, save_processed=False)
    
    # Train recommendation model
    recommender = ContentBasedFilter()
    recommender.train(processed_reviews, restaurants_df)
    
    # Test recommendations
    test_preferences = {
        'dishes': ['biryani', 'dosa'],
        'ambience': ['casual', 'family friendly'],
        'cuisine': 'South Indian',
        'min_rating': 3.5
    }
    
    recommendations = recommender.get_recommendations(test_preferences, n_recommendations=5)
    
    print("\n🍽️ Top 5 Recommendations:")
    for i, rec in enumerate(recommendations, 1):
        print(f"{i}. {rec['name']} ({rec['cuisine']}) - Score: {rec['similarity_score']:.3f}") 