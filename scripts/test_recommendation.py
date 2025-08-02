#!/usr/bin/env python3
"""
Test script for the Content-Based Filtering Recommendation System.

This script tests the complete recommendation pipeline including:
- Training the recommendation model
- Testing various user preferences
- Evaluating recommendation quality
"""

import sys
from pathlib import Path
import pandas as pd
import json

# Add src to path to import our modules
sys.path.append(str(Path(__file__).parent.parent / "src"))

from recommendation.content_based_filter import ContentBasedFilter
from nlp.pipeline import NLPPipeline
from data_processing.data_collector import DataCollector


def main():
    """Test the recommendation system."""
    print("🎯 Testing Content-Based Filtering Recommendation System")
    print("=" * 70)
    
    # Load or generate data
    try:
        print("\n📂 Loading processed data...")
        processed_data_path = Path(__file__).parent.parent / "data" / "processed" / "nlp_processed_reviews.csv"
        raw_data_path = Path(__file__).parent.parent / "data" / "raw"
        
        processed_reviews = pd.read_csv(processed_data_path)
        restaurants_df = pd.read_csv(raw_data_path / "restaurants.csv")
        
        print(f"✅ Loaded {len(processed_reviews)} processed reviews and {len(restaurants_df)} restaurants")
        
    except FileNotFoundError:
        print("📊 Generating and processing data...")
        collector = DataCollector()
        restaurants_df, reviews_df = collector.prepare_sample_data(
            num_restaurants=25, 
            num_reviews=150
        )
        
        # Process reviews
        pipeline = NLPPipeline()
        processed_reviews = pipeline.run_pipeline(reviews_df, save_processed=True)
        print(f"✅ Generated and processed {len(processed_reviews)} reviews")
    
    # Initialize and train recommendation model
    print("\n🎯 Training recommendation model...")
    recommender = ContentBasedFilter()
    recommender.train(processed_reviews, restaurants_df)
    
    # Test different user preferences
    test_cases = [
        {
            'name': 'South Indian Food Lover',
            'preferences': {
                'dishes': ['dosa', 'idli', 'sambar'],
                'ambience': ['casual', 'traditional'],
                'cuisine': 'South Indian',
                'min_rating': 3.5
            }
        },
        {
            'name': 'Biryani Enthusiast',
            'preferences': {
                'dishes': ['biryani', 'chicken biryani'],
                'ambience': ['family friendly', 'casual'],
                'min_rating': 4.0
            }
        },
        {
            'name': 'Fine Dining Seeker',
            'preferences': {
                'ambience': ['fine dining', 'elegant', 'romantic'],
                'cuisine': 'North Indian',
                'min_rating': 4.2
            }
        },
        {
            'name': 'Budget Conscious',
            'preferences': {
                'dishes': ['dosa', 'idli'],
                'ambience': ['casual'],
                'price_range': 'Budget',
                'min_rating': 3.0
            }
        }
    ]
    
    print("\n🍽️ Testing Recommendation Scenarios:")
    print("=" * 50)
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n{i}. {test_case['name']}")
        print("-" * 30)
        print(f"Preferences: {test_case['preferences']}")
        
        # Get recommendations
        recommendations = recommender.get_recommendations(
            test_case['preferences'], 
            n_recommendations=5
        )
        
        print("Top 5 Recommendations:")
        for j, rec in enumerate(recommendations, 1):
            print(f"   {j}. {rec['name']}")
            print(f"      Cuisine: {rec['cuisine']} | Location: {rec['location']}")
            print(f"      Rating: {rec['rating']} | Price: {rec['price_range']}")
            print(f"      Similarity Score: {rec['similarity_score']:.3f}")
            print()
    
    # Test model persistence
    print("\n💾 Testing model persistence...")
    model_path = Path(__file__).parent.parent / "models" / "recommendation_model"
    recommender.save_model(model_path)
    
    # Test model loading
    print("📂 Testing model loading...")
    new_recommender = ContentBasedFilter()
    new_recommender.load_model(model_path)
    
    # Verify loaded model works
    test_preferences = {'dishes': ['biryani'], 'ambience': ['casual']}
    recommendations = new_recommender.get_recommendations(test_preferences, n_recommendations=3)
    print(f"✅ Loaded model works! Generated {len(recommendations)} recommendations")
    
    # Model statistics
    print(f"\n📊 Model Statistics:")
    print(f"   • Restaurants in model: {len(recommender.restaurant_profiles)}")
    print(f"   • Similarity matrix shape: {recommender.similarity_matrix.shape}")
    print(f"   • Features used: {len(recommender.feature_names) if recommender.feature_names is not None else 'N/A'}")
    
    # Show sample restaurant profiles
    print(f"\n🏪 Sample Restaurant Profiles:")
    sample_profiles = recommender.restaurant_profiles.head(3)
    for _, profile in sample_profiles.iterrows():
        print(f"   • {profile['name']} ({profile['cuisine']})")
        print(f"     - Avg sentiment: {profile['sentiment_polarity']:.3f}")
        print(f"     - Dish features: Biryani={profile['has_biryani']:.2f}, Dosa={profile['has_dosa']:.2f}")
        print(f"     - Ambience: Casual={profile['has_casual']:.2f}, Fine Dining={profile['has_fine_dining']:.2f}")
        print()
    
    print("🎉 Recommendation system test completed successfully!")
    print(f"📁 Model saved to: models/recommendation_model/")


if __name__ == "__main__":
    main() 