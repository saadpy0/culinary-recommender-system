#!/usr/bin/env python3
"""
Script to generate sample data for the Chennai Culinary Recommender System.

This script creates sample restaurant and review data that can be used
for development and testing of the recommendation engine.
"""

import sys
from pathlib import Path

# Add src to path to import our modules
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data_processing.data_collector import DataCollector


def main():
    """Generate sample data for development and testing."""
    print("🍽️  Chennai Culinary Recommender - Sample Data Generator")
    print("=" * 60)
    
    # Initialize data collector
    collector = DataCollector()
    
    # Generate sample data
    try:
        print("\n📊 Generating sample dataset...")
        restaurants_df, reviews_df = collector.prepare_sample_data(
            num_restaurants=30,  # Start with smaller dataset for testing
            num_reviews=200
        )
        
        print("\n✅ Sample data generation completed successfully!")
        print(f"\n📈 Dataset Statistics:")
        print(f"   • Restaurants: {len(restaurants_df)}")
        print(f"   • Reviews: {len(reviews_df)}")
        print(f"   • Avg reviews per restaurant: {len(reviews_df) / len(restaurants_df):.1f}")
        
        # Show sample data
        print(f"\n🏪 Sample Restaurants:")
        print(restaurants_df[['name', 'cuisine', 'location', 'rating']].head())
        
        print(f"\n💬 Sample Reviews:")
        print(reviews_df[['restaurant_name', 'rating', 'sentiment', 'review_text']].head(3))
        
        print(f"\n📁 Data saved to:")
        print(f"   • data/raw/restaurants.csv")
        print(f"   • data/raw/reviews.csv")
        print(f"   • data/raw/restaurants.json")
        print(f"   • data/raw/reviews.json")
        
    except Exception as e:
        print(f"\n❌ Error generating sample data: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()