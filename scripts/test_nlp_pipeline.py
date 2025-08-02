#!/usr/bin/env python3
"""
Test script for the complete NLP pipeline.

This script tests the entire NLP pipeline including:
- Data preprocessing
- Entity extraction
- Sentiment analysis
- Feature engineering
"""

import sys
from pathlib import Path
import pandas as pd
import json

# Add src to path to import our modules
sys.path.append(str(Path(__file__).parent.parent / "src"))

from nlp.pipeline import NLPPipeline
from data_processing.data_collector import DataCollector


def main():
    """Test the complete NLP pipeline."""
    print("🧠 Testing Complete NLP Pipeline")
    print("=" * 60)
    
    # Load or generate sample data
    try:
        print("\n📂 Loading sample data...")
        data_dir = Path(__file__).parent.parent / "data" / "raw"
        reviews_df = pd.read_csv(data_dir / "reviews.csv")
        restaurants_df = pd.read_csv(data_dir / "restaurants.csv")
        
        print(f"✅ Loaded {len(reviews_df)} reviews and {len(restaurants_df)} restaurants")
        
    except FileNotFoundError:
        print("📊 Generating sample data...")
        collector = DataCollector()
        restaurants_df, reviews_df = collector.prepare_sample_data(
            num_restaurants=20, 
            num_reviews=100
        )
        print(f"✅ Generated {len(reviews_df)} reviews and {len(restaurants_df)} restaurants")
    
    # Initialize NLP pipeline
    print("\n🔧 Initializing NLP pipeline...")
    pipeline = NLPPipeline()
    
    # Run complete pipeline
    print("\n🚀 Running complete NLP pipeline...")
    processed_df = pipeline.run_pipeline(
        reviews_df, 
        save_processed=True,
        output_path=Path(__file__).parent.parent / "data" / "processed"
    )
    
    # Get pipeline summary
    print("\n📋 Pipeline Summary:")
    summary = pipeline.get_pipeline_summary()
    print(json.dumps(summary, indent=2))
    
    # Display sample results
    print("\n📊 Sample Results:")
    print("-" * 40)
    
    # Show sample processed reviews
    sample_cols = [
        'review_text', 'cleaned_text', 'sentiment_category', 
        'sentiment_polarity', 'extracted_dishes', 'extracted_ambience',
        'dish_count', 'ambience_count'
    ]
    
    available_cols = [col for col in sample_cols if col in processed_df.columns]
    print(processed_df[available_cols].head(3))
    
    # Show feature statistics
    print(f"\n📈 Feature Statistics:")
    print(f"   • Total features: {len(processed_df.columns)}")
    print(f"   • Reviews processed: {len(processed_df)}")
    print(f"   • Average sentiment polarity: {processed_df['sentiment_polarity'].mean():.3f}")
    print(f"   • Reviews with dishes: {len(processed_df[processed_df['dish_count'] > 0])}")
    print(f"   • Reviews with ambience: {len(processed_df[processed_df['ambience_count'] > 0])}")
    
    # Show top dishes and ambience
    if 'extracted_dishes' in processed_df.columns:
        all_dishes = []
        for dishes in processed_df['extracted_dishes']:
            if dishes and dishes.strip():
                all_dishes.extend([d.strip() for d in dishes.split(',')])
        
        from collections import Counter
        dish_counts = Counter(all_dishes)
        print(f"\n🍽️ Top 5 Dishes Mentioned:")
        for dish, count in dish_counts.most_common(5):
            print(f"   • {dish}: {count}")
    
    if 'extracted_ambience' in processed_df.columns:
        all_ambience = []
        for ambience in processed_df['extracted_ambience']:
            if ambience and ambience.strip():
                all_ambience.extend([a.strip() for a in ambience.split(',')])
        
        ambience_counts = Counter(all_ambience)
        print(f"\n🏠 Top 5 Ambience Mentions:")
        for ambience, count in ambience_counts.most_common(5):
            print(f"   • {ambience}: {count}")
    
    # Test pipeline persistence
    print(f"\n💾 Testing pipeline persistence...")
    pipeline_path = Path(__file__).parent.parent / "models" / "nlp_pipeline"
    pipeline.save_pipeline(pipeline_path)
    
    # Test pipeline loading
    print(f"📂 Testing pipeline loading...")
    new_pipeline = NLPPipeline()
    new_pipeline.load_pipeline(pipeline_path)
    print(f"✅ Pipeline loaded successfully!")
    
    print(f"\n🎉 NLP Pipeline test completed successfully!")
    print(f"📁 Processed data saved to: data/processed/")
    print(f"📁 Pipeline saved to: models/nlp_pipeline/")


if __name__ == "__main__":
    main() 