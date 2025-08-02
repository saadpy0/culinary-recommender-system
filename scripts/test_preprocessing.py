#!/usr/bin/env python3
"""
Test script for the data preprocessing pipeline.

This script loads the sample data and tests the preprocessing
functionality to ensure it works correctly.
"""

import sys
from pathlib import Path
import pandas as pd

# Add src to path to import our modules
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data_processing.data_preprocessor import DataPreprocessor


def main():
    """Test the data preprocessing pipeline."""
    print("🧹 Testing Data Preprocessing Pipeline")
    print("=" * 50)
    
    # Load sample data
    try:
        print("\n📂 Loading sample data...")
        data_dir = Path(__file__).parent.parent / "data" / "raw"
        reviews_df = pd.read_csv(data_dir / "reviews.csv")
        restaurants_df = pd.read_csv(data_dir / "restaurants.csv")
        
        print(f"✅ Loaded {len(reviews_df)} reviews and {len(restaurants_df)} restaurants")
        
    except FileNotFoundError:
        print("❌ Sample data not found. Please run generate_sample_data.py first.")
        return
    
    # Initialize preprocessor
    print("\n🔧 Initializing preprocessor...")
    preprocessor = DataPreprocessor()
    
    # Test single review preprocessing
    print("\n🧪 Testing single review preprocessing...")
    sample_review = reviews_df.iloc[0]['review_text']
    print(f"Original: {sample_review}")
    
    processed = preprocessor.preprocess_review(sample_review)
    print(f"Cleaned: {processed['cleaned_text']}")
    print(f"Processed: {processed['processed_text']}")
    print(f"Features: {processed['features']}")
    
    # Test dataset preprocessing (small sample)
    print("\n📊 Testing dataset preprocessing (first 10 reviews)...")
    sample_df = reviews_df.head(10).copy()
    processed_df = preprocessor.preprocess_dataset(sample_df)
    
    print("\n📈 Preprocessing Results:")
    print(f"   • Reviews processed: {len(processed_df)}")
    print(f"   • Avg word count: {processed_df['word_count'].mean():.1f}")
    print(f"   • Avg sentence count: {processed_df['sentence_count'].mean():.1f}")
    print(f"   • Avg lexical diversity: {processed_df['lexical_diversity'].mean():.3f}")
    
    # Get text statistics
    print("\n📊 Text Statistics:")
    stats = preprocessor.get_text_statistics(processed_df)
    print(f"   • Total words: {stats['total_words']}")
    print(f"   • Unique words: {stats['unique_words']}")
    print(f"   • Vocabulary size: {stats['vocabulary_size']}")
    print(f"   • Avg words per review: {stats['avg_words_per_review']}")
    
    print("\n🔝 Most common words:")
    for word, count in stats['most_common_words'][:10]:
        print(f"   • {word}: {count}")
    
    # Save processed data
    print("\n💾 Saving processed data...")
    processed_data_dir = Path(__file__).parent.parent / "data" / "processed"
    processed_data_dir.mkdir(exist_ok=True)
    
    processed_df.to_csv(processed_data_dir / "processed_reviews_sample.csv", index=False)
    print(f"✅ Processed data saved to {processed_data_dir}")
    
    print("\n🎉 Preprocessing pipeline test completed successfully!")


if __name__ == "__main__":
    main() 