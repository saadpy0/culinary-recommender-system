"""
NLP Pipeline for Chennai Culinary Recommender System.

This module orchestrates the complete NLP pipeline including:
- Data preprocessing and cleaning
- Entity extraction (dishes and ambience)
- Sentiment analysis
- Feature engineering for recommendation engine
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import pickle
import json

from data_processing.data_preprocessor import DataPreprocessor
from nlp.entity_extractor import EntityExtractor
from nlp.sentiment_analyzer import SentimentAnalyzer


class NLPPipeline:
    """
    Complete NLP pipeline for restaurant review analysis.
    
    This class orchestrates the entire NLP workflow:
    1. Data preprocessing and cleaning
    2. Entity extraction (dishes and ambience)
    3. Sentiment analysis
    4. Feature engineering
    5. Model persistence and loading
    """
    
    def __init__(self, spacy_model: str = "en_core_web_sm"):
        """
        Initialize the NLP pipeline.
        
        Args:
            spacy_model: Name of the spaCy model to load
        """
        self.preprocessor = DataPreprocessor(spacy_model)
        self.entity_extractor = EntityExtractor(spacy_model)
        self.sentiment_analyzer = SentimentAnalyzer(spacy_model)
        
        # Pipeline state
        self.is_trained = False
        self.pipeline_stats = {}
        
    def preprocess_data(self, df: pd.DataFrame, text_column: str = 'review_text') -> pd.DataFrame:
        """
        Preprocess the input data.
        
        Args:
            df: DataFrame containing reviews
            text_column: Name of the column containing review text
            
        Returns:
            Preprocessed DataFrame
        """
        print("🔄 Step 1: Data Preprocessing")
        print("-" * 40)
        
        processed_df = self.preprocessor.preprocess_dataset(df, text_column)
        
        # Get preprocessing statistics
        preprocess_stats = self.preprocessor.get_text_statistics(processed_df)
        self.pipeline_stats['preprocessing'] = preprocess_stats
        
        print(f"✅ Preprocessing completed: {len(processed_df)} reviews processed")
        return processed_df
    
    def extract_entities(self, df: pd.DataFrame, text_column: str = 'cleaned_text') -> pd.DataFrame:
        """
        Extract entities (dishes and ambience) from preprocessed data.
        
        Args:
            df: Preprocessed DataFrame
            text_column: Name of the column containing cleaned text
            
        Returns:
            DataFrame with extracted entities
        """
        print("\n🔍 Step 2: Entity Extraction")
        print("-" * 40)
        
        entity_df = self.entity_extractor.extract_entities_from_dataset(df, text_column)
        
        # Get entity statistics
        entity_stats = self.entity_extractor.get_entity_statistics(entity_df)
        self.pipeline_stats['entity_extraction'] = entity_stats
        
        print(f"✅ Entity extraction completed:")
        print(f"   • Dishes found: {entity_stats['total_dish_mentions']}")
        print(f"   • Ambience mentions: {entity_stats['total_ambience_mentions']}")
        print(f"   • Reviews with dishes: {entity_stats['reviews_with_dishes']}")
        print(f"   • Reviews with ambience: {entity_stats['reviews_with_ambience']}")
        
        return entity_df
    
    def analyze_sentiment(self, df: pd.DataFrame, text_column: str = 'cleaned_text', 
                         method: str = 'combined') -> pd.DataFrame:
        """
        Analyze sentiment of the reviews.
        
        Args:
            df: DataFrame with entities extracted
            text_column: Name of the column containing cleaned text
            method: Sentiment analysis method to use
            
        Returns:
            DataFrame with sentiment analysis results
        """
        print("\n😊 Step 3: Sentiment Analysis")
        print("-" * 40)
        
        sentiment_df = self.sentiment_analyzer.analyze_sentiment_dataset(
            df, text_column, method
        )
        
        # Get sentiment statistics
        sentiment_stats = self.sentiment_analyzer.get_sentiment_statistics(sentiment_df)
        self.pipeline_stats['sentiment_analysis'] = sentiment_stats
        
        print(f"✅ Sentiment analysis completed:")
        print(f"   • Positive: {sentiment_stats['positive_percentage']}%")
        print(f"   • Negative: {sentiment_stats['negative_percentage']}%")
        print(f"   • Neutral: {sentiment_stats['neutral_percentage']}%")
        
        return sentiment_df
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer features for the recommendation engine.
        
        Args:
            df: DataFrame with all NLP processing completed
            
        Returns:
            DataFrame with engineered features
        """
        print("\n⚙️ Step 4: Feature Engineering")
        print("-" * 40)
        
        # Extract sentiment features
        df = self.sentiment_analyzer.extract_sentiment_features(df)
        
        # Create additional features
        df['total_entities'] = df['dish_count'] + df['ambience_count']
        df['entity_density'] = df['total_entities'] / df['word_count'].replace(0, 1)
        
        # Create dish-specific features
        df['has_biryani'] = df['extracted_dishes'].str.contains('biryani', case=False, na=False).astype(int)
        df['has_dosa'] = df['extracted_dishes'].str.contains('dosa', case=False, na=False).astype(int)
        df['has_idli'] = df['extracted_dishes'].str.contains('idli', case=False, na=False).astype(int)
        df['has_south_indian'] = df['extracted_dishes'].str.contains('sambar|rasam|vada', case=False, na=False).astype(int)
        
        # Create ambience-specific features
        df['has_casual'] = df['extracted_ambience'].str.contains('casual', case=False, na=False).astype(int)
        df['has_fine_dining'] = df['extracted_ambience'].str.contains('fine|elegant', case=False, na=False).astype(int)
        df['has_family'] = df['extracted_ambience'].str.contains('family', case=False, na=False).astype(int)
        df['has_romantic'] = df['extracted_ambience'].str.contains('romantic|cozy', case=False, na=False).astype(int)
        
        # Create review quality features
        df['review_length_score'] = np.log1p(df['word_count'])
        df['review_complexity'] = df['lexical_diversity'] * df['sentence_count']
        
        # Create sentiment-weighted features
        df['weighted_dish_score'] = df['dish_count'] * df['sentiment_polarity']
        df['weighted_ambience_score'] = df['ambience_count'] * df['sentiment_polarity']
        
        print(f"✅ Feature engineering completed: {len(df.columns)} total features")
        return df
    
    def run_pipeline(self, df: pd.DataFrame, text_column: str = 'review_text', 
                    save_processed: bool = True, output_path: Optional[Path] = None) -> pd.DataFrame:
        """
        Run the complete NLP pipeline.
        
        Args:
            df: Input DataFrame with reviews
            text_column: Name of the column containing review text
            save_processed: Whether to save the processed data
            output_path: Path to save processed data (optional)
            
        Returns:
            Fully processed DataFrame with all features
        """
        print("🚀 Starting Complete NLP Pipeline")
        print("=" * 60)
        
        # Step 1: Preprocessing
        processed_df = self.preprocess_data(df, text_column)
        
        # Step 2: Entity Extraction
        entity_df = self.extract_entities(processed_df)
        
        # Step 3: Sentiment Analysis
        sentiment_df = self.analyze_sentiment(entity_df)
        
        # Step 4: Feature Engineering
        final_df = self.engineer_features(sentiment_df)
        
        # Mark pipeline as trained
        self.is_trained = True
        
        # Save processed data if requested
        if save_processed:
            if output_path is None:
                output_path = Path("data/processed")
            output_path.mkdir(parents=True, exist_ok=True)
            
            # Save as CSV
            final_df.to_csv(output_path / "nlp_processed_reviews.csv", index=False)
            
            # Save pipeline statistics
            with open(output_path / "pipeline_stats.json", 'w') as f:
                json.dump(self.pipeline_stats, f, indent=2, default=str)
            
            print(f"\n💾 Processed data saved to: {output_path}")
        
        print("\n🎉 NLP Pipeline completed successfully!")
        print(f"📊 Final dataset shape: {final_df.shape}")
        
        return final_df
    
    def get_pipeline_summary(self) -> Dict[str, any]:
        """
        Get a summary of the pipeline results.
        
        Returns:
            Dictionary containing pipeline summary
        """
        if not self.is_trained:
            return {"error": "Pipeline not yet trained"}
        
        summary = {
            'pipeline_status': 'trained',
            'statistics': self.pipeline_stats,
            'feature_count': self.pipeline_stats.get('preprocessing', {}).get('vocabulary_size', 0),
            'total_reviews_processed': self.pipeline_stats.get('preprocessing', {}).get('total_reviews', 0)
        }
        
        return summary
    
    def save_pipeline(self, path: Path) -> None:
        """
        Save the trained pipeline to disk.
        
        Args:
            path: Path to save the pipeline
        """
        if not self.is_trained:
            raise ValueError("Pipeline must be trained before saving")
        
        path.mkdir(parents=True, exist_ok=True)
        
        # Save pipeline components
        with open(path / "preprocessor.pkl", 'wb') as f:
            pickle.dump(self.preprocessor, f)
        
        with open(path / "entity_extractor.pkl", 'wb') as f:
            pickle.dump(self.entity_extractor, f)
        
        with open(path / "sentiment_analyzer.pkl", 'wb') as f:
            pickle.dump(self.sentiment_analyzer, f)
        
        # Save pipeline statistics
        with open(path / "pipeline_stats.json", 'w') as f:
            json.dump(self.pipeline_stats, f, indent=2, default=str)
        
        print(f"✅ Pipeline saved to: {path}")
    
    def load_pipeline(self, path: Path) -> None:
        """
        Load a trained pipeline from disk.
        
        Args:
            path: Path to load the pipeline from
        """
        # Load pipeline components
        with open(path / "preprocessor.pkl", 'rb') as f:
            self.preprocessor = pickle.load(f)
        
        with open(path / "entity_extractor.pkl", 'rb') as f:
            self.entity_extractor = pickle.load(f)
        
        with open(path / "sentiment_analyzer.pkl", 'rb') as f:
            self.sentiment_analyzer = pickle.load(f)
        
        # Load pipeline statistics
        with open(path / "pipeline_stats.json", 'r') as f:
            self.pipeline_stats = json.load(f)
        
        self.is_trained = True
        print(f"✅ Pipeline loaded from: {path}")


if __name__ == "__main__":
    # Test the NLP pipeline
    from data_processing.data_collector import DataCollector
    
    # Generate sample data
    collector = DataCollector()
    restaurants_df, reviews_df = collector.prepare_sample_data(num_restaurants=10, num_reviews=50)
    
    # Initialize and run pipeline
    pipeline = NLPPipeline()
    processed_df = pipeline.run_pipeline(reviews_df)
    
    # Print summary
    summary = pipeline.get_pipeline_summary()
    print("\n📋 Pipeline Summary:")
    print(json.dumps(summary, indent=2)) 