"""
Data Collection Module for Chennai Culinary Recommender System.

This module handles data collection from various sources including
sample data generation, web scraping, and API integration.
"""

import json
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional
import random
from datetime import datetime, timedelta
import sys

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from config.settings import RAW_DATA_DIR, PROCESSED_DATA_DIR, CHENNAI_CUISINES, AMBIENCE_KEYWORDS


class DataCollector:
    """
    Handles data collection and initial processing for the recommendation system.
    
    This class provides methods to:
    - Generate sample restaurant and review data
    - Collect data from external APIs (future implementation)
    - Scrape review websites (future implementation)
    - Validate and clean collected data
    """
    
    def __init__(self):
        """Initialize the DataCollector with default configurations."""
        self.raw_data_dir = RAW_DATA_DIR
        self.processed_data_dir = PROCESSED_DATA_DIR
        
        # Ensure directories exist
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)
        self.processed_data_dir.mkdir(parents=True, exist_ok=True)
    
    def generate_sample_restaurants(self, num_restaurants: int = 50) -> pd.DataFrame:
        """
        Generate sample restaurant data for Chennai.
        
        Args:
            num_restaurants: Number of restaurants to generate
            
        Returns:
            DataFrame with restaurant information
        """
        # Chennai areas for realistic location data
        chennai_areas = [
            "T. Nagar", "Anna Nagar", "Adyar", "Velachery", "OMR", 
            "Besant Nagar", "Mylapore", "Nungambakkam", "Express Avenue",
            "Phoenix MarketCity", "Marina Beach", "ECR", "Porur", "Tambaram"
        ]
        
        # Sample restaurant names with Chennai flavor
        restaurant_names = [
            "Saravana Bhavan", "Murugan Idli Shop", "Adyar Ananda Bhavan",
            "Hotel Raintree", "Dakshin Restaurant", "Southern Spice",
            "Mathsya Restaurant", "Peshawri", "Benjarong", "Trishna",
            "The Marina", "Azzuri Bay", "Cafe Mocha", "Copper Chimney",
            "Mainland China", "Barbeque Nation", "Absolute Barbecues",
            "The French Loaf", "Amethyst Cafe", "Chamiers Cafe"
        ]
        
        restaurants_data = []
        
        for i in range(num_restaurants):
            restaurant = {
                "restaurant_id": f"rest_{i+1:03d}",
                "name": random.choice(restaurant_names) + f" {random.choice(['Deluxe', 'Express', 'Classic', 'Special', ''])}".strip(),
                "cuisine": random.choice(CHENNAI_CUISINES),
                "location": random.choice(chennai_areas),
                "price_range": random.choice(["Budget", "Mid-range", "Fine Dining"]),
                "rating": round(random.uniform(3.0, 4.8), 1),
                "total_reviews": random.randint(50, 2000),
                "phone": f"+91-44-{random.randint(2000000, 9999999)}",
                "address": f"{random.randint(1, 999)} {random.choice(['Main Road', 'Street', 'Avenue'])}, {random.choice(chennai_areas)}, Chennai",
                "latitude": round(random.uniform(12.8, 13.3), 6),
                "longitude": round(random.uniform(80.1, 80.3), 6),
                "established_year": random.randint(1990, 2020),
                "seating_capacity": random.randint(20, 200),
                "delivery_available": random.choice([True, False]),
                "ambience_tags": random.sample(AMBIENCE_KEYWORDS, k=random.randint(2, 4))
            }
            restaurants_data.append(restaurant)
        
        return pd.DataFrame(restaurants_data)
    
    def generate_sample_reviews(self, restaurants_df: pd.DataFrame, num_reviews: int = 500) -> pd.DataFrame:
        """
        Generate sample review data for the restaurants.
        
        Args:
            restaurants_df: DataFrame containing restaurant information
            num_reviews: Number of reviews to generate
            
        Returns:
            DataFrame with review information
        """
        # Sample review templates with Chennai-specific dishes and experiences
        positive_reviews = [
            "Amazing {dish}! The taste was authentic and the {ambience} atmosphere made it perfect for {occasion}.",
            "Loved the {dish} here. Very fresh ingredients and the service was excellent. Great {ambience} place.",
            "Best {dish} in Chennai! The preparation is traditional and the {ambience} setting is wonderful.",
            "Outstanding {dish} with perfect spices. The restaurant has a {ambience} vibe that's very welcoming.",
            "Delicious {dish} and amazing hospitality. The {ambience} ambience makes it ideal for {occasion}."
        ]
        
        negative_reviews = [
            "The {dish} was disappointing. Too {issue} and the service was slow. The {ambience} setting couldn't save it.",
            "Expected better {dish}. It was {issue} and overpriced. The {ambience} atmosphere was the only good thing.",
            "Poor quality {dish}. Very {issue} and not worth the money. Even the {ambience} ambience felt forced.",
            "Terrible {dish}! Completely {issue} and the staff was rude. The {ambience} place doesn't match the hype."
        ]
        
        neutral_reviews = [
            "Average {dish}. Nothing special but not bad either. The {ambience} setting is decent for {occasion}.",
            "The {dish} was okay. Could be better but acceptable. Nice {ambience} place for a casual meal.",
            "Decent {dish} but room for improvement. The {ambience} atmosphere is good for {occasion}."
        ]
        
        # Chennai dishes
        dishes = [
            "biryani", "dosa", "idli", "vada", "sambar", "rasam", "chettinad chicken",
            "fish curry", "paneer butter masala", "chicken 65", "mutton varuval",
            "prawn curry", "vegetable biryani", "masala dosa", "rava dosa", "uttapam",
            "filter coffee", "payasam", "halwa", "chicken biryani", "vegetarian thali"
        ]
        
        occasions = [
            "family dinner", "date night", "business lunch", "celebration", 
            "casual dining", "weekend outing", "birthday party"
        ]
        
        issues = [
            "salty", "bland", "oily", "spicy", "cold", "overcooked", "undercooked"
        ]
        
        reviews_data = []
        
        for i in range(num_reviews):
            restaurant = restaurants_df.iloc[random.randint(0, len(restaurants_df)-1)]
            
            # Determine sentiment based on restaurant rating
            if restaurant['rating'] >= 4.0:
                sentiment_weights = [0.7, 0.1, 0.2]  # positive, negative, neutral
            elif restaurant['rating'] >= 3.5:
                sentiment_weights = [0.4, 0.2, 0.4]
            else:
                sentiment_weights = [0.2, 0.5, 0.3]
            
            sentiment = random.choices(['positive', 'negative', 'neutral'], weights=sentiment_weights)[0]
            
            if sentiment == 'positive':
                review_template = random.choice(positive_reviews)
                rating = random.choice([4, 5])
            elif sentiment == 'negative':
                review_template = random.choice(negative_reviews)
                rating = random.choice([1, 2])
            else:
                review_template = random.choice(neutral_reviews)
                rating = 3
            
            # Fill in the template
            review_text = review_template.format(
                dish=random.choice(dishes),
                ambience=random.choice(restaurant['ambience_tags']),
                occasion=random.choice(occasions),
                issue=random.choice(issues)
            )
            
            review = {
                "review_id": f"rev_{i+1:04d}",
                "restaurant_id": restaurant['restaurant_id'],
                "restaurant_name": restaurant['name'],
                "user_id": f"user_{random.randint(1, 200):03d}",
                "rating": rating,
                "review_text": review_text,
                "review_date": (datetime.now() - timedelta(days=random.randint(0, 365))).strftime('%Y-%m-%d'),
                "helpful_count": random.randint(0, 50),
                "sentiment": sentiment,
                "dishes_mentioned": [random.choice(dishes) for _ in range(random.randint(1, 3))],
                "ambience_mentioned": random.sample(restaurant['ambience_tags'], k=min(2, len(restaurant['ambience_tags']))),
                "verified_visit": random.choice([True, False])
            }
            reviews_data.append(review)
        
        return pd.DataFrame(reviews_data)
    
    def save_sample_data(self, restaurants_df: pd.DataFrame, reviews_df: pd.DataFrame) -> None:
        """
        Save the generated sample data to files.
        
        Args:
            restaurants_df: Restaurant data
            reviews_df: Review data
        """
        # Save to CSV files
        restaurants_df.to_csv(self.raw_data_dir / "restaurants.csv", index=False)
        reviews_df.to_csv(self.raw_data_dir / "reviews.csv", index=False)
        
        # Save to JSON for API testing
        restaurants_df.to_json(self.raw_data_dir / "restaurants.json", orient="records", indent=2)
        reviews_df.to_json(self.raw_data_dir / "reviews.json", orient="records", indent=2)
        
        print(f"Sample data saved to {self.raw_data_dir}")
        print(f"Generated {len(restaurants_df)} restaurants and {len(reviews_df)} reviews")
    
    def prepare_sample_data(self, num_restaurants: int = 50, num_reviews: int = 500) -> None:
        """
        Generate and save complete sample dataset.
        
        Args:
            num_restaurants: Number of restaurants to generate
            num_reviews: Number of reviews to generate
        """
        print("Generating sample restaurant data...")
        restaurants_df = self.generate_sample_restaurants(num_restaurants)
        
        print("Generating sample review data...")
        reviews_df = self.generate_sample_reviews(restaurants_df, num_reviews)
        
        print("Saving sample data...")
        self.save_sample_data(restaurants_df, reviews_df)
        
        return restaurants_df, reviews_df


if __name__ == "__main__":
    # Generate sample data when run directly
    collector = DataCollector()
    collector.prepare_sample_data()