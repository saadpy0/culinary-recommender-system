"""
Configuration settings for the Culinary Recommender System.
"""

import os
from pathlib import Path
from typing import Optional

# Project Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

# Database Configuration
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./culinary_recommender.db")

# API Configuration
API_HOST = os.getenv("API_HOST", "localhost")
API_PORT = int(os.getenv("API_PORT", "8000"))
DEBUG = os.getenv("DEBUG", "True").lower() == "true"

# NLP Configuration
SPACY_MODEL = os.getenv("SPACY_MODEL", "en_core_web_sm")
SENTIMENT_MODEL = os.getenv("SENTIMENT_MODEL", "cardiffnlp/twitter-roberta-base-sentiment-latest")

# Scraping Configuration
USER_AGENT = os.getenv(
    "USER_AGENT", 
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
)
REQUEST_DELAY = float(os.getenv("REQUEST_DELAY", "1.0"))

# Recommendation Engine Configuration
MAX_RECOMMENDATIONS = int(os.getenv("MAX_RECOMMENDATIONS", "10"))
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.1"))

# Logging Configuration
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# Chennai specific settings
CITY_NAME = "Chennai"
CITY_COORDINATES = {"latitude": 13.0827, "longitude": 80.2707}

# Categories and Cuisines specific to Chennai
CHENNAI_CUISINES = [
    "South Indian", "Tamil", "Chettinad", "North Indian", "Chinese", 
    "Continental", "Italian", "Mexican", "Thai", "Japanese", "Seafood",
    "Street Food", "Fast Food", "Cafe", "Bakery", "Desserts"
]

AMBIENCE_KEYWORDS = [
    "casual", "fine dining", "family friendly", "romantic", "cozy", 
    "outdoor seating", "rooftop", "beach view", "air conditioned",
    "quiet", "lively", "traditional", "modern", "elegant", "rustic"
]

DISH_CATEGORIES = [
    "appetizers", "main course", "desserts", "beverages", "snacks",
    "breakfast", "lunch", "dinner", "biryani", "dosa", "idli", "vada"
]