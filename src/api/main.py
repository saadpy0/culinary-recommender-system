"""
FastAPI Application for Chennai Culinary Recommender System.

This module provides REST API endpoints for:
- Restaurant recommendations based on user preferences
- System health and status
- Model information and statistics
"""

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Optional, Any
import sys
from pathlib import Path
import json
import pandas as pd

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from ..recommendation.content_based_filter import ContentBasedFilter
from ..nlp.pipeline import NLPPipeline
from ..data_processing.data_collector import DataCollector


# Pydantic models for API requests/responses
class RecommendationRequest(BaseModel):
    """Request model for restaurant recommendations."""
    dishes: Optional[List[str]] = []
    ambience: Optional[List[str]] = []
    cuisine: Optional[str] = ""
    location: Optional[str] = ""
    min_rating: Optional[float] = 0.0
    price_range: Optional[str] = ""
    n_recommendations: Optional[int] = 10


class RestaurantRecommendation(BaseModel):
    """Response model for restaurant recommendations."""
    restaurant_id: str
    name: str
    cuisine: str
    location: str
    rating: float
    price_range: str
    similarity_score: float
    dish_features: Dict[str, float]
    ambience_features: Dict[str, float]
    sentiment_score: float


class RecommendationResponse(BaseModel):
    """Response model for recommendation endpoint."""
    recommendations: List[RestaurantRecommendation]
    total_recommendations: int
    user_preferences: Dict[str, Any]


class SystemStatus(BaseModel):
    """Response model for system status."""
    status: str
    version: str
    model_loaded: bool
    restaurants_count: int
    last_updated: str


# Initialize FastAPI app
app = FastAPI(
    title="Chennai Culinary Recommender API",
    description="AI-powered restaurant recommendation system for Chennai",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for models
recommender_model = None
nlp_pipeline = None
restaurants_df = None


def load_models():
    """Load the trained models."""
    global recommender_model, nlp_pipeline, restaurants_df
    
    try:
        # Load recommendation model
        model_path = project_root / "models" / "recommendation_model"
        if model_path.exists():
            recommender_model = ContentBasedFilter()
            recommender_model.load_model(model_path)
            print("✅ Recommendation model loaded successfully")
        else:
            print("⚠️ No trained model found, will train on startup")
            train_models()
        
        # Load restaurant data
        data_path = project_root / "data" / "raw" / "restaurants.csv"
        if data_path.exists():
            restaurants_df = pd.read_csv(data_path)
            print(f"✅ Loaded {len(restaurants_df)} restaurants")
        
    except Exception as e:
        print(f"❌ Error loading models: {str(e)}")
        raise


def train_models():
    """Train models if not already trained."""
    global recommender_model, nlp_pipeline, restaurants_df
    
    print("🔄 Training models...")
    
    # Generate sample data
    collector = DataCollector()
    restaurants_df, reviews_df = collector.prepare_sample_data(
        num_restaurants=30, 
        num_reviews=200
    )
    
    # Process reviews with NLP pipeline
    nlp_pipeline = NLPPipeline()
    processed_reviews = nlp_pipeline.run_pipeline(reviews_df, save_processed=True)
    
    # Train recommendation model
    recommender_model = ContentBasedFilter()
    recommender_model.train(processed_reviews, restaurants_df)
    
    # Save models
    model_path = project_root / "models" / "recommendation_model"
    recommender_model.save_model(model_path)
    
    print("✅ Models trained and saved successfully")


@app.on_event("startup")
async def startup_event():
    """Initialize models on startup."""
    load_models()


@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Chennai Culinary Recommender API",
        "version": "1.0.0",
        "docs": "/docs",
        "status": "/health"
    }


@app.get("/health", response_model=SystemStatus)
async def health_check():
    """Health check endpoint."""
    return SystemStatus(
        status="healthy" if recommender_model and recommender_model.is_trained else "initializing",
        version="1.0.0",
        model_loaded=recommender_model is not None and recommender_model.is_trained,
        restaurants_count=len(restaurants_df) if restaurants_df is not None else 0,
        last_updated="2025-01-27"
    )


@app.post("/recommend", response_model=RecommendationResponse)
async def get_recommendations(request: RecommendationRequest):
    """
    Get restaurant recommendations based on user preferences.
    
    Args:
        request: User preferences for dishes, ambience, cuisine, etc.
        
    Returns:
        List of recommended restaurants with similarity scores
    """
    if not recommender_model or not recommender_model.is_trained:
        raise HTTPException(status_code=503, detail="Recommendation model not ready")
    
    try:
        # Convert request to preferences dictionary
        preferences = {
            'dishes': request.dishes,
            'ambience': request.ambience,
            'cuisine': request.cuisine,
            'location': request.location,
            'min_rating': request.min_rating,
            'price_range': request.price_range
        }
        
        # Get recommendations
        recommendations = recommender_model.get_recommendations(
            preferences, 
            n_recommendations=request.n_recommendations
        )
        
        # Convert to response format
        response_recommendations = []
        for rec in recommendations:
            response_rec = RestaurantRecommendation(
                restaurant_id=rec['restaurant_id'],
                name=rec['name'],
                cuisine=rec['cuisine'],
                location=rec['location'],
                rating=rec['rating'],
                price_range=rec['price_range'],
                similarity_score=rec['similarity_score'],
                dish_features=rec['dish_features'],
                ambience_features=rec['ambience_features'],
                sentiment_score=rec['sentiment_score']
            )
            response_recommendations.append(response_rec)
        
        return RecommendationResponse(
            recommendations=response_recommendations,
            total_recommendations=len(response_recommendations),
            user_preferences=preferences
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating recommendations: {str(e)}")


@app.get("/restaurants", response_model=List[Dict[str, Any]])
async def get_restaurants():
    """Get list of all restaurants in the system."""
    if restaurants_df is None:
        raise HTTPException(status_code=503, detail="Restaurant data not available")
    
    return restaurants_df.to_dict('records')


@app.get("/restaurants/{restaurant_id}", response_model=Dict[str, Any])
async def get_restaurant(restaurant_id: str):
    """Get details of a specific restaurant."""
    if restaurants_df is None:
        raise HTTPException(status_code=503, detail="Restaurant data not available")
    
    restaurant = restaurants_df[restaurants_df['restaurant_id'] == restaurant_id]
    if restaurant.empty:
        raise HTTPException(status_code=404, detail="Restaurant not found")
    
    return restaurant.iloc[0].to_dict()


@app.get("/cuisines", response_model=List[str])
async def get_cuisines():
    """Get list of available cuisines."""
    if restaurants_df is None:
        raise HTTPException(status_code=503, detail="Restaurant data not available")
    
    return restaurants_df['cuisine'].unique().tolist()


@app.get("/locations", response_model=List[str])
async def get_locations():
    """Get list of available locations."""
    if restaurants_df is None:
        raise HTTPException(status_code=503, detail="Restaurant data not available")
    
    return restaurants_df['location'].unique().tolist()


@app.post("/retrain")
async def retrain_models():
    """Retrain the recommendation models."""
    try:
        train_models()
        return {"message": "Models retrained successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retraining models: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000) 