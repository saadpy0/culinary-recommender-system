#!/usr/bin/env python3
"""
Script to run the Chennai Culinary Recommender API server.

This script starts the FastAPI server with proper configuration
and provides information about available endpoints.
"""

import sys
from pathlib import Path
import uvicorn

# Add src to path to import our modules
sys.path.append(str(Path(__file__).parent.parent / "src"))

from api.main import app


def main():
    """Run the FastAPI server."""
    print("🚀 Starting Chennai Culinary Recommender API Server")
    print("=" * 60)
    
    print("\n📋 Available Endpoints:")
    print("   • GET  /              - API information")
    print("   • GET  /health        - System health check")
    print("   • POST /recommend     - Get restaurant recommendations")
    print("   • GET  /restaurants   - List all restaurants")
    print("   • GET  /cuisines      - List available cuisines")
    print("   • GET  /locations     - List available locations")
    print("   • POST /retrain       - Retrain models")
    
    print("\n📚 Documentation:")
    print("   • Swagger UI: http://localhost:8000/docs")
    print("   • ReDoc:      http://localhost:8000/redoc")
    
    print("\n🔧 Configuration:")
    print("   • Host: 0.0.0.0")
    print("   • Port: 8000")
    print("   • Environment: Development")
    
    print("\n🎯 Example API Usage:")
    print("   curl -X POST 'http://localhost:8000/recommend' \\")
    print("        -H 'Content-Type: application/json' \\")
    print("        -d '{")
    print("          \"dishes\": [\"biryani\", \"dosa\"],")
    print("          \"ambience\": [\"casual\", \"family friendly\"],")
    print("          \"cuisine\": \"South Indian\",")
    print("          \"min_rating\": 3.5,")
    print("          \"n_recommendations\": 5")
    print("        }'")
    
    print("\n🚀 Starting server...")
    print("-" * 60)
    
    # Start the server
    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )


if __name__ == "__main__":
    main() 