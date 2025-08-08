from fastapi import FastAPI, HTTPException, Depends, Security
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, Filter, FieldCondition, MatchValue, SearchParams, VectorParams, Distance
import os
import logging
from datetime import datetime
import hashlib
import numpy as np
import uuid
from fastapi.responses import JSONResponse

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="DriveBidz Car Recommendation Engine",
    description="AI-powered car similarity search and recommendation system",
    version="2.0.0"
)

# Security configuration
API_KEY = os.getenv("API_KEY", "sementicSearch@0099756")  # Change this in production
security = HTTPBearer()

def verify_api_key(credentials: HTTPAuthorizationCredentials = Security(security)):
    """Verify API key for authentication"""
    if credentials.credentials != API_KEY:
        raise HTTPException(
            status_code=401,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return credentials.credentials

# Initialize embedding model
try:
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    logger.info("Embedding model loaded successfully")
except Exception as e:
    logger.error(f"Failed to load embedding model: {e}")
    raise RuntimeError(f"Failed to load embedding model: {e}")

# Qdrant configuration
QDRANT_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.Smmz9zctO545yfbFOLkC6j9XpPc2VM8MObiXHPLJLOg"
QDRANT_URL = "https://350f0f3e-24ac-4497-ab24-cab3a959d146.eu-west-1-0.aws.cloud.qdrant.io"
COLLECTION_NAME = "cars_embeddings"

# Initialize Qdrant client
try:
    qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    logger.info("Qdrant client initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize Qdrant client: {e}")
    raise RuntimeError(f"Failed to initialize Qdrant client: {e}")

# Initialize collection
def initialize_collection():
    """Initialize Qdrant collection with proper configuration"""
    try:
        collections = qdrant.get_collections().collections
        collection_names = [c.name for c in collections]
        
        if COLLECTION_NAME not in collection_names:
            qdrant.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=384, distance=Distance.COSINE),
            )
            logger.info(f"Created collection: {COLLECTION_NAME}")
        else:
            logger.info(f"Collection {COLLECTION_NAME} already exists")
    except Exception as e:
        logger.error(f"Failed to initialize collection: {e}")
        raise RuntimeError(f"Failed to initialize collection: {e}")

# Initialize collection on startup
initialize_collection()

# Enhanced Car model based on your JSON structure
class Car(BaseModel):
    """Enhanced Car model with all relevant fields"""
    mongo_id: str = Field(..., description="MongoDB ObjectId as string")
    status: str = Field(..., description="Status of the listing (open, sold, draft, etc)")
    regNo: Optional[str] = Field(None, description="Registration number")
    title: Optional[str] = Field(None, description="Car title/name")
    make: Optional[str] = Field(None, description="Car manufacturer")
    model: Optional[int] = Field(None, description="Car model year")
    variant: Optional[str] = Field(None, description="Car variant")
    engineSize: Optional[int] = Field(None, description="Engine size in cc")
    fuel: Optional[str] = Field(None, description="Fuel type")
    transmission: Optional[str] = Field(None, description="Transmission type")
    color: Optional[str] = Field(None, description="Car color")
    mileage: Optional[int] = Field(None, description="Mileage in km")
    condition: Optional[str] = Field(None, description="Car condition")
    city: Optional[str] = Field(None, description="City location")
    noOfOwners: Optional[int] = Field(None, description="Number of previous owners")
    horsePower: Optional[int] = Field(None, description="Engine horsepower")
    description: Optional[str] = Field(None, description="Car description")
    buyNowPrice: Optional[float] = Field(None, description="Buy now price")
    startingBidPrice: Optional[float] = Field(None, description="Starting bid price")
    reserveBidPrice: Optional[float] = Field(None, description="Reserve bid price")
    accidentHistory: Optional[str] = Field(None, description="Accident history")
    features: Optional[Dict[str, List[str]]] = Field(None, description="Car features")

class CarEmbeddingService:
    """Service for handling car embeddings and text generation"""
    
    @staticmethod
    def generate_car_text(car: Car) -> str:
        """Generate comprehensive text representation of car for embedding"""
        text_parts = []
        
        # Primary identifiers
        if car.make:
            text_parts.append(f"Make: {car.make}")
        if car.model:
            text_parts.append(f"Model: {car.model}")
        if car.variant:
            text_parts.append(f"Variant: {car.variant}")
        if car.title:
            text_parts.append(f"Title: {car.title}")
        
        # Technical specifications
        if car.engineSize:
            text_parts.append(f"Engine: {car.engineSize}cc")
        if car.fuel:
            text_parts.append(f"Fuel: {car.fuel}")
        if car.transmission:
            text_parts.append(f"Transmission: {car.transmission}")
        if car.horsePower:
            text_parts.append(f"Power: {car.horsePower}hp")
        
        # Physical attributes
        if car.color:
            text_parts.append(f"Color: {car.color}")
        if car.condition:
            text_parts.append(f"Condition: {car.condition}")
        if car.mileage:
            text_parts.append(f"Mileage: {car.mileage}km")
        if car.noOfOwners:
            text_parts.append(f"Owners: {car.noOfOwners}")
        
        # Location and history
        if car.city:
            text_parts.append(f"Location: {car.city}")
        if car.accidentHistory:
            text_parts.append(f"Accident History: {car.accidentHistory}")
        
        # Features
        if car.features:
            for category, feature_list in car.features.items():
                if feature_list:
                    text_parts.append(f"{category.title()}: {', '.join(feature_list)}")
        
        # Pricing
        if car.buyNowPrice:
            text_parts.append(f"Buy Now: ${car.buyNowPrice}")
        if car.startingBidPrice:
            text_parts.append(f"Starting Bid: ${car.startingBidPrice}")
        if car.reserveBidPrice:
            text_parts.append(f"Reserve: ${car.reserveBidPrice}")
        
        # Description
        if car.description:
            text_parts.append(f"Description: {car.description}")
        
        return " | ".join(text_parts)
    
    @staticmethod
    def generate_embedding(text: str) -> List[float]:
        """Generate embedding vector from text"""
        try:
            embedding = model.encode(text)
            
            # Convert to numpy array and then to list of floats
            embedding_array = np.array(embedding)
            embedding_list = embedding_array.flatten().astype(float).tolist()
            
            logger.info(f"Generated embedding with {len(embedding_list)} dimensions")
            return embedding_list
        except Exception as e:
            logger.error(f"Failed to generate embedding: {e}")
            raise HTTPException(status_code=500, detail=f"Failed to generate embedding: {str(e)}")

# Request/Response models
class StoreCarRequest(BaseModel):
    car: Car

class SearchCarRequest(BaseModel):
    car: Car
    limit: int = Field(default=10, ge=1, le=50, description="Number of similar cars to return")
    min_similarity: float = Field(default=0.7, ge=0.0, le=1.0, description="Minimum similarity threshold")

class SimilarCarResult(BaseModel):
    mongo_id: str = Field(..., description="MongoDB ObjectId of the car")
    qdrant_id: str = Field(..., description="Qdrant UUID of the car")
    similarity_score: float = Field(..., description="Similarity score")

class SimilarCarResponse(BaseModel):
    similar_cars: List[SimilarCarResult] = Field(..., description="List of similar cars with their IDs and scores")
    total_found: int = Field(..., description="Total number of similar cars found")
    search_similarity_threshold: float = Field(..., description="Similarity threshold used")

class ApiResponse(BaseModel):
    status: str
    message: str
    data: Optional[Any] = None

# API Endpoints
@app.post("/store-car", response_model=ApiResponse)
async def store_car(
    request: StoreCarRequest,
    api_key: str = Depends(verify_api_key)
):
    """Store a car with its embedding for similarity search"""
    try:
        car = request.car
        
        # Generate UUID for Qdrant
        qdrant_id = str(uuid.uuid4())
        
        # Generate text representation
        car_text = CarEmbeddingService.generate_car_text(car)
        logger.info(f"Generated text for car {car.mongo_id}: {car_text[:100]}...")
        
        # Generate embedding
        embedding = CarEmbeddingService.generate_embedding(car_text)
        
        # Prepare payload (exclude sensitive data if needed)
        payload = car.dict()
        payload["embedding_text"] = car_text
        payload["stored_at"] = datetime.utcnow().isoformat()
        
        # Store in Qdrant using UUID as id
        qdrant.upsert(
            collection_name=COLLECTION_NAME,
            points=[
                PointStruct(
                    id=qdrant_id,
                    vector=embedding,
                    payload=payload
                )
            ]
        )
        
        logger.info(f"Successfully stored car {car.mongo_id} with Qdrant ID {qdrant_id}")
        return ApiResponse(
            status="success",
            message="Car stored successfully",
            data={
                "mongo_id": car.mongo_id, 
                "qdrant_id": qdrant_id,
                "embedding_dimensions": len(embedding)
            }
        )
        
    except Exception as e:
        logger.error(f"Error storing car: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to store car: {str(e)}")

@app.post("/search-similar", response_model=SimilarCarResponse)
async def search_similar_cars(
    request: SearchCarRequest,
    api_key: str = Depends(verify_api_key)
):
    """Search for similar cars and return their MongoDB ObjectIds and Qdrant IDs"""
    try:
        car = request.car
        
        # Generate text representation for search
        car_text = CarEmbeddingService.generate_car_text(car)
        logger.info(f"Searching for cars similar to: {car_text[:100]}...")
        
        # Generate embedding for search
        search_embedding = CarEmbeddingService.generate_embedding(car_text)
        
        # Search in Qdrant
        search_results = qdrant.search(
            collection_name=COLLECTION_NAME,
            query_vector=search_embedding,
            limit=request.limit,
            score_threshold=request.min_similarity,
            search_params=SearchParams(hnsw_ef=128)
        )
        
        # Extract both Qdrant IDs and MongoDB ObjectIds from results
        similar_cars = []
        for result in search_results:
            if result.payload and "mongo_id" in result.payload:
                similar_cars.append(SimilarCarResult(
                    mongo_id=result.payload["mongo_id"],
                    qdrant_id=str(result.id),
                    similarity_score=result.score
                ))
            else:
                logger.warning(f"Missing mongo_id in payload for Qdrant ID {result.id}")
        
        logger.info(f"Found {len(similar_cars)} similar cars")
        
        return SimilarCarResponse(
            similar_cars=similar_cars,
            total_found=len(similar_cars),
            search_similarity_threshold=request.min_similarity
        )
        
    except Exception as e:
        logger.error(f"Error searching similar cars: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to search similar cars: {str(e)}")

@app.get("/collection-stats")
async def get_collection_stats(api_key: str = Depends(verify_api_key)):
    """Get collection statistics"""
    try:
        collection_info = qdrant.get_collection(COLLECTION_NAME)
        
        # Handle different collection info structure
        vectors_config = collection_info.config.params.vectors
        if vectors_config is None:
            # Default values if no vectors config
            vector_size = 384
            distance_metric = "COSINE"
        elif isinstance(vectors_config, dict):
            # Multiple vectors case
            first_vector = next(iter(vectors_config.values()))
            vector_size = first_vector.size
            distance_metric = first_vector.distance.name
        else:
            # Single vector case
            vector_size = vectors_config.size
            distance_metric = vectors_config.distance.name
        
        return {
            "status": "success",
            "collection_name": COLLECTION_NAME,
            "total_cars": collection_info.points_count,
            "vector_size": vector_size,
            "distance_metric": distance_metric
        }
    except Exception as e:
        logger.error(f"Error getting collection stats: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get collection stats: {str(e)}")

@app.delete("/car/{mongo_id}")
async def delete_car(mongo_id: str, api_key: str = Depends(verify_api_key)):
    """Delete a car from the collection using its MongoDB ObjectId"""
    try:
        # First, find the car by mongo_id to get its Qdrant ID
        search_results = qdrant.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="mongo_id",
                        match=MatchValue(value=mongo_id)
                    )
                ]
            ),
            limit=1
        )
        
        if not search_results[0]:  # No results found
            raise HTTPException(
                status_code=404,
                detail=f"Car with MongoDB ID {mongo_id} not found"
            )
        
        # Get the Qdrant ID from the search result
        qdrant_id = str(search_results[0][0].id)
        
        # Delete using Qdrant ID
        qdrant.delete(
            collection_name=COLLECTION_NAME,
            points_selector=[qdrant_id]
        )
        
        logger.info(f"Deleted car {mongo_id} (Qdrant ID: {qdrant_id})")
        return ApiResponse(
            status="success",
            message=f"Car {mongo_id} deleted successfully",
            data={"mongo_id": mongo_id, "qdrant_id": qdrant_id}
        )
    except HTTPException:
        raise  # Re-raise HTTP exceptions
    except Exception as e:
        logger.error(f"Error deleting car {mongo_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to delete car: {str(e)}")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "service": "DriveBidz Car Recommendation Engine",
        "version": "2.0.0"
    }

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    logger.error(f"HTTP Exception: {exc.detail}")
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "status": "error",
            "message": exc.detail
        }
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"General Exception: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "message": "Internal server error"
        }
    )
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", 8080)), 
        reload=True,
        log_level="info"
    )
