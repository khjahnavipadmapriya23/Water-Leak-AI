from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Optional
import pandas as pd
import numpy as np
import os
import json
from datetime import datetime

# Import our modules
from simulator import generate_pipeline_data, generate_training_data, generate_test_data_with_leak
from model import train_global_model, save_global_model, load_global_model, get_global_model
from detector import initialize_detector, detect_leaks

# Initialize FastAPI app
app = FastAPI(
    title="Water Pipeline Leak Detection API",
    description="AI-based smart water pipeline leakage detection system",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for request/response
class DataGenerationRequest(BaseModel):
    duration_minutes: int = 180
    leak: bool = False
    leak_node: int = 2
    leak_severity: float = 0.5
    leak_start_minute: int = 60

class TrainingRequest(BaseModel):
    duration_minutes: int = 1440
    epochs: int = 50
    batch_size: int = 32

class DetectionRequest(BaseModel):
    duration_minutes: int = 180
    leak: bool = False
    leak_node: int = 2
    leak_severity: float = 0.5
    leak_start_minute: int = 60
    window_size: int = 10

class ModelStatusResponse(BaseModel):
    model_trained: bool
    model_loaded: bool
    detector_initialized: bool
    threshold: Optional[float] = None

# Global variables for tracking state
model_trained = False
detector_initialized = False
model_loaded = False

# Helper functions
def dataframe_to_dict(df: pd.DataFrame) -> Dict:
    """Convert DataFrame to dictionary format for JSON response."""
    result = {
        'timestamps': df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S').tolist(),
        'data': {}
    }
    
    # Add pressure columns
    for col in df.columns:
        if col != 'timestamp':
            result['data'][col] = df[col].tolist()
    
    return result

# API Endpoints

@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Water Pipeline Leak Detection API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": [
            "/generate-data",
            "/train-model", 
            "/detect",
            "/model-status",
            "/health"
        ]
    }

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "model_trained": model_trained,
        "detector_initialized": detector_initialized
    }

@app.post("/generate-data")
async def generate_data(request: DataGenerationRequest):
    """Generate simulated pipeline data."""
    try:
        # Generate data
        data = generate_pipeline_data(
            duration_minutes=request.duration_minutes,
            leak=request.leak,
            leak_node=request.leak_node,
            leak_severity=request.leak_severity,
            leak_start_minute=request.leak_start_minute
        )
        
        # Convert to dictionary
        result = dataframe_to_dict(data)
        
        # Add metadata
        result['metadata'] = {
            'duration_minutes': request.duration_minutes,
            'leak_injected': request.leak,
            'leak_node': request.leak_node if request.leak else None,
            'leak_severity': request.leak_severity if request.leak else None,
            'leak_start_minute': request.leak_start_minute if request.leak else None,
            'total_records': len(data)
        }
        
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating data: {str(e)}")

@app.post("/train-model")
async def train_model(request: TrainingRequest):
    """Train the autoencoder model."""
    global model_trained, detector_initialized
    
    try:
        # Generate training data (normal data)
        print(f"Generating {request.duration_minutes} minutes of training data...")
        train_data = generate_training_data(request.duration_minutes)
        
        # Train model
        print("Training autoencoder model...")
        training_results = train_global_model(
            train_data,
            epochs=request.epochs,
            batch_size=request.batch_size,
            verbose=0
        )
        
        # Initialize detector with normal data
        print("Initializing leak detector...")
        normal_data = generate_training_data(min(200, request.duration_minutes // 2))
        initialize_detector(normal_data)
        
        # Update global state
        model_trained = True
        detector_initialized = True
        
        # Save model
        try:
            save_global_model()
            print("Model saved successfully")
        except Exception as e:
            print(f"Warning: Could not save model: {e}")
        
        return {
            "success": True,
            "message": "Model trained successfully",
            "training_results": training_results,
            "detector_initialized": True,
            "model_trained": True
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error training model: {str(e)}")

@app.post("/detect")
async def detect_leak(request: DetectionRequest):
    """Detect leaks in the provided data."""
    global model_trained, detector_initialized
    
    if not model_trained:
        raise HTTPException(
            status_code=400, 
            detail="Model not trained. Please train the model first using /train-model"
        )
    
    if not detector_initialized:
        raise HTTPException(
            status_code=400,
            detail="Detector not initialized. Please train the model first."
        )
    
    try:
        # Generate test data
        test_data = generate_pipeline_data(
            duration_minutes=request.duration_minutes,
            leak=request.leak,
            leak_node=request.leak_node,
            leak_severity=request.leak_severity,
            leak_start_minute=request.leak_start_minute
        )
        
        # Perform detection
        detection_results = detect_leaks(test_data, window_size=request.window_size)
        
        # Prepare response
        response = {
            "success": True,
            "detection_results": detection_results,
            "test_data": dataframe_to_dict(test_data),
            "ground_truth": {
                "leak_injected": request.leak,
                "leak_node": request.leak_node if request.leak else None,
                "leak_severity": request.leak_severity if request.leak else None,
                "leak_start_minute": request.leak_start_minute if request.leak else None
            }
        }
        
        return response
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error during detection: {str(e)}")

@app.get("/model-status", response_model=ModelStatusResponse)
async def get_model_status():
    """Get the current status of the model and detector."""
    global model_trained, detector_initialized, model_loaded
    
    # Check if model exists in memory
    model = get_global_model()
    current_model_trained = model.model is not None
    
    # Get detector threshold if available
    threshold = None
    if detector_initialized:
        try:
            from detector import get_global_detector
            detector = get_global_detector()
            threshold = detector.threshold
        except:
            pass
    
    return ModelStatusResponse(
        model_trained=current_model_trained,
        model_loaded=model_loaded,
        detector_initialized=detector_initialized,
        threshold=threshold
    )

@app.post("/load-model")
async def load_model_endpoint():
    """Load a pre-trained model from disk."""
    global model_trained, detector_initialized, model_loaded
    
    try:
        # Check if model files exist
        if not os.path.exists("autoencoder_model.h5"):
            raise HTTPException(
                status_code=404, 
                detail="Model file not found. Please train a model first."
            )
        
        if not os.path.exists("scaler.pkl"):
            raise HTTPException(
                status_code=404,
                detail="Scaler file not found. Please train a model first."
            )
        
        # Load model
        load_global_model()
        
        # Initialize detector
        normal_data = generate_training_data(200)
        initialize_detector(normal_data)
        
        # Update global state
        model_loaded = True
        model_trained = True
        detector_initialized = True
        
        return {
            "success": True,
            "message": "Model loaded successfully",
            "model_loaded": True,
            "detector_initialized": True
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error loading model: {str(e)}")

@app.get("/evaluate-metrics")
async def evaluate_metrics():
    """Evaluate detection performance on test data."""
    global model_trained, detector_initialized
    
    if not model_trained or not detector_initialized:
        raise HTTPException(
            status_code=400,
            detail="Model not trained or detector not initialized"
        )
    
    try:
        # Test on multiple scenarios
        test_scenarios = [
            {"leak": False, "leak_node": 0, "leak_severity": 0.0},
            {"leak": True, "leak_node": 0, "leak_severity": 0.3},
            {"leak": True, "leak_node": 1, "leak_severity": 0.5},
            {"leak": True, "leak_node": 2, "leak_severity": 0.7},
            {"leak": True, "leak_node": 3, "leak_severity": 0.5},
            {"leak": True, "leak_node": 4, "leak_severity": 0.3},
        ]
        
        results = []
        total_correct = 0
        total_localization_correct = 0
        
        for i, scenario in enumerate(test_scenarios):
            # Generate test data
            test_data = generate_pipeline_data(
                duration_minutes=120,
                leak=scenario["leak"],
                leak_node=scenario["leak_node"],
                leak_severity=scenario["leak_severity"],
                leak_start_minute=60
            )
            
            # Detect
            detection = detect_leaks(test_data)
            
            # Evaluate
            correct_detection = (scenario["leak"] == detection["leak_detected"])
            correct_localization = (
                not scenario["leak"] or 
                detection["leak_node"] == scenario["leak_node"]
            )
            
            total_correct += correct_detection
            if scenario["leak"]:
                total_localization_correct += correct_localization
            
            results.append({
                "scenario": i,
                "ground_truth": scenario,
                "detection": {
                    "leak_detected": detection["leak_detected"],
                    "leak_node": detection["leak_node"],
                    "confidence": detection["confidence"],
                    "max_anomaly_score": detection["max_anomaly_score"]
                },
                "correct_detection": correct_detection,
                "correct_localization": correct_localization
            })
        
        # Calculate metrics
        detection_accuracy = total_correct / len(test_scenarios)
        localization_accuracy = (
            total_localization_correct / sum(1 for s in test_scenarios if s["leak"])
            if any(s["leak"] for s in test_scenarios) else 0
        )
        
        return {
            "evaluation_results": results,
            "metrics": {
                "detection_accuracy": detection_accuracy,
                "localization_accuracy": localization_accuracy,
                "total_scenarios": len(test_scenarios),
                "correct_detections": total_correct,
                "correct_localizations": total_localization_correct
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error during evaluation: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
