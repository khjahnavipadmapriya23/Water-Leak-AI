import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import os
from typing import Tuple, Optional
import joblib


class PipelineAutoencoder:
    """Shallow autoencoder for pipeline pressure anomaly detection."""
    
    def __init__(self, input_dim: int = 5):
        self.input_dim = input_dim
        self.model = None
        self.scaler = None
        
    def build_model(self) -> keras.Model:
        """Build the autoencoder architecture."""
        # Input layer
        input_layer = layers.Input(shape=(self.input_dim,))
        
        # Encoder
        encoded = layers.Dense(32, activation='relu')(input_layer)
        encoded = layers.Dense(16, activation='relu')(encoded)
        
        # Decoder
        decoded = layers.Dense(32, activation='relu')(encoded)
        decoded = layers.Dense(self.input_dim, activation='linear')(decoded)
        
        # Autoencoder model
        autoencoder = keras.Model(inputs=input_layer, outputs=decoded)
        
        # Compile model
        autoencoder.compile(
            optimizer='adam',
            loss='mse',
            metrics=['mae']
        )
        
        return autoencoder
    
    def preprocess_data(self, data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Preprocess data for training/prediction."""
        # Extract pressure columns
        pressure_columns = [col for col in data.columns if 'pressure' in col]
        X = data[pressure_columns].values
        
        # Fit scaler if not already fitted
        if self.scaler is None:
            from sklearn.preprocessing import StandardScaler
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        
        return X_scaled, X
    
    def train_model(
        self, 
        data: pd.DataFrame, 
        validation_split: float = 0.2,
        epochs: int = 50,
        batch_size: int = 32,
        verbose: int = 1
    ) -> dict:
        """Train the autoencoder model."""
        # Build model if not already built
        if self.model is None:
            self.model = self.build_model()
        
        # Preprocess data
        X_scaled, X_original = self.preprocess_data(data)
        
        # Train model
        history = self.model.fit(
            X_scaled, X_scaled,  # Autoencoder tries to reconstruct input
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=verbose,
            shuffle=True
        )
        
        return {
            'loss': history.history['loss'][-1],
            'val_loss': history.history['val_loss'][-1],
            'epochs_trained': len(history.history['loss'])
        }
    
    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """Generate reconstructions for input data."""
        if self.model is None:
            raise ValueError("Model not trained. Call train_model() first.")
        
        X_scaled, _ = self.preprocess_data(data)
        reconstructions = self.model.predict(X_scaled)
        
        # Inverse transform to original scale
        reconstructions_original = self.scaler.inverse_transform(reconstructions)
        
        return reconstructions_original
    
    def save_model(self, model_path: str = "autoencoder_model.h5", scaler_path: str = "scaler.pkl"):
        """Save the trained model and scaler."""
        if self.model is None:
            raise ValueError("No model to save. Train the model first.")
        
        # Save model
        self.model.save(model_path)
        
        # Save scaler
        if self.scaler is not None:
            joblib.dump(self.scaler, scaler_path)
        
        print(f"Model saved to {model_path}")
        print(f"Scaler saved to {scaler_path}")
    
    def load_model(self, model_path: str = "autoencoder_model.h5", scaler_path: str = "scaler.pkl"):
        """Load a trained model and scaler."""
        # Load model
        if os.path.exists(model_path):
            self.model = keras.models.load_model(model_path)
            print(f"Model loaded from {model_path}")
        else:
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Load scaler
        if os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
            print(f"Scaler loaded from {scaler_path}")
        else:
            raise FileNotFoundError(f"Scaler file not found: {scaler_path}")
    
    def get_model_summary(self) -> str:
        """Get model architecture summary."""
        if self.model is None:
            return "Model not built yet."
        
        import io
        import sys
        
        # Capture model summary
        old_stdout = sys.stdout
        sys.stdout = buffer = io.StringIO()
        self.model.summary()
        sys.stdout = old_stdout
        
        return buffer.getvalue()


# Global model instance
_global_model = None


def get_global_model() -> PipelineAutoencoder:
    """Get or create the global model instance."""
    global _global_model
    if _global_model is None:
        _global_model = PipelineAutoencoder()
    return _global_model


def train_global_model(data: pd.DataFrame, **kwargs) -> dict:
    """Train the global model instance."""
    model = get_global_model()
    return model.train_model(data, **kwargs)


def save_global_model(model_path: str = "autoencoder_model.h5", scaler_path: str = "scaler.pkl"):
    """Save the global model instance."""
    model = get_global_model()
    model.save_model(model_path, scaler_path)


def load_global_model(model_path: str = "autoencoder_model.h5", scaler_path: str = "scaler.pkl"):
    """Load the global model instance."""
    model = get_global_model()
    model.load_model(model_path, scaler_path)


if __name__ == "__main__":
    # Test the model
    from simulator import generate_training_data
    
    print("Testing autoencoder model...")
    
    # Generate training data
    train_data = generate_training_data(1440)  # 1 day of data
    print(f"Training data shape: {train_data.shape}")
    
    # Create and train model
    autoencoder = PipelineAutoencoder()
    print("Building model...")
    autoencoder.build_model()
    print(autoencoder.get_model_summary())
    
    print("Training model...")
    training_results = autoencoder.train_model(train_data, epochs=10, verbose=1)
    print(f"Training results: {training_results}")
    
    # Test prediction
    print("Testing prediction...")
    test_data = generate_training_data(100)
    reconstructions = autoencoder.predict(test_data)
    print(f"Original shape: {test_data[[col for col in test_data.columns if 'pressure' in col]].values.shape}")
    print(f"Reconstructions shape: {reconstructions.shape}")
    
    # Save model
    autoencoder.save_model("test_model.h5", "test_scaler.pkl")
    print("Model saved successfully!")
