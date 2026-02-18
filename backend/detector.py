import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from model import get_global_model
import warnings
warnings.filterwarnings('ignore')


class LeakDetector:
    """Leak detection using autoencoder reconstruction error."""
    
    def __init__(self, threshold_percentile: float = 98):
        self.threshold_percentile = threshold_percentile
        self.threshold = None
    
    def compute_reconstruction_error(self, data: pd.DataFrame) -> np.ndarray:
        """
        Compute reconstruction error for each timestep.
        
        Args:
            data: DataFrame with pressure columns
            
        Returns:
            Array of reconstruction errors (MSE) for each timestep
        """
        model = get_global_model()
        if model.model is None:

            raise ValueError("Model not trained. Train the model first.")
        
        # Get original pressure values
        pressure_columns = [col for col in data.columns if 'pressure' in col]
        original = data[pressure_columns].values
        
        # Get reconstructions
        model = get_global_model()
        reconstructions = model.predict(data)

        
        # Compute MSE for each timestep
        reconstruction_errors = np.mean((original - reconstructions) ** 2, axis=1)
        
        return reconstruction_errors
    
    def compute_per_feature_error(self, data: pd.DataFrame) -> np.ndarray:
        """
        Compute reconstruction error for each feature (sensor).
        
        Args:
            data: DataFrame with pressure columns
            
        Returns:
            Array of shape (n_timesteps, n_features) with per-feature errors
        """
        model = get_global_model()
        if model.model is None:

            raise ValueError("Model not trained. Train the model first.")
        
        # Get original pressure values
        pressure_columns = [col for col in data.columns if 'pressure' in col]
        original = data[pressure_columns].values
        
        # Get reconstructions
        model = get_global_model()
        reconstructions = model.predict(data)

        
        # Compute squared error for each feature
        per_feature_errors = (original - reconstructions) ** 2
        
        return per_feature_errors
    
    def set_threshold(self, normal_data: pd.DataFrame):
        """
        Set anomaly threshold based on normal data.
        
        Args:
            normal_data: DataFrame with normal (no-leak) data
        """
        reconstruction_errors = self.compute_reconstruction_error(normal_data)
        self.threshold = np.percentile(reconstruction_errors, self.threshold_percentile)
        print(f"Anomaly threshold set to: {self.threshold:.6f}")
    
    def detect_leak(self, data: pd.DataFrame, window_size: int = 15) -> Dict:

        if self.threshold is None:
            raise ValueError("Threshold not set. Call set_threshold() first.")

        reconstruction_errors = self.compute_reconstruction_error(data)

        if len(reconstruction_errors) >= window_size:
            smoothed_errors = np.convolve(
                reconstruction_errors,
                np.ones(window_size) / window_size,
                mode='same'
            )
        else:
            smoothed_errors = reconstruction_errors

        anomaly_mask = smoothed_errors > self.threshold

        max_error = np.max(reconstruction_errors) if np.max(reconstruction_errors) > 0 else 1
        anomaly_scores = reconstruction_errors / max_error

        anomaly_segments = []

        if np.any(anomaly_mask):
            anomaly_indices = np.where(anomaly_mask)[0]

            start_idx = int(anomaly_indices[0])
            prev_idx = start_idx

            for idx in anomaly_indices[1:]:
                idx = int(idx)

                if idx != prev_idx + 1:
                    anomaly_segments.append([start_idx, prev_idx])
                    start_idx = idx

                prev_idx = idx

            anomaly_segments.append([start_idx, prev_idx])
            min_segment_length = 5

            valid_segments = [
                seg for seg in anomaly_segments
                if (seg[1] - seg[0] + 1) >= min_segment_length
            ]
            anomaly_segments = valid_segments

        return {
        'leak_detected': len(anomaly_segments) > 0,
        'anomaly_scores': anomaly_scores.tolist(),
        'reconstruction_errors': reconstruction_errors.tolist(),
        'smoothed_errors': smoothed_errors.tolist(),
        'threshold': float(self.threshold),
        'anomaly_segments': anomaly_segments,
        'max_anomaly_score': float(np.max(anomaly_scores)),
        'avg_anomaly_score': float(np.mean(anomaly_scores))
    }

    
    def localize_leak(self, data: pd.DataFrame, anomaly_segments: List[Tuple[int, int]]) -> Dict:
        """
        Localize leak based on per-feature reconstruction errors.
        
        Args:
            data: DataFrame with pressure data
            anomaly_segments: List of (start, end) tuples for anomaly segments
            
        Returns:
            Dictionary with localization results
        """
        if len(anomaly_segments) == 0:
            return {
                'leak_node': None,
                'sensor_importance': {},
                'confidence': 0.0
            }
        
        # Compute per-feature errors
        per_feature_errors = self.compute_per_feature_error(data)
        
        # Aggregate errors for anomaly segments
        segment_errors = []
        for start, end in anomaly_segments:
            segment_error = np.mean(per_feature_errors[start:end+1], axis=0)
            segment_errors.append(segment_error)
        
        # Average across all segments
        avg_segment_errors = np.mean(segment_errors, axis=0)
        
        # Find node with highest error
        leak_node = int(np.argmax(avg_segment_errors))
        
        # Normalize importance scores
        max_error = np.max(avg_segment_errors) if np.max(avg_segment_errors) > 0 else 1
        normalized_importance = avg_segment_errors / max_error
        
        # Create sensor importance dictionary
        pressure_columns = [col for col in data.columns if 'pressure' in col]
        sensor_importance = {}
        for i, col in enumerate(pressure_columns):
            sensor_importance[col] = float(normalized_importance[i])
        
        # Calculate confidence based on error distribution
        error_std = np.std(avg_segment_errors)
        error_range = np.max(avg_segment_errors) - np.min(avg_segment_errors)
        confidence = min(1.0, (error_range / (error_std + 1e-6)) / 5.0)  # Normalize to 0-1
        
        return {
            'leak_node': leak_node,
            'sensor_importance': sensor_importance,
            'confidence': float(confidence),
            'raw_errors': avg_segment_errors.tolist()
        }
    
    def detect_and_localize(self, data: pd.DataFrame, window_size: int = 15) -> Dict:
        """
        Complete detection and localization pipeline.
        
        Args:
            data: DataFrame with pressure data
            window_size: Size of sliding window for averaging
            
        Returns:
            Dictionary with complete results
        """
        # Detect anomalies
        detection_results = self.detect_leak(data, window_size)
        
        # Localize if anomalies detected
        if detection_results['leak_detected']:
            localization_results = self.localize_leak(data, detection_results['anomaly_segments'])
            detection_results.update(localization_results)
        else:
            detection_results.update({
                'leak_node': None,
                'sensor_importance': {},
                'confidence': 0.0
            })
        
        return detection_results


# Global detector instance
_global_detector = None


def get_global_detector() -> LeakDetector:
    """Get or create the global detector instance."""
    global _global_detector
    if _global_detector is None:
        _global_detector = LeakDetector()
    return _global_detector


def initialize_detector(normal_data: pd.DataFrame, threshold_percentile: float = 98):
    """Initialize the global detector with normal data."""
    detector = get_global_detector()
    detector.threshold_percentile = threshold_percentile
    detector.set_threshold(normal_data)


def detect_leaks(data: pd.DataFrame, window_size: int = 15) -> Dict:
    """Detect leaks using the global detector."""
    detector = get_global_detector()
    return detector.detect_and_localize(data, window_size)


if __name__ == "__main__":
    # Test the detector
    from simulator import generate_training_data, generate_test_data_with_leak
    from model import train_global_model
    
    print("Testing leak detector...")
    
    # Generate training data and train model
    print("Training model...")
    train_data = generate_training_data(1440)
    train_global_model(train_data, epochs=10, verbose=0)
    
    # Initialize detector
    print("Initializing detector...")
    normal_data = generate_training_data(200)
    initialize_detector(normal_data)
    
    # Test with normal data
    print("Testing with normal data...")
    test_normal = generate_training_data(100)
    normal_results = detect_leaks(test_normal)
    print(f"Normal data results: Leak detected = {normal_results['leak_detected']}")
    
    # Test with leak data
    print("Testing with leak data...")
    test_leak = generate_test_data_with_leak(100, leak_node=2, leak_severity=0.7)
    leak_results = detect_leaks(test_leak)
    print(f"Leak data results: Leak detected = {leak_results['leak_detected']}")
    print(f"Leak node: {leak_results['leak_node']}")
    print(f"Confidence: {leak_results['confidence']:.3f}")
    print("Sensor importance:", leak_results['sensor_importance'])
