import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from typing import List, Tuple
from .models import DroneData

class BehaviorAnalyzer:
    """
    Neural network-based behavior pattern analyzer for drones.
    """
    
    BEHAVIOR_PATTERNS = {
        'circling': 0.6,      # Surveillance behavior
        'aggressive': 0.9,    # Fast approach with intent
        'steady': 0.3,        # Normal flight
        'hovering': 0.4,      # Stationary observation
        'zigzag': 0.65,       # Evasive maneuvers
        'spiral_descent': 0.8 # Potential attack pattern
    }

    def __init__(self):
        self.model = self._build_model()
        self.feature_scaler = None
        self.trained = False

    def _build_model(self) -> models.Model:
        """Initialize the neural network model for behavior classification"""
        model = models.Sequential([
            layers.Dense(64, activation='relu', input_shape=(7,)),
            layers.Dropout(0.2),
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(16, activation='relu'),
            layers.Dense(len(self.BEHAVIOR_PATTERNS), activation='softmax')
        ])
        model.compile(optimizer='adam',
                     loss='sparse_categorical_crossentropy',
                     metrics=['accuracy'])
        return model

    def extract_features(self, drone: DroneData) -> np.ndarray:
        """Extract behavioral features from drone data"""
        if len(drone.last_positions) < 3:
            return np.zeros(7)
            
        positions = np.array(drone.last_positions)
        velocities = np.array(drone.last_velocities)
        
        velocity_changes = np.diff(velocities, axis=0)
        acceleration_magnitude = np.mean([np.linalg.norm(acc) for acc in velocity_changes])
        
        path_linearity = np.linalg.norm(positions[-1] - positions[0]) / \
                        np.sum([np.linalg.norm(positions[i+1] - positions[i]) 
                               for i in range(len(positions)-1)])
                               
        vertical_movement = np.mean(np.diff(positions[:, 2]))
        avg_speed = np.mean([np.linalg.norm(v) for v in velocities])
        
        direction_changes = np.diff(np.arctan2(velocities[:, 1], velocities[:, 0]))
        turning_rate = np.mean(np.abs(direction_changes))
        
        vertical_acc = np.mean(np.diff(velocities[:, 2]))
        
        return np.array([
            acceleration_magnitude,
            path_linearity,
            vertical_movement,
            avg_speed,
            turning_rate,
            vertical_acc,
            drone.distance
        ])

    def train(self, training_data: List[Tuple[DroneData, str]], epochs: int = 50):
        """Train the behavior classifier with labeled data"""
        if not training_data:
            return
            
        X = np.array([self.extract_features(drone) for drone, _ in training_data])
        y = np.array([list(self.BEHAVIOR_PATTERNS.keys()).index(label) 
                     for _, label in training_data])
        
        if self.feature_scaler is None:
            self.feature_scaler = tf.keras.layers.Normalization(axis=-1)
            self.feature_scaler.adapt(X)
        
        X_normalized = self.feature_scaler(X)
        self.model.fit(X_normalized, y, epochs=epochs, batch_size=32, 
                      validation_split=0.2, verbose=0)
        self.trained = True

    def analyze(self, drone: DroneData) -> Tuple[str, float]:
        """Analyze drone behavior and return pattern with confidence score"""
        if not self.trained or len(drone.last_positions) < 3:
            pattern = self._rule_based_analysis(drone)
            return pattern, 1.0
            
        features = self.extract_features(drone)
        features_normalized = self.feature_scaler(features.reshape(1, -1))
        
        prediction = self.model.predict(features_normalized, verbose=0)
        behavior_idx = np.argmax(prediction[0])
        confidence = float(prediction[0][behavior_idx])
        
        if confidence < 0.6:
            pattern = self._rule_based_analysis(drone)
            return pattern, 1.0
            
        pattern = list(self.BEHAVIOR_PATTERNS.keys())[behavior_idx]
        return pattern, confidence

    def _rule_based_analysis(self, drone: DroneData) -> str:
        """Rule-based behavior analysis fallback"""
        if len(drone.last_positions) < 3:
            return "unknown"
            
        positions = np.array(drone.last_positions)
        velocities = np.array(drone.last_velocities)
        
        velocity_changes = np.diff(velocities, axis=0)
        acceleration_magnitude = np.mean([np.linalg.norm(acc) for acc in velocity_changes])
        path_linearity = np.linalg.norm(positions[-1] - positions[0]) / \
                        np.sum([np.linalg.norm(positions[i+1] - positions[i]) 
                               for i in range(len(positions)-1)])
        
        vertical_movement = np.mean(np.diff(positions[:, 2]))
        avg_speed = np.mean([np.linalg.norm(v) for v in velocities])
        
        if avg_speed < 2.0 and acceleration_magnitude < 1.0:
            return "hovering"
            
        if path_linearity < 0.5 and len(positions) > 4:
            center = np.mean(positions, axis=0)
            radii = [np.linalg.norm(p - center) for p in positions]
            if np.var(radii) < 5.0:
                return "circling"
        
        if acceleration_magnitude > 5.0 and np.dot(drone.velocity, -drone.direction) > 0.8:
            return "aggressive"
            
        if path_linearity < 0.7 and len(positions) > 4:
            direction_changes = np.diff(np.arctan2(velocities[:, 1], velocities[:, 0]))
            if np.any(np.abs(direction_changes) > np.pi/3):
                return "zigzag"
        
        if vertical_movement < -1.0 and path_linearity < 0.6:
            radius_change = np.diff([np.linalg.norm(p[:2]) for p in positions])
            if np.all(radius_change < 0):
                return "spiral_descent"
        
        return "steady"