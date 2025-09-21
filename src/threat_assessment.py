import numpy as np
from typing import List, Dict, Tuple
from tensorflow.keras import layers, models

from .models import DroneData
from .behavior_analysis import BehaviorAnalyzer
from .swarm_detection import SwarmDetector
from .trajectory_prediction import TrajectoryPredictor

class ThreatAssessment:
    """
    Main threat assessment system that integrates behavior analysis,
    swarm detection, and trajectory prediction.
    """
    
    def __init__(self, weights: Dict[str, float] = None):
        """
        Initialize the threat assessment system.
        
        Args:
            weights: Optional dictionary of weights for different threat factors
        """
        self.base_weights = {
            'velocity': 0.2,
            'distance': 0.25,
            'direction': 0.25,
            'size': 0.1,
            'trajectory': 0.1,
            'swarm': 0.05,
            'behavior': 0.05
        }
        self.weights = weights if weights else self.base_weights.copy()
        
        # Initialize components
        self.behavior_analyzer = BehaviorAnalyzer()
        self.swarm_detector = SwarmDetector()
        self.trajectory_predictor = TrajectoryPredictor()
        
        # Constants
        self.max_tracking_distance = 200.0  # meters
        self.danger_radius = 100.0         # meters
        self.critical_radius = 50.0        # meters
        
        # Neural network for priority classification
        self._init_priority_classifier()
        self.priority_scaler = None
        self.priority_trained = False

    def _init_priority_classifier(self):
        """Initialize neural network for threat priority classification"""
        self.priority_model = models.Sequential([
            layers.Dense(128, activation='relu', input_shape=(12,)),
            layers.Dropout(0.3),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(32, activation='relu'),
            layers.Dense(1, activation='sigmoid')
        ])
        self.priority_model.compile(
            optimizer='adam',
            loss='mean_squared_error',
            metrics=['mae']
        )

    def train_priority_classifier(self, training_data: List[Tuple[DroneData, float]], swarms: Dict[int, List[DroneData]]):
        """Train the neural network for threat priority classification"""
        if not training_data:
            return
            
        X = np.array([self._extract_priority_features(drone, swarms) for drone, _ in training_data])
        y = np.array([threat_level for _, threat_level in training_data])
        
        if self.priority_scaler is None:
            self.priority_scaler = layers.Normalization(axis=-1)
            self.priority_scaler.adapt(X)
        
        X_normalized = self.priority_scaler(X)
        self.priority_model.fit(X_normalized, y, epochs=100, batch_size=32, 
                              validation_split=0.2, verbose=0)
        self.priority_trained = True

    def _extract_priority_features(self, drone: DroneData, swarms: Dict[int, List[DroneData]]) -> np.ndarray:
        """Extract features for priority classification"""
        # Get behavioral features
        behavior_features = self.behavior_analyzer.extract_features(drone)
        
        # Calculate basic threat metrics
        velocity_magnitude = np.linalg.norm(drone.velocity)
        approach_vector = -drone.position / np.linalg.norm(drone.position)
        direction_alignment = np.dot(drone.velocity, approach_vector)
        
        # Calculate distance-based features
        distance_to_danger = max(0, (drone.distance - self.critical_radius) / 
                               (self.danger_radius - self.critical_radius))
        min_future_dist = self.trajectory_predictor.calculate_min_future_distance(drone)
        future_distance_threat = max(0, (min_future_dist - self.critical_radius) / 
                                   (self.danger_radius - self.critical_radius))
        
        # Get swarm threat
        swarm_score = self.swarm_detector.calculate_swarm_threat(drone, swarms)
        
        # Combine all features
        return np.concatenate([
            behavior_features,
            [velocity_magnitude / 30.0,
             direction_alignment,
             distance_to_danger,
             future_distance_threat,
             swarm_score]
        ])

    def calculate_threat_level(self, drone: DroneData, swarms: Dict[int, List[DroneData]]) -> float:
        """
        Calculate overall threat level using neural network if trained,
        otherwise use rule-based calculation.
        """
        if self.priority_trained and len(drone.last_positions) >= 3:
            features = self._extract_priority_features(drone, swarms)
            features_normalized = self.priority_scaler(features.reshape(1, -1))
            prediction = self.priority_model.predict(features_normalized, verbose=0)
            threat_level = float(prediction[0][0])
            
            if threat_level < 0.05 and drone.distance < self.critical_radius:
                return self._rule_based_threat_calculation(drone, swarms)
            
            return threat_level
        
        return self._rule_based_threat_calculation(drone, swarms)

    def _rule_based_threat_calculation(self, drone: DroneData, swarms: Dict[int, List[DroneData]]) -> float:
        """Calculate threat level using rule-based approach"""
        if drone.distance > self.max_tracking_distance:
            return 0.0

        # Update behavior pattern
        behavior_pattern, _ = self.behavior_analyzer.analyze(drone)
        drone.behavior_pattern = behavior_pattern
        
        # Calculate proximity threat
        if drone.distance < self.critical_radius:
            proximity_score = 1.0
        else:
            proximity_score = (self.danger_radius / max(drone.distance, 1.0)) ** 1.5
        
        # Calculate velocity-based threat
        velocity_magnitude = np.linalg.norm(drone.velocity)
        velocity_score = min(velocity_magnitude / 15.0, 1.0)
        
        # Calculate direction threat
        approach_vector = -drone.position / np.linalg.norm(drone.position)
        direction_score = max(0, np.dot(drone.velocity, approach_vector))
        
        # Calculate size threat
        size_score = min((drone.size / 0.5) ** 2, 1.0)
        
        # Get specialized threat scores
        trajectory_score = self.trajectory_predictor.calculate_trajectory_threat(drone)
        swarm_score = self.swarm_detector.calculate_swarm_threat(drone, swarms)
        behavior_score = self.behavior_analyzer.BEHAVIOR_PATTERNS.get(behavior_pattern, 0.5)
        
        # Adjust weights based on context
        self._adjust_weights(drone, swarm_score)
        
        # Calculate base threat
        if drone.distance < self.critical_radius:
            base_threat = 1.0
        else:
            base_threat = (
                self.weights['velocity'] * velocity_score +
                self.weights['distance'] * proximity_score +
                self.weights['direction'] * direction_score +
                self.weights['size'] * size_score +
                self.weights['trajectory'] * trajectory_score +
                self.weights['swarm'] * swarm_score +
                self.weights['behavior'] * behavior_score
            )
            
            # Increase threat for aggressive approach
            if direction_score > 0.8 and velocity_score > 0.5:
                base_threat *= 1.2
        
        return min(1.0, base_threat)

    def _adjust_weights(self, drone: DroneData, swarm_score: float):
        """Dynamically adjust weights based on context"""
        self.weights = self.base_weights.copy()
        
        # Increase proximity importance for close drones
        if drone.distance < self.danger_radius:
            self.weights['distance'] *= 2.0
            self.weights['velocity'] *= 1.5
            
        # Further increase for critically close drones
        if drone.distance < self.critical_radius:
            self.weights['distance'] *= 3.0
            self.weights['velocity'] *= 2.0
            
        # Adjust for predicted close approach
        if drone.min_future_distance < self.danger_radius:
            self.weights['trajectory'] *= 1.5
            self.weights['direction'] *= 1.5
            
        # Adjust for swarm behavior
        if swarm_score > 0.5:
            self.weights['swarm'] *= 1.4
            
        # Adjust for dangerous behavior patterns
        if drone.behavior_pattern in ['aggressive', 'spiral_descent']:
            self.weights['velocity'] *= 1.3
            self.weights['direction'] *= 1.2
            
        # Normalize weights
        weight_sum = sum(self.weights.values())
        self.weights = {k: v/weight_sum for k, v in self.weights.items()}

    def prioritize_threats(self, drones: List[DroneData]) -> List[Tuple[DroneData, float]]:
        """Return drones sorted by threat level (highest threat first)"""
        # Detect swarms first
        swarms = self.swarm_detector.detect_swarms(drones)
        
        # Calculate threat levels with swarm context
        threat_levels = [
            (drone, self.calculate_threat_level(drone, swarms))
            for drone in drones
        ]
        
        return sorted(threat_levels, key=lambda x: x[1], reverse=True)