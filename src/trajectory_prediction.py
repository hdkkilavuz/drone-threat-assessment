import numpy as np
from typing import List, Optional
from scipy.interpolate import InterpolatedUnivariateSpline
from .models import DroneData

class TrajectoryPredictor:
    """
    Predictor for analyzing and forecasting drone trajectories.
    """
    
    def __init__(self, prediction_horizon: float = 5.0, prediction_steps: int = 20):
        """
        Initialize the trajectory predictor.
        
        Args:
            prediction_horizon (float): How far into the future to predict (seconds)
            prediction_steps (int): Number of points to predict in the time window
        """
        self.prediction_horizon = prediction_horizon
        self.prediction_steps = prediction_steps
        self.safety_radius = 20.0  # meters

    def predict_trajectory(self, drone: DroneData) -> List[np.ndarray]:
        """
        Predict future positions using current state and history.
        
        Args:
            drone: DroneData object to analyze
            
        Returns:
            List of predicted positions as numpy arrays
        """
        if len(drone.last_positions) < 3:
            return self._linear_prediction(drone)

        times = np.array(drone.last_timestamps)
        positions = np.array(drone.last_positions)
        
        # Create splines for each dimension
        splines = [
            InterpolatedUnivariateSpline(times, positions[:, i], k=min(3, len(times)-1))
            for i in range(3)
        ]
        
        # Predict future positions
        future_times = np.linspace(
            times[-1],
            times[-1] + self.prediction_horizon,
            self.prediction_steps
        )
        
        future_positions = []
        for t in future_times:
            pos = np.array([spline(t) for spline in splines])
            future_positions.append(pos)
            
        return future_positions

    def _linear_prediction(self, drone: DroneData) -> List[np.ndarray]:
        """Simple linear prediction when not enough history is available"""
        future_positions = []
        for i in range(self.prediction_steps):
            t = i * (self.prediction_horizon / self.prediction_steps)
            pos = drone.position + drone.velocity * t
            future_positions.append(pos)
        return future_positions

    def calculate_collision_time(self, drone: DroneData) -> Optional[float]:
        """
        Calculate time until potential collision with observer.
        
        Args:
            drone: DroneData object to analyze
            
        Returns:
            Time in seconds until collision, or None if no collision predicted
        """
        predicted_positions = self.predict_trajectory(drone)
        drone.predicted_positions = predicted_positions
        
        for i, pos in enumerate(predicted_positions):
            distance = np.linalg.norm(pos)
            if distance < self.safety_radius:
                return i * (self.prediction_horizon / self.prediction_steps)
                
        return None

    def calculate_min_future_distance(self, drone: DroneData) -> float:
        """
        Calculate minimum predicted future distance to observer.
        
        Args:
            drone: DroneData object to analyze
            
        Returns:
            Minimum predicted distance in meters
        """
        if len(drone.last_positions) < 2:
            future_pos = drone.position + drone.velocity * self.prediction_horizon
            return min(drone.distance, np.linalg.norm(future_pos))
            
        predicted_positions = self.predict_trajectory(drone)
        distances = [np.linalg.norm(pos) for pos in predicted_positions]
        return min(drone.distance, min(distances))

    def calculate_trajectory_threat(self, drone: DroneData) -> float:
        """
        Calculate threat level based on trajectory analysis.
        
        Args:
            drone: DroneData object to analyze
            
        Returns:
            Float between 0 and 1 representing trajectory-based threat level
        """
        if not drone.last_positions or len(drone.last_positions) < 2:
            return 0.0
            
        positions = np.array(drone.last_positions)
        velocities = np.diff(positions, axis=0)
        
        if len(velocities) > 1:
            acceleration = np.diff(velocities, axis=0)
            acceleration_magnitude = np.mean([np.linalg.norm(a) for a in acceleration])
            trajectory_score = min(acceleration_magnitude / 5.0, 1.0)
        else:
            trajectory_score = 0.0
            
        return trajectory_score