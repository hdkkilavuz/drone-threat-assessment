import numpy as np
from typing import Dict, List
from sklearn.cluster import DBSCAN
from .models import DroneData

class SwarmDetector:
    """
    Detector for identifying and analyzing swarm behavior among drones.
    """
    
    def __init__(self, max_swarm_distance: float = 30.0, min_swarm_size: int = 2):
        """
        Initialize the swarm detector.
        
        Args:
            max_swarm_distance (float): Maximum distance between drones to be considered part of same swarm
            min_swarm_size (int): Minimum number of drones to be considered a swarm
        """
        self.max_swarm_distance = max_swarm_distance
        self.min_swarm_size = min_swarm_size

    def detect_swarms(self, drones: List[DroneData]) -> Dict[int, List[DroneData]]:
        """
        Detect and group drones into swarms using DBSCAN clustering.
        
        Args:
            drones: List of DroneData objects to analyze
            
        Returns:
            Dictionary mapping swarm IDs to lists of drones in each swarm
        """
        if len(drones) < self.min_swarm_size:
            return {}
            
        positions = np.array([drone.position for drone in drones])
        clustering = DBSCAN(
            eps=self.max_swarm_distance, 
            min_samples=self.min_swarm_size
        ).fit(positions)
        
        swarms = {}
        for i, label in enumerate(clustering.labels_):
            if label >= 0:  # -1 means noise (no cluster)
                if label not in swarms:
                    swarms[label] = []
                swarms[label].append(drones[i])
                drones[i].swarm_id = label
                
        return swarms

    def calculate_swarm_threat(self, drone: DroneData, swarms: Dict[int, List[DroneData]]) -> float:
        """
        Calculate threat level based on swarm behavior.
        
        Args:
            drone: DroneData object to analyze
            swarms: Dictionary of detected swarms
            
        Returns:
            Float between 0 and 1 representing the swarm-based threat level
        """
        if drone.swarm_id is None or drone.swarm_id not in swarms:
            return 0.0
            
        swarm = swarms[drone.swarm_id]
        swarm_size = len(swarm)
        
        # Calculate swarm density (drones per cubic meter)
        volume = 4/3 * np.pi * (self.max_swarm_distance ** 3)
        swarm_density = swarm_size / volume
        
        # Calculate velocity alignment
        swarm_velocities = np.array([d.velocity for d in swarm])
        mean_velocity = np.mean(swarm_velocities, axis=0)
        mean_velocity_norm = np.linalg.norm(mean_velocity)
        
        if mean_velocity_norm > 0:
            velocity_alignment = np.mean([
                np.dot(v, mean_velocity)/(np.linalg.norm(v)*mean_velocity_norm)
                for v in swarm_velocities
            ])
        else:
            velocity_alignment = 0.0
        
        # Combine factors with weights
        swarm_threat = min(1.0, (
            0.4 * np.log2(1 + swarm_size) +     # Size contribution
            0.3 * swarm_density +                # Density contribution
            0.3 * velocity_alignment             # Alignment contribution
        ))
        
        return swarm_threat