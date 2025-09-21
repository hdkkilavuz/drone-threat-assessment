import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class DroneData:
    """
    Data class representing a drone's state and historical data.
    
    Attributes:
        id (str): Unique identifier for the drone
        position (np.ndarray): Current [x, y, z] position in meters
        velocity (np.ndarray): Current [vx, vy, vz] velocity in m/s
        distance (float): Euclidean distance from observer in meters
        direction (np.ndarray): Unit vector pointing to drone from observer
        size (float): Drone size in meters (default 0.5 for medium size)
        last_positions (List[np.ndarray]): Historical position data
        last_velocities (List[np.ndarray]): Historical velocity data
        last_timestamps (List[float]): Timestamps for historical data
        behavior_pattern (str): Identified behavior pattern
        swarm_id (Optional[int]): ID of swarm this drone belongs to, if any
        predicted_positions (List[np.ndarray]): Predicted future positions
        time_to_collision (Optional[float]): Predicted time until collision
        collision_course (bool): Whether drone is on collision course
        min_future_distance (float): Minimum predicted future distance
    """
    id: str
    position: np.ndarray
    velocity: np.ndarray
    distance: float
    direction: np.ndarray
    size: float = 0.5
    last_positions: List[np.ndarray] = field(default_factory=list)
    last_velocities: List[np.ndarray] = field(default_factory=list)
    last_timestamps: List[float] = field(default_factory=list)
    behavior_pattern: str = "unknown"
    swarm_id: Optional[int] = None
    predicted_positions: List[np.ndarray] = field(default_factory=list)
    time_to_collision: Optional[float] = None
    collision_course: bool = False
    min_future_distance: float = float('inf')