import numpy as np
from typing import List, Callable
from threading import Thread, Event
import time

from .threat_assessment import DroneData, ThreatAssessment
from .visualization import DroneVisualizer

class DroneDetector:
    def __init__(self, threat_callback: Callable[[DroneData, float], None]):
        self.threat_assessor = ThreatAssessment()
        self.threat_callback = threat_callback
        self.stop_event = Event()
        self.detection_thread = None
        self.min_threat_threshold = 0.3
        self.visualizer = DroneVisualizer()
        self.visualization_thread = None
        self.update_interval = 0.05  # 50ms update rate
        self.last_update = time.time()

    def process_drones(self, drones: List[DroneData]):
        """Process detected drones and trigger callbacks for significant threats"""
        if not drones:
            return

        current_time = time.time()
        if current_time - self.last_update < self.update_interval:
            return  # Skip update if too soon
            
        self.last_update = current_time

        # Get prioritized threats
        threat_list = self.threat_assessor.prioritize_threats(drones)
        
        # Update visualization with all drones and their threat levels
        if not self.stop_event.is_set():
            self.visualizer.update_visualization(threat_list)
        
        # Only process high-priority threats for callbacks
        for drone, threat_level in threat_list:
            if threat_level > self.min_threat_threshold:
                self.threat_callback(drone, threat_level)

    def start_detection(self, get_drone_data_callback: Callable[[], List[DroneData]]):
        """Start continuous drone detection system"""
        def detection_loop():
            while not self.stop_event.is_set():
                try:
                    # Get latest drone data
                    drones = get_drone_data_callback()
                    self.process_drones(drones)
                    time.sleep(0.05)  # 50ms sleep to prevent CPU overuse
                except Exception as e:
                    print(f"Detection error: {str(e)}")
                    self.stop_event.set()
                    break

        # Start the detection thread
        self.detection_thread = Thread(target=detection_loop)
        self.detection_thread.start()
        
        # Start visualization in the main thread
        try:
            self.visualizer.start()
        except Exception as e:
            print(f"Visualization error: {str(e)}")
        finally:
            self.stop_event.set()  # Signal detection thread to stop

    def stop_detection(self):
        """Stop the detection system"""
        self.stop_event.set()
        if self.detection_thread:
            self.detection_thread.join(timeout=1.0)  # Wait up to 1 second for thread to finish
        self.visualizer.close()

# Example usage with simulated moving drones
def mock_drone_data() -> List[DroneData]:
    """Mock function to simulate drone data with various behavior patterns"""
    current_time = time.time()
    t = current_time * 0.2  # Slowed down time scaling for more visible movement
    
    # Aggressive drone approaching from bottom left at high speed
    aggressive_pos = np.array([
        max(-150.0 + t * 60.0, -20.0),  # Start closer, much faster approach
        max(-150.0 + t * 60.0, -20.0),
        15.0 + 8.0 * np.sin(t * 1.2)  # More aggressive altitude changes
    ])
    aggressive_vel = np.array([
        60.0,  # Much higher velocity
        60.0,
        9.6 * np.cos(t * 1.2)  # More aggressive vertical movement
    ])
    
    # Hovering drone at the top
    hover_pos = np.array([
        0.0 + 5.0 * np.sin(t * 0.2),  # Small horizontal drift
        0.0 + 5.0 * np.cos(t * 0.3),
        120.0 + 2.0 * np.sin(t * 0.5)  # Small vertical drift
    ])
    hover_vel = np.array([
        np.cos(t * 0.2),  # Very slow drift
        np.sin(t * 0.3),
        np.cos(t * 0.5)
    ])
    
    # Three swarm drones circling at bottom right
    swarm_center = np.array([150.0, 150.0, 40.0])  # Bottom right position
    swarm_radius = 30.0  # Circle radius
    swarm_speeds = [0.5, 0.5, 0.5]  # Slower rotation speeds
    swarm_phase_offsets = [0.0, 2*np.pi/3, 4*np.pi/3]  # Evenly spaced around circle
    
    # Create drone list
    drones = []
    
    # Add aggressive drone with increased size and threat parameters
    aggressive_distance = float(np.linalg.norm(aggressive_pos))
    aggressive_drone = DroneData(
        id="aggressive_drone",
        position=aggressive_pos,
        velocity=aggressive_vel,
        distance=aggressive_distance,
        direction=aggressive_pos / aggressive_distance,
        size=1.5,  # Even larger size for more threat
        last_positions=[],
        last_velocities=[],
        last_timestamps=[]
    )
    aggressive_drone.behavior_pattern = "aggressive"
    drones.append(aggressive_drone)
    
    # Add hovering drone
    hover_distance = float(np.linalg.norm(hover_pos))
    hover_drone = DroneData(
        id="hover_drone",
        position=hover_pos,
        velocity=hover_vel,
        distance=hover_distance,
        direction=hover_pos / hover_distance,
        size=0.5,
        last_positions=[],
        last_velocities=[],
        last_timestamps=[]
    )
    hover_drone.behavior_pattern = "hovering"
    drones.append(hover_drone)
    
    # Add swarm drones
    for i in range(3):
        angle = t * swarm_speeds[i] + swarm_phase_offsets[i]
        swarm_pos = swarm_center + np.array([
            swarm_radius * np.cos(angle),
            swarm_radius * np.sin(angle),
            5.0 * np.sin(t * 0.3 + i * 2*np.pi/3)  # Slight vertical variation
        ])
        
        # Calculate tangential velocity for circular motion
        swarm_vel = np.array([
            -swarm_radius * swarm_speeds[i] * np.sin(angle),
            swarm_radius * swarm_speeds[i] * np.cos(angle),
            1.5 * np.cos(t * 0.3 + i * 2*np.pi/3)  # Vertical velocity component
        ])
        
        swarm_distance = float(np.linalg.norm(swarm_pos))
        swarm_drone = DroneData(
            id=f"swarm_drone_{i}",
            position=swarm_pos,
            velocity=swarm_vel,
            distance=swarm_distance,
            direction=swarm_pos / swarm_distance,
            size=0.4,
            last_positions=[],
            last_velocities=[],
            last_timestamps=[]
        )
        swarm_drone.behavior_pattern = "circling"
        drones.append(swarm_drone)
    
    return drones

def example_threat_callback(drone: DroneData, threat_level: float):
    """Example callback function - replace with actual threat handling logic"""
    print(f"Threat detected! Drone {drone.id} at threat level: {threat_level:.2f}")
    print(f"Distance: {drone.distance:.1f}m, Velocity: {np.linalg.norm(drone.velocity):.1f}m/s")

if __name__ == "__main__":
    # Example usage with visualization
    detector = DroneDetector(threat_callback=example_threat_callback)
    try:
        detector.start_detection(mock_drone_data)
        # Run for 30 seconds
        time.sleep(30)
    finally:
        detector.stop_detection()