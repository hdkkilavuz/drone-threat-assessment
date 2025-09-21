import numpy as np
from src.threat_assessment import DroneData, ThreatAssessment
from datetime import datetime
from typing import List, Dict, Tuple

def create_swarm_scenario(base_pos: np.ndarray, base_vel: np.ndarray, 
                         size: int, spread: float, base_time: float) -> List[DroneData]:
    """Create a swarm of drones with coordinated movement"""
    swarm = []
    for i in range(size):
        # Add slight variation to positions and velocities
        pos_offset = np.random.normal(0, spread, 3)
        vel_offset = np.random.normal(0, 1, 3)
        
        positions = [
            base_pos + pos_offset + j*base_vel + np.random.normal(0, spread/2, 3)
            for j in range(5)
        ]
        velocities = [
            base_vel + vel_offset + np.random.normal(0, 0.5, 3)
            for _ in range(5)
        ]
        timestamps = [base_time + j for j in range(5)]
        
        drone = DroneData(
            id=f"swarm_{i}",
            position=positions[-1],
            velocity=velocities[-1],
            distance=np.linalg.norm(positions[-1]),
            direction=positions[-1] / np.linalg.norm(positions[-1]),
            size=0.8
        )
        drone.last_positions = positions
        drone.last_velocities = velocities
        drone.last_timestamps = timestamps
        swarm.append(drone)
    return swarm

def create_training_data():
    """Create synthetic training data with known threat levels"""
    training_data = []
    base_time = datetime.now().timestamp()
    
    # High threat scenarios
    for i in range(10):
        # Fast approaching, close distance
        positions = [np.array([50.0 - j*10, 0.0, 0.0]) for j in range(5)]
        velocities = [np.array([-25.0, 0.0, 0.0]) for _ in range(5)]
        timestamps = [base_time + j for j in range(5)]
        
        drone = DroneData(
            id=f"high_threat_{i}",
            position=positions[-1],
            velocity=velocities[-1],
            distance=np.linalg.norm(positions[-1]),
            direction=positions[-1] / np.linalg.norm(positions[-1]),
            size=1.2
        )
        drone.last_positions = positions
        drone.last_velocities = velocities
        drone.last_timestamps = timestamps
        training_data.append((drone, 0.9))

    # Coordinated swarm attack (highest threat)
    swarm_base_pos = np.array([120.0, 0.0, 30.0])
    swarm_base_vel = np.array([-20.0, 0.0, -5.0])
    swarm = create_swarm_scenario(swarm_base_pos, swarm_base_vel, 5, 10.0, base_time)
    for drone in swarm:
        training_data.append((drone, 0.95))  # Highest threat due to swarm behavior

    # Medium threat scenarios
    for i in range(10):
        # Circling at medium distance
        t = np.linspace(0, 2*np.pi, 5)
        circle_positions = [
            np.array([100.0 + 20*np.cos(angle), 20*np.sin(angle), 30.0])
            for angle in t
        ]
        circle_velocities = [
            np.array([-15*np.sin(angle), 15*np.cos(angle), 0.0])
            for angle in t
        ]
        timestamps = [base_time + j for j in range(5)]
        
        drone = DroneData(
            id=f"medium_threat_{i}",
            position=circle_positions[-1],
            velocity=circle_velocities[-1],
            distance=np.linalg.norm(circle_positions[-1]),
            direction=circle_positions[-1] / np.linalg.norm(circle_positions[-1]),
            size=0.8
        )
        drone.last_positions = circle_positions
        drone.last_velocities = circle_velocities
        drone.last_timestamps = timestamps
        training_data.append((drone, 0.5))

    # Scattered swarm (medium threat)
    scattered_swarm_pos = np.array([150.0, 50.0, 40.0])
    scattered_swarm_vel = np.array([-5.0, 2.0, 0.0])
    scattered_swarm = create_swarm_scenario(scattered_swarm_pos, scattered_swarm_vel, 3, 30.0, base_time)
    for drone in scattered_swarm:
        training_data.append((drone, 0.4))  # Lower threat due to scattered formation

    # Low threat scenarios
    for i in range(10):
        # Slow moving, far distance
        positions = [
            np.array([200.0 + j*2, 50.0, 40.0 + np.random.normal(0, 1)])
            for j in range(5)
        ]
        velocities = [
            np.array([2.0, 0.0, np.random.normal(0, 0.2)])
            for _ in range(5)
        ]
        timestamps = [base_time + j for j in range(5)]
        
        drone = DroneData(
            id=f"low_threat_{i}",
            position=positions[-1],
            velocity=velocities[-1],
            distance=np.linalg.norm(positions[-1]),
            direction=positions[-1] / np.linalg.norm(positions[-1]),
            size=0.3
        )
        drone.last_positions = positions
        drone.last_velocities = velocities
        drone.last_timestamps = timestamps
        training_data.append((drone, 0.1))
        
    return training_data

def test_threat_assessment(threat_assessor, test_drone, swarms=None):
    """Test the threat assessment on a single drone"""
    if swarms is None:
        swarms = {}
        
    threat_level = threat_assessor.calculate_threat_level(test_drone, swarms)
    print(f"\nDrone {test_drone.id}:")
    print(f"Position: {test_drone.position}")
    print(f"Velocity: {test_drone.velocity}")
    print(f"Distance: {test_drone.distance:.1f}m")
    print(f"Behavior: {test_drone.behavior_pattern}")
    print(f"Threat Level: {threat_level:.3f}")
    return threat_level

if __name__ == "__main__":
    # Create and train the threat assessor
    threat_assessor = ThreatAssessment()
    print("Creating training data...")
    training_data = create_training_data()
    
    print("\nTraining neural network threat classifier...")
    threat_assessor.train_priority_classifier(training_data, {})
    
    # Create test scenarios
    base_time = datetime.now().timestamp()
    
    # Test case 1: Aggressive swarm approach
    swarm_pos = np.array([100.0, 20.0, 30.0])
    swarm_vel = np.array([-30.0, -5.0, -10.0])
    test_swarm = create_swarm_scenario(swarm_pos, swarm_vel, 4, 8.0, base_time)
    swarm_dict = {0: test_swarm}  # Create swarm dictionary
    
    print("\nTesting swarm behavior:")
    for drone in test_swarm:
        test_threat_assessment(threat_assessor, drone, swarm_dict)
    
    # Test case 2: Mixed scenario
    # Fast approaching drone
    positions = [np.array([80.0 - j*15, 5.0, 0.0]) for j in range(5)]
    velocities = [np.array([-25.0, 0.0, 0.0]) for _ in range(5)]
    timestamps = [base_time + j for j in range(5)]
    
    aggressive_test = DroneData(
        id="test_aggressive",
        position=positions[-1],
        velocity=velocities[-1],
        distance=np.linalg.norm(positions[-1]),
        direction=positions[-1] / np.linalg.norm(positions[-1]),
        size=1.0
    )
    aggressive_test.last_positions = positions
    aggressive_test.last_velocities = velocities
    aggressive_test.last_timestamps = timestamps
    
    # Circling drone at medium distance
    t = np.linspace(0, 2*np.pi, 5)
    circle_positions = [
        np.array([120.0 + 30*np.cos(angle), 30*np.sin(angle), 40.0])
        for angle in t
    ]
    circle_velocities = [
        np.array([-20*np.sin(angle), 20*np.cos(angle), 0.0])
        for angle in t
    ]
    
    circling_test = DroneData(
        id="test_circling",
        position=circle_positions[-1],
        velocity=circle_velocities[-1],
        distance=np.linalg.norm(circle_positions[-1]),
        direction=circle_positions[-1] / np.linalg.norm(circle_positions[-1]),
        size=0.7
    )
    circling_test.last_positions = circle_positions
    circling_test.last_velocities = circle_velocities
    circling_test.last_timestamps = timestamps
    
    # Safe distance drone
    positions = [
        np.array([180.0 + j*2, 50.0, 40.0])
        for j in range(5)
    ]
    velocities = [
        np.array([2.0, 0.0, 0.0])
        for _ in range(5)
    ]
    
    safe_test = DroneData(
        id="test_safe",
        position=positions[-1],
        velocity=velocities[-1],
        distance=np.linalg.norm(positions[-1]),
        direction=positions[-1] / np.linalg.norm(positions[-1]),
        size=0.5
    )
    safe_test.last_positions = positions
    safe_test.last_velocities = velocities
    safe_test.last_timestamps = timestamps
    
    print("\nTesting mixed scenario:")
    test_threat_assessment(threat_assessor, aggressive_test)
    test_threat_assessment(threat_assessor, circling_test)
    test_threat_assessment(threat_assessor, safe_test)
    
    # Compare with rule-based assessment
    print("\nComparing with rule-based assessment:")
    print("\nRule-based assessment:")
    print(f"Aggressive drone threat: {threat_assessor._rule_based_threat_calculation(aggressive_test, {}):.3f}")
    print(f"Circling drone threat: {threat_assessor._rule_based_threat_calculation(circling_test, {}):.3f}")
    print(f"Safe drone threat: {threat_assessor._rule_based_threat_calculation(safe_test, {}):.3f}")
    print(f"Swarm drone threat: {threat_assessor._rule_based_threat_calculation(test_swarm[0], swarm_dict):.3f}")