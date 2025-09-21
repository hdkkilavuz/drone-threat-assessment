import numpy as np
from src.threat_assessment import DroneData, ThreatAssessment
from datetime import datetime

def create_training_data():
    """Create synthetic training data for behavior patterns"""
    training_data = []
    base_time = datetime.now().timestamp()
    
    # Generate aggressive approach patterns
    for i in range(10):
        positions = [np.array([100.0 - j*20, 0.0, 0.0]) for j in range(5)]
        velocities = [np.array([-25.0, 0.0, 0.0]) for _ in range(5)]
        timestamps = [base_time + j for j in range(5)]
        
        drone = DroneData(
            id=f"aggressive_{i}",
            position=positions[-1],
            velocity=velocities[-1],
            distance=np.linalg.norm(positions[-1]),
            direction=positions[-1] / np.linalg.norm(positions[-1])
        )
        drone.last_positions = positions
        drone.last_velocities = velocities
        drone.last_timestamps = timestamps
        training_data.append((drone, "aggressive"))

    # Generate circling patterns
    for i in range(10):
        circle_positions = [
            np.array([50.0 + 10*np.cos(t), 10*np.sin(t), 0.0])
            for t in np.linspace(0, 2*np.pi, 5)
        ]
        circle_velocities = [
            np.array([-10*np.sin(t), 10*np.cos(t), 0.0])
            for t in np.linspace(0, 2*np.pi, 5)
        ]
        timestamps = [base_time + j for j in range(5)]
        
        drone = DroneData(
            id=f"circling_{i}",
            position=circle_positions[-1],
            velocity=circle_velocities[-1],
            distance=np.linalg.norm(circle_positions[-1]),
            direction=circle_positions[-1] / np.linalg.norm(circle_positions[-1])
        )
        drone.last_positions = circle_positions
        drone.last_velocities = circle_velocities
        drone.last_timestamps = timestamps
        training_data.append((drone, "circling"))

    # Generate hovering patterns
    for i in range(10):
        hover_positions = [
            np.array([50.0 + np.random.normal(0, 1), 
                     np.random.normal(0, 1),
                     30.0 + np.random.normal(0, 0.5)])
            for _ in range(5)
        ]
        hover_velocities = [
            np.array([np.random.normal(0, 0.5),
                     np.random.normal(0, 0.5),
                     np.random.normal(0, 0.2)])
            for _ in range(5)
        ]
        timestamps = [base_time + j for j in range(5)]
        
        drone = DroneData(
            id=f"hovering_{i}",
            position=hover_positions[-1],
            velocity=hover_velocities[-1],
            distance=np.linalg.norm(hover_positions[-1]),
            direction=hover_positions[-1] / np.linalg.norm(hover_positions[-1])
        )
        drone.last_positions = hover_positions
        drone.last_velocities = hover_velocities
        drone.last_timestamps = timestamps
        training_data.append((drone, "hovering"))
        
    return training_data

def test_classification(threat_assessor, test_drone):
    """Test the classifier on a single drone"""
    behavior = threat_assessor.analyze_behavior_pattern(test_drone)
    confidence = threat_assessor._get_classification_confidence(test_drone)
    print(f"\nDrone {test_drone.id}:")
    print(f"Classified behavior: {behavior}")
    print(f"Confidence: {confidence:.2f}")
    return behavior, confidence

if __name__ == "__main__":
    # Create and train the threat assessor
    threat_assessor = ThreatAssessment()
    print("Creating training data...")
    training_data = create_training_data()
    
    print("\nTraining neural network classifier...")
    threat_assessor.train_behavior_classifier(training_data)
    
    # Create test drones with different behaviors
    base_time = datetime.now().timestamp()
    
    # Test aggressive approach
    positions = [np.array([100.0 - j*20, 5.0, 0.0]) for j in range(5)]
    velocities = [np.array([-25.0, 0.0, 0.0]) for _ in range(5)]
    timestamps = [base_time + j for j in range(5)]
    
    aggressive_test = DroneData(
        id="test_aggressive",
        position=positions[-1],
        velocity=velocities[-1],
        distance=np.linalg.norm(positions[-1]),
        direction=positions[-1] / np.linalg.norm(positions[-1])
    )
    aggressive_test.last_positions = positions
    aggressive_test.last_velocities = velocities
    aggressive_test.last_timestamps = timestamps
    
    # Test hovering behavior
    hover_positions = [
        np.array([45.0 + np.random.normal(0, 1),
                 np.random.normal(0, 1),
                 30.0 + np.random.normal(0, 0.5)])
        for _ in range(5)
    ]
    hover_velocities = [
        np.array([np.random.normal(0, 0.5),
                 np.random.normal(0, 0.5),
                 np.random.normal(0, 0.2)])
        for _ in range(5)
    ]
    
    hovering_test = DroneData(
        id="test_hovering",
        position=hover_positions[-1],
        velocity=hover_velocities[-1],
        distance=np.linalg.norm(hover_positions[-1]),
        direction=hover_positions[-1] / np.linalg.norm(hover_positions[-1])
    )
    hovering_test.last_positions = hover_positions
    hovering_test.last_velocities = hover_velocities
    hovering_test.last_timestamps = timestamps
    
    print("\nTesting classifier on different behaviors:")
    test_classification(threat_assessor, aggressive_test)
    test_classification(threat_assessor, hovering_test)