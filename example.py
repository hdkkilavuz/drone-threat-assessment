import numpy as np
from datetime import datetime
from src.models import DroneData
from src.threat_assessment import ThreatAssessment

def create_example_drones():
    """Create example drones with different behaviors"""
    # Aggressive drone on direct approach
    aggressive_drone = DroneData(
        id="aggressive_drone",
        position=np.array([100.0, 0.0, 0.0]),
        velocity=np.array([-20.0, 0.0, 0.0]),
        distance=100.0,
        direction=np.array([-1.0, 0.0, 0.0]),
        size=1.0,
        last_positions=[
            np.array([140.0, 0.0, 0.0]),
            np.array([120.0, 0.0, 0.0]),
            np.array([100.0, 0.0, 0.0])
        ],
        last_velocities=[
            np.array([-20.0, 0.0, 0.0]),
            np.array([-20.0, 0.0, 0.0]),
            np.array([-20.0, 0.0, 0.0])
        ],
        last_timestamps=[
            datetime.now().timestamp() - 2,
            datetime.now().timestamp() - 1,
            datetime.now().timestamp()
        ]
    )

    # Circling surveillance drone
    angle = np.pi / 4
    circle_drone = DroneData(
        id="circle_drone",
        position=np.array([100.0 * np.cos(angle), 100.0 * np.sin(angle), 0.0]),
        velocity=np.array([-15.0 * np.sin(angle), 15.0 * np.cos(angle), 0.0]),
        distance=100.0,
        direction=np.array([np.cos(angle), np.sin(angle), 0.0]),
        size=0.5,
        last_positions=[
            np.array([100.0, 0.0, 0.0]),
            np.array([70.7, 70.7, 0.0]),
            np.array([0.0, 100.0, 0.0])
        ],
        last_velocities=[
            np.array([0.0, 15.0, 0.0]),
            np.array([-10.6, 10.6, 0.0]),
            np.array([-15.0, 0.0, 0.0])
        ],
        last_timestamps=[
            datetime.now().timestamp() - 2,
            datetime.now().timestamp() - 1,
            datetime.now().timestamp()
        ]
    )

    # Swarm of drones
    swarm_drones = []
    for i in range(3):
        swarm_drones.append(DroneData(
            id=f"swarm_drone_{i}",
            position=np.array([150.0 + i*5, 50.0, 0.0]),
            velocity=np.array([-10.0, 0.0, 0.0]),
            distance=np.sqrt((150.0 + i*5)**2 + 50.0**2),
            direction=np.array([-1.0, 0.0, 0.0]),
            size=0.3,
            last_positions=[
                np.array([170.0 + i*5, 50.0, 0.0]),
                np.array([160.0 + i*5, 50.0, 0.0]),
                np.array([150.0 + i*5, 50.0, 0.0])
            ],
            last_velocities=[
                np.array([-10.0, 0.0, 0.0]),
                np.array([-10.0, 0.0, 0.0]),
                np.array([-10.0, 0.0, 0.0])
            ],
            last_timestamps=[
                datetime.now().timestamp() - 2,
                datetime.now().timestamp() - 1,
                datetime.now().timestamp()
            ]
        ))

    return [aggressive_drone, circle_drone] + swarm_drones

def main():
    # Initialize threat assessment system
    threat_assessor = ThreatAssessment()
    
    # Create example drones
    drones = create_example_drones()
    
    # Assess threats and get prioritized list
    prioritized_threats = threat_assessor.prioritize_threats(drones)
    
    # Print results
    print("\nThreat Assessment Results:")
    print("-" * 50)
    
    for drone, threat_level in prioritized_threats:
        print(f"Drone ID: {drone.id}")
        print(f"Threat Level: {threat_level:.2f}")
        print(f"Distance: {drone.distance:.1f}m")
        print(f"Speed: {np.linalg.norm(drone.velocity):.1f}m/s")
        print(f"Behavior: {drone.behavior_pattern}")
        if drone.swarm_id is not None:
            print(f"Part of Swarm: {drone.swarm_id}")
        print("-" * 50)

if __name__ == "__main__":
    main()