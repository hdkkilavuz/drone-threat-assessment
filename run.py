import os
import sys
import time
import numpy as np
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.drone_detector import DroneDetector
from src.threat_assessment import DroneData, ThreatAssessment
from datetime import datetime
from typing import List

def create_example_drones() -> List[DroneData]:
    """Create example drones with various behaviors"""
    current_time = time.time()
    t = current_time * 0.2  # Slowed down time scaling
    
    drones = []
    base_time = datetime.now().timestamp()
    
    # 1. Aggressive drone on direct approach
    aggressive_pos = np.array([-100.0 + t * 40.0, -20.0, 30.0])
    aggressive_vel = np.array([40.0, 0.0, 0.0])
    aggressive_distance = float(np.linalg.norm(aggressive_pos))
    
    aggressive_history_pos = [aggressive_pos - aggressive_vel * i * 0.1 for i in range(5)]
    aggressive_history_vel = [aggressive_vel for _ in range(5)]
    aggressive_timestamps = [base_time - i * 0.1 for i in range(5)]
    
    aggressive_drone = DroneData(
        id="aggressive_drone",
        position=aggressive_pos,
        velocity=aggressive_vel,
        distance=aggressive_distance,
        direction=aggressive_pos / aggressive_distance,
        size=1.2,
        last_positions=aggressive_history_pos,
        last_velocities=aggressive_history_vel,
        last_timestamps=aggressive_timestamps
    )
    drones.append(aggressive_drone)
    
    # 2. Coordinated swarm attack from the right
    swarm_base_pos = np.array([150.0, 100.0, 50.0])
    swarm_vel = np.array([-30.0, -20.0, 0.0])
    
    for i in range(3):
        offset = np.array([i * 10.0, i * 10.0, i * 5.0])
        swarm_pos = swarm_base_pos + offset + t * swarm_vel
        swarm_distance = float(np.linalg.norm(swarm_pos))
        
        swarm_history_pos = [swarm_pos - swarm_vel * j * 0.1 for j in range(5)]
        swarm_history_vel = [swarm_vel for _ in range(5)]
        swarm_timestamps = [base_time - j * 0.1 for j in range(5)]
        
        swarm_drone = DroneData(
            id=f"swarm_drone_{i}",
            position=swarm_pos,
            velocity=swarm_vel,
            distance=swarm_distance,
            direction=swarm_pos / swarm_distance,
            size=0.8,
            last_positions=swarm_history_pos,
            last_velocities=swarm_history_vel,
            last_timestamps=swarm_timestamps
        )
        drones.append(swarm_drone)
    
    # 3. Circling surveillance drone at high altitude
    circle_center = np.array([0.0, 100.0, 80.0])
    circle_radius = 30.0
    angle = t * 0.5
    circle_pos = circle_center + np.array([
        circle_radius * np.cos(angle),
        circle_radius * np.sin(angle),
        5.0 * np.sin(t * 0.3)
    ])
    circle_vel = np.array([
        -circle_radius * 0.5 * np.sin(angle),
        circle_radius * 0.5 * np.cos(angle),
        1.5 * np.cos(t * 0.3)
    ])
    circle_distance = float(np.linalg.norm(circle_pos))
    
    circle_history_pos = []
    circle_history_vel = []
    for i in range(5):
        past_angle = angle - i * 0.1
        past_pos = circle_center + np.array([
            circle_radius * np.cos(past_angle),
            circle_radius * np.sin(past_angle),
            5.0 * np.sin((t - i * 0.1) * 0.3)
        ])
        past_vel = np.array([
            -circle_radius * 0.5 * np.sin(past_angle),
            circle_radius * 0.5 * np.cos(past_angle),
            1.5 * np.cos((t - i * 0.1) * 0.3)
        ])
        circle_history_pos.append(past_pos)
        circle_history_vel.append(past_vel)
    
    circle_timestamps = [base_time - i * 0.1 for i in range(5)]
    
    circle_drone = DroneData(
        id="circle_drone",
        position=circle_pos,
        velocity=circle_vel,
        distance=circle_distance,
        direction=circle_pos / circle_distance,
        size=0.6,
        last_positions=circle_history_pos,
        last_velocities=circle_history_vel,
        last_timestamps=circle_timestamps
    )
    drones.append(circle_drone)
    
    # 4. Spiral descending drone from high altitude
    spiral_height = 150.0 - t * 10.0  # Descending
    spiral_radius = 40.0 + t * 5.0    # Expanding spiral
    spiral_angle = t * 2.0
    
    spiral_pos = np.array([
        spiral_radius * np.cos(spiral_angle),
        spiral_radius * np.sin(spiral_angle),
        max(30.0, spiral_height)
    ])
    spiral_vel = np.array([
        -spiral_radius * 2.0 * np.sin(spiral_angle) + 5.0 * np.cos(spiral_angle),
        spiral_radius * 2.0 * np.cos(spiral_angle) + 5.0 * np.sin(spiral_angle),
        -10.0
    ])
    spiral_distance = float(np.linalg.norm(spiral_pos))
    
    spiral_history_pos = []
    spiral_history_vel = []
    for i in range(5):
        past_height = spiral_height + i * 10.0
        past_radius = spiral_radius - i * 5.0
        past_angle = spiral_angle - i * 2.0
        
        past_pos = np.array([
            past_radius * np.cos(past_angle),
            past_radius * np.sin(past_angle),
            past_height
        ])
        past_vel = np.array([
            -past_radius * 2.0 * np.sin(past_angle) + 5.0 * np.cos(past_angle),
            past_radius * 2.0 * np.cos(past_angle) + 5.0 * np.sin(past_angle),
            -10.0
        ])
        spiral_history_pos.append(past_pos)
        spiral_history_vel.append(past_vel)
    
    spiral_timestamps = [base_time - i * 0.1 for i in range(5)]
    
    spiral_drone = DroneData(
        id="spiral_drone",
        position=spiral_pos,
        velocity=spiral_vel,
        distance=spiral_distance,
        direction=spiral_pos / spiral_distance,
        size=1.0,
        last_positions=spiral_history_pos,
        last_velocities=spiral_history_vel,
        last_timestamps=spiral_timestamps
    )
    drones.append(spiral_drone)
    
    # 5. Zigzag evasive drone
    zigzag_base = np.array([-50.0 + t * 20.0, 0.0, 40.0])
    zigzag_phase = t * 3.0
    zigzag_pos = zigzag_base + np.array([
        0.0,
        30.0 * np.sin(zigzag_phase),
        10.0 * np.sin(zigzag_phase * 2.0)
    ])
    zigzag_vel = np.array([
        20.0,
        90.0 * np.cos(zigzag_phase),
        20.0 * np.cos(zigzag_phase * 2.0)
    ])
    zigzag_distance = float(np.linalg.norm(zigzag_pos))
    
    zigzag_history_pos = []
    zigzag_history_vel = []
    for i in range(5):
        past_phase = zigzag_phase - i * 0.3
        past_base = zigzag_base - np.array([i * 2.0, 0.0, 0.0])
        
        past_pos = past_base + np.array([
            0.0,
            30.0 * np.sin(past_phase),
            10.0 * np.sin(past_phase * 2.0)
        ])
        past_vel = np.array([
            20.0,
            90.0 * np.cos(past_phase),
            20.0 * np.cos(past_phase * 2.0)
        ])
        zigzag_history_pos.append(past_pos)
        zigzag_history_vel.append(past_vel)
    
    zigzag_timestamps = [base_time - i * 0.1 for i in range(5)]
    
    zigzag_drone = DroneData(
        id="zigzag_drone",
        position=zigzag_pos,
        velocity=zigzag_vel,
        distance=zigzag_distance,
        direction=zigzag_pos / zigzag_distance,
        size=0.4,
        last_positions=zigzag_history_pos,
        last_velocities=zigzag_history_vel,
        last_timestamps=zigzag_timestamps
    )
    drones.append(zigzag_drone)
    
    # 6. Hovering reconnaissance drone
    hover_pos = np.array([
        80.0 + 5.0 * np.sin(t * 0.2),
        80.0 + 5.0 * np.cos(t * 0.3),
        60.0 + 2.0 * np.sin(t * 0.5)
    ])
    hover_vel = np.array([
        np.cos(t * 0.2),
        -np.sin(t * 0.3),
        np.cos(t * 0.5)
    ])
    hover_distance = float(np.linalg.norm(hover_pos))
    
    hover_history_pos = []
    hover_history_vel = []
    for i in range(5):
        past_t = t - i * 0.1
        past_pos = np.array([
            80.0 + 5.0 * np.sin(past_t * 0.2),
            80.0 + 5.0 * np.cos(past_t * 0.3),
            60.0 + 2.0 * np.sin(past_t * 0.5)
        ])
        past_vel = np.array([
            np.cos(past_t * 0.2),
            -np.sin(past_t * 0.3),
            np.cos(past_t * 0.5)
        ])
        hover_history_pos.append(past_pos)
        hover_history_vel.append(past_vel)
    
    hover_timestamps = [base_time - i * 0.1 for i in range(5)]
    
    hover_drone = DroneData(
        id="hover_drone",
        position=hover_pos,
        velocity=hover_vel,
        distance=hover_distance,
        direction=hover_pos / hover_distance,
        size=0.5,
        last_positions=hover_history_pos,
        last_velocities=hover_history_vel,
        last_timestamps=hover_timestamps
    )
    drones.append(hover_drone)
    
    return drones

def example_threat_callback(drone: DroneData, threat_level: float):
    """Example callback function with enhanced information"""
    threat_description = "CRITICAL" if threat_level > 0.8 else \
                        "HIGH" if threat_level > 0.6 else \
                        "MEDIUM" if threat_level > 0.4 else "LOW"
    
    print(f"\nThreat Alert: {threat_description}")
    print(f"Drone ID: {drone.id}")
    print(f"Threat Level: {threat_level:.2f}")
    print(f"Distance: {drone.distance:.1f}m")
    print(f"Speed: {np.linalg.norm(drone.velocity):.1f}m/s")
    print(f"Behavior: {drone.behavior_pattern}")
    if drone.swarm_id is not None:
        print("Part of coordinated swarm!")
    print("-" * 40)

if __name__ == "__main__":
    detector = None
    try:
        print("\nStarting enhanced drone detection system...")
        print("\nScenario: Complex Multi-Drone Threat Assessment")
        print("1. Aggressive drone on direct approach")
        print("2. Coordinated swarm attack (3 drones) from the right")
        print("3. Surveillance drone in circular pattern")
        print("4. Spiral descending drone from high altitude")
        print("5. Zigzag evasive drone with erratic movement")
        print("6. Hovering reconnaissance drone")
        print("\nThreat visualization:")
        print("- Red: Critical threat (Threat level > 0.8)")
        print("- Orange: High threat (Threat level > 0.6)")
        print("- Yellow: Medium threat (Threat level > 0.4)")
        print("- Green: Low threat (Threat level < 0.4)")
        print("\nPress Ctrl+C to stop the simulation...")
        
        detector = DroneDetector(threat_callback=example_threat_callback)
        detector.start_detection(create_example_drones)
        
    except KeyboardInterrupt:
        print("\nReceived stop signal, shutting down...")
    finally:
        if detector:
            print("Stopping detection system...")
            detector.stop_detection()
            time.sleep(0.5)  # Allow time for cleanup