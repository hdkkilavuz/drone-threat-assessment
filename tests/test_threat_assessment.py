import unittest
import numpy as np
from src.threat_assessment import DroneData, ThreatAssessment
from datetime import datetime, timedelta

class TestThreatAssessment(unittest.TestCase):
    def setUp(self):
        self.threat_assessor = ThreatAssessment()

    def test_threat_calculation(self):
        # Test case 1: High threat - fast approaching drone at close distance with erratic movement
        drone_high_threat = DroneData(
            id="drone1",
            position=np.array([10.0, 0.0, 0.0]),
            velocity=np.array([-20.0, 0.0, 0.0]),
            distance=10.0,
            direction=np.array([-1.0, 0.0, 0.0]),
            size=1.0,  # Large drone
            last_positions=[
                np.array([30.0, 5.0, 0.0]),
                np.array([20.0, -2.0, 2.0]),
                np.array([15.0, 1.0, -1.0]),
                np.array([10.0, 0.0, 0.0])
            ]
        )
        
        # Test case 2: Low threat - slow drone far away with steady movement
        drone_low_threat = DroneData(
            id="drone2",
            position=np.array([200.0, 0.0, 0.0]),
            velocity=np.array([1.0, 0.0, 0.0]),
            distance=200.0,
            direction=np.array([1.0, 0.0, 0.0]),
            size=0.3,  # Small drone
            last_positions=[
                np.array([197.0, 0.0, 0.0]),
                np.array([198.0, 0.0, 0.0]),
                np.array([199.0, 0.0, 0.0]),
                np.array([200.0, 0.0, 0.0])
            ]
        )

        high_threat_score = self.threat_assessor.calculate_threat_level(drone_high_threat)
        low_threat_score = self.threat_assessor.calculate_threat_level(drone_low_threat)

        self.assertGreater(high_threat_score, 0.7, 
                          "High threat drone should have high threat score")
        self.assertLess(low_threat_score, 0.3, 
                          "Low threat drone should have low threat score")

    def test_threat_prioritization(self):
        drones = [
            DroneData(
                id="drone1",
                position=np.array([100.0, 0.0, 0.0]),
                velocity=np.array([-5.0, 0.0, 0.0]),
                distance=100.0,
                direction=np.array([-1.0, 0.0, 0.0])
            ),
            DroneData(
                id="drone2",
                position=np.array([20.0, 0.0, 0.0]),
                velocity=np.array([-15.0, 0.0, 0.0]),
                distance=20.0,
                direction=np.array([-1.0, 0.0, 0.0])
            )
        ]

        prioritized = self.threat_assessor.prioritize_threats(drones)
        self.assertEqual(prioritized[0][0].id, "drone2", 
                        "Closer, faster drone should be highest priority")

    def test_trajectory_threat(self):
        # Test erratic movement
        erratic_drone = DroneData(
            id="erratic",
            position=np.array([30.0, 0.0, 0.0]),
            velocity=np.array([-10.0, 5.0, -3.0]),
            distance=30.0,
            direction=np.array([-1.0, 0.0, 0.0]),
            last_positions=[
                np.array([40.0, -5.0, 2.0]),
                np.array([35.0, 3.0, -1.0]),
                np.array([32.0, -2.0, 3.0]),
                np.array([30.0, 0.0, 0.0])
            ]
        )
        
        # Test steady movement
        steady_drone = DroneData(
            id="steady",
            position=np.array([30.0, 0.0, 0.0]),
            velocity=np.array([-5.0, 0.0, 0.0]),
            distance=30.0,
            direction=np.array([-1.0, 0.0, 0.0]),
            last_positions=[
                np.array([45.0, 0.0, 0.0]),
                np.array([40.0, 0.0, 0.0]),
                np.array([35.0, 0.0, 0.0]),
                np.array([30.0, 0.0, 0.0])
            ]
        )

        erratic_trajectory_score = self.threat_assessor.calculate_trajectory_threat(erratic_drone)
        steady_trajectory_score = self.threat_assessor.calculate_trajectory_threat(steady_drone)

        self.assertGreater(erratic_trajectory_score, steady_trajectory_score, 
                          "Erratic movement should have higher trajectory threat")

    def test_size_threat(self):
        large_drone = DroneData(
            id="large",
            position=np.array([50.0, 0.0, 0.0]),
            velocity=np.array([-5.0, 0.0, 0.0]),
            distance=50.0,
            direction=np.array([-1.0, 0.0, 0.0]),
            size=1.5  # Large drone
        )
        
        small_drone = DroneData(
            id="small",
            position=np.array([50.0, 0.0, 0.0]),
            velocity=np.array([-5.0, 0.0, 0.0]),
            distance=50.0,
            direction=np.array([-1.0, 0.0, 0.0]),
            size=0.3  # Small drone
        )

        large_size_score = self.threat_assessor.calculate_size_threat(large_drone)
        small_size_score = self.threat_assessor.calculate_size_threat(small_drone)

        self.assertGreater(large_size_score, small_size_score,
                          "Larger drone should have higher size threat")

    def test_dynamic_weights(self):
        # Test close drone (should trigger dynamic weights)
        close_drone = DroneData(
            id="close",
            position=np.array([15.0, 0.0, 0.0]),
            velocity=np.array([-5.0, 0.0, 0.0]),
            distance=15.0,
            direction=np.array([-1.0, 0.0, 0.0])
        )
        
        # Test far drone (should use base weights)
        far_drone = DroneData(
            id="far",
            position=np.array([50.0, 0.0, 0.0]),
            velocity=np.array([-5.0, 0.0, 0.0]),
            distance=50.0,
            direction=np.array([-1.0, 0.0, 0.0])
        )

        # Calculate threats
        self.threat_assessor.calculate_threat_level(close_drone)
        close_distance_weight = self.threat_assessor.weights['distance']
        
        self.threat_assessor.calculate_threat_level(far_drone)
        far_distance_weight = self.threat_assessor.weights['distance']

        self.assertGreater(close_distance_weight, far_distance_weight,
                          "Distance weight should be higher for close drones")

class TestAdvancedThreatAssessment(unittest.TestCase):
    def setUp(self):
        self.threat_assessor = ThreatAssessment()
        self.base_time = datetime.now().timestamp()

    def create_drone_with_history(self, id: str, positions: List[np.ndarray], 
                                velocities: List[np.ndarray], timestamps: List[float]) -> DroneData:
        """Helper to create a drone with history"""
        current_pos = positions[-1]
        current_vel = velocities[-1]
        distance = np.linalg.norm(current_pos)
        direction = current_pos / distance
        
        drone = DroneData(
            id=id,
            position=current_pos,
            velocity=current_vel,
            distance=distance,
            direction=direction,
            last_positions=positions,
            last_velocities=velocities,
            last_timestamps=timestamps
        )
        return drone

    def test_swarm_detection(self):
        # Create a swarm of 3 closely flying drones
        swarm_drones = [
            DroneData(
                id=f"swarm_{i}",
                position=np.array([100.0 + i*5, 0.0, 0.0]),
                velocity=np.array([-10.0, 0.0, 0.0]),
                distance=100.0 + i*5,
                direction=np.array([1.0, 0.0, 0.0])
            ) for i in range(3)
        ]
        
        # Add an isolated drone
        isolated_drone = DroneData(
            id="isolated",
            position=np.array([200.0, 100.0, 0.0]),
            velocity=np.array([-5.0, 0.0, 0.0]),
            distance=223.6,
            direction=np.array([0.89, 0.45, 0.0])
        )
        
        all_drones = swarm_drones + [isolated_drone]
        swarms = self.threat_assessor.detect_swarms(all_drones)
        
        self.assertEqual(len(swarms), 1, "Should detect one swarm")
        self.assertEqual(len(swarms[0]), 3, "Swarm should contain 3 drones")
        self.assertIsNone(isolated_drone.swarm_id, "Isolated drone should not be part of a swarm")

    def test_behavior_pattern_recognition(self):
        # Test circling behavior
        circle_positions = [
            np.array([50.0 + 10*np.cos(t), 10*np.sin(t), 0.0])
            for t in np.linspace(0, 2*np.pi, 5)
        ]
        circle_velocities = [
            np.array([-10*np.sin(t), 10*np.cos(t), 0.0])
            for t in np.linspace(0, 2*np.pi, 5)
        ]
        timestamps = [self.base_time + i for i in range(5)]
        
        circling_drone = self.create_drone_with_history(
            "circling", circle_positions, circle_velocities, timestamps
        )
        
        pattern = self.threat_assessor.analyze_behavior_pattern(circling_drone)
        self.assertEqual(pattern, "circling", "Should detect circling behavior")
        
        # Test aggressive behavior
        aggressive_positions = [
            np.array([100.0 - i*20, 0.0, 0.0]) for i in range(5)
        ]
        aggressive_velocities = [
            np.array([-25.0, 0.0, 0.0]) for _ in range(5)
        ]
        
        aggressive_drone = self.create_drone_with_history(
            "aggressive", aggressive_positions, aggressive_velocities, timestamps
        )
        
        pattern = self.threat_assessor.analyze_behavior_pattern(aggressive_drone)
        self.assertEqual(pattern, "aggressive", "Should detect aggressive behavior")

    def test_predictive_analysis(self):
        # Create drone with steady approach trajectory
        positions = [
            np.array([100.0 - i*10, 0.0, 0.0]) for i in range(5)
        ]
        velocities = [
            np.array([-10.0, 0.0, 0.0]) for _ in range(5)
        ]
        timestamps = [self.base_time + i for i in range(5)]
        
        approaching_drone = self.create_drone_with_history(
            "approaching", positions, velocities, timestamps
        )
        
        # Predict future position
        future_pos = self.threat_assessor.predict_future_position(approaching_drone, time_horizon=1.0)
        expected_pos = np.array([50.0, 0.0, 0.0])  # Current position - velocity
        np.testing.assert_array_almost_equal(
            future_pos, expected_pos, decimal=1,
            err_msg="Future position prediction should match expected trajectory"
        )

    def test_dynamic_weight_adjustment(self):
        # Test weight adjustment for close, aggressive drone
        close_drone = DroneData(
            id="close_aggressive",
            position=np.array([15.0, 0.0, 0.0]),
            velocity=np.array([-20.0, 0.0, 0.0]),
            distance=15.0,
            direction=np.array([-1.0, 0.0, 0.0]),
            behavior_pattern="aggressive"
        )
        
        original_weights = self.threat_assessor.weights.copy()
        self.threat_assessor.adjust_weights(close_drone, swarm_score=0.0)
        
        self.assertGreater(
            self.threat_assessor.weights['distance'],
            original_weights['distance'],
            "Distance weight should increase for close drones"
        )
        self.assertGreater(
            self.threat_assessor.weights['velocity'],
            original_weights['velocity'],
            "Velocity weight should increase for aggressive drones"
        )

    def test_comprehensive_threat_assessment(self):
        # Create a swarm of aggressive drones
        swarm_positions = [
            [np.array([50.0 + i*5 - j*10, 0.0, 0.0]) for j in range(5)]
            for i in range(3)
        ]
        swarm_velocities = [
            [np.array([-15.0, 0.0, 0.0]) for _ in range(5)]
            for _ in range(3)
        ]
        timestamps = [self.base_time + i for i in range(5)]
        
        swarm_drones = [
            self.create_drone_with_history(
                f"swarm_{i}", 
                swarm_positions[i],
                swarm_velocities[i],
                timestamps
            )
            for i in range(3)
        ]
        
        # Add an isolated, non-threatening drone
        safe_positions = [np.array([200.0, 100.0, 0.0]) for _ in range(5)]
        safe_velocities = [np.array([1.0, 1.0, 0.0]) for _ in range(5)]
        safe_drone = self.create_drone_with_history(
            "safe", safe_positions, safe_velocities, timestamps
        )
        
        all_drones = swarm_drones + [safe_drone]
        threat_levels = self.threat_assessor.prioritize_threats(all_drones)
        
        # Verify threat assessment
        self.assertEqual(
            len(threat_levels), 4,
            "Should assess all drones"
        )
        self.assertGreater(
            threat_levels[0][1], threat_levels[-1][1],
            "Swarm drones should have higher threat level than isolated safe drone"
        )
        self.assertEqual(
            threat_levels[-1][0].id, "safe",
            "Safe drone should have lowest threat level"
        )

class TestNeuralNetworkBehaviorClassification(unittest.TestCase):
    def setUp(self):
        self.threat_assessor = ThreatAssessment()
        self.base_time = datetime.now().timestamp()

    def create_training_data(self) -> List[Tuple[DroneData, str]]:
        """Create synthetic training data for behavior classification"""
        training_data = []
        
        # Generate aggressive approach pattern
        for i in range(5):
            positions = [np.array([100.0 - j*20, 0.0, 0.0]) for j in range(5)]
            velocities = [np.array([-25.0, 0.0, 0.0]) for _ in range(5)]
            timestamps = [self.base_time + j for j in range(5)]
            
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

        # Generate circling pattern
        for i in range(5):
            circle_positions = [
                np.array([50.0 + 10*np.cos(t), 10*np.sin(t), 0.0])
                for t in np.linspace(0, 2*np.pi, 5)
            ]
            circle_velocities = [
                np.array([-10*np.sin(t), 10*np.cos(t), 0.0])
                for t in np.linspace(0, 2*np.pi, 5)
            ]
            timestamps = [self.base_time + j for j in range(5)]
            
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

        return training_data

    def test_neural_network_training(self):
        """Test that the neural network can be trained successfully"""
        training_data = self.create_training_data()
        self.threat_assessor.train_behavior_classifier(training_data)
        self.assertTrue(self.threat_assessor.trained)
        self.assertIsNotNone(self.threat_assessor.feature_scaler)

    def test_behavior_classification(self):
        """Test neural network behavior classification"""
        # Train the model first
        training_data = self.create_training_data()
        self.threat_assessor.train_behavior_classifier(training_data)

        # Create a new aggressive drone for testing
        positions = [np.array([100.0 - i*20, 0.0, 0.0]) for i in range(5)]
        velocities = [np.array([-25.0, 0.0, 0.0]) for _ in range(5)]
        timestamps = [self.base_time + i for i in range(5)]
        
        test_drone = DroneData(
            id="test_aggressive",
            position=positions[-1],
            velocity=velocities[-1],
            distance=np.linalg.norm(positions[-1]),
            direction=positions[-1] / np.linalg.norm(positions[-1])
        )
        test_drone.last_positions = positions
        test_drone.last_velocities = velocities
        test_drone.last_timestamps = timestamps

        # Test classification
        behavior = self.threat_assessor.analyze_behavior_pattern(test_drone)
        self.assertEqual(behavior, "aggressive", 
                        "Neural network should classify aggressive behavior correctly")

    def test_fallback_to_rule_based(self):
        """Test fallback to rule-based classification when confidence is low"""
        # Create a drone with ambiguous behavior
        positions = [
            np.array([50.0 - i*5, i*2, 0.0]) for i in range(5)
        ]
        velocities = [
            np.array([-5.0, 2.0, 0.0]) for _ in range(5)
        ]
        timestamps = [self.base_time + i for i in range(5)]
        
        drone = DroneData(
            id="ambiguous",
            position=positions[-1],
            velocity=velocities[-1],
            distance=np.linalg.norm(positions[-1]),
            direction=positions[-1] / np.linalg.norm(positions[-1])
        )
        drone.last_positions = positions
        drone.last_velocities = velocities
        drone.last_timestamps = timestamps

        # Without training, should fall back to rule-based
        behavior = self.threat_assessor.analyze_behavior_pattern(drone)
        self.assertIn(behavior, self.threat_assessor.behavior_patterns.keys(),
                     "Should fall back to rule-based classification")

if __name__ == '__main__':
    unittest.main()