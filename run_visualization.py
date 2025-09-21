import sys
import os

# Add the src directory to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.drone_detector import DroneDetector, mock_drone_data, example_threat_callback

if __name__ == "__main__":
    detector = DroneDetector(threat_callback=example_threat_callback)
    try:
        detector.start_detection(mock_drone_data)
        input("Press Enter to stop the visualization...")
    finally:
        detector.stop_detection()