# Drone Detection and Threat Assessment System

This project implements a real-time drone detection and threat assessment system with visualization capabilities. The system can monitor multiple drones simultaneously, assess their threat levels, and provide visual feedback through an interactive display.

## Project Structure

```
├── requirements.txt       # Project dependencies
├── run_visualization.py  # Entry point for visualization
├── run.py               # Main entry point
├── src/
│   ├── __init__.py
│   ├── drone_detector.py      # Core drone detection system
│   ├── spatial_audio.py       # Audio processing functionality
│   ├── threat_assessment.py   # Threat level calculation
│   └── visualization.py       # Visual representation system
└── tests/
    └── test_threat_assessment.py  # Unit tests for threat assessment
```

## Installation

1. Create a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # On Unix/macOS
# or
.venv\Scripts\activate     # On Windows
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Requirements

- Python 3.8 or higher
- Required packages:
  - numpy>=1.21.0
  - pytest>=7.0.0 (for running tests)

## Key Components

### Drone Detector
- Main system coordinator that processes drone data
- Manages continuous detection through threading
- Interfaces with visualization and threat assessment

### Threat Assessment
- Evaluates and prioritizes potential drone threats
- Considers factors like distance, velocity, and behavior patterns
- Assigns threat levels to detected drones

### Visualization
- Real-time visual representation of detected drones
- Shows threat levels and drone positions
- Interactive display system


## Features

- Real-time drone detection and tracking
- Threat level assessment and prioritization
- Multi-threaded processing for continuous monitoring
- Interactive visualization of drone positions and threats
- Support for different drone behavior patterns:
  - Aggressive approach
  - Hovering
  - Swarm/circling behavior

## Usage

To run the system with visualization:

```bash
python run_visualization.py
```

For core functionality without visualization:

```bash
python run.py
```

## Testing

Run the tests using:

```bash
python -m pytest tests/
```

## Contributing

Please read our contributing guidelines before submitting pull requests.

## License

(Add appropriate license information)

# Drone Threat Assessment Library

A comprehensive library for real-time drone threat assessment and behavior analysis.

## Features

- Real-time threat level assessment
- Machine learning-based behavior analysis
- Swarm detection and analysis
- Trajectory prediction
- Neural network-based priority classification

## Installation

### Install from GitHub

```bash
pip install git+https://github.com/yourusername/drone-threat-assessment.git
```

Or clone and install in development mode:

```bash
git clone https://github.com/yourusername/drone-threat-assessment
cd drone-threat-assessment
pip install -e .
```

## Quick Start

```python
import numpy as np
from drone_threat_assessment import DroneData, ThreatAssessment

# Initialize the threat assessment system
threat_assessor = ThreatAssessment()

# Create a drone object with position, velocity, etc.
drone = DroneData(
    id="drone1",
    position=np.array([100.0, 0.0, 0.0]),
    velocity=np.array([-10.0, 0.0, 0.0]),
    distance=100.0,
    direction=np.array([-1.0, 0.0, 0.0])
)

# Assess threat level
threat_level = threat_assessor.calculate_threat_level(drone, swarms={})
print(f"Threat Level: {threat_level:.2f}")

# Example with multiple drones and swarm detection
drones = [
    DroneData(
        id=f"drone_{i}",
        position=np.array([100.0 + i*5, 50.0, 0.0]),
        velocity=np.array([-10.0, 0.0, 0.0]),
        distance=np.sqrt((100.0 + i*5)**2 + 50.0**2),
        direction=np.array([-1.0, 0.0, 0.0])
    ) for i in range(3)
]

# Get prioritized threats
threats = threat_assessor.prioritize_threats(drones)
for drone, threat_level in threats:
    print(f"Drone {drone.id}: Threat Level {threat_level:.2f}")
```

## Advanced Usage

### Behavior Analysis

```python
from drone_threat_assessment import BehaviorAnalyzer

analyzer = BehaviorAnalyzer()
pattern, confidence = analyzer.analyze(drone)
print(f"Behavior Pattern: {pattern}, Confidence: {confidence:.2f}")
```

### Swarm Detection

```python
from drone_threat_assessment import SwarmDetector

detector = SwarmDetector(max_swarm_distance=30.0)
swarms = detector.detect_swarms(drones)
for swarm_id, swarm_drones in swarms.items():
    print(f"Swarm {swarm_id}: {len(swarm_drones)} drones")
```

### Trajectory Prediction

```python
from drone_threat_assessment import TrajectoryPredictor

predictor = TrajectoryPredictor()
collision_risk = predictor.calculate_trajectory_threat(drone)
print(f"Collision Risk: {collision_risk:.2f}")
```

## Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

MIT License