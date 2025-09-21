import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.colors as colors
from typing import List, Dict
from .threat_assessment import DroneData
import threading
import queue
import time

class DroneVisualizer:
    def __init__(self):
        self.update_queue = queue.Queue()
        self.running = True
        plt.ion()  # Enable interactive mode
        self.fig = plt.figure(figsize=(12, 8))
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.drone_plots = {}
        self.trail_plots = {}
        self.text_labels = {}
        self.last_update = time.time()
        self.update_interval = 0.1  # Update every 100ms
        self.setup_plot()
        
        # Add close event handler
        self.fig.canvas.mpl_connect('close_event', self.on_close)

    def setup_plot(self):
        self.ax.set_xlabel('X (meters)')
        self.ax.set_ylabel('Y (meters)')
        self.ax.set_zlabel('Z (meters)')
        self.ax.set_title('Drone Threat Visualization')
        
        # Set fixed bounds for better performance
        self.ax.set_xlim([-250, 250])
        self.ax.set_ylim([-250, 250])
        self.ax.set_zlim([0, 150])
        
        # Add observer point
        self.ax.scatter(0, 0, 0, color='blue', marker='*', s=200, label='Observer')
        self.ax.legend()

    def on_close(self, event):
        """Handle window close event"""
        self.running = False

    def threat_to_color(self, threat_level: float, is_highest_priority: bool = False) -> str:
        """Convert threat level to color"""
        if is_highest_priority:
            return 'red'
        elif threat_level > 0.7:
            return 'orange'
        elif threat_level > 0.4:
            return 'yellow'
        return 'green'  # Lower threat levels

    def get_drone_marker(self, drone_id: str) -> tuple:
        """Return marker style and size based on drone type"""
        if "aggressive" in drone_id:
            return '^', 400  # Triangle, largest size
        elif "spiral" in drone_id:
            return 's', 350  # Square, large size
        elif "swarm" in drone_id:
            return 'o', 300  # Circle, medium size
        return 'o', 250  # Default

    def update_visualization(self, drones_with_threats: List[tuple[DroneData, float]]):
        """Queue the update to be processed in the main thread"""
        self.update_queue.put(drones_with_threats)

    def _process_update(self, drones_with_threats: List[tuple[DroneData, float]]):
        """Process the actual visualization update in the main thread"""
        current_time = time.time()
        if current_time - self.last_update < self.update_interval:
            return  # Skip update if too soon
            
        self.last_update = current_time
        
        # Clear old text labels
        for text in self.text_labels.values():
            text.remove()
        self.text_labels.clear()
        
        current_drone_ids = set()
        
        for idx, (drone, threat_level) in enumerate(drones_with_threats):
            current_drone_ids.add(drone.id)
            position = drone.position
            is_highest_priority = (idx == 0)
            color = self.threat_to_color(threat_level, is_highest_priority)
            marker, size = self.get_drone_marker(drone.id)
            
            # Update or create drone plot
            if drone.id in self.drone_plots:
                self.drone_plots[drone.id]._offsets3d = ([position[0]], [position[1]], [position[2]])
                self.drone_plots[drone.id].set_color(color)
            else:
                self.drone_plots[drone.id] = self.ax.scatter(
                    position[0], position[1], position[2],
                    color=color, marker=marker, s=size,
                    edgecolors='black', linewidth=2
                )
            
            # Update trails only for high-threat drones
            if threat_level > 0.6 and drone.last_positions and len(drone.last_positions) > 1:
                positions = np.array(drone.last_positions[-5:])  # Only show last 5 positions
                if drone.id in self.trail_plots:
                    self.trail_plots[drone.id].remove()
                self.trail_plots[drone.id] = self.ax.plot(
                    positions[:, 0], positions[:, 1], positions[:, 2],
                    color=color, alpha=0.6,
                    linestyle='--', linewidth=2
                )[0]
            
            # Add simplified text labels
            if threat_level > 0.4:  # Only show labels for significant threats
                text_offset = 15
                self.text_labels[drone.id] = self.ax.text(
                    position[0], position[1], position[2] + text_offset,
                    f'{drone.id}\nThreat: {threat_level:.1f}',
                    color='black',
                    fontweight='bold',
                    fontsize=10,
                    bbox=dict(facecolor='white', alpha=0.7)
                )
        
        # Remove old drones
        for drone_id in list(self.drone_plots.keys()):
            if drone_id not in current_drone_ids:
                self.drone_plots[drone_id].remove()
                del self.drone_plots[drone_id]
                if drone_id in self.trail_plots:
                    self.trail_plots[drone_id].remove()
                    del self.trail_plots[drone_id]
        
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def start(self):
        """Start the visualization loop in the main thread"""
        plt.show(block=False)
        
        while self.running:
            try:
                # Use timeout to check running flag regularly
                drones_with_threats = self.update_queue.get(timeout=0.1)
                self._process_update(drones_with_threats)
                
                # Check if window is still open
                if not plt.fignum_exists(self.fig.number):
                    self.running = False
                    break
                    
                plt.pause(0.01)  # Allow GUI to update
                
            except queue.Empty:
                # Check if window is still open
                if not plt.fignum_exists(self.fig.number):
                    self.running = False
                    break
                continue
            except Exception as e:
                print(f"Visualization error: {str(e)}")
                self.running = False
                break

    def close(self):
        """Close the visualization cleanly"""
        self.running = False
        plt.ioff()  # Disable interactive mode
        if plt.fignum_exists(self.fig.number):
            plt.close(self.fig)
        
        # Clear all stored plots and labels
        self.drone_plots.clear()
        self.trail_plots.clear()
        self.text_labels.clear()