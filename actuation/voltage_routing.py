#!/usr/bin/env python3
"""
Advanced Voltage Routing System for Sensory-Driven Actuation

This system routes voltage through sensory logic to bone rig locations,
implementing sophisticated force maintenance and pseudo-model physics.
"""

import numpy as np
import asyncio
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum
import time
from models.joint_system import Joint, MovementType
from hardware.motor_control import MotorController, MotorCommand


class VoltageRoute(Enum):
    """Voltage routing paths through the system"""
    SENSORY_TO_BONE = "sensory_to_bone"
    BONE_TO_MUSCLE = "bone_to_muscle"
    MUSCLE_TO_ACTUATOR = "muscle_to_actuator"
    DIRECT_ACTUATION = "direct_actuation"


class ForceState(Enum):
    """Force maintenance states"""
    HOLDING = "holding"
    RELEASING = "releasing"
    APPLYING = "applying"
    MAINTAINING = "maintaining"


@dataclass
class VoltageSignal:
    """Voltage signal with routing information"""
    source_id: str
    target_bone: str
    voltage: float
    current: float
    frequency: float
    phase: float
    route_type: VoltageRoute
    timestamp: float = field(default_factory=time.time)
    priority: int = 1  # 1-10, higher is more important


@dataclass
class BoneRigLocation:
    """Bone rig location with electrical properties"""
    bone_name: str
    position: np.ndarray
    resistance: float  # Ohms
    capacitance: float  # Farads
    inductance: float  # Henries
    connected_muscles: List[str]
    voltage_threshold: float
    max_current: float


@dataclass
class NMForceActuator:
    """Nanomachine-based force actuator with gel-like properties"""
    actuator_id: str
    location: str
    max_force: float  # Newtons
    current_force: float = 0.0
    force_state: ForceState = ForceState.RELEASING
    viscosity: float = 0.8  # Gel-like viscosity (0-1)
    elasticity: float = 0.6  # Water-like elasticity (0-1)
    response_time: float = 0.1  # seconds
    hold_force_threshold: float = 0.1
    release_rate: float = 0.95  # Force release factor per second


@dataclass
class LiDARDot:
    """LiDAR point with weight mapping"""
    position: np.ndarray
    intensity: float
    weight_value: float
    mesh_vertex_indices: List[int]
    confidence: float
    timestamp: float = field(default_factory=time.time)


class VoltageRoutingSystem:
    """Advanced voltage routing system for sensory-driven actuation"""
    
    def __init__(self, motor_controller: Optional[MotorController] = None):
        self.motor_controller = motor_controller
        
        # System components
        self.bone_rig_locations: Dict[str, BoneRigLocation] = {}
        self.nm_actuators: Dict[str, NMForceActuator] = {}
        self.voltage_signals: List[VoltageSignal] = []
        self.lidar_dots: List[LiDARDot] = []
        
        # Routing matrices
        self.sensory_to_bone_matrix: np.ndarray = np.eye(20)  # 20x20 identity matrix
        self.bone_to_muscle_matrix: np.ndarray = np.eye(15)   # 15x15 identity matrix
        self.muscle_to_actuator_matrix: np.ndarray = np.eye(10) # 10x10 identity matrix
        
        # System state
        self.active_voltages: Dict[str, float] = {}
        self.force_maintenance_active: bool = False
        self.last_update_time: float = time.time()
        
        # Initialize system components
        self._initialize_bone_rig_locations()
        self._initialize_nm_actuators()
    
    def _initialize_bone_rig_locations(self):
        """Initialize bone rig locations with electrical properties"""
        bone_configs = {
            "skull": BoneRigLocation(
                bone_name="skull",
                position=np.array([0.0, 1.7, 0.0]),
                resistance=1000.0,
                capacitance=1e-6,
                inductance=1e-3,
                connected_muscles=["frontalis", "occipitalis", "temporalis"],
                voltage_threshold=2.0,
                max_current=0.01
            ),
            "cervical_vertebrae": BoneRigLocation(
                bone_name="cervical_vertebrae",
                position=np.array([0.0, 1.5, 0.0]),
                resistance=800.0,
                capacitance=1.2e-6,
                inductance=8e-4,
                connected_muscles=["sternocleidomastoid", "trapezius"],
                voltage_threshold=1.8,
                max_current=0.015
            ),
            "humerus_right": BoneRigLocation(
                bone_name="humerus_right",
                position=np.array([0.3, 1.3, 0.0]),
                resistance=600.0,
                capacitance=1.5e-6,
                inductance=6e-4,
                connected_muscles=["deltoid", "biceps", "triceps"],
                voltage_threshold=2.5,
                max_current=0.02
            ),
            "humerus_left": BoneRigLocation(
                bone_name="humerus_left",
                position=np.array([-0.3, 1.3, 0.0]),
                resistance=600.0,
                capacitance=1.5e-6,
                inductance=6e-4,
                connected_muscles=["deltoid", "biceps", "triceps"],
                voltage_threshold=2.5,
                max_current=0.02
            ),
            "femur_right": BoneRigLocation(
                bone_name="femur_right",
                position=np.array([0.15, 0.8, 0.0]),
                resistance=500.0,
                capacitance=2e-6,
                inductance=5e-4,
                connected_muscles=["quadriceps", "hamstrings"],
                voltage_threshold=3.0,
                max_current=0.025
            ),
            "femur_left": BoneRigLocation(
                bone_name="femur_left",
                position=np.array([-0.15, 0.8, 0.0]),
                resistance=500.0,
                capacitance=2e-6,
                inductance=5e-4,
                connected_muscles=["quadriceps", "hamstrings"],
                voltage_threshold=3.0,
                max_current=0.025
            )
        }
        
        self.bone_rig_locations.update(bone_configs)
    
    def _initialize_nm_actuators(self):
        """Initialize nanomachine force actuators"""
        actuator_configs = {
            "neck_flexor": NMForceActuator(
                actuator_id="neck_flexor",
                location="cervical_vertebrae",
                max_force=50.0,
                viscosity=0.7,
                elasticity=0.8,
                response_time=0.05
            ),
            "neck_extensor": NMForceActuator(
                actuator_id="neck_extensor",
                location="cervical_vertebrae",
                max_force=60.0,
                viscosity=0.8,
                elasticity=0.7,
                response_time=0.06
            ),
            "head_rotator_left": NMForceActuator(
                actuator_id="head_rotator_left",
                location="skull",
                max_force=30.0,
                viscosity=0.6,
                elasticity=0.9,
                response_time=0.04
            ),
            "head_rotator_right": NMForceActuator(
                actuator_id="head_rotator_right",
                location="skull",
                max_force=30.0,
                viscosity=0.6,
                elasticity=0.9,
                response_time=0.04
            ),
            "arm_flexor_right": NMForceActuator(
                actuator_id="arm_flexor_right",
                location="humerus_right",
                max_force=80.0,
                viscosity=0.75,
                elasticity=0.65,
                response_time=0.08
            ),
            "arm_flexor_left": NMForceActuator(
                actuator_id="arm_flexor_left",
                location="humerus_left",
                max_force=80.0,
                viscosity=0.75,
                elasticity=0.65,
                response_time=0.08
            ),
            "leg_extensor_right": NMForceActuator(
                actuator_id="leg_extensor_right",
                location="femur_right",
                max_force=120.0,
                viscosity=0.85,
                elasticity=0.6,
                response_time=0.1
            ),
            "leg_extensor_left": NMForceActuator(
                actuator_id="leg_extensor_left",
                location="femur_left",
                max_force=120.0,
                viscosity=0.85,
                elasticity=0.6,
                response_time=0.1
            )
        }
        
        self.nm_actuators.update(actuator_configs)
    
    def route_voltage_signal(self, signal: VoltageSignal) -> bool:
        """Route voltage signal through sensory logic to bone rig location"""
        if signal.target_bone not in self.bone_rig_locations:
            return False
        
        bone_location = self.bone_rig_locations[signal.target_bone]
        
        # Check if voltage meets threshold
        if signal.voltage < bone_location.voltage_threshold:
            return False
        
        # Check current limit
        if signal.current > bone_location.max_current:
            signal.current = bone_location.max_current
        
        # Add to active signals
        self.voltage_signals.append(signal)
        self.active_voltages[signal.target_bone] = signal.voltage
        
        # Route to connected actuators
        self._route_to_actuators(signal, bone_location)
        
        return True
    
    def _route_to_actuators(self, signal: VoltageSignal, bone_location: BoneRigLocation):
        """Route voltage signal to connected NM actuators"""
        for muscle_name in bone_location.connected_muscles:
            # Find actuators connected to this muscle/bone
            for actuator_id, actuator in self.nm_actuators.items():
                if actuator.location == bone_location.bone_name:
                    # Apply voltage-based force actuation
                    self._apply_nm_force(actuator, signal)
    
    def _apply_nm_force(self, actuator: NMForceActuator, signal: VoltageSignal):
        """Apply force using nanomachine actuator with gel-like properties"""
        # Calculate force based on voltage and actuator properties
        voltage_factor = signal.voltage / 5.0  # Normalize to 5V reference
        current_factor = signal.current / 0.02  # Normalize to 20mA reference
        
        # Gel-like force response (non-linear, viscous)
        base_force = actuator.max_force * voltage_factor * current_factor
        
        # Apply viscosity damping
        viscous_damping = 1.0 - (actuator.viscosity * 0.3)
        damped_force = base_force * viscous_damping
        
        # Apply elasticity (spring-like behavior)
        elastic_factor = 1.0 + (actuator.elasticity * 0.2)
        final_force = damped_force * elastic_factor
        
        # Update actuator force with response time consideration
        force_delta = (final_force - actuator.current_force) * actuator.response_time
        actuator.current_force += force_delta
        
        # Clamp to maximum force
        actuator.current_force = min(actuator.current_force, actuator.max_force)
        
        # Update force state
        if actuator.current_force > actuator.hold_force_threshold:
            if actuator.force_state == ForceState.RELEASING:
                actuator.force_state = ForceState.APPLYING
            elif actuator.force_state == ForceState.APPLYING:
                actuator.force_state = ForceState.HOLDING
        else:
            actuator.force_state = ForceState.RELEASING
    
    def maintain_nm_force(self, actuator_id: str, target_force: float, 
                         hold_duration: float) -> bool:
        """Maintain nanomachine force with hold/release logic"""
        if actuator_id not in self.nm_actuators:
            return False
        
        actuator = self.nm_actuators[actuator_id]
        
        # Apply force
        actuator.current_force = min(target_force, actuator.max_force)
        actuator.force_state = ForceState.HOLDING
        
        # Schedule release after hold duration
        asyncio.create_task(self._schedule_force_release(actuator_id, hold_duration))
        
        return True
    
    async def _schedule_force_release(self, actuator_id: str, delay: float):
        """Schedule force release after specified duration"""
        await asyncio.sleep(delay)
        
        if actuator_id in self.nm_actuators:
            actuator = self.nm_actuators[actuator_id]
            actuator.force_state = ForceState.RELEASING
            
            # Gradual force release
            while actuator.current_force > 0.01:
                actuator.current_force *= actuator.release_rate
                await asyncio.sleep(0.1)
            
            actuator.current_force = 0.0
            actuator.force_state = ForceState.RELEASING
    
    def add_lidar_dots(self, dots: List[LiDARDot]):
        """Add LiDAR dots with weight values for mesh mapping"""
        self.lidar_dots.extend(dots)
        
        # Apply weight values to mesh (if mesh system available)
        self._apply_mesh_weights(dots)
    
    def _apply_mesh_weights(self, dots: List[LiDARDot]):
        """Apply weight values from LiDAR dots to mesh vertices"""
        for dot in dots:
            for vertex_idx in dot.mesh_vertex_indices:
                # This would integrate with the mesh system
                # For now, we'll store the weight information
                weight_info = {
                    "vertex_index": vertex_idx,
                    "weight_value": dot.weight_value,
                    "position": dot.position,
                    "intensity": dot.intensity,
                    "confidence": dot.confidence
                }
                # Store for mesh system integration
    
    def process_sensory_input(self, sensory_data: Dict[str, float]) -> List[VoltageSignal]:
        """Process sensory input and generate voltage signals"""
        generated_signals = []
        
        for sensor_id, sensor_value in sensory_data.items():
            # Map sensory input to bone locations
            target_bone = self._map_sensor_to_bone(sensor_id)
            if not target_bone:
                continue
            
            # Convert sensory value to voltage and current
            voltage = self._sensor_to_voltage(sensor_value)
            current = self._sensor_to_current(sensor_value)
            
            # Create voltage signal
            signal = VoltageSignal(
                source_id=sensor_id,
                target_bone=target_bone,
                voltage=voltage,
                current=current,
                frequency=50.0,  # 50Hz base frequency
                phase=0.0,
                route_type=VoltageRoute.SENSORY_TO_BONE,
                priority=self._calculate_signal_priority(sensor_value)
            )
            
            generated_signals.append(signal)
        
        return generated_signals
    
    def _map_sensor_to_bone(self, sensor_id: str) -> Optional[str]:
        """Map sensor ID to target bone location"""
        bone_mapping = {
            "head_sensor": "skull",
            "neck_sensor": "cervical_vertebrae",
            "right_arm_sensor": "humerus_right",
            "left_arm_sensor": "humerus_left",
            "right_leg_sensor": "femur_right",
            "left_leg_sensor": "femur_left"
        }
        
        return bone_mapping.get(sensor_id)
    
    def _sensor_to_voltage(self, sensor_value: float) -> float:
        """Convert sensor value to voltage"""
        # Normalize sensor value (0-1) to voltage range (0-5V)
        return sensor_value * 5.0
    
    def _sensor_to_current(self, sensor_value: float) -> float:
        """Convert sensor value to current"""
        # Normalize sensor value (0-1) to current range (0-20mA)
        return sensor_value * 0.02
    
    def _calculate_signal_priority(self, sensor_value: float) -> int:
        """Calculate signal priority based on sensor value"""
        if sensor_value > 0.8:
            return 10  # High priority
        elif sensor_value > 0.5:
            return 7   # Medium priority
        elif sensor_value > 0.2:
            return 4   # Low priority
        else:
            return 1   # Minimal priority
    
    def update_actuation(self, dt: float):
        """Update all actuation systems"""
        current_time = time.time()
        
        # Update voltage signals
        self.voltage_signals = [
            signal for signal in self.voltage_signals 
            if current_time - signal.timestamp < 1.0  # Remove signals older than 1 second
        ]
        
        # Update NM actuators
        for actuator in self.nm_actuators.values():
            if actuator.force_state == ForceState.RELEASING:
                # Gradual force release
                actuator.current_force *= (1.0 - actuator.release_rate * dt)
                if actuator.current_force < 0.01:
                    actuator.current_force = 0.0
                    actuator.force_state = ForceState.RELEASING
        
        # Update LiDAR dots (remove old ones)
        self.lidar_dots = [
            dot for dot in self.lidar_dots
            if current_time - dot.timestamp < 5.0  # Keep dots for 5 seconds
        ]
        
        self.last_update_time = current_time
    
    def get_actuation_status(self) -> Dict:
        """Get current actuation system status"""
        return {
            "active_voltage_signals": len(self.voltage_signals),
            "active_bone_locations": len(self.active_voltages),
            "nm_actuators_active": len([a for a in self.nm_actuators.values() if a.current_force > 0.1]),
            "total_force_applied": sum(a.current_force for a in self.nm_actuators.values()),
            "lidar_dots_count": len(self.lidar_dots),
            "force_maintenance_active": self.force_maintenance_active
        }
    
    def execute_neck_movement(self, flexion_angle: float, rotation_angle: float) -> bool:
        """Execute neck movement with NM actuation"""
        # Apply neck flexion/extension
        if abs(flexion_angle) > 1.0:
            if flexion_angle > 0:
                # Neck flexion
                self.maintain_nm_force("neck_flexor", abs(flexion_angle) * 2.0, 0.5)
            else:
                # Neck extension
                self.maintain_nm_force("neck_extensor", abs(flexion_angle) * 2.0, 0.5)
        
        # Apply head rotation
        if abs(rotation_angle) > 1.0:
            if rotation_angle > 0:
                # Left rotation
                self.maintain_nm_force("head_rotator_left", abs(rotation_angle) * 1.5, 0.3)
            else:
                # Right rotation
                self.maintain_nm_force("head_rotator_right", abs(rotation_angle) * 1.5, 0.3)
        
        return True
    
    def execute_limb_actuation(self, limb: str, movement_type: str, intensity: float) -> bool:
        """Execute limb actuation with NM motion"""
        actuator_mapping = {
            ("right", "flex"): "arm_flexor_right",
            ("left", "flex"): "arm_flexor_left",
            ("right", "extend"): "arm_flexor_right",  # Same actuator, different control
            ("left", "extend"): "arm_flexor_left",
            ("right", "kick"): "leg_extensor_right",
            ("left", "kick"): "leg_extensor_left"
        }
        
        actuator_key = (limb, movement_type)
        if actuator_key not in actuator_mapping:
            return False
        
        actuator_id = actuator_mapping[actuator_key]
        target_force = intensity * 100.0  # Scale intensity to force
        
        return self.maintain_nm_force(actuator_id, target_force, 0.8)


def create_voltage_routing_system(motor_controller: Optional[MotorController] = None) -> VoltageRoutingSystem:
    """Create voltage routing system for advanced actuation"""
    return VoltageRoutingSystem(motor_controller)
