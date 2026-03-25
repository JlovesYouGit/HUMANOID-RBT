#!/usr/bin/env python3
"""
Arms/Legs Lower Areas Actuation System with NM Motion Integration

This system provides advanced control over arm and leg movements with
nanomachine-based force maintenance and voltage routing integration.
"""

import numpy as np
import asyncio
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum
import time
from models.joint_system import Joint, MovementType
from actuation.voltage_routing import VoltageRoutingSystem, VoltageSignal, VoltageRoute
from actuation.pseudo_muscle_system import PseudoMuscleSystem, MuscleState


class LimbType(Enum):
    """Types of limbs"""
    RIGHT_ARM = "right_arm"
    LEFT_ARM = "left_arm"
    RIGHT_LEG = "right_leg"
    LEFT_LEG = "left_leg"


class LimbMovementType(Enum):
    """Types of limb movements"""
    FLEXION = "flexion"           # Bending joint
    EXTENSION = "extension"       # Straightening joint
    ABDUCTION = "abduction"       # Moving away from body
    ADDUCTION = "adduction"       # Moving toward body
    ROTATION = "rotation"         # Rotating limb
    CIRCUMDUCTION = "circumduction"  # Circular movement


class LowerAreaType(Enum):
    """Lower areas of limbs"""
    FOREARM = "forearm"
    HAND = "hand"
    SHIN = "shin"
    FOOT = "foot"
    ANKLE = "ankle"
    WRIST = "wrist"


@dataclass
class LimbActuatorConfig:
    """Configuration for limb actuator"""
    actuator_id: str
    limb_type: LimbType
    movement_type: LimbMovementType
    primary_muscles: List[str]
    secondary_muscles: List[str]
    target_bone: str
    max_angle: float  # degrees
    max_torque: float  # Nm
    voltage_requirement: float  # volts
    current_requirement: float  # amps
    response_time: float  # seconds
    nm_force_multiplier: float = 1.0


@dataclass
class LowerAreaConfig:
    """Configuration for lower limb areas"""
    area_id: str
    area_type: LowerAreaType
    limb_type: LimbType
    connected_joints: List[str]
    muscle_groups: List[str]
    sensitivity_level: float  # 0-1
    fine_motor_control: bool
    nm_density: float  # nanomachines per cm³


@dataclass
class LimbMovementState:
    """Current state of limb movement"""
    current_angles: Dict[str, float] = field(default_factory=dict)
    target_angles: Dict[str, float] = field(default_factory=dict)
    current_velocities: Dict[str, float] = field(default_factory=dict)
    active_actuators: List[str] = field(default_factory=list)
    nm_force_distribution: Dict[str, float] = field(default_factory=dict)
    is_moving: bool = False
    movement_start_time: float = 0.0
    fatigue_levels: Dict[str, float] = field(default_factory=dict)


class LimbActuationSystem:
    """Advanced limb actuation system with NM motion integration"""
    
    def __init__(self, voltage_routing: VoltageRoutingSystem, 
                 muscle_system: PseudoMuscleSystem):
        self.voltage_routing = voltage_routing
        self.muscle_system = muscle_system
        
        # Limb states
        self.limb_states: Dict[LimbType, LimbMovementState] = {}
        
        # Actuator and area configurations
        self.limb_actuators: Dict[str, LimbActuatorConfig] = {}
        self.lower_areas: Dict[str, LowerAreaConfig] = {}
        
        # Control parameters
        self.movement_smoothing_factor: float = 0.85
        self.max_angular_acceleration: float = 240.0  # degrees/second²
        self.nm_force_decay_rate: float = 0.98  # per second
        self.fine_motor_gain: float = 1.5
        self.cooldown_period: float = 0.2  # seconds between movements
        
        # Initialize configurations
        self._initialize_limb_states()
        self._initialize_limb_actuators()
        self._initialize_lower_areas()
    
    def _initialize_limb_states(self):
        """Initialize limb movement states"""
        for limb_type in LimbType:
            self.limb_states[limb_type] = LimbMovementState()
    
    def _initialize_limb_actuators(self):
        """Initialize limb actuator configurations"""
        # Right arm actuators
        right_arm_actuators = {
            "right_shoulder_flexor": LimbActuatorConfig(
                actuator_id="right_shoulder_flexor",
                limb_type=LimbType.RIGHT_ARM,
                movement_type=LimbMovementType.FLEXION,
                primary_muscles=["deltoid_anterior", "pectoralis_major_clavicular"],
                secondary_muscles=["coracobrachialis", "biceps_brachii"],
                target_bone="humerus_right",
                max_angle=180.0,
                max_torque=50.0,
                voltage_requirement=5.0,
                current_requirement=0.025,
                response_time=0.15,
                nm_force_multiplier=1.2
            ),
            "right_elbow_flexor": LimbActuatorConfig(
                actuator_id="right_elbow_flexor",
                limb_type=LimbType.RIGHT_ARM,
                movement_type=LimbMovementType.FLEXION,
                primary_muscles=["biceps_brachii", "brachialis"],
                secondary_muscles=["brachioradialis", "pronator_teres"],
                target_bone="radius_right",
                max_angle=145.0,
                max_torque=30.0,
                voltage_requirement=4.0,
                current_requirement=0.020,
                response_time=0.1,
                nm_force_multiplier=1.3
            ),
            "right_wrist_flexor": LimbActuatorConfig(
                actuator_id="right_wrist_flexor",
                limb_type=LimbType.RIGHT_ARM,
                movement_type=LimbMovementType.FLEXION,
                primary_muscles=["flexor_carpi_radialis", "flexor_carpi_ulnaris"],
                secondary_muscles=["palmaris_longus", "flexor_digitorum"],
                target_bone="carpals_right",
                max_angle=80.0,
                max_torque=8.0,
                voltage_requirement=2.5,
                current_requirement=0.010,
                response_time=0.05,
                nm_force_multiplier=1.5
            ),
            "right_finger_flexor": LimbActuatorConfig(
                actuator_id="right_finger_flexor",
                limb_type=LimbType.RIGHT_ARM,
                movement_type=LimbMovementType.FLEXION,
                primary_muscles=["flexor_digitorum_superficialis", "flexor_digitorum_profundus"],
                secondary_muscles=["lumbricals", "interossei"],
                target_bone="phalanges_right",
                max_angle=90.0,
                max_torque=3.0,
                voltage_requirement=1.8,
                current_requirement=0.008,
                response_time=0.03,
                nm_force_multiplier=2.0
            )
        }
        
        # Left arm actuators (mirror of right)
        left_arm_actuators = {}
        for actuator_id, config in right_arm_actuators.items():
            left_id = actuator_id.replace("right", "left")
            left_config = LimbActuatorConfig(
                actuator_id=left_id,
                limb_type=LimbType.LEFT_ARM,
                movement_type=config.movement_type,
                primary_muscles=[m.replace("right", "left") for m in config.primary_muscles],
                secondary_muscles=[m.replace("right", "left") for m in config.secondary_muscles],
                target_bone=config.target_bone.replace("right", "left"),
                max_angle=config.max_angle,
                max_torque=config.max_torque,
                voltage_requirement=config.voltage_requirement,
                current_requirement=config.current_requirement,
                response_time=config.response_time,
                nm_force_multiplier=config.nm_force_multiplier
            )
            left_arm_actuators[left_id] = left_config
        
        # Right leg actuators
        right_leg_actuators = {
            "right_hip_flexor": LimbActuatorConfig(
                actuator_id="right_hip_flexor",
                limb_type=LimbType.RIGHT_LEG,
                movement_type=LimbMovementType.FLEXION,
                primary_muscles=["iliopsoas", "rectus_femoris"],
                secondary_muscles=["sartorius", "tensor_fasciae_latae"],
                target_bone="femur_right",
                max_angle=120.0,
                max_torque=150.0,
                voltage_requirement=6.0,
                current_requirement=0.035,
                response_time=0.2,
                nm_force_multiplier=1.1
            ),
            "right_knee_flexor": LimbActuatorConfig(
                actuator_id="right_knee_flexor",
                limb_type=LimbType.RIGHT_LEG,
                movement_type=LimbMovementType.FLEXION,
                primary_muscles=["hamstrings", "gastrocnemius"],
                secondary_muscles=["popliteus", "soleus"],
                target_bone="tibia_right",
                max_angle=135.0,
                max_torque=80.0,
                voltage_requirement=5.0,
                current_requirement=0.030,
                response_time=0.15,
                nm_force_multiplier=1.2
            ),
            "right_ankle_flexor": LimbActuatorConfig(
                actuator_id="right_ankle_flexor",
                limb_type=LimbType.RIGHT_LEG,
                movement_type=LimbMovementType.FLEXION,
                primary_muscles=["tibialis_anterior", "extensor_digitorum"],
                secondary_muscles=["peroneus_longus", "peroneus_brevis"],
                target_bone="metatarsals_right",
                max_angle=45.0,
                max_torque=20.0,
                voltage_requirement=3.0,
                current_requirement=0.015,
                response_time=0.08,
                nm_force_multiplier=1.4
            )
        }
        
        # Left leg actuators (mirror of right)
        left_leg_actuators = {}
        for actuator_id, config in right_leg_actuators.items():
            left_id = actuator_id.replace("right", "left")
            left_config = LimbActuatorConfig(
                actuator_id=left_id,
                limb_type=LimbType.LEFT_LEG,
                movement_type=config.movement_type,
                primary_muscles=[m.replace("right", "left") for m in config.primary_muscles],
                secondary_muscles=[m.replace("right", "left") for m in config.secondary_muscles],
                target_bone=config.target_bone.replace("right", "left"),
                max_angle=config.max_angle,
                max_torque=config.max_torque,
                voltage_requirement=config.voltage_requirement,
                current_requirement=config.current_requirement,
                response_time=config.response_time,
                nm_force_multiplier=config.nm_force_multiplier
            )
            left_leg_actuators[left_id] = left_config
        
        # Combine all actuators
        self.limb_actuators.update(right_arm_actuators)
        self.limb_actuators.update(left_arm_actuators)
        self.limb_actuators.update(right_leg_actuators)
        self.limb_actuators.update(left_leg_actuators)
    
    def _initialize_lower_areas(self):
        """Initialize lower area configurations"""
        # Arm lower areas
        arm_areas = {
            "right_forearm": LowerAreaConfig(
                area_id="right_forearm",
                area_type=LowerAreaType.FOREARM,
                limb_type=LimbType.RIGHT_ARM,
                connected_joints=["elbow", "wrist"],
                muscle_groups=["flexor_forearm", "extensor_forearm"],
                sensitivity_level=0.7,
                fine_motor_control=True,
                nm_density=1500.0
            ),
            "right_hand": LowerAreaConfig(
                area_id="right_hand",
                area_type=LowerAreaType.HAND,
                limb_type=LimbType.RIGHT_ARM,
                connected_joints=["wrist", "fingers"],
                muscle_groups=["thenar", "hypothenar", "interossei"],
                sensitivity_level=0.9,
                fine_motor_control=True,
                nm_density=2000.0
            ),
            "right_wrist": LowerAreaConfig(
                area_id="right_wrist",
                area_type=LowerAreaType.WRIST,
                limb_type=LimbType.RIGHT_ARM,
                connected_joints=["wrist"],
                muscle_groups=["flexor_wrist", "extensor_wrist"],
                sensitivity_level=0.8,
                fine_motor_control=True,
                nm_density=1800.0
            ),
            "left_forearm": LowerAreaConfig(
                area_id="left_forearm",
                area_type=LowerAreaType.FOREARM,
                limb_type=LimbType.LEFT_ARM,
                connected_joints=["elbow", "wrist"],
                muscle_groups=["flexor_forearm", "extensor_forearm"],
                sensitivity_level=0.7,
                fine_motor_control=True,
                nm_density=1500.0
            ),
            "left_hand": LowerAreaConfig(
                area_id="left_hand",
                area_type=LowerAreaType.HAND,
                limb_type=LimbType.LEFT_ARM,
                connected_joints=["wrist", "fingers"],
                muscle_groups=["thenar", "hypothenar", "interossei"],
                sensitivity_level=0.9,
                fine_motor_control=True,
                nm_density=2000.0
            ),
            "left_wrist": LowerAreaConfig(
                area_id="left_wrist",
                area_type=LowerAreaType.WRIST,
                limb_type=LimbType.LEFT_ARM,
                connected_joints=["wrist"],
                muscle_groups=["flexor_wrist", "extensor_wrist"],
                sensitivity_level=0.8,
                fine_motor_control=True,
                nm_density=1800.0
            )
        }
        
        # Leg lower areas
        leg_areas = {
            "right_shin": LowerAreaConfig(
                area_id="right_shin",
                area_type=LowerAreaType.SHIN,
                limb_type=LimbType.RIGHT_LEG,
                connected_joints=["knee", "ankle"],
                muscle_groups=["tibialis_anterior", "gastrocnemius"],
                sensitivity_level=0.6,
                fine_motor_control=False,
                nm_density=1200.0
            ),
            "right_foot": LowerAreaConfig(
                area_id="right_foot",
                area_type=LowerAreaType.FOOT,
                limb_type=LimbType.RIGHT_LEG,
                connected_joints=["ankle", "toes"],
                muscle_groups=["intrinsic_foot", "plantar"],
                sensitivity_level=0.8,
                fine_motor_control=True,
                nm_density=1600.0
            ),
            "right_ankle": LowerAreaConfig(
                area_id="right_ankle",
                area_type=LowerAreaType.ANKLE,
                limb_type=LimbType.RIGHT_LEG,
                connected_joints=["ankle"],
                muscle_groups=["peroneal", "tibial"],
                sensitivity_level=0.7,
                fine_motor_control=False,
                nm_density=1400.0
            ),
            "left_shin": LowerAreaConfig(
                area_id="left_shin",
                area_type=LowerAreaType.SHIN,
                limb_type=LimbType.LEFT_LEG,
                connected_joints=["knee", "ankle"],
                muscle_groups=["tibialis_anterior", "gastrocnemius"],
                sensitivity_level=0.6,
                fine_motor_control=False,
                nm_density=1200.0
            ),
            "left_foot": LowerAreaConfig(
                area_id="left_foot",
                area_type=LowerAreaType.FOOT,
                limb_type=LimbType.LEFT_LEG,
                connected_joints=["ankle", "toes"],
                muscle_groups=["intrinsic_foot", "plantar"],
                sensitivity_level=0.8,
                fine_motor_control=True,
                nm_density=1600.0
            ),
            "left_ankle": LowerAreaConfig(
                area_id="left_ankle",
                area_type=LowerAreaType.ANKLE,
                limb_type=LimbType.LEFT_LEG,
                connected_joints=["ankle"],
                muscle_groups=["peroneal", "tibial"],
                sensitivity_level=0.7,
                fine_motor_control=False,
                nm_density=1400.0
            )
        }
        
        self.lower_areas.update(arm_areas)
        self.lower_areas.update(leg_areas)
    
    async def execute_limb_movement(self, limb_type: LimbType, 
                                  movement_type: LimbMovementType,
                                  target_angle: float, duration: float = 1.0) -> bool:
        """Execute limb movement with NM force integration"""
        # Find appropriate actuators
        actuators = self._find_actuators_for_limb_movement(limb_type, movement_type)
        if not actuators:
            return False
        
        # Get limb state
        limb_state = self.limb_states[limb_type]
        
        # Check cooldown period
        if time.time() - limb_state.movement_start_time < self.cooldown_period:
            return False
        
        # Calculate movement parameters
        movement_velocity = abs(target_angle) / duration
        
        # Apply fine motor control gain for sensitive areas
        if self._is_fine_motor_movement(limb_type, movement_type):
            target_angle *= self.fine_motor_gain
        
        # Clamp to limits
        for actuator in actuators:
            if abs(target_angle) > actuator.max_angle:
                target_angle = np.sign(target_angle) * actuator.max_angle
            if movement_velocity > actuator.max_torque / actuator.response_time:
                movement_velocity = actuator.max_torque / actuator.response_time
        
        # Set target in state
        self._set_limb_movement_target(limb_type, movement_type, target_angle)
        
        # Execute movement through multiple systems
        await self._execute_voltage_actuation(actuators, target_angle, duration)
        await self._apply_nm_force_distribution(actuators, target_angle, duration)
        await self._apply_muscle_activation(actuators, target_angle, duration)
        
        # Update movement state
        limb_state.is_moving = True
        limb_state.movement_start_time = time.time()
        limb_state.active_actuators = [a.actuator_id for a in actuators]
        
        return True
    
    def _find_actuators_for_limb_movement(self, limb_type: LimbType, 
                                       movement_type: LimbMovementType) -> List[LimbActuatorConfig]:
        """Find actuators for specific limb movement"""
        actuators = []
        
        for actuator in self.limb_actuators.values():
            if actuator.limb_type == limb_type and actuator.movement_type == movement_type:
                actuators.append(actuator)
        
        return actuators
    
    def _is_fine_motor_movement(self, limb_type: LimbType, 
                              movement_type: LimbMovementType) -> bool:
        """Check if movement requires fine motor control"""
        if limb_type in [LimbType.RIGHT_ARM, LimbType.LEFT_ARM]:
            # Arm movements, especially wrist and finger, require fine control
            return movement_type in [LimbMovementType.FLEXION, LimbMovementType.ROTATION]
        
        return False
    
    def _set_limb_movement_target(self, limb_type: LimbType, 
                                movement_type: LimbMovementType, target_angle: float):
        """Set movement target in limb state"""
        limb_state = self.limb_states[limb_type]
        movement_key = f"{movement_type.value}"
        
        limb_state.target_angles[movement_key] = target_angle
        if movement_key not in limb_state.current_angles:
            limb_state.current_angles[movement_key] = 0.0
        if movement_key not in limb_state.current_velocities:
            limb_state.current_velocities[movement_key] = 0.0
    
    async def _execute_voltage_actuation(self, actuators: List[LimbActuatorConfig],
                                       target_angle: float, duration: float):
        """Execute movement through voltage routing system"""
        for actuator in actuators:
            # Calculate voltage and current requirements
            voltage_factor = abs(target_angle) / actuator.max_angle
            current_factor = abs(target_angle) / actuator.max_angle
            
            voltage = actuator.voltage_requirement * voltage_factor
            current = actuator.current_requirement * current_factor
            
            # Apply NM force multiplier
            voltage *= actuator.nm_force_multiplier
            
            # Create voltage signal
            signal = VoltageSignal(
                source_id=f"limb_controller_{actuator.actuator_id}",
                target_bone=actuator.target_bone,
                voltage=voltage,
                current=current,
                frequency=50.0,
                phase=0.0,
                route_type=VoltageRoute.BONE_TO_MUSCLE,
                priority=7  # High priority for limb movements
            )
            
            # Route voltage signal
            self.voltage_routing.route_voltage_signal(signal)
    
    async def _apply_nm_force_distribution(self, actuators: List[LimbActuatorConfig],
                                         target_angle: float, duration: float):
        """Apply NM force distribution for smooth movement"""
        for actuator in actuators:
            # Calculate force distribution based on NM density
            force_magnitude = abs(target_angle) * actuator.nm_force_multiplier * 10.0
            
            # Get lower area for this actuator
            lower_area = self._get_lower_area_for_actuator(actuator)
            if lower_area:
                # Apply NM force with density consideration
                density_factor = lower_area.nm_density / 1000.0  # Normalize to 1000
                adjusted_force = force_magnitude * density_factor
                
                # Apply fine motor control adjustment
                if lower_area.fine_motor_control:
                    adjusted_force *= self.fine_motor_gain
                
                # Maintain NM force
                self.voltage_routing.maintain_nm_force(
                    actuator.actuator_id, adjusted_force, duration
                )
                
                # Store force distribution
                limb_state = self.limb_states[actuator.limb_type]
                limb_state.nm_force_distribution[actuator.actuator_id] = adjusted_force
    
    def _get_lower_area_for_actuator(self, actuator: LimbActuatorConfig) -> Optional[LowerAreaConfig]:
        """Get lower area configuration for actuator"""
        # Map actuator to lower area based on limb and bone
        limb_prefix = actuator.limb_type.value
        bone_mapping = {
            "radius_right": "right_forearm",
            "radius_left": "left_forearm",
            "carpals_right": "right_wrist",
            "carpals_left": "left_wrist",
            "phalanges_right": "right_hand",
            "phalanges_left": "left_hand",
            "tibia_right": "right_shin",
            "tibia_left": "left_shin",
            "metatarsals_right": "right_foot",
            "metatarsals_left": "left_foot"
        }
        
        area_id = bone_mapping.get(actuator.target_bone)
        return self.lower_areas.get(area_id) if area_id else None
    
    async def _apply_muscle_activation(self, actuators: List[LimbActuatorConfig],
                                     target_angle: float, duration: float):
        """Apply muscle system activation for movement"""
        for actuator in actuators:
            # Calculate activation level
            activation_level = abs(target_angle) / actuator.max_angle
            
            # Get lower area for sensitivity adjustment
            lower_area = self._get_lower_area_for_actuator(actuator)
            if lower_area:
                activation_level *= lower_area.sensitivity_level
            
            # Activate primary muscles
            for muscle_name in actuator.primary_muscles:
                self.muscle_system.activate_muscle_group(muscle_name, activation_level)
            
            # Activate secondary muscles with lower activation
            secondary_activation = activation_level * 0.6
            for muscle_name in actuator.secondary_muscles:
                self.muscle_system.activate_muscle_group(muscle_name, secondary_activation)
            
            # Schedule relaxation
            asyncio.create_task(self._schedule_muscle_relaxation(
                actuator.primary_muscles + actuator.secondary_muscles,
                duration
            ))
    
    async def _schedule_muscle_relaxation(self, muscle_names: List[str], delay: float):
        """Schedule muscle relaxation after movement"""
        await asyncio.sleep(delay)
        
        for muscle_name in muscle_names:
            self.muscle_system.apply_muscle_relaxation(muscle_name, 0.5)
    
    async def execute_complex_limb_sequence(self, limb_type: LimbType,
                                          movement_sequence: List[Dict]) -> bool:
        """Execute complex limb movement sequence"""
        for movement in movement_sequence:
            movement_type_str = movement.get("type")
            target_angle = movement.get("angle", 0.0)
            duration = movement.get("duration", 1.0)
            delay = movement.get("delay", 0.0)
            
            # Convert string to enum
            try:
                movement_type = LimbMovementType(movement_type_str)
            except ValueError:
                continue
            
            # Wait for delay
            if delay > 0:
                await asyncio.sleep(delay)
            
            # Execute movement
            success = await self.execute_limb_movement(limb_type, movement_type, target_angle, duration)
            if not success:
                return False
        
        return True
    
    def execute_gesture(self, gesture_name: str) -> bool:
        """Execute predefined gesture"""
        gestures = {
            "wave_right": [
                {"type": "flexion", "angle": 45.0, "duration": 0.5},
                {"type": "extension", "angle": -45.0, "duration": 0.5},
                {"type": "flexion", "angle": 30.0, "duration": 0.3},
                {"type": "extension", "angle": -30.0, "duration": 0.3}
            ],
            "grasp_right": [
                {"type": "flexion", "angle": 60.0, "duration": 0.8},
                {"type": "flexion", "angle": 90.0, "duration": 0.4}  # Finger close
            ],
            "kick_right": [
                {"type": "flexion", "angle": 90.0, "duration": 0.6},
                {"type": "extension", "angle": -90.0, "duration": 0.8}
            ],
            "point_right": [
                {"type": "extension", "angle": -10.0, "duration": 0.3},
                {"type": "flexion", "angle": 45.0, "duration": 0.5}  # Point finger
            ]
        }
        
        if gesture_name not in gestures:
            return False
        
        # Determine limb type from gesture name
        if "right" in gesture_name:
            if "arm" in gesture_name or "wave" in gesture_name or "grasp" in gesture_name or "point" in gesture_name:
                limb_type = LimbType.RIGHT_ARM
            else:
                limb_type = LimbType.RIGHT_LEG
        elif "left" in gesture_name:
            if "arm" in gesture_name or "wave" in gesture_name or "grasp" in gesture_name or "point" in gesture_name:
                limb_type = LimbType.LEFT_ARM
            else:
                limb_type = LimbType.LEFT_LEG
        else:
            return False
        
        # Execute gesture sequence
        asyncio.create_task(self.execute_complex_limb_sequence(limb_type, gestures[gesture_name]))
        
        return True
    
    def update_limb_states(self, dt: float):
        """Update all limb movement states"""
        for limb_type, limb_state in self.limb_states.items():
            # Update movement physics
            self._update_limb_physics(limb_state, dt)
            
            # Update NM force distribution
            self._update_nm_force_distribution(limb_state, dt)
            
            # Check movement completion
            self._check_limb_movement_completion(limb_state)
            
            # Apply fatigue
            self._apply_fatigue_effects(limb_state, dt)
    
    def _update_limb_physics(self, limb_state: LimbMovementState, dt: float):
        """Update limb movement physics"""
        for movement_key, target_angle in limb_state.target_angles.items():
            if movement_key not in limb_state.current_angles:
                continue
            
            current_angle = limb_state.current_angles[movement_key]
            error = target_angle - current_angle
            
            # Calculate acceleration
            acceleration = np.clip(error * 15.0, -self.max_angular_acceleration, self.max_angular_acceleration)
            
            # Update velocity
            if movement_key not in limb_state.current_velocities:
                limb_state.current_velocities[movement_key] = 0.0
            
            limb_state.current_velocities[movement_key] += acceleration * dt
            
            # Apply damping
            limb_state.current_velocities[movement_key] *= self.movement_smoothing_factor
            
            # Update position
            limb_state.current_angles[movement_key] += limb_state.current_velocities[movement_key] * dt
    
    def _update_nm_force_distribution(self, limb_state: LimbMovementState, dt: float):
        """Update NM force distribution"""
        for actuator_id, force in limb_state.nm_force_distribution.items():
            # Apply decay
            limb_state.nm_force_distribution[actuator_id] *= self.nm_force_decay_rate
            
            # Remove very small forces
            if limb_state.nm_force_distribution[actuator_id] < 0.1:
                del limb_state.nm_force_distribution[actuator_id]
    
    def _check_limb_movement_completion(self, limb_state: LimbMovementState):
        """Check if limb movements have completed"""
        tolerance = 3.0  # degrees
        velocity_tolerance = 10.0  # degrees/second
        
        all_completed = True
        
        for movement_key, target_angle in limb_state.target_angles.items():
            if movement_key not in limb_state.current_angles:
                continue
            
            current_angle = limb_state.current_angles[movement_key]
            velocity = limb_state.current_velocities.get(movement_key, 0.0)
            
            if (abs(target_angle - current_angle) > tolerance or 
                abs(velocity) > velocity_tolerance):
                all_completed = False
                break
        
        if all_completed:
            limb_state.is_moving = False
            limb_state.active_actuators.clear()
    
    def _apply_fatigue_effects(self, limb_state: LimbMovementState, dt: float):
        """Apply fatigue effects to limb muscles"""
        for actuator_id in limb_state.active_actuators:
            if actuator_id not in limb_state.fatigue_levels:
                limb_state.fatigue_levels[actuator_id] = 0.0
            
            # Increase fatigue during movement
            limb_state.fatigue_levels[actuator_id] += 0.01 * dt
            limb_state.fatigue_levels[actuator_id] = min(1.0, limb_state.fatigue_levels[actuator_id])
        
        # Recovery during rest
        for actuator_id in limb_state.fatigue_levels:
            if actuator_id not in limb_state.active_actuators:
                limb_state.fatigue_levels[actuator_id] *= 0.99
                if limb_state.fatigue_levels[actuator_id] < 0.01:
                    del limb_state.fatigue_levels[actuator_id]
    
    def get_limb_status(self, limb_type: LimbType) -> Dict:
        """Get current limb status"""
        limb_state = self.limb_states[limb_type]
        
        return {
            "current_angles": limb_state.current_angles.copy(),
            "target_angles": limb_state.target_angles.copy(),
            "current_velocities": limb_state.current_velocities.copy(),
            "is_moving": limb_state.is_moving,
            "active_actuators": limb_state.active_actuators.copy(),
            "nm_force_distribution": limb_state.nm_force_distribution.copy(),
            "fatigue_levels": limb_state.fatigue_levels.copy(),
            "movement_start_time": limb_state.movement_start_time
        }
    
    def get_system_status(self) -> Dict:
        """Get limb actuation system status"""
        status = {
            "actuators_configured": len(self.limb_actuators),
            "lower_areas_configured": len(self.lower_areas),
            "limb_states": {}
        }
        
        for limb_type in LimbType:
            status["limb_states"][limb_type.value] = self.get_limb_status(limb_type)
        
        return status


def create_limb_actuation_system(voltage_routing: VoltageRoutingSystem,
                              muscle_system: PseudoMuscleSystem) -> LimbActuationSystem:
    """Create limb actuation system with NM motion integration"""
    return LimbActuationSystem(voltage_routing, muscle_system)
