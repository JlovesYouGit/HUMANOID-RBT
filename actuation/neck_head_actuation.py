#!/usr/bin/env python3
"""
Neck Movement and Head Rotation Actuation System

This system provides sophisticated control over neck movements and head rotations
using voltage routing, NM force maintenance, and pseudo-model physics.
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


class NeckMovementType(Enum):
    """Types of neck movements"""
    FLEXION = "flexion"           # Chin to chest
    EXTENSION = "extension"       # Look up
    LATERAL_FLEXION = "lateral_flexion"  # Ear to shoulder
    ROTATION = "rotation"         # Turn head left/right
    CIRCUMDUCTION = "circumduction"      # Circular movement


class HeadRotationType(Enum):
    """Types of head rotations"""
    NOD = "nod"                   # Up/down nodding
    SHAKE = "shake"               # Left/right shaking
    TILT = "tilt"                 # Ear to shoulder tilt
    ROLL = "roll"                 # Circular rolling


@dataclass
class NeckActuatorConfig:
    """Configuration for neck actuator"""
    actuator_id: str
    movement_type: NeckMovementType
    primary_muscles: List[str]
    secondary_muscles: List[str]
    max_angle: float  # degrees
    max_velocity: float  # degrees/second
    voltage_requirement: float  # volts
    current_requirement: float  # amps
    response_time: float  # seconds


@dataclass
class HeadRotationConfig:
    """Configuration for head rotation"""
    rotation_id: str
    rotation_type: HeadRotationType
    primary_muscles: List[str]
    secondary_muscles: List[str]
    max_angle: float  # degrees
    angular_velocity: float  # degrees/second
    damping_factor: float
    return_speed: float  # degrees/second for return to neutral


@dataclass
class NeckMovementState:
    """Current state of neck movement"""
    current_flexion: float = 0.0
    current_extension: float = 0.0
    current_lateral_flexion: float = 0.0
    current_rotation: float = 0.0
    target_flexion: float = 0.0
    target_extension: float = 0.0
    target_lateral_flexion: float = 0.0
    target_rotation: float = 0.0
    velocity_flexion: float = 0.0
    velocity_extension: float = 0.0
    velocity_lateral: float = 0.0
    velocity_rotation: float = 0.0
    is_moving: bool = False
    movement_start_time: float = 0.0


class NeckHeadActuationSystem:
    """Advanced neck and head actuation system"""
    
    def __init__(self, voltage_routing: VoltageRoutingSystem, 
                 muscle_system: PseudoMuscleSystem):
        self.voltage_routing = voltage_routing
        self.muscle_system = muscle_system
        
        # Movement state
        self.neck_state = NeckMovementState()
        
        # Actuator configurations
        self.neck_actuators: Dict[str, NeckActuatorConfig] = {}
        self.head_rotations: Dict[str, HeadRotationConfig] = {}
        
        # Control parameters
        self.movement_smoothing_factor: float = 0.8
        self.max_acceleration: float = 180.0  # degrees/second²
        self.neutral_return_threshold: float = 2.0  # degrees
        self.fatigue_compensation: float = 1.2
        
        # Initialize configurations
        self._initialize_neck_actuators()
        self._initialize_head_rotations()
    
    def _initialize_neck_actuators(self):
        """Initialize neck actuator configurations"""
        actuators = {
            "neck_flexor": NeckActuatorConfig(
                actuator_id="neck_flexor",
                movement_type=NeckMovementType.FLEXION,
                primary_muscles=["sternocleidomastoid_anterior", "scalenes_anterior"],
                secondary_muscles=["platysma", "mylohyoid"],
                max_angle=45.0,
                max_velocity=30.0,
                voltage_requirement=3.0,
                current_requirement=0.015,
                response_time=0.2
            ),
            "neck_extensor": NeckActuatorConfig(
                actuator_id="neck_extensor",
                movement_type=NeckMovementType.EXTENSION,
                primary_muscles=["trapezius_superior", "splenius_capitis"],
                secondary_muscles=["semispinalis_capitis", "erector_spinae_cervical"],
                max_angle=55.0,
                max_velocity=25.0,
                voltage_requirement=3.5,
                current_requirement=0.018,
                response_time=0.25
            ),
            "neck_lateral_flexor_left": NeckActuatorConfig(
                actuator_id="neck_lateral_flexor_left",
                movement_type=NeckMovementType.LATERAL_FLEXION,
                primary_muscles=["sternocleidomastoid_left", "scaleneus_medius_left"],
                secondary_muscles=["levator_scapulae_left", "splenius_cervicis_left"],
                max_angle=40.0,
                max_velocity=35.0,
                voltage_requirement=2.8,
                current_requirement=0.012,
                response_time=0.15
            ),
            "neck_lateral_flexor_right": NeckActuatorConfig(
                actuator_id="neck_lateral_flexor_right",
                movement_type=NeckMovementType.LATERAL_FLEXION,
                primary_muscles=["sternocleidomastoid_right", "scaleneus_medius_right"],
                secondary_muscles=["levator_scapulae_right", "splenius_cervicis_right"],
                max_angle=40.0,
                max_velocity=35.0,
                voltage_requirement=2.8,
                current_requirement=0.012,
                response_time=0.15
            ),
            "neck_rotator_left": NeckActuatorConfig(
                actuator_id="neck_rotator_left",
                movement_type=NeckMovementType.ROTATION,
                primary_muscles=["sternocleidomastoid_left", "splenius_capitis_left"],
                secondary_muscles=["obliquus_capitis_inferior_left", "rectus_capitis_posterior_left"],
                max_angle=80.0,
                max_velocity=90.0,
                voltage_requirement=4.0,
                current_requirement=0.020,
                response_time=0.1
            ),
            "neck_rotator_right": NeckActuatorConfig(
                actuator_id="neck_rotator_right",
                movement_type=NeckMovementType.ROTATION,
                primary_muscles=["sternocleidomastoid_right", "splenius_capitis_right"],
                secondary_muscles=["obliquus_capitis_inferior_right", "rectus_capitis_posterior_right"],
                max_angle=80.0,
                max_velocity=90.0,
                voltage_requirement=4.0,
                current_requirement=0.020,
                response_time=0.1
            )
        }
        
        self.neck_actuators.update(actuators)
    
    def _initialize_head_rotations(self):
        """Initialize head rotation configurations"""
        rotations = {
            "head_nod": HeadRotationConfig(
                rotation_id="head_nod",
                rotation_type=HeadRotationType.NOD,
                primary_muscles=["sternocleidomastoid_bilateral", "longus_capitis"],
                secondary_muscles=["rectus_capitis_anterior", "rectus_capitis_lateralis"],
                max_angle=30.0,
                angular_velocity=45.0,
                damping_factor=0.7,
                return_speed=15.0
            ),
            "head_shake": HeadRotationConfig(
                rotation_id="head_shake",
                rotation_type=HeadRotationType.SHAKE,
                primary_muscles=["sternocleidomastoid_asymmetric", "splenius_capitis_asymmetric"],
                secondary_muscles=["obliquus_capitis_superior", "semispinalis_capitis"],
                max_angle=45.0,
                angular_velocity=120.0,
                damping_factor=0.6,
                return_speed=25.0
            ),
            "head_tilt": HeadRotationConfig(
                rotation_id="head_tilt",
                rotation_type=HeadRotationType.TILT,
                primary_muscles=["sternocleidomastoid_unilateral", "scaleneus_posterior"],
                secondary_muscles=["levator_scapulae_unilateral", "splenius_cervicis_unilateral"],
                max_angle=35.0,
                angular_velocity=60.0,
                damping_factor=0.8,
                return_speed=20.0
            ),
            "head_roll": HeadRotationConfig(
                rotation_id="head_roll",
                rotation_type=HeadRotationType.ROLL,
                primary_muscles=["obliquus_capitis_superior", "rectus_capitis_posterior_major"],
                secondary_muscles=["obliquus_capitis_inferior", "semispinalis_capitis_cervical"],
                max_angle=20.0,
                angular_velocity=30.0,
                damping_factor=0.9,
                return_speed=10.0
            )
        }
        
        self.head_rotations.update(rotations)
    
    async def execute_neck_movement(self, movement_type: NeckMovementType, 
                                  target_angle: float, duration: float = 1.0) -> bool:
        """Execute neck movement with voltage routing and NM actuation"""
        # Find appropriate actuator(s)
        actuators = self._find_actuators_for_movement(movement_type)
        if not actuators:
            return False
        
        # Calculate movement parameters
        movement_velocity = abs(target_angle) / duration
        movement_acceleration = movement_velocity / (duration * 0.5)  # Peak at halfway
        
        # Clamp to limits
        for actuator in actuators:
            if abs(target_angle) > actuator.max_angle:
                target_angle = np.sign(target_angle) * actuator.max_angle
            if movement_velocity > actuator.max_velocity:
                movement_velocity = actuator.max_velocity
                duration = abs(target_angle) / movement_velocity
        
        # Set target in state
        self._set_movement_target(movement_type, target_angle)
        
        # Execute movement through voltage routing
        await self._execute_voltage_actuation(actuators, target_angle, duration)
        
        # Apply muscle system activation
        await self._apply_muscle_activation(actuators, target_angle, duration)
        
        # Update movement state
        self.neck_state.is_moving = True
        self.neck_state.movement_start_time = time.time()
        
        return True
    
    def _find_actuators_for_movement(self, movement_type: NeckMovementType) -> List[NeckActuatorConfig]:
        """Find actuators for specific movement type"""
        actuators = []
        
        for actuator in self.neck_actuators.values():
            if actuator.movement_type == movement_type:
                actuators.append(actuator)
            elif movement_type == NeckMovementType.LATERAL_FLEXION:
                # Both left and right for lateral flexion
                if "lateral_flexor" in actuator.actuator_id:
                    actuators.append(actuator)
            elif movement_type == NeckMovementType.ROTATION:
                # Both left and right for rotation
                if "rotator" in actuator.actuator_id:
                    actuators.append(actuator)
        
        return actuators
    
    def _set_movement_target(self, movement_type: NeckMovementType, target_angle: float):
        """Set movement target in neck state"""
        if movement_type == NeckMovementType.FLEXION:
            self.neck_state.target_flexion = target_angle
        elif movement_type == NeckMovementType.EXTENSION:
            self.neck_state.target_extension = target_angle
        elif movement_type == NeckMovementType.LATERAL_FLEXION:
            self.neck_state.target_lateral_flexion = target_angle
        elif movement_type == NeckMovementType.ROTATION:
            self.neck_state.target_rotation = target_angle
    
    async def _execute_voltage_actuation(self, actuators: List[NeckActuatorConfig], 
                                       target_angle: float, duration: float):
        """Execute movement through voltage routing system"""
        for actuator in actuators:
            # Calculate voltage and current requirements
            voltage_factor = abs(target_angle) / actuator.max_angle
            current_factor = abs(target_angle) / actuator.max_angle
            
            voltage = actuator.voltage_requirement * voltage_factor * self.fatigue_compensation
            current = actuator.current_requirement * current_factor * self.fatigue_compensation
            
            # Create voltage signal
            signal = VoltageSignal(
                source_id=f"neck_controller_{actuator.actuator_id}",
                target_bone="cervical_vertebrae" if "neck" in actuator.actuator_id else "skull",
                voltage=voltage,
                current=current,
                frequency=50.0,
                phase=0.0,
                route_type=VoltageRoute.SENSORY_TO_BONE,
                priority=8  # High priority for neck movements
            )
            
            # Route voltage signal
            self.voltage_routing.route_voltage_signal(signal)
            
            # Apply NM force maintenance
            force_magnitude = abs(target_angle) * 2.0  # Scale angle to force
            self.voltage_routing.maintain_nm_force(
                actuator.actuator_id, force_magnitude, duration
            )
    
    async def _apply_muscle_activation(self, actuators: List[NeckActuatorConfig],
                                     target_angle: float, duration: float):
        """Apply muscle system activation for movement"""
        for actuator in actuators:
            # Calculate activation level
            activation_level = abs(target_angle) / actuator.max_angle
            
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
    
    async def execute_head_rotation(self, rotation_type: HeadRotationType,
                                  target_angle: float, duration: float = 0.8) -> bool:
        """Execute head rotation with smooth control"""
        if rotation_type not in [r.rotation_type for r in self.head_rotations.values()]:
            return False
        
        # Find rotation configuration
        rotation_config = None
        for config in self.head_rotations.values():
            if config.rotation_type == rotation_type:
                rotation_config = config
                break
        
        if not rotation_config:
            return False
        
        # Clamp angle to limits
        if abs(target_angle) > rotation_config.max_angle:
            target_angle = np.sign(target_angle) * rotation_config.max_angle
        
        # Calculate angular velocity
        angular_velocity = min(abs(target_angle) / duration, rotation_config.angular_velocity)
        
        # Execute rotation through neck movement system
        if rotation_type == HeadRotationType.NOD:
            await self.execute_neck_movement(NeckMovementType.FLEXION, target_angle, duration)
        elif rotation_type == HeadRotationType.SHAKE:
            await self.execute_neck_movement(NeckMovementType.ROTATION, target_angle, duration)
        elif rotation_type == HeadRotationType.TILT:
            await self.execute_neck_movement(NeckMovementType.LATERAL_FLEXION, target_angle, duration)
        elif rotation_type == HeadRotationType.ROLL:
            # Roll is combination of movements
            await self.execute_neck_movement(NeckMovementType.ROTATION, target_angle * 0.5, duration)
            await self.execute_neck_movement(NeckMovementType.LATERAL_FLEXION, target_angle * 0.3, duration)
        
        return True
    
    async def execute_complex_movement(self, movement_sequence: List[Dict]) -> bool:
        """Execute complex neck/head movement sequence"""
        for movement in movement_sequence:
            movement_type = movement.get("type")
            target_angle = movement.get("angle", 0.0)
            duration = movement.get("duration", 1.0)
            delay = movement.get("delay", 0.0)
            
            # Wait for delay
            if delay > 0:
                await asyncio.sleep(delay)
            
            # Execute movement
            if movement_type in [mt.value for mt in NeckMovementType]:
                neck_movement_type = NeckMovementType(movement_type)
                await self.execute_neck_movement(neck_movement_type, target_angle, duration)
            elif movement_type in [rt.value for rt in HeadRotationType]:
                head_rotation_type = HeadRotationType(movement_type)
                await self.execute_head_rotation(head_rotation_type, target_angle, duration)
        
        return True
    
    def return_to_neutral(self, return_speed: float = 20.0) -> bool:
        """Return neck and head to neutral position"""
        neutral_duration = 1.0
        
        # Check if movement is needed
        needs_movement = (
            abs(self.neck_state.current_flexion) > self.neutral_return_threshold or
            abs(self.neck_state.current_extension) > self.neutral_return_threshold or
            abs(self.neck_state.current_lateral_flexion) > self.neutral_return_threshold or
            abs(self.neck_state.current_rotation) > self.neutral_return_threshold
        )
        
        if not needs_movement:
            return True
        
        # Return all movements to neutral
        asyncio.create_task(self._execute_neutral_return(neutral_duration))
        
        return True
    
    async def _execute_neutral_return(self, duration: float):
        """Execute return to neutral position"""
        # Calculate return movements
        flexion_return = -self.neck_state.current_flexion
        extension_return = -self.neck_state.current_extension
        lateral_return = -self.neck_state.current_lateral_flexion
        rotation_return = -self.neck_state.current_rotation
        
        # Execute return movements
        tasks = []
        
        if abs(flexion_return) > 1.0:
            tasks.append(self.execute_neck_movement(NeckMovementType.FLEXION, flexion_return, duration))
        
        if abs(extension_return) > 1.0:
            tasks.append(self.execute_neck_movement(NeckMovementType.EXTENSION, extension_return, duration))
        
        if abs(lateral_return) > 1.0:
            tasks.append(self.execute_neck_movement(NeckMovementType.LATERAL_FLEXION, lateral_return, duration))
        
        if abs(rotation_return) > 1.0:
            tasks.append(self.execute_neck_movement(NeckMovementType.ROTATION, rotation_return, duration))
        
        # Wait for all movements to complete
        if tasks:
            await asyncio.gather(*tasks)
    
    def update_movement_state(self, dt: float):
        """Update movement state with physics simulation"""
        # Update velocities and positions
        self._update_movement_physics(dt)
        
        # Check movement completion
        self._check_movement_completion()
        
        # Apply damping
        self._apply_movement_damping(dt)
    
    def _update_movement_physics(self, dt: float):
        """Update movement physics"""
        # Flexion/extension
        flexion_error = self.neck_state.target_flexion - self.neck_state.current_flexion
        extension_error = self.neck_state.target_extension - self.neck_state.current_extension
        
        # Update velocities with acceleration limits
        flexion_accel = np.clip(flexion_error * 10.0, -self.max_acceleration, self.max_acceleration)
        extension_accel = np.clip(extension_error * 10.0, -self.max_acceleration, self.max_acceleration)
        
        self.neck_state.velocity_flexion += flexion_accel * dt
        self.neck_state.velocity_extension += extension_accel * dt
        
        # Update positions
        self.neck_state.current_flexion += self.neck_state.velocity_flexion * dt
        self.neck_state.current_extension += self.neck_state.velocity_extension * dt
        
        # Similar updates for lateral flexion and rotation
        lateral_error = self.neck_state.target_lateral_flexion - self.neck_state.current_lateral_flexion
        rotation_error = self.neck_state.target_rotation - self.neck_state.current_rotation
        
        lateral_accel = np.clip(lateral_error * 10.0, -self.max_acceleration, self.max_acceleration)
        rotation_accel = np.clip(rotation_error * 10.0, -self.max_acceleration, self.max_acceleration)
        
        self.neck_state.velocity_lateral += lateral_accel * dt
        self.neck_state.velocity_rotation += rotation_accel * dt
        
        self.neck_state.current_lateral_flexion += self.neck_state.velocity_lateral * dt
        self.neck_state.current_rotation += self.neck_state.velocity_rotation * dt
    
    def _check_movement_completion(self):
        """Check if movements have completed"""
        tolerance = 2.0  # degrees
        velocity_tolerance = 5.0  # degrees/second
        
        completed = (
            abs(self.neck_state.target_flexion - self.neck_state.current_flexion) < tolerance and
            abs(self.neck_state.target_extension - self.neck_state.current_extension) < tolerance and
            abs(self.neck_state.target_lateral_flexion - self.neck_state.current_lateral_flexion) < tolerance and
            abs(self.neck_state.target_rotation - self.neck_state.current_rotation) < tolerance and
            abs(self.neck_state.velocity_flexion) < velocity_tolerance and
            abs(self.neck_state.velocity_extension) < velocity_tolerance and
            abs(self.neck_state.velocity_lateral) < velocity_tolerance and
            abs(self.neck_state.velocity_rotation) < velocity_tolerance
        )
        
        if completed:
            self.neck_state.is_moving = False
    
    def _apply_movement_damping(self, dt: float):
        """Apply damping to movement velocities"""
        damping_factor = 0.95
        
        self.neck_state.velocity_flexion *= damping_factor
        self.neck_state.velocity_extension *= damping_factor
        self.neck_state.velocity_lateral *= damping_factor
        self.neck_state.velocity_rotation *= damping_factor
    
    def get_neck_position(self) -> Dict[str, float]:
        """Get current neck position"""
        return {
            "flexion": self.neck_state.current_flexion,
            "extension": self.neck_state.current_extension,
            "lateral_flexion": self.neck_state.current_lateral_flexion,
            "rotation": self.neck_state.current_rotation,
            "is_moving": self.neck_state.is_moving
        }
    
    def get_system_status(self) -> Dict:
        """Get neck/head actuation system status"""
        return {
            "neck_position": self.get_neck_position(),
            "actuators_configured": len(self.neck_actuators),
            "rotations_configured": len(self.head_rotations),
            "is_moving": self.neck_state.is_moving,
            "movement_start_time": self.neck_state.movement_start_time,
            "fatigue_compensation": self.fatigue_compensation,
            "muscle_system_active": bool(self.muscle_system),
            "voltage_routing_active": bool(self.voltage_routing)
        }


def create_neck_head_actuation_system(voltage_routing: VoltageRoutingSystem,
                                     muscle_system: PseudoMuscleSystem) -> NeckHeadActuationSystem:
    """Create neck and head actuation system"""
    return NeckHeadActuationSystem(voltage_routing, muscle_system)
