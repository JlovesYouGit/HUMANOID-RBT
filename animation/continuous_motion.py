"""
Continuous Motion System for Human Motion

This module provides continuous motion capabilities including:
- Smooth trajectory generation
- Real-time motion blending
- Continuous movement streams
- Motion interpolation and filtering
"""

import numpy as np
import asyncio
from typing import Dict, List, Optional, Callable, Tuple
from dataclasses import dataclass
from enum import Enum
import time
import math
from scipy import interpolate
from models.joint_system import HumanBodySystem, MovementType


class MotionState(Enum):
    IDLE = "idle"
    STARTING = "starting"
    ACTIVE = "active"
    STOPPING = "stopping"
    BLENDING = "blending"


@dataclass
class MotionTarget:
    """Target for continuous motion"""
    joint_name: str
    movement_type: MovementType
    target_angle: float
    velocity: float = 30.0  # degrees per second
    acceleration: float = 60.0  # degrees per second^2
    duration: Optional[float] = None  # If None, calculate from velocity


@dataclass
class MotionTrajectory:
    """Continuous motion trajectory"""
    joint_name: str
    movement_type: MovementType
    timestamps: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    accelerations: np.ndarray


class ContinuousMotionController:
    """Controller for continuous joint movements"""
    
    def __init__(self, body_system: HumanBodySystem, update_rate: float = 60.0):
        self.body_system = body_system
        self.update_rate = update_rate
        self.dt = 1.0 / update_rate
        
        # Motion state
        self.active_motions: Dict[str, Dict[str, 'MotionInstance']] = {}
        self.motion_state = MotionState.IDLE
        
        # Current joint states
        self.current_positions: Dict[str, Dict[str, float]] = {}
        self.current_velocities: Dict[str, Dict[str, float]] = {}
        self.current_accelerations: Dict[str, Dict[str, float]] = {}
        
        # Motion blending
        self.blending_factor: float = 0.3
        self.max_blend_time: float = 0.5
        
        # Callbacks
        self.update_callbacks: List[Callable] = []
        
        # Initialize current states
        self._initialize_states()
    
    def _initialize_states(self):
        """Initialize current joint states from body system"""
        joint_states = self.body_system.get_full_body_state()
        
        for joint_name, movements in joint_states.items():
            self.current_positions[joint_name] = {}
            self.current_velocities[joint_name] = {}
            self.current_accelerations[joint_name] = {}
            
            for movement_type in movements:
                self.current_positions[joint_name][movement_type] = 0.0
                self.current_velocities[joint_name][movement_type] = 0.0
                self.current_accelerations[joint_name][movement_type] = 0.0
    
    def start_continuous_motion(self, targets: List[MotionTarget], 
                              blend: bool = True) -> bool:
        """Start continuous motion with multiple targets"""
        try:
            if blend and self.motion_state == MotionState.ACTIVE:
                # Blend with existing motion
                self._blend_motions(targets)
            else:
                # Start new motions
                for target in targets:
                    self._start_motion_instance(target)
            
            self.motion_state = MotionState.ACTIVE
            return True
            
        except Exception as e:
            print(f"❌ Failed to start continuous motion: {e}")
            return False
    
    def _start_motion_instance(self, target: MotionTarget):
        """Start a single motion instance"""
        if target.joint_name not in self.active_motions:
            self.active_motions[target.joint_name] = {}
        
        # Get current position
        current_pos = self.current_positions.get(target.joint_name, {}).get(
            target.movement_type.value, 0.0
        )
        
        # Calculate duration if not provided
        if target.duration is None:
            distance = abs(target.target_angle - current_pos)
            target.duration = self._calculate_duration(
                distance, target.velocity, target.acceleration
            )
        
        # Create motion instance
        motion_instance = MotionInstance(
            target=target,
            start_position=current_pos,
            start_time=time.time(),
            current_position=current_pos,
            current_velocity=0.0
        )
        
        self.active_motions[target.joint_name][target.movement_type.value] = motion_instance
    
    def _calculate_duration(self, distance: float, max_velocity: float, 
                          acceleration: float) -> float:
        """Calculate motion duration using trapezoidal velocity profile"""
        if distance <= 0:
            return 0.0
        
        # Time to accelerate to max velocity
        t_acc = max_velocity / acceleration
        
        # Distance covered during acceleration
        d_acc = 0.5 * acceleration * t_acc ** 2
        
        if 2 * d_acc >= distance:
            # Triangular profile (no constant velocity phase)
            return 2 * math.sqrt(distance / acceleration)
        else:
            # Trapezoidal profile
            d_const = distance - 2 * d_acc
            t_const = d_const / max_velocity
            return 2 * t_acc + t_const
    
    def _blend_motions(self, new_targets: List[MotionTarget]):
        """Blend new motions with existing ones"""
        current_time = time.time()
        
        for target in new_targets:
            if target.joint_name in self.active_motions:
                existing_motions = self.active_motions[target.joint_name]
                
                # Gradually transition existing motions
                for movement_type, motion_instance in existing_motions.items():
                    # Reduce existing motion influence
                    motion_instance.blend_factor *= (1 - self.blending_factor)
            
            # Start new motion with blending
            self._start_motion_instance(target)
    
    def update(self) -> Dict[str, Dict[str, float]]:
        """Update continuous motion and return new joint positions"""
        current_time = time.time()
        updated_positions = {}
        
        for joint_name, motions in self.active_motions.items():
            updated_positions[joint_name] = {}
            
            for movement_type, motion_instance in motions.items():
                # Update motion instance
                new_position, new_velocity = self._update_motion_instance(
                    motion_instance, current_time
                )
                
                updated_positions[joint_name][movement_type] = new_position
                
                # Update current state
                if joint_name not in self.current_positions:
                    self.current_positions[joint_name] = {}
                    self.current_velocities[joint_name] = {}
                
                self.current_positions[joint_name][movement_type] = new_position
                self.current_velocities[joint_name][movement_type] = new_velocity
        
        # Apply to body system
        for joint_name, movements in updated_positions.items():
            for movement_type, angle in movements.items():
                self.body_system.set_joint_movement(
                    joint_name, MovementType(movement_type), angle
                )
        
        # Remove completed motions
        self._cleanup_completed_motions()
        
        # Call update callbacks
        for callback in self.update_callbacks:
            try:
                callback(updated_positions)
            except Exception as e:
                print(f"❌ Error in update callback: {e}")
        
        return updated_positions
    
    def _update_motion_instance(self, motion_instance: 'MotionInstance', 
                              current_time: float) -> Tuple[float, float]:
        """Update individual motion instance"""
        elapsed = current_time - motion_instance.start_time
        
        if elapsed >= motion_instance.target.duration:
            # Motion complete
            return motion_instance.target.target_angle, 0.0
        
        # Calculate position using trapezoidal velocity profile
        progress = elapsed / motion_instance.target.duration
        
        if progress < 0.5:
            # Acceleration phase
            t = elapsed
            accel = motion_instance.target.acceleration
            
            if motion_instance.target.target_angle > motion_instance.start_position:
                position = motion_instance.start_position + 0.5 * accel * t ** 2
                velocity = accel * t
            else:
                position = motion_instance.start_position - 0.5 * accel * t ** 2
                velocity = -accel * t
        else:
            # Deceleration phase
            remaining_time = motion_instance.target.duration - elapsed
            target_pos = motion_instance.target.target_angle
            
            # Calculate velocity needed to reach target
            distance_remaining = target_pos - motion_instance.current_position
            velocity = distance_remaining / remaining_time
            
            # Update position
            position = motion_instance.current_position + velocity * self.dt
        
        motion_instance.current_position = position
        motion_instance.current_velocity = velocity
        
        return position, velocity
    
    def _cleanup_completed_motions(self):
        """Remove completed motion instances"""
        current_time = time.time()
        
        for joint_name in list(self.active_motions.keys()):
            movements = self.active_motions[joint_name]
            
            for movement_type in list(movements.keys()):
                motion_instance = movements[movement_type]
                
                if (current_time - motion_instance.start_time) >= motion_instance.target.duration:
                    del movements[movement_type]
            
            if not movements:
                del self.active_motions[joint_name]
        
        # Update motion state
        if not self.active_motions:
            self.motion_state = MotionState.IDLE
    
    def stop_all_motions(self, blend_time: float = 0.5):
        """Stop all active motions with smooth deceleration"""
        current_time = time.time()
        
        for joint_name, motions in self.active_motions.items():
            for movement_type, motion_instance in motions.items():
                # Modify motion to stop at current position
                motion_instance.target.target_angle = motion_instance.current_position
                motion_instance.target.duration = blend_time
                motion_instance.start_time = current_time
                motion_instance.start_position = motion_instance.current_position
    
    def add_motion_callback(self, callback: Callable):
        """Add callback for motion updates"""
        self.update_callbacks.append(callback)
    
    def remove_motion_callback(self, callback: Callable):
        """Remove motion update callback"""
        if callback in self.update_callbacks:
            self.update_callbacks.remove(callback)
    
    def get_motion_status(self) -> Dict:
        """Get current motion status"""
        return {
            "state": self.motion_state.value,
            "active_motions": len(self.active_motions),
            "current_positions": self.current_positions,
            "current_velocities": self.current_velocities
        }


class MotionInstance:
    """Instance of a continuous motion"""
    
    def __init__(self, target: MotionTarget, start_position: float, 
                 start_time: float, blend_factor: float = 1.0):
        self.target = target
        self.start_position = start_position
        self.start_time = start_time
        self.current_position = start_position
        self.current_velocity = 0.0
        self.blend_factor = blend_factor


class ContinuousMotionGenerator:
    """Generate continuous motion patterns"""
    
    def __init__(self, motion_controller: ContinuousMotionController):
        self.motion_controller = motion_controller
    
    def generate_sinusoidal_motion(self, joint_name: str, movement_type: MovementType,
                                 amplitude: float, frequency: float, 
                                 duration: float) -> List[MotionTarget]:
        """Generate sinusoidal motion pattern"""
        targets = []
        num_points = int(duration * self.motion_controller.update_rate)
        
        for i in range(num_points):
            t = i / self.motion_controller.update_rate
            angle = amplitude * math.sin(2 * math.pi * frequency * t)
            
            target = MotionTarget(
                joint_name=joint_name,
                movement_type=movement_type,
                target_angle=angle,
                velocity=abs(amplitude * 2 * math.pi * frequency),
                duration=self.motion_controller.dt
            )
            targets.append(target)
        
        return targets
    
    def generate_walking_cycle(self, step_length: float, step_height: float,
                              duration: float) -> List[MotionTarget]:
        """Generate continuous walking motion"""
        targets = []
        num_points = int(duration * self.motion_controller.update_rate)
        
        for i in range(num_points):
            t = i / self.motion_controller.update_rate
            phase = (t / duration) * 2 * math.pi
            
            # Hip flexion
            hip_flexion = 30 * math.sin(phase)
            targets.append(MotionTarget(
                joint_name="left_hip",
                movement_type=MovementType.FLEXION,
                target_angle=hip_flexion,
                duration=self.motion_controller.dt
            ))
            
            targets.append(MotionTarget(
                joint_name="right_hip",
                movement_type=MovementType.FLEXION,
                target_angle=-hip_flexion,
                duration=self.motion_controller.dt
            ))
            
            # Knee flexion
            knee_flexion = max(0, 60 * math.sin(phase))
            targets.append(MotionTarget(
                joint_name="left_knee",
                movement_type=MovementType.FLEXION,
                target_angle=knee_flexion,
                duration=self.motion_controller.dt
            ))
        
        return targets
    
    def generate_reaching_motion(self, arm: str, target_position: np.ndarray,
                               duration: float) -> List[MotionTarget]:
        """Generate continuous reaching motion"""
        targets = []
        num_points = int(duration * self.motion_controller.update_rate)
        
        # Simplified reaching - interpolate joint angles
        start_angles = {
            "shoulder": 0.0,
            "elbow": 0.0,
            "wrist": 0.0
        }
        
        # Calculate target angles (simplified inverse kinematics)
        target_angles = self._calculate_reaching_angles(target_position, arm)
        
        for i in range(num_points):
            t = i / num_points
            
            for joint, start_angle in start_angles.items():
                target_angle = start_angle + t * (target_angles[joint] - start_angle)
                
                joint_name = f"{arm}_{joint}"
                movement_type = MovementType.FLEXION
                
                targets.append(MotionTarget(
                    joint_name=joint_name,
                    movement_type=movement_type,
                    target_angle=target_angle,
                    duration=self.motion_controller.dt
                ))
        
        return targets
    
    def _calculate_reaching_angles(self, target_position: np.ndarray, 
                                 arm: str) -> Dict[str, float]:
        """Calculate joint angles for reaching (simplified)"""
        # Simplified calculation - would use proper inverse kinematics
        x, y, z = target_position
        
        # Rough estimates
        shoulder_angle = math.atan2(x, y) * 180 / math.pi
        elbow_angle = min(90, abs(y - 1.4) * 100)
        wrist_angle = max(-30, min(30, z * 50))
        
        return {
            "shoulder": shoulder_angle,
            "elbow": elbow_angle,
            "wrist": wrist_angle
        }


class ContinuousMotionLoop:
    """Async loop for continuous motion updates"""
    
    def __init__(self, motion_controller: ContinuousMotionController):
        self.motion_controller = motion_controller
        self.running = False
        self.task = None
    
    async def start(self):
        """Start the continuous motion loop"""
        self.running = True
        self.task = asyncio.create_task(self._update_loop())
    
    async def stop(self):
        """Stop the continuous motion loop"""
        self.running = False
        if self.task:
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass
    
    async def _update_loop(self):
        """Main update loop"""
        while self.running:
            try:
                # Update motion controller
                self.motion_controller.update()
                
                # Sleep for update rate
                await asyncio.sleep(self.motion_controller.dt)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"❌ Error in continuous motion loop: {e}")
                await asyncio.sleep(0.1)
