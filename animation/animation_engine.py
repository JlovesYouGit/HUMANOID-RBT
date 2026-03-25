import numpy as np
import asyncio
from typing import Dict, List, Optional, Callable
from dataclasses import dataclass
from models.joint_system import HumanBodySystem, Joint, MovementType
from models.mesh_system import BodyMesh, MeshDeformer
from ai.gemini_controller import MovementSequence, MovementCommand
import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Keyframe:
    timestamp: float
    joint_states: Dict[str, Dict[str, float]]
    mesh_transformations: Dict[str, np.ndarray]


@dataclass
class AnimationClip:
    name: str
    duration: float
    keyframes: List[Keyframe]
    loop: bool = False


class InterpolationType:
    LINEAR = "linear"
    SMOOTH = "smooth"
    EASE_IN = "ease_in"
    EASE_OUT = "ease_out"
    EASE_IN_OUT = "ease_in_out"


class AnimationEngine:
    def __init__(self, body_system: HumanBodySystem, body_mesh: BodyMesh):
        self.body_system = body_system
        self.body_mesh = body_mesh
        self.animation_clips: Dict[str, AnimationClip] = {}
        self.current_clip: Optional[AnimationClip] = None
        self.current_time: float = 0.0
        self.is_playing: bool = False
        self.playback_speed: float = 1.0
        self.update_callbacks: List[Callable] = []
        
    def add_clip(self, clip: AnimationClip) -> None:
        self.animation_clips[clip.name] = clip
    
    def get_clip(self, name: str) -> Optional[AnimationClip]:
        return self.animation_clips.get(name)
    
    def create_clip_from_sequence(self, sequence: MovementSequence, clip_name: str) -> AnimationClip:
        keyframes = []
        
        # Sort commands by sequence order
        sorted_commands = sorted(sequence.commands, key=lambda x: x.sequence_order)
        
        current_time = 0.0
        current_states = self.body_system.get_full_body_state()
        
        # Add initial keyframe
        keyframes.append(Keyframe(
            timestamp=0.0,
            joint_states=current_states.copy(),
            mesh_transformations={}
        ))
        
        # Process each command
        for command in sorted_commands:
            # Get current joint state
            joint = self.body_system.get_joint(command.joint_name)
            if not joint:
                continue
            
            # Update joint state
            current_states[command.joint_name] = current_states.get(command.joint_name, {})
            current_states[command.joint_name][command.movement_type.value] = command.angle
            
            # Add keyframe at the end of this movement
            current_time += command.duration
            keyframes.append(Keyframe(
                timestamp=current_time,
                joint_states=current_states.copy(),
                mesh_transformations={}
            ))
        
        return AnimationClip(
            name=clip_name,
            duration=current_time,
            keyframes=keyframes
        )
    
    def interpolate_value(self, start_val: float, end_val: float, t: float, interpolation_type: str = InterpolationType.LINEAR) -> float:
        if interpolation_type == InterpolationType.LINEAR:
            return start_val + (end_val - start_val) * t
        elif interpolation_type == InterpolationType.SMOOTH:
            # Smooth step function
            t = t * t * (3 - 2 * t)
            return start_val + (end_val - start_val) * t
        elif interpolation_type == InterpolationType.EASE_IN:
            t = t * t
            return start_val + (end_val - start_val) * t
        elif interpolation_type == InterpolationType.EASE_OUT:
            t = 1 - (1 - t) * (1 - t)
            return start_val + (end_val - start_val) * t
        elif interpolation_type == InterpolationType.EASE_IN_OUT:
            if t < 0.5:
                t = 2 * t * t
            else:
                t = 1 - 2 * (1 - t) * (1 - t)
            return start_val + (end_val - start_val) * t
        else:
            return start_val + (end_val - start_val) * t
    
    def interpolate_joint_states(self, start_states: Dict[str, Dict[str, float]], 
                               end_states: Dict[str, Dict[str, float]], 
                               t: float, interpolation_type: str = InterpolationType.LINEAR) -> Dict[str, Dict[str, float]]:
        interpolated_states = {}
        
        all_joints = set(start_states.keys()) | set(end_states.keys())
        
        for joint_name in all_joints:
            interpolated_states[joint_name] = {}
            
            start_joint_state = start_states.get(joint_name, {})
            end_joint_state = end_states.get(joint_name, {})
            
            all_movements = set(start_joint_state.keys()) | set(end_joint_state.keys())
            
            for movement_type in all_movements:
                start_val = start_joint_state.get(movement_type, 0.0)
                end_val = end_joint_state.get(movement_type, 0.0)
                
                interpolated_states[joint_name][movement_type] = self.interpolate_value(
                    start_val, end_val, t, interpolation_type
                )
        
        return interpolated_states
    
    def update_mesh_deformation(self, joint_states: Dict[str, Dict[str, float]]) -> None:
        for joint_name, movements in joint_states.items():
            joint = self.body_system.get_joint(joint_name)
            if not joint:
                continue
            
            joint_center = joint.position
            
            # Apply movements to connected mesh parts
            for part_name, part in self.body_mesh.parts.items():
                if joint_name in part.joint_connections:
                    for movement_type, angle in movements.items():
                        if movement_type == MovementType.FLEXION.value or movement_type == MovementType.EXTENSION.value:
                            MeshDeformer.apply_flexion_extension(part, angle, joint_center)
                        elif movement_type == MovementType.ABDUCTION.value or movement_type == MovementType.ADDUCTION.value:
                            MeshDeformer.apply_abduction_adduction(part, angle, joint_center)
    
    def evaluate_at_time(self, clip: AnimationClip, time: float) -> Keyframe:
        if time <= 0:
            return clip.keyframes[0]
        
        if time >= clip.duration:
            if clip.loop:
                time = time % clip.duration
            else:
                return clip.keyframes[-1]
        
        # Find surrounding keyframes
        prev_keyframe = None
        next_keyframe = None
        
        for i, keyframe in enumerate(clip.keyframes):
            if keyframe.timestamp <= time:
                prev_keyframe = keyframe
            if keyframe.timestamp >= time and next_keyframe is None:
                next_keyframe = keyframe
                break
        
        if prev_keyframe is None:
            prev_keyframe = clip.keyframes[0]
        if next_keyframe is None:
            next_keyframe = clip.keyframes[-1]
        
        if prev_keyframe == next_keyframe:
            return prev_keyframe
        
        # Interpolate between keyframes
        time_diff = next_keyframe.timestamp - prev_keyframe.timestamp
        if time_diff == 0:
            return prev_keyframe
        
        t = (time - prev_keyframe.timestamp) / time_diff
        
        interpolated_joint_states = self.interpolate_joint_states(
            prev_keyframe.joint_states,
            next_keyframe.joint_states,
            t,
            InterpolationType.SMOOTH
        )
        
        return Keyframe(
            timestamp=time,
            joint_states=interpolated_joint_states,
            mesh_transformations={}
        )
    
    def play_clip(self, clip_name: str, loop: bool = False) -> bool:
        clip = self.get_clip(clip_name)
        if not clip:
            logger.error(f"Animation clip '{clip_name}' not found")
            return False
        
        clip.loop = loop
        self.current_clip = clip
        self.current_time = 0.0
        self.is_playing = True
        
        logger.info(f"Playing animation clip: {clip_name}")
        return True
    
    def stop(self) -> None:
        self.is_playing = False
        self.current_clip = None
        self.current_time = 0.0
    
    def pause(self) -> None:
        self.is_playing = False
    
    def resume(self) -> None:
        if self.current_clip:
            self.is_playing = True
    
    def update(self, delta_time: float) -> None:
        if not self.is_playing or not self.current_clip:
            return
        
        # Update current time
        self.current_time += delta_time * self.playback_speed
        
        # Check if animation should stop
        if self.current_time >= self.current_clip.duration:
            if self.current_clip.loop:
                self.current_time = self.current_time % self.current_clip.duration
            else:
                self.stop()
                return
        
        # Evaluate current frame
        current_keyframe = self.evaluate_at_time(self.current_clip, self.current_time)
        
        # Apply joint states to body system
        for joint_name, movements in current_keyframe.joint_states.items():
            for movement_type, angle in movements.items():
                self.body_system.set_joint_movement(joint_name, MovementType(movement_type), angle)
        
        # Update mesh deformation
        self.update_mesh_deformation(current_keyframe.joint_states)
        
        # Call update callbacks
        for callback in self.update_callbacks:
            try:
                callback(current_keyframe)
            except Exception as e:
                logger.error(f"Error in update callback: {e}")
    
    def add_update_callback(self, callback: Callable) -> None:
        self.update_callbacks.append(callback)
    
    def remove_update_callback(self, callback: Callable) -> None:
        if callback in self.update_callbacks:
            self.update_callbacks.remove(callback)
    
    def set_playback_speed(self, speed: float) -> None:
        self.playback_speed = max(0.1, speed)
    
    def get_current_state(self) -> Dict[str, any]:
        return {
            "is_playing": self.is_playing,
            "current_clip": self.current_clip.name if self.current_clip else None,
            "current_time": self.current_time,
            "duration": self.current_clip.duration if self.current_clip else 0.0,
            "playback_speed": self.playback_speed,
            "joint_states": self.body_system.get_full_body_state()
        }


class AnimationLoop:
    def __init__(self, animation_engine: AnimationEngine, target_fps: int = 60):
        self.animation_engine = animation_engine
        self.target_fps = target_fps
        self.frame_time = 1.0 / target_fps
        self.running = False
        self.last_time = 0.0
    
    async def start(self) -> None:
        self.running = True
        self.last_time = time.time()
        
        while self.running:
            current_time = time.time()
            delta_time = current_time - self.last_time
            
            if delta_time >= self.frame_time:
                self.animation_engine.update(delta_time)
                self.last_time = current_time
            
            await asyncio.sleep(0.001)  # Small sleep to prevent CPU overload
    
    def stop(self) -> None:
        self.running = False
