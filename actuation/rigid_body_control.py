#!/usr/bin/env python3
"""
Rigid Body Control System with Byte-Based Joint Controls

This system implements precise rigid body control using byte-based joint controls,
data signatures for body components, and tilt/angle limits for realistic movement.
"""

import numpy as np
import struct
import asyncio
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass, field
from enum import Enum
import time
from pathlib import Path


class JointType(Enum):
    """Types of joints in the rigid body system"""
    REVOLUTE = "revolute"           # Rotational joint
    PRISMATIC = "prismatic"         # Linear joint
    SPHERICAL = "spherical"         # Ball joint
    UNIVERSAL = "universal"         # Universal joint
    FIXED = "fixed"                 # Fixed connection


class BodyComponentType(Enum):
    """Types of body components"""
    HEAD = "head"
    NECK = "neck"
    TORSO = "torso"
    PELVIS = "pelvis"
    SHOULDER_LEFT = "shoulder_left"
    SHOULDER_RIGHT = "shoulder_right"
    UPPER_ARM_LEFT = "upper_arm_left"
    UPPER_ARM_RIGHT = "upper_arm_right"
    FOREARM_LEFT = "forearm_left"
    FOREARM_RIGHT = "forearm_right"
    HAND_LEFT = "hand_left"
    HAND_RIGHT = "hand_right"
    THIGH_LEFT = "thigh_left"
    THIGH_RIGHT = "thigh_right"
    SHIN_LEFT = "shin_left"
    SHIN_RIGHT = "shin_right"
    FOOT_LEFT = "foot_left"
    FOOT_RIGHT = "foot_right"


@dataclass
class JointConstraints:
    """Constraints for joint movement"""
    min_angle: float = -180.0      # Minimum angle in degrees
    max_angle: float = 180.0       # Maximum angle in degrees
    max_velocity: float = 360.0     # Maximum angular velocity (deg/s)
    max_acceleration: float = 720.0 # Maximum angular acceleration (deg/s²)
    max_torque: float = 100.0       # Maximum torque (Nm)
    
    # Tilt limits (X-axis rotation limits)
    tilt_x_min: float = -45.0       # Minimum tilt in X direction
    tilt_x_max: float = 45.0        # Maximum tilt in X direction
    
    # Point Y limits (Y-axis angle limits)
    point_y_min: float = -90.0      # Minimum point angle in Y direction
    point_y_max: float = 90.0       # Maximum point angle in Y direction
    
    # Angle limiter settings
    angle_limiter_enabled: bool = True
    limiter_threshold: float = 0.95    # Apply limiter at 95% of max
    limiter_smoothing: float = 0.1      # Smoothing factor for limiting
    limiter_hysteresis: float = 2.0     # Hysteresis in degrees


@dataclass
class JointSignature:
    """Data signature for joint identification and control"""
    component_id: int              # Unique component identifier (0-255)
    joint_id: int                   # Joint identifier within component (0-255)
    joint_type: JointType
    signature_bytes: bytes = field(default_factory=bytes(4))  # 4-byte signature
    checksum: int = 0              # CRC8 checksum
    
    def generate_signature(self):
        """Generate unique signature bytes"""
        # Combine component and joint IDs with type
        type_code = {
            JointType.REVOLUTE: 0x01,
            JointType.PRISMATIC: 0x02,
            JointType.SPHERICAL: 0x03,
            JointType.UNIVERSAL: 0x04,
            JointType.FIXED: 0x05
        }[self.joint_type]
        
        # Create 4-byte signature: [component_id, joint_id, type_code, checksum]
        signature_bytes = bytes([self.component_id, self.joint_id, type_code, 0x00])
        
        # Calculate checksum
        checksum = self.calculate_checksum(signature_bytes[:3])
        signature_bytes = bytes([self.component_id, self.joint_id, type_code, checksum])
        
        self.signature_bytes = signature_bytes
        self.checksum = checksum
    
    def calculate_checksum(self, data: bytes) -> int:
        """Calculate CRC8 checksum"""
        crc = 0x00
        for byte in data:
            crc ^= byte
            for _ in range(8):
                if crc & 0x80:
                    crc = (crc << 1) ^ 0x07
                else:
                    crc <<= 1
                crc &= 0xFF
        return crc
    
    def verify_signature(self, signature_bytes: bytes) -> bool:
        """Verify signature integrity"""
        if len(signature_bytes) != 4:
            return False
        
        expected_checksum = self.calculate_checksum(signature_bytes[:3])
        return signature_bytes[3] == expected_checksum


@dataclass
class JointControlByte:
    """Byte-based joint control structure"""
    joint_signature: JointSignature
    control_byte: bytes = field(default_factory=bytes(8))  # 8-byte control packet
    
    # Control packet structure:
    # Byte 0-1: Angle (int16, -180° to +180°)
    # Byte 2: Velocity (uint8, 0-255 deg/s)
    # Byte 3: Acceleration (uint8, 0-255 deg/s²)
    # Byte 4: Torque (uint8, 0-255% of max)
    # Byte 5: Mode (uint8, bit flags)
    # Byte 6: Reserved
    # Byte 7: Checksum
    
    def encode_control(self, angle: float, velocity: float, acceleration: float, 
                       torque_percent: float, mode_flags: int = 0x00) -> bytes:
        """Encode control parameters into byte packet"""
        # Pack angle as int16 (-18000 to +18000 for 0.01° precision)
        angle_int16 = int(np.clip(angle * 100, -18000, 18000))
        
        # Pack velocity and acceleration as uint8 (0-255)
        velocity_uint8 = int(np.clip(velocity / 360 * 255, 0, 255))
        acceleration_uint8 = int(np.clip(acceleration / 720 * 255, 0, 255))
        
        # Pack torque as uint8 (0-255%)
        torque_uint8 = int(np.clip(torque_percent * 255 / 100, 0, 255))
        
        # Create control packet
        packet = struct.pack('>hBBBB', angle_int16, velocity_uint8, acceleration_uint8, 
                           torque_uint8, mode_flags, 0x00)
        
        # Calculate checksum
        checksum = self.calculate_checksum(packet[:6])
        packet = packet[:6] + bytes([checksum])
        
        self.control_byte = packet
        return packet
    
    def decode_control(self, control_bytes: bytes) -> Dict[str, float]:
        """Decode control parameters from byte packet"""
        if len(control_bytes) != 8:
            raise ValueError("Control packet must be 8 bytes")
        
        # Verify checksum
        checksum = self.calculate_checksum(control_bytes[:6])
        if checksum != control_bytes[7]:
            raise ValueError("Checksum verification failed")
        
        # Unpack control parameters
        angle_int16, velocity_uint8, acceleration_uint8, torque_uint8, mode_flags, _ = struct.unpack('>hBBBBB', control_bytes[:7])
        
        return {
            'angle': angle_int16 / 100.0,  # Convert back to degrees
            'velocity': velocity_uint8 * 360 / 255.0,  # Convert back to deg/s
            'acceleration': acceleration_uint8 * 720 / 255.0,  # Convert back to deg/s²
            'torque_percent': torque_uint8 * 100 / 255.0,  # Convert back to percentage
            'mode_flags': mode_flags
        }
    
    def calculate_checksum(self, data: bytes) -> int:
        """Calculate checksum for control packet"""
        crc = 0x00
        for byte in data:
            crc ^= byte
            for _ in range(8):
                if crc & 0x80:
                    crc = (crc << 1) ^ 0x07
                else:
                    crc <<= 1
                crc &= 0xFF
        return crc


@dataclass
class RigidBodyJoint:
    """Individual rigid body joint with full control capabilities"""
    joint_id: str
    component_type: BodyComponentType
    joint_type: JointType
    signature: JointSignature
    constraints: JointConstraints
    control_byte: JointControlByte
    current_state: Dict[str, float] = field(default_factory=dict)
    
    # Angle limiter state
    limiter_state: Dict[str, float] = field(default_factory=dict)
    previous_angle: float = 0.0
    limiter_active: bool = False
    last_limit_time: float = 0.0
    
    def __post_init__(self):
        """Initialize joint state"""
        self.current_state = {
            'angle': 0.0,
            'velocity': 0.0,
            'acceleration': 0.0,
            'torque': 0.0,
            'tilt_x': 0.0,
            'point_y': 0.0,
            'enabled': True
        }
        
        # Initialize limiter state
        self.limiter_state = {
            'limited_angle': 0.0,
            'limiting_active': False,
            'hysteresis_state': 'normal',
            'last_limit_direction': 'none'
        }
        
        # Generate signature
        self.signature.generate_signature()
        
        # Initialize control byte
        self.control_byte = JointControlByte(self.signature)
    
    def set_target_angle(self, angle: float, velocity: float = 0.0, 
                         acceleration: float = 0.0, torque_percent: float = 50.0) -> bool:
        """Set target angle with constraints checking and angle limiting"""
        current_time = time.time()
        
        # Apply angle limiter if enabled
        if self.constraints.angle_limiter_enabled:
            angle = self.apply_angle_limiter(angle, current_time)
        
        # Check angle constraints
        if angle < self.constraints.min_angle or angle > self.constraints.max_angle:
            return False
        
        # Check tilt X limits
        if abs(angle) > abs(self.constraints.tilt_x_max):
            return False
        
        # Check point Y limits
        if angle < self.constraints.point_y_min or angle > self.constraints.point_y_max:
            return False
        
        # Check velocity and acceleration
        if abs(velocity) > self.constraints.max_velocity:
            return False
        
        if abs(acceleration) > self.constraints.max_acceleration:
            return False
        
        # Store previous angle for limiter
        self.previous_angle = self.current_state['angle']
        
        # Update current state
        self.current_state['angle'] = angle
        self.current_state['velocity'] = velocity
        self.current_state['acceleration'] = acceleration
        self.current_state['torque'] = torque_percent * self.constraints.max_torque / 100.0
        
        # Update tilt and point angles
        self.current_state['tilt_x'] = np.clip(angle, self.constraints.tilt_x_min, self.constraints.tilt_x_max)
        self.current_state['point_y'] = np.clip(angle, self.constraints.point_y_min, self.constraints.point_y_max)
        
        # Generate control byte
        self.control_byte.encode_control(angle, velocity, acceleration, torque_percent)
        
        return True
    
    def apply_angle_limiter(self, target_angle: float, current_time: float) -> float:
        """Apply angle limiting to prevent exceeding maximum point"""
        if not self.constraints.angle_limiter_enabled:
            return target_angle
        
        # Calculate limiter threshold
        limiter_threshold = self.constraints.max_angle * self.constraints.limiter_threshold
        
        # Check if we're approaching the limit
        approaching_max = target_angle > limiter_threshold
        approaching_min = target_angle < -limiter_threshold
        
        if approaching_max:
            # Apply smoothing to approach maximum
            max_limit = self.constraints.max_angle
            distance_to_limit = max_limit - target_angle
            
            if distance_to_limit < self.constraints.limiter_hysteresis:
                # Apply limiting with smoothing
                limited_angle = self.limiter_state['limited_angle']
                self.limiter_state['limiting_active'] = True
                self.limiter_state['last_limit_direction'] = 'max'
                self.last_limit_time = current_time
            else:
                # Smooth approach to limit
                smoothing_factor = self.constraints.limiter_smoothing
                limited_angle = (target_angle * (1 - smoothing_factor) + 
                                self.limiter_state['limited_angle'] * smoothing_factor)
                self.limiter_state['limiting_active'] = False
        
        elif approaching_min:
            # Apply smoothing to approach minimum
            min_limit = self.constraints.min_angle
            distance_to_limit = target_angle - min_limit
            
            if distance_to_limit < self.constraints.limiter_hysteresis:
                # Apply limiting with smoothing
                limited_angle = self.limiter_state['limited_angle']
                self.limiter_state['limiting_active'] = True
                self.limiter_state['last_limit_direction'] = 'min'
                self.last_limit_time = current_time
            else:
                # Smooth approach to limit
                smoothing_factor = self.constraints.limiter_smoothing
                limited_angle = (target_angle * (1 - smoothing_factor) + 
                                self.limiter_state['limited_angle'] * smoothing_factor)
                self.limiter_state['limiting_active'] = False
        
        else:
            # Normal operation, no limiting needed
            limited_angle = target_angle
            self.limiter_state['limiting_active'] = False
            self.limiter_state['last_limit_direction'] = 'none'
        
        # Update limiter state
        self.limiter_state['limited_angle'] = limited_angle
        
        return limited_angle
    
    def get_limiter_status(self) -> Dict[str, Any]:
        """Get current angle limiter status"""
        return {
            'enabled': self.constraints.angle_limiter_enabled,
            'active': self.limiter_state['limiting_active'],
            'limited_angle': self.limiter_state['limited_angle'],
            'target_angle': self.current_state['angle'],
            'threshold': self.constraints.max_angle * self.constraints.limiter_threshold,
            'hysteresis': self.constraints.limiter_hysteresis,
            'last_limit_direction': self.limiter_state['last_limit_direction'],
            'last_limit_time': self.last_limit_time,
            'distance_to_max': self.constraints.max_angle - self.current_state['angle'],
            'distance_to_min': self.current_state['angle'] - self.constraints.min_angle
        }
    
    def configure_angle_limiter(self, enabled: bool = True, threshold: float = 0.95,
                             smoothing: float = 0.1, hysteresis: float = 2.0):
        """Configure angle limiter parameters"""
        self.constraints.angle_limiter_enabled = enabled
        self.constraints.limiter_threshold = np.clip(threshold, 0.5, 1.0)
        self.constraints.limiter_smoothing = np.clip(smoothing, 0.0, 1.0)
        self.constraints.limiter_hysteresis = max(0.0, hysteresis)
    
    def get_control_bytes(self) -> bytes:
        """Get current control byte packet"""
        return self.control_byte.control_byte
    
    def update_from_bytes(self, control_bytes: bytes) -> bool:
        """Update joint state from control bytes"""
        try:
            control_params = self.control_byte.decode_control(control_bytes)
            
            # Apply constraints
            angle = np.clip(control_params['angle'], 
                          self.constraints.min_angle, self.constraints.max_angle)
            velocity = np.clip(control_params['velocity'],
                             -self.constraints.max_velocity, self.constraints.max_velocity)
            acceleration = np.clip(control_params['acceleration'],
                                 -self.constraints.max_acceleration, self.constraints.max_acceleration)
            
            # Update state
            self.current_state.update({
                'angle': angle,
                'velocity': velocity,
                'acceleration': acceleration,
                'torque': control_params['torque_percent'] * self.constraints.max_torque / 100.0,
                'tilt_x': np.clip(angle, self.constraints.tilt_x_min, self.constraints.tilt_x_max),
                'point_y': np.clip(angle, self.constraints.point_y_min, self.constraints.point_y_max)
            })
            
            return True
            
        except Exception as e:
            print(f"Error updating joint {self.joint_id} from bytes: {e}")
            return False
    
    def get_transform_matrix(self) -> np.ndarray:
        """Get 4x4 transformation matrix for this joint"""
        # Create transformation matrix based on current angle
        angle_rad = np.radians(self.current_state['angle'])
        
        # Simple rotation around Z-axis for demonstration
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)
        
        transform = np.array([
            [cos_a, -sin_a, 0, 0],
            [sin_a, cos_a, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        
        return transform


@dataclass
class BodyComponent:
    """Body component containing multiple joints"""
    component_type: BodyComponentType
    component_id: int
    joints: Dict[str, RigidBodyJoint] = field(default_factory=dict)
    mass: float = 1.0
    center_of_mass: np.ndarray = field(default_factory=lambda: np.array([0, 0, 0]))
    
    def add_joint(self, joint: RigidBodyJoint):
        """Add joint to component"""
        self.joints[joint.joint_id] = joint
    
    def get_all_control_bytes(self) -> Dict[str, bytes]:
        """Get control bytes for all joints in component"""
        return {joint_id: joint.get_control_bytes() for joint_id, joint in self.joints.items()}
    
    def update_from_bytes(self, joint_id: str, control_bytes: bytes) -> bool:
        """Update specific joint from control bytes"""
        if joint_id in self.joints:
            return self.joints[joint_id].update_from_bytes(control_bytes)
        return False
    
    def get_component_transform(self) -> np.ndarray:
        """Get combined transformation for component"""
        # Combine all joint transformations
        combined_transform = np.eye(4)
        
        for joint in self.joints.values():
            combined_transform = combined_transform @ joint.get_transform_matrix()
        
        return combined_transform


class RigidBodyController:
    """Main rigid body controller managing all components and joints"""
    
    def __init__(self):
        self.components: Dict[BodyComponentType, BodyComponent] = {}
        self.joint_registry: Dict[str, RigidBodyJoint] = {}
        self.signature_registry: Dict[bytes, RigidBodyJoint] = {}
        
        # Control parameters
        self.update_rate: float = 100.0  # Hz
        self.dt: float = 1.0 / self.update_rate
        self.running: bool = False
        
        # Initialize body components
        self._initialize_body_components()
        
        # Initialize joint registry
        self._initialize_joint_registry()
    
    def _initialize_body_components(self):
        """Initialize all body components with appropriate constraints"""
        # Head component
        head_component = BodyComponent(
            component_type=BodyComponentType.HEAD,
            component_id=0x01,
            mass=4.5,
            center_of_mass=np.array([0, 0, 0.2])
        )
        
        # Neck component
        neck_component = BodyComponent(
            component_type=BodyComponentType.NECK,
            component_id=0x02,
            mass=1.2,
            center_of_mass=np.array([0, 0, 0.1])
        )
        
        # Torso component
        torso_component = BodyComponent(
            component_type=BodyComponentType.TORSO,
            component_id=0x03,
            mass=25.0,
            center_of_mass=np.array([0, 0, 0.4])
        )
        
        # Pelvis component
        pelvis_component = BodyComponent(
            component_type=BodyComponentType.PELVIS,
            component_id=0x04,
            mass=12.0,
            center_of_mass=np.array([0, 0, 0.1])
        )
        
        # Arm components
        shoulder_left = BodyComponent(
            component_type=BodyComponentType.SHOULDER_LEFT,
            component_id=0x05,
            mass=2.5,
            center_of_mass=np.array([0.15, 0, 0.6])
        )
        
        shoulder_right = BodyComponent(
            component_type=BodyComponentType.SHOULDER_RIGHT,
            component_id=0x06,
            mass=2.5,
            center_of_mass=np.array([-0.15, 0, 0.6])
        )
        
        # Leg components
        thigh_left = BodyComponent(
            component_type=BodyComponentType.THIGH_LEFT,
            component_id=0x07,
            mass=8.0,
            center_of_mass=np.array([0.1, 0, -0.3])
        )
        
        thigh_right = BodyComponent(
            component_type=BodyComponentType.THIGH_RIGHT,
            component_id=0x08,
            mass=8.0,
            center_of_mass=np.array([-0.1, 0, -0.3])
        )
        
        # Store components
        self.components = {
            BodyComponentType.HEAD: head_component,
            BodyComponentType.NECK: neck_component,
            BodyComponentType.TORSO: torso_component,
            BodyComponentType.PELVIS: pelvis_component,
            BodyComponentType.SHOULDER_LEFT: shoulder_left,
            BodyComponentType.SHOULDER_RIGHT: shoulder_right,
            BodyComponentType.THIGH_LEFT: thigh_left,
            BodyComponentType.THIGH_RIGHT: thigh_right
        }
    
    def _initialize_joint_registry(self):
        """Initialize all joints with their signatures and constraints"""
        # Neck joints
        neck_flexion = RigidBodyJoint(
            joint_id="neck_flexion",
            component_type=BodyComponentType.NECK,
            joint_type=JointType.REVOLUTE,
            signature=JointSignature(component_id=0x02, joint_id=0x01, joint_type=JointType.REVOLUTE),
            constraints=JointConstraints(
                min_angle=-45.0, max_angle=45.0,
                tilt_x_min=-30.0, tilt_x_max=30.0,
                point_y_min=-45.0, point_y_max=45.0
            ),
            control_byte=JointControlByte(JointSignature(0x02, 0x01, JointType.REVOLUTE))
        )
        
        neck_rotation = RigidBodyJoint(
            joint_id="neck_rotation",
            component_type=BodyComponentType.NECK,
            joint_type=JointType.REVOLUTE,
            signature=JointSignature(component_id=0x02, joint_id=0x02, joint_type=JointType.REVOLUTE),
            constraints=JointConstraints(
                min_angle=-80.0, max_angle=80.0,
                tilt_x_min=-60.0, tilt_x_max=60.0,
                point_y_min=-80.0, point_y_max=80.0
            ),
            control_byte=JointControlByte(JointSignature(0x02, 0x02, JointType.REVOLUTE))
        )
        
        # Shoulder joints
        shoulder_flexion_left = RigidBodyJoint(
            joint_id="shoulder_flexion_left",
            component_type=BodyComponentType.SHOULDER_LEFT,
            joint_type=JointType.REVOLUTE,
            signature=JointSignature(component_id=0x05, joint_id=0x01, joint_type=JointType.REVOLUTE),
            constraints=JointConstraints(
                min_angle=-180.0, max_angle=180.0,
                tilt_x_min=-90.0, tilt_x_max=90.0,
                point_y_min=-180.0, point_y_max=180.0
            ),
            control_byte=JointControlByte(JointSignature(0x05, 0x01, JointType.REVOLUTE))
        )
        
        shoulder_flexion_right = RigidBodyJoint(
            joint_id="shoulder_flexion_right",
            component_type=BodyComponentType.SHOULDER_RIGHT,
            joint_type=JointType.REVOLUTE,
            signature=JointSignature(component_id=0x06, joint_id=0x01, joint_type=JointType.REVOLUTE),
            constraints=JointConstraints(
                min_angle=-180.0, max_angle=180.0,
                tilt_x_min=-90.0, tilt_x_max=90.0,
                point_y_min=-180.0, point_y_max=180.0
            ),
            control_byte=JointControlByte(JointSignature(0x06, 0x01, JointType.REVOLUTE))
        )
        
        # Hip joints
        hip_flexion_left = RigidBodyJoint(
            joint_id="hip_flexion_left",
            component_type=BodyComponentType.THIGH_LEFT,
            joint_type=JointType.REVOLUTE,
            signature=JointSignature(component_id=0x07, joint_id=0x01, joint_type=JointType.REVOLUTE),
            constraints=JointConstraints(
                min_angle=-120.0, max_angle=30.0,
                tilt_x_min=-45.0, tilt_x_max=45.0,
                point_y_min=-120.0, point_y_max=30.0
            ),
            control_byte=JointControlByte(JointSignature(0x07, 0x01, JointType.REVOLUTE))
        )
        
        hip_flexion_right = RigidBodyJoint(
            joint_id="hip_flexion_right",
            component_type=BodyComponentType.THIGH_RIGHT,
            joint_type=JointType.REVOLUTE,
            signature=JointSignature(component_id=0x08, joint_id=0x01, joint_type=JointType.REVOLUTE),
            constraints=JointConstraints(
                min_angle=-120.0, max_angle=30.0,
                tilt_x_min=-45.0, tilt_x_max=45.0,
                point_y_min=-120.0, point_y_max=30.0
            ),
            control_byte=JointControlByte(JointSignature(0x08, 0x01, JointType.REVOLUTE))
        )
        
        # Add joints to components
        self.components[BodyComponentType.NECK].add_joint(neck_flexion)
        self.components[BodyComponentType.NECK].add_joint(neck_rotation)
        self.components[BodyComponentType.SHOULDER_LEFT].add_joint(shoulder_flexion_left)
        self.components[BodyComponentType.SHOULDER_RIGHT].add_joint(shoulder_flexion_right)
        self.components[BodyComponentType.THIGH_LEFT].add_joint(hip_flexion_left)
        self.components[BodyComponentType.THIGH_RIGHT].add_joint(hip_flexion_right)
        
        # Register all joints
        self.joint_registry = {
            "neck_flexion": neck_flexion,
            "neck_rotation": neck_rotation,
            "shoulder_flexion_left": shoulder_flexion_left,
            "shoulder_flexion_right": shoulder_flexion_right,
            "hip_flexion_left": hip_flexion_left,
            "hip_flexion_right": hip_flexion_right
        }
        
        # Register by signature
        for joint in self.joint_registry.values():
            self.signature_registry[joint.signature.signature_bytes] = joint
    
    def set_joint_angle(self, joint_id: str, angle: float, velocity: float = 0.0,
                       acceleration: float = 0.0, torque_percent: float = 50.0) -> bool:
        """Set joint angle with byte-based control"""
        if joint_id not in self.joint_registry:
            return False
        
        return self.joint_registry[joint_id].set_target_angle(
            angle, velocity, acceleration, torque_percent
        )
    
    def get_joint_control_bytes(self, joint_id: str) -> Optional[bytes]:
        """Get control bytes for specific joint"""
        if joint_id not in self.joint_registry:
            return None
        
        return self.joint_registry[joint_id].get_control_bytes()
    
    def update_joint_from_bytes(self, joint_id: str, control_bytes: bytes) -> bool:
        """Update joint from control bytes"""
        if joint_id not in self.joint_registry:
            return False
        
        return self.joint_registry[joint_id].update_from_bytes(control_bytes)
    
    def update_joint_from_signature(self, signature_bytes: bytes, control_bytes: bytes) -> bool:
        """Update joint using signature lookup"""
        if signature_bytes not in self.signature_registry:
            return False
        
        joint = self.signature_registry[signature_bytes]
        return joint.update_from_bytes(control_bytes)
    
    def get_all_control_bytes(self) -> Dict[str, Dict[str, bytes]]:
        """Get all control bytes organized by component"""
        all_bytes = {}
        
        for component_type, component in self.components.items():
            all_bytes[component_type.value] = component.get_all_control_bytes()
        
        return all_bytes
    
    def get_joint_state(self, joint_id: str) -> Optional[Dict[str, float]]:
        """Get current state of specific joint"""
        if joint_id not in self.joint_registry:
            return None
        
        return self.joint_registry[joint_id].current_state.copy()
    
    def get_component_transform(self, component_type: BodyComponentType) -> np.ndarray:
        """Get transformation matrix for component"""
        if component_type not in self.components:
            return np.eye(4)
        
        return self.components[component_type].get_component_transform()
    
    def get_full_body_transform(self) -> np.ndarray:
        """Get full body transformation"""
        # Combine all component transformations
        full_transform = np.eye(4)
        
        # Order: pelvis -> torso -> neck -> head
        component_order = [
            BodyComponentType.PELVIS,
            BodyComponentType.TORSO,
            BodyComponentType.NECK,
            BodyComponentType.HEAD
        ]
        
        for component_type in component_order:
            if component_type in self.components:
                full_transform = full_transform @ self.get_component_transform(component_type)
        
        return full_transform
    
    def validate_all_constraints(self) -> Dict[str, bool]:
        """Validate all joint constraints including angle limiters"""
        validation_results = {}
        
        for joint_id, joint in self.joint_registry.items():
            state = joint.current_state
            
            # Check angle limits
            angle_valid = (joint.constraints.min_angle <= state['angle'] <= joint.constraints.max_angle)
            
            # Check tilt X limits
            tilt_x_valid = (joint.constraints.tilt_x_min <= state['tilt_x'] <= joint.constraints.tilt_x_max)
            
            # Check point Y limits
            point_y_valid = (joint.constraints.point_y_min <= state['point_y'] <= joint.constraints.point_y_max)
            
            # Check velocity limits
            velocity_valid = abs(state['velocity']) <= joint.constraints.max_velocity
            
            # Check acceleration limits
            acceleration_valid = abs(state['acceleration']) <= joint.constraints.max_acceleration
            
            # Check angle limiter status
            limiter_status = joint.get_limiter_status()
            limiter_valid = not (limiter_status['active'] and 
                              abs(limiter_status['distance_to_max']) < limiter_status['hysteresis'])
            
            validation_results[joint_id] = all([angle_valid, tilt_x_valid, point_y_valid, 
                                             velocity_valid, acceleration_valid, limiter_valid])
        
        return validation_results
    
    def get_all_limiter_status(self) -> Dict[str, Dict[str, Any]]:
        """Get angle limiter status for all joints"""
        limiter_status = {}
        
        for joint_id, joint in self.joint_registry.items():
            limiter_status[joint_id] = joint.get_limiter_status()
        
        return limiter_status
    
    def configure_all_angle_limiters(self, enabled: bool = True, threshold: float = 0.95,
                                   smoothing: float = 0.1, hysteresis: float = 2.0):
        """Configure angle limiter for all joints"""
        for joint in self.joint_registry.values():
            joint.configure_angle_limiter(enabled, threshold, smoothing, hysteresis)
    
    def reset_all_angle_limiters(self):
        """Reset all angle limiters to default state"""
        for joint in self.joint_registry.values():
            joint.limiter_state['limited_angle'] = 0.0
            joint.limiter_state['limiting_active'] = False
            joint.limiter_state['hysteresis_state'] = 'normal'
            joint.limiter_state['last_limit_direction'] = 'none'
            joint.last_limit_time = 0.0
    
    def reset_to_neutral(self):
        """Reset all joints to neutral positions"""
        for joint in self.joint_registry.values():
            joint.set_target_angle(0.0, 0.0, 0.0, 0.0)
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get comprehensive system status"""
        return {
            "components": len(self.components),
            "joints": len(self.joint_registry),
            "signatures": len(self.signature_registry),
            "update_rate": self.update_rate,
            "running": self.running,
            "constraint_validation": self.validate_all_constraints(),
            "joint_states": {joint_id: joint.current_state for joint_id, joint in self.joint_registry.items()}
        }
    
    def export_configuration(self, filepath: str):
        """Export joint configuration to file"""
        config = {
            "components": {},
            "joints": {},
            "constraints": {}
        }
        
        for component_type, component in self.components.items():
            config["components"][component_type.value] = {
                "component_id": component.component_id,
                "mass": component.mass,
                "center_of_mass": component.center_of_mass.tolist()
            }
        
        for joint_id, joint in self.joint_registry.items():
            config["joints"][joint_id] = {
                "component_type": joint.component_type.value,
                "joint_type": joint.joint_type.value,
                "signature": joint.signature.signature_bytes.hex(),
                "current_state": joint.current_state
            }
            
            config["constraints"][joint_id] = {
                "min_angle": joint.constraints.min_angle,
                "max_angle": joint.constraints.max_angle,
                "max_velocity": joint.constraints.max_velocity,
                "max_acceleration": joint.constraints.max_acceleration,
                "max_torque": joint.constraints.max_torque,
                "tilt_x_min": joint.constraints.tilt_x_min,
                "tilt_x_max": joint.constraints.tilt_x_max,
                "point_y_min": joint.constraints.point_y_min,
                "point_y_max": joint.constraints.point_y_max
            }
        
        with open(filepath, 'w') as f:
            json.dump(config, f, indent=2)
    
    def import_configuration(self, filepath: str):
        """Import joint configuration from file"""
        with open(filepath, 'r') as f:
            config = json.load(f)
        
        # Import components
        for component_name, component_data in config["components"].items():
            component_type = BodyComponentType(component_name)
            if component_type in self.components:
                self.components[component_type].mass = component_data["mass"]
                self.components[component_type].center_of_mass = np.array(component_data["center_of_mass"])
        
        # Import joint states
        for joint_id, joint_data in config["joints"].items():
            if joint_id in self.joint_registry:
                self.joint_registry[joint_id].current_state = joint_data["current_state"]
        
        print(f"Configuration imported from {filepath}")


# Factory function
def create_rigid_body_controller() -> RigidBodyController:
    """Create rigid body controller with default configuration"""
    return RigidBodyController()


# Example usage
async def demo_rigid_body_control():
    """Demonstrate rigid body control system"""
    print("🦴 Rigid Body Control System Demo")
    
    # Create controller
    controller = create_rigid_body_controller()
    
    print(f"✅ Controller initialized with {len(controller.joint_registry)} joints")
    
    # Demo joint control
    print("\n🎮 Testing joint control:")
    
    # Set neck flexion
    success = controller.set_joint_angle("neck_flexion", 30.0, velocity=45.0, torque_percent=60.0)
    print(f"Neck flexion set to 30°: {'✅' if success else '❌'}")
    
    # Set shoulder flexion
    success = controller.set_joint_angle("shoulder_flexion_left", 90.0, velocity=60.0, torque_percent=75.0)
    print(f"Left shoulder flexion set to 90°: {'✅' if success else '❌'}")
    
    # Get control bytes
    neck_bytes = controller.get_joint_control_bytes("neck_flexion")
    print(f"Neck control bytes: {neck_bytes.hex() if neck_bytes else 'None'}")
    
    # Update from bytes
    if neck_bytes:
        success = controller.update_joint_from_bytes("neck_flexion", neck_bytes)
        print(f"Updated neck from bytes: {'✅' if success else '❌'}")
    
    # Show joint states
    print("\n📊 Current joint states:")
    for joint_id, state in controller.get_system_status()["joint_states"].items():
        print(f"  {joint_id}: angle={state['angle']:.1f}°, tilt_x={state['tilt_x']:.1f}°, point_y={state['point_y']:.1f}°")
    
    # Validate constraints
    print("\n🛡️ Constraint validation:")
    validation = controller.validate_all_constraints()
    for joint_id, valid in validation.items():
        print(f"  {joint_id}: {'✅' if valid else '❌'}")
    
    # Get all control bytes
    print("\n📦 All control bytes:")
    all_bytes = controller.get_all_control_bytes()
    for component, joints in all_bytes.items():
        print(f"  {component}:")
        for joint_id, bytes_data in joints.items():
            print(f"    {joint_id}: {bytes_data.hex()}")
    
    # Export configuration
    controller.export_configuration("rigid_body_config.json")
    print("\n💾 Configuration exported to rigid_body_config.json")
    
    # Reset to neutral
    controller.reset_to_neutral()
    print("\n🔄 Reset all joints to neutral position")


if __name__ == "__main__":
    asyncio.run(demo_rigid_body_control())
