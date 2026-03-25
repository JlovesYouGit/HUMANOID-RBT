"""
Advanced Kinematics for Human Motion System

This module provides forward and inverse kinematics solvers
for humanoid robots with anatomically accurate joint structures.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
from enum import Enum
import scipy.optimize
from models.joint_system import Joint, MovementType


class JointType(Enum):
    REVOLUTE = "revolute"
    PRISMATIC = "prismatic"
    SPHERICAL = "spherical"
    UNIVERSAL = "universal"


@dataclass
class DHParameter:
    """Denavit-Hartenberg parameter for robotic kinematics"""
    a: float  # Link length
    alpha: float  # Link twist
    d: float  # Link offset
    theta: float  # Joint angle


@dataclass
class JointLimits:
    """Joint limits for kinematic calculations"""
    min_angle: float
    max_angle: float
    max_velocity: float
    max_acceleration: float


@dataclass
class KinematicChain:
    """Kinematic chain for a limb or body segment"""
    name: str
    joints: List[str]
    dh_parameters: List[DHParameter]
    joint_limits: Dict[str, JointLimits]
    end_effector_name: str


class ForwardKinematics:
    """Forward kinematics solver for humanoid robots"""
    
    def __init__(self, joint_definitions: Dict[str, Joint]):
        self.joint_definitions = joint_definitions
        self.transformation_cache = {}
    
    def dh_transform_matrix(self, dh_param: DHParameter) -> np.ndarray:
        """Create transformation matrix from DH parameters"""
        a, alpha, d, theta = dh_param.a, dh_param.alpha, dh_param.d, dh_param.theta
        
        ct = np.cos(theta)
        st = np.sin(theta)
        ca = np.cos(alpha)
        sa = np.sin(alpha)
        
        return np.array([
            [ct, -st*ca, st*sa, a*ct],
            [st, ct*ca, -ct*sa, a*st],
            [0, sa, ca, d],
            [0, 0, 0, 1]
        ])
    
    def joint_transform_matrix(self, joint_name: str, joint_angle: float, 
                              movement_type: MovementType) -> np.ndarray:
        """Create transformation matrix for a specific joint movement"""
        joint = self.joint_definitions.get(joint_name)
        if not joint:
            return np.eye(4)
        
        position = joint.position
        angle_rad = np.radians(joint_angle)
        
        # Create rotation based on movement type
        if movement_type in [MovementType.FLEXION, MovementType.EXTENSION]:
            # Rotation around local X-axis (sagittal plane)
            rotation = np.array([
                [1, 0, 0, 0],
                [0, np.cos(angle_rad), -np.sin(angle_rad), 0],
                [0, np.sin(angle_rad), np.cos(angle_rad), 0],
                [0, 0, 0, 1]
            ])
        elif movement_type in [MovementType.ABDUCTION, MovementType.ADDUCTION]:
            # Rotation around local Z-axis (frontal plane)
            rotation = np.array([
                [np.cos(angle_rad), -np.sin(angle_rad), 0, 0],
                [np.sin(angle_rad), np.cos(angle_rad), 0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1]
            ])
        elif movement_type in [MovementType.INTERNAL_ROTATION, MovementType.EXTERNAL_ROTATION]:
            # Rotation around local Y-axis (transverse plane)
            rotation = np.array([
                [np.cos(angle_rad), 0, np.sin(angle_rad), 0],
                [0, 1, 0, 0],
                [-np.sin(angle_rad), 0, np.cos(angle_rad), 0],
                [0, 0, 0, 1]
            ])
        else:
            rotation = np.eye(4)
        
        # Combine translation and rotation
        translation = np.eye(4)
        translation[:3, 3] = position
        
        return translation @ rotation
    
    def calculate_end_effector_position(self, joint_chain: List[str], 
                                      joint_angles: Dict[str, Dict[str, float]],
                                      base_transform: np.ndarray = None) -> np.ndarray:
        """Calculate end-effector position for a kinematic chain"""
        if base_transform is None:
            base_transform = np.eye(4)
        
        current_transform = base_transform.copy()
        
        for joint_name in joint_chain:
            if joint_name in joint_angles:
                joint_state = joint_angles[joint_name]
                
                # Apply each movement type for the joint
                for movement_type, angle in joint_state.items():
                    if angle != 0:  # Only apply non-zero movements
                        try:
                            movement_enum = MovementType(movement_type)
                            joint_transform = self.joint_transform_matrix(
                                joint_name, angle, movement_enum
                            )
                            current_transform = current_transform @ joint_transform
                        except ValueError:
                            continue  # Skip invalid movement types
        
        # Extract position from transformation matrix
        return current_transform[:3, 3]
    
    def calculate_full_pose(self, joint_states: Dict[str, Dict[str, float]]) -> Dict[str, np.ndarray]:
        """Calculate positions for all joints in the system"""
        positions = {}
        
        # Start with root position
        positions['root'] = np.array([0.0, 0.0, 0.0])
        
        # Calculate positions for each joint based on hierarchy
        for joint_name, joint in self.joint_definitions.items():
            if joint_name in joint_states:
                # Find the kinematic chain from root to this joint
                chain = self._find_kinematic_chain(joint_name)
                
                if chain:
                    position = self.calculate_end_effector_position(
                        chain, joint_states
                    )
                    positions[joint_name] = position
        
        return positions
    
    def _find_kinematic_chain(self, joint_name: str) -> Optional[List[str]]:
        """Find kinematic chain from root to specified joint"""
        chain = []
        current = joint_name
        
        while current:
            chain.insert(0, current)
            joint = self.joint_definitions.get(current)
            if not joint or not joint.parent_joint:
                break
            current = joint.parent_joint
        
        return chain if chain else None


class InverseKinematics:
    """Inverse kinematics solver for humanoid robots"""
    
    def __init__(self, forward_kinematics: ForwardKinematics):
        self.fk = forward_kinematics
        self.joint_definitions = forward_kinematics.joint_definitions
    
    def jacobian_numerical(self, joint_chain: List[str], 
                          joint_angles: Dict[str, Dict[str, float]],
                          delta: float = 0.001) -> np.ndarray:
        """Calculate Jacobian matrix numerically"""
        end_effector_pos = self.fk.calculate_end_effector_position(
            joint_chain, joint_angles
        )
        
        jacobian = np.zeros((3, len(joint_chain)))
        
        for i, joint_name in enumerate(joint_chain):
            if joint_name in joint_angles:
                # Perturb each joint slightly
                perturbed_angles = joint_angles.copy()
                
                # Find the first non-zero movement to perturb
                for movement_type, angle in joint_angles[joint_name].items():
                    perturbed_angles[joint_name][movement_type] = angle + delta
                    break
                
                perturbed_pos = self.fk.calculate_end_effector_position(
                        joint_chain, perturbed_angles
                    )
                
                # Calculate partial derivative
                jacobian[:, i] = (perturbed_pos - end_effector_pos) / delta
        
        return jacobian
    
    def ik_jacobian_transpose(self, joint_chain: List[str],
                           target_position: np.ndarray,
                           initial_angles: Dict[str, Dict[str, float]],
                           max_iterations: int = 100,
                           tolerance: float = 0.001,
                           alpha: float = 0.1) -> Optional[Dict[str, Dict[str, float]]]:
        """Inverse kinematics using Jacobian transpose method"""
        current_angles = initial_angles.copy()
        
        for iteration in range(max_iterations):
            current_pos = self.fk.calculate_end_effector_position(
                joint_chain, current_angles
            )
            
            error = target_position - current_pos
            error_magnitude = np.linalg.norm(error)
            
            if error_magnitude < tolerance:
                return current_angles
            
            # Calculate Jacobian
            jacobian = self.jacobian_numerical(joint_chain, current_angles)
            
            # Jacobian transpose method
            delta_angles = alpha * jacobian.T @ error
            
            # Update joint angles
            for i, joint_name in enumerate(joint_chain):
                if joint_name in current_angles:
                    # Find the first movement type to update
                    for movement_type in current_angles[joint_name]:
                        current_angles[joint_name][movement_type] += delta_angles[i]
                        break
            
            # Apply joint limits
            current_angles = self._apply_joint_limits(current_angles)
        
        return None  # Solution not found
    
    def ik_optimization(self, joint_chain: List[str],
                       target_position: np.ndarray,
                       initial_angles: Dict[str, Dict[str, float]],
                       max_iterations: int = 1000) -> Optional[Dict[str, Dict[str, float]]]:
        """Inverse kinematics using numerical optimization"""
        def objective_function(angle_vector):
            # Convert vector back to dictionary format
            angles_dict = {}
            idx = 0
            
            for joint_name in joint_chain:
                if joint_name in initial_angles:
                    angles_dict[joint_name] = {}
                    for movement_type in initial_angles[joint_name]:
                        angles_dict[joint_name][movement_type] = angle_vector[idx]
                        idx += 1
            
            # Calculate position error
            current_pos = self.fk.calculate_end_effector_position(
                joint_chain, angles_dict
            )
            
            return np.linalg.norm(current_pos - target_position)
        
        # Convert initial angles to vector
        initial_vector = []
        for joint_name in joint_chain:
            if joint_name in initial_angles:
                for angle in initial_angles[joint_name].values():
                    initial_vector.append(angle)
        
        # Define bounds based on joint limits
        bounds = []
        for joint_name in joint_chain:
            joint = self.joint_definitions.get(joint_name)
            if joint:
                for movement_range in joint.movement_ranges:
                    bounds.append((movement_range.min_angle, movement_range.max_angle))
        
        # Optimize
        result = scipy.optimize.minimize(
            objective_function,
            initial_vector,
            method='L-BFGS-B',
            bounds=bounds,
            options={'maxiter': max_iterations}
        )
        
        if result.success:
            # Convert result back to dictionary format
            angles_dict = {}
            idx = 0
            
            for joint_name in joint_chain:
                if joint_name in initial_angles:
                    angles_dict[joint_name] = {}
                    for movement_type in initial_angles[joint_name]:
                        angles_dict[joint_name][movement_type] = result.x[idx]
                        idx += 1
            
            return angles_dict
        
        return None
    
    def _apply_joint_limits(self, joint_angles: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
        """Apply joint limits to angle values"""
        limited_angles = joint_angles.copy()
        
        for joint_name, movements in joint_angles.items():
            joint = self.joint_definitions.get(joint_name)
            if joint:
                limited_angles[joint_name] = {}
                for movement_type, angle in movements.items():
                    movement_range = joint.get_movement_range(MovementType(movement_type))
                    if movement_range:
                        limited_angle = np.clip(angle, movement_range.min_angle, movement_range.max_angle)
                        limited_angles[joint_name][movement_type] = limited_angle
                    else:
                        limited_angles[joint_name][movement_type] = angle
        
        return limited_angles


class HumanoidKinematics:
    """Specialized kinematics for humanoid robots"""
    
    def __init__(self, joint_definitions: Dict[str, Joint]):
        self.fk = ForwardKinematics(joint_definitions)
        self.ik = InverseKinematics(self.fk)
        
        # Define common kinematic chains
        self.left_arm_chain = ['root', 'left_shoulder', 'left_elbow', 'left_wrist']
        self.right_arm_chain = ['root', 'right_shoulder', 'right_elbow', 'right_wrist']
        self.left_leg_chain = ['root', 'left_hip', 'left_knee', 'left_ankle']
        self.right_leg_chain = ['root', 'right_hip', 'right_knee', 'right_ankle']
    
    def reach_position(self, arm: str, target_position: np.ndarray,
                     current_angles: Dict[str, Dict[str, float]]) -> Optional[Dict[str, Dict[str, float]]]:
        """Calculate joint angles to reach target position with specified arm"""
        if arm.lower() == 'left':
            chain = self.left_arm_chain
            prefix = 'left'
        elif arm.lower() == 'right':
            chain = self.right_arm_chain
            prefix = 'right'
        else:
            return None
        
        # Filter angles for the specified arm
        arm_angles = {}
        for joint_name in chain:
            if joint_name in current_angles:
                arm_angles[joint_name] = current_angles[joint_name]
        
        # Solve IK
        result = self.ik.ik_optimization(chain, target_position, arm_angles)
        
        return result
    
    def calculate_walking_trajectory(self, step_length: float, step_height: float,
                                   num_steps: int = 20) -> List[Dict[str, Dict[str, float]]]:
        """Calculate joint trajectory for walking motion"""
        trajectory = []
        
        for step in range(num_steps):
            t = step / (num_steps - 1)
            
            # Simple walking pattern
            # Hip flexion/extension
            hip_flexion = 30 * np.sin(2 * np.pi * t)
            
            # Knee flexion
            knee_flexion = max(0, 60 * np.sin(2 * np.pi * t))
            
            # Ankle movement
            ankle_flexion = 15 * np.sin(2 * np.pi * t)
            
            step_angles = {
                'left_hip': {'flexion': hip_flexion},
                'left_knee': {'flexion': knee_flexion},
                'left_ankle': {'dorsiflexion': ankle_flexion},
                'right_hip': {'flexion': -hip_flexion},
                'right_knee': {'flexion': knee_flexion if t > 0.5 else 0},
                'right_ankle': {'dorsiflexion': -ankle_flexion}
            }
            
            trajectory.append(step_angles)
        
        return trajectory
    
    def calculate_balance_correction(self, current_com: np.ndarray,
                                   target_com: np.ndarray) -> Dict[str, Dict[str, float]]:
        """Calculate joint corrections for balance"""
        com_error = target_com - current_com
        
        # Simple proportional control for balance
        correction_angles = {}
        
        # Ankle strategy for small disturbances
        if abs(com_error[0]) < 0.1:  # Small forward/backward error
            correction_angles['left_ankle'] = {'plantarflexion': com_error[0] * 100}
            correction_angles['right_ankle'] = {'plantarflexion': com_error[0] * 100}
        
        # Hip strategy for larger disturbances
        elif abs(com_error[0]) < 0.2:  # Medium forward/backward error
            correction_angles['left_hip'] = {'flexion': com_error[0] * 50}
            correction_angles['right_hip'] = {'flexion': com_error[0] * 50}
        
        # Step strategy for very large disturbances
        else:
            # Would trigger stepping motion
            pass
        
        return correction_angles


def create_humanoid_kinematics(joint_definitions: Dict[str, Joint]) -> HumanoidKinematics:
    """Create humanoid kinematics system from joint definitions"""
    return HumanoidKinematics(joint_definitions)


# Example usage
if __name__ == "__main__":
    from models.joint_system import create_anatomical_joints
    
    # Create joint system
    joint_system = create_anatomical_joints()
    
    # Create kinematics solver
    humanoid_kinematics = create_humanoid_kinematics(joint_system.joints)
    
    # Test forward kinematics
    test_joint_states = {
        'left_shoulder': {'abduction': 45.0, 'flexion': 30.0},
        'left_elbow': {'flexion': 60.0},
        'left_wrist': {'flexion': 20.0}
    }
    
    positions = humanoid_kinematics.fk.calculate_full_pose(test_joint_states)
    print(f"🦴 Joint positions: {len(positions)} joints calculated")
    
    # Test inverse kinematics
    target_pos = np.array([0.3, 1.2, 0.1])
    ik_result = humanoid_kinematics.reach_position('left', target_pos, test_joint_states)
    
    if ik_result:
        print(f"🎯 IK solution found for target position {target_pos}")
        for joint, angles in ik_result.items():
            print(f"   {joint}: {angles}")
    else:
        print(f"❌ No IK solution found for target position {target_pos}")
    
    # Test walking trajectory
    walking_trajectory = humanoid_kinematics.calculate_walking_trajectory(
        step_length=0.5, step_height=0.1, num_steps=10
    )
    print(f"🚶 Walking trajectory: {len(walking_trajectory)} steps generated")
