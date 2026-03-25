import numpy as np
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass
from enum import Enum
from models.joint_system import Joint, MovementType, MovementRange
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ConstraintType(Enum):
    ANGULAR = "angular"
    VELOCITY = "velocity"
    ACCELERATION = "acceleration"
    COORDINATION = "coordination"
    BALANCE = "balance"
    COLLISION = "collision"


@dataclass
class ConstraintViolation:
    constraint_name: str
    joint_name: str
    movement_type: MovementType
    current_value: float
    limit_value: float
    violation_type: str
    severity: float  # 0.0 to 1.0


class AngularConstraint:
    def __init__(self, joint_name: str, movement_type: MovementType, 
                 min_angle: float, max_angle: float, soft_limits: bool = True):
        self.joint_name = joint_name
        self.movement_type = movement_type
        self.min_angle = min_angle
        self.max_angle = max_angle
        self.soft_limits = soft_limits
        self.constraint_name = f"angular_{joint_name}_{movement_type.value}"
        
        # Soft limit parameters
        self.soft_min = min_angle + (max_angle - min_angle) * 0.1 if soft_limits else min_angle
        self.soft_max = max_angle - (max_angle - min_angle) * 0.1 if soft_limits else max_angle
    
    def check_violation(self, current_angle: float) -> Optional[ConstraintViolation]:
        if current_angle < self.min_angle:
            return ConstraintViolation(
                constraint_name=self.constraint_name,
                joint_name=self.joint_name,
                movement_type=self.movement_type,
                current_value=current_angle,
                limit_value=self.min_angle,
                violation_type="below_minimum",
                severity=min(1.0, abs(current_angle - self.min_angle) / 10.0)
            )
        elif current_angle > self.max_angle:
            return ConstraintViolation(
                constraint_name=self.constraint_name,
                joint_name=self.joint_name,
                movement_type=self.movement_type,
                current_value=current_angle,
                limit_value=self.max_angle,
                violation_type="above_maximum",
                severity=min(1.0, abs(current_angle - self.max_angle) / 10.0)
            )
        return None
    
    def apply_correction(self, current_angle: float) -> float:
        if self.soft_limits:
            # Apply soft correction within soft limits
            if current_angle < self.soft_min:
                correction_factor = (current_angle - self.min_angle) / (self.soft_min - self.min_angle)
                return self.min_angle + (self.soft_min - self.min_angle) * correction_factor
            elif current_angle > self.soft_max:
                correction_factor = (self.max_angle - current_angle) / (self.max_angle - self.soft_max)
                return self.max_angle - (self.max_angle - self.soft_max) * correction_factor
        
        # Hard limit enforcement
        return np.clip(current_angle, self.min_angle, self.max_angle)


class VelocityConstraint:
    def __init__(self, joint_name: str, movement_type: MovementType, 
                 max_velocity: float, units: str = "degrees/sec"):
        self.joint_name = joint_name
        self.movement_type = movement_type
        self.max_velocity = max_velocity
        self.units = units
        self.constraint_name = f"velocity_{joint_name}_{movement_type.value}"
        self.last_angle: Optional[float] = None
        self.last_time: Optional[float] = None
    
    def check_violation(self, current_angle: float, current_time: float) -> Optional[ConstraintViolation]:
        if self.last_angle is None or self.last_time is None:
            self.last_angle = current_angle
            self.last_time = current_time
            return None
        
        time_diff = current_time - self.last_time
        if time_diff <= 0:
            return None
        
        velocity = abs(current_angle - self.last_angle) / time_diff
        
        if velocity > self.max_velocity:
            return ConstraintViolation(
                constraint_name=self.constraint_name,
                joint_name=self.joint_name,
                movement_type=self.movement_type,
                current_value=velocity,
                limit_value=self.max_velocity,
                violation_type="exceeds_max_velocity",
                severity=min(1.0, (velocity - self.max_velocity) / self.max_velocity)
            )
        
        self.last_angle = current_angle
        self.last_time = current_time
        return None
    
    def apply_correction(self, target_angle: float, current_angle: float, 
                        max_time_step: float) -> float:
        max_change = self.max_velocity * max_time_step
        angle_change = target_angle - current_angle
        
        if abs(angle_change) > max_change:
            return current_angle + np.sign(angle_change) * max_change
        return target_angle


class CoordinationConstraint:
    def __init__(self, primary_joint: str, primary_movement: MovementType,
                 secondary_joint: str, secondary_movement: MovementType,
                 coordination_function: Callable[[float], float]):
        self.primary_joint = primary_joint
        self.primary_movement = primary_movement
        self.secondary_joint = secondary_joint
        self.secondary_movement = secondary_movement
        self.coordination_function = coordination_function
        self.constraint_name = f"coordination_{primary_joint}_{secondary_joint}"
    
    def check_violation(self, primary_angle: float, secondary_angle: float) -> Optional[ConstraintViolation]:
        expected_secondary = self.coordination_function(primary_angle)
        deviation = abs(secondary_angle - expected_secondary)
        tolerance = 15.0  # degrees
        
        if deviation > tolerance:
            return ConstraintViolation(
                constraint_name=self.constraint_name,
                joint_name=self.secondary_joint,
                movement_type=self.secondary_movement,
                current_value=secondary_angle,
                limit_value=expected_secondary,
                violation_type="coordination_mismatch",
                severity=min(1.0, deviation / tolerance)
            )
        return None
    
    def apply_correction(self, primary_angle: float, secondary_angle: float) -> float:
        expected_secondary = self.coordination_function(primary_angle)
        # Blend current angle with expected coordination
        blend_factor = 0.7
        return secondary_angle * (1 - blend_factor) + expected_secondary * blend_factor


class BalanceConstraint:
    def __init__(self, base_joints: List[str], max_com_displacement: float = 0.1):
        self.base_joints = base_joints
        self.max_com_displacement = max_com_displacement
        self.constraint_name = "balance_center_of_mass"
    
    def calculate_center_of_mass(self, joint_positions: Dict[str, np.ndarray], 
                                joint_angles: Dict[str, Dict[str, float]]) -> np.ndarray:
        # Simplified COM calculation based on joint positions and angles
        total_mass = 0.0
        weighted_position = np.zeros(3)
        
        for joint_name in self.base_joints:
            if joint_name in joint_positions:
                # Assign masses based on body part (simplified)
                if "hip" in joint_name or "knee" in joint_name or "ankle" in joint_name:
                    mass = 5.0  # Lower body parts are heavier
                else:
                    mass = 2.0
                
                position = joint_positions[joint_name]
                weighted_position += position * mass
                total_mass += mass
        
        if total_mass > 0:
            return weighted_position / total_mass
        return np.zeros(3)
    
    def check_violation(self, joint_positions: Dict[str, np.ndarray], 
                       joint_angles: Dict[str, Dict[str, float]]) -> Optional[ConstraintViolation]:
        com = self.calculate_center_of_mass(joint_positions, joint_angles)
        
        # Check if COM is within support polygon (simplified as base area)
        base_center = np.array([0.0, 0.0, 0.0])
        displacement = np.linalg.norm(com[:2] - base_center[:2])  # Only x,y displacement
        
        if displacement > self.max_com_displacement:
            return ConstraintViolation(
                constraint_name=self.constraint_name,
                joint_name="center_of_mass",
                movement_type=MovementType.ABDUCTION,  # Placeholder
                current_value=displacement,
                limit_value=self.max_com_displacement,
                violation_type="balance_lost",
                severity=min(1.0, displacement / self.max_com_displacement)
            )
        return None


class MovementConstraintSystem:
    def __init__(self):
        self.angular_constraints: Dict[str, AngularConstraint] = {}
        self.velocity_constraints: Dict[str, VelocityConstraint] = {}
        self.coordination_constraints: Dict[str, CoordinationConstraint] = {}
        self.balance_constraint: Optional[BalanceConstraint] = None
        self.violations: List[ConstraintViolation] = []
        self.constraint_enabled: Dict[str, bool] = {}
    
    def add_angular_constraint(self, constraint: AngularConstraint) -> None:
        self.angular_constraints[constraint.constraint_name] = constraint
        self.constraint_enabled[constraint.constraint_name] = True
    
    def add_velocity_constraint(self, constraint: VelocityConstraint) -> None:
        self.velocity_constraints[constraint.constraint_name] = constraint
        self.constraint_enabled[constraint.constraint_name] = True
    
    def add_coordination_constraint(self, constraint: CoordinationConstraint) -> None:
        self.coordination_constraints[constraint.constraint_name] = constraint
        self.constraint_enabled[constraint.constraint_name] = True
    
    def set_balance_constraint(self, constraint: BalanceConstraint) -> None:
        self.balance_constraint = constraint
    
    def enable_constraint(self, constraint_name: str, enabled: bool = True) -> None:
        self.constraint_enabled[constraint_name] = enabled
    
    def check_all_constraints(self, joint_states: Dict[str, Dict[str, float]], 
                            joint_positions: Dict[str, np.ndarray],
                            current_time: float) -> List[ConstraintViolation]:
        self.violations = []
        
        # Check angular constraints
        for constraint_name, constraint in self.angular_constraints.items():
            if not self.constraint_enabled.get(constraint_name, True):
                continue
            
            if constraint.joint_name in joint_states:
                joint_state = joint_states[constraint.joint_name]
                if constraint.movement_type.value in joint_state:
                    current_angle = joint_state[constraint.movement_type.value]
                    violation = constraint.check_violation(current_angle)
                    if violation:
                        self.violations.append(violation)
        
        # Check velocity constraints
        for constraint_name, constraint in self.velocity_constraints.items():
            if not self.constraint_enabled.get(constraint_name, True):
                continue
            
            if constraint.joint_name in joint_states:
                joint_state = joint_states[constraint.joint_name]
                if constraint.movement_type.value in joint_state:
                    current_angle = joint_state[constraint.movement_type.value]
                    violation = constraint.check_violation(current_angle, current_time)
                    if violation:
                        self.violations.append(violation)
        
        # Check coordination constraints
        for constraint_name, constraint in self.coordination_constraints.items():
            if not self.constraint_enabled.get(constraint_name, True):
                continue
            
            if (constraint.primary_joint in joint_states and 
                constraint.secondary_joint in joint_states):
                primary_state = joint_states[constraint.primary_joint]
                secondary_state = joint_states[constraint.secondary_joint]
                
                if (constraint.primary_movement.value in primary_state and 
                    constraint.secondary_movement.value in secondary_state):
                    primary_angle = primary_state[constraint.primary_movement.value]
                    secondary_angle = secondary_state[constraint.secondary_movement.value]
                    violation = constraint.check_violation(primary_angle, secondary_angle)
                    if violation:
                        self.violations.append(violation)
        
        # Check balance constraint
        if self.balance_constraint and self.constraint_enabled.get("balance", True):
            violation = self.balance_constraint.check_violation(joint_positions, joint_states)
            if violation:
                self.violations.append(violation)
        
        return self.violations
    
    def apply_corrections(self, joint_states: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
        corrected_states = joint_states.copy()
        
        # Apply angular corrections
        for constraint_name, constraint in self.angular_constraints.items():
            if not self.constraint_enabled.get(constraint_name, True):
                continue
            
            if constraint.joint_name in corrected_states:
                joint_state = corrected_states[constraint.joint_name]
                if constraint.movement_type.value in joint_state:
                    current_angle = joint_state[constraint.movement_type.value]
                    corrected_angle = constraint.apply_correction(current_angle)
                    corrected_states[constraint.joint_name][constraint.movement_type.value] = corrected_angle
        
        # Apply coordination corrections
        for constraint_name, constraint in self.coordination_constraints.items():
            if not self.constraint_enabled.get(constraint_name, True):
                continue
            
            if (constraint.primary_joint in corrected_states and 
                constraint.secondary_joint in corrected_states):
                primary_state = corrected_states[constraint.primary_joint]
                secondary_state = corrected_states[constraint.secondary_joint]
                
                if (constraint.primary_movement.value in primary_state and 
                    constraint.secondary_movement.value in secondary_state):
                    primary_angle = primary_state[constraint.primary_movement.value]
                    secondary_angle = secondary_state[constraint.secondary_movement.value]
                    corrected_secondary = constraint.apply_correction(primary_angle, secondary_angle)
                    corrected_states[constraint.secondary_joint][constraint.secondary_movement.value] = corrected_secondary
        
        return corrected_states
    
    def get_violation_summary(self) -> Dict[str, any]:
        if not self.violations:
            return {"total_violations": 0, "max_severity": 0.0, "violations": []}
        
        total_violations = len(self.violations)
        max_severity = max(v.severity for v in self.violations)
        
        violations_by_type = {}
        for violation in self.violations:
            violation_type = violation.violation_type
            if violation_type not in violations_by_type:
                violations_by_type[violation_type] = []
            violations_by_type[violation_type].append(violation)
        
        return {
            "total_violations": total_violations,
            "max_severity": max_severity,
            "violations_by_type": violations_by_type,
            "critical_violations": [v for v in self.violations if v.severity > 0.7]
        }


def create_anatomical_constraints() -> MovementConstraintSystem:
    system = MovementConstraintSystem()
    
    # Angular constraints for major joints
    system.add_angular_constraint(AngularConstraint(
        joint_name="glenohumeral",
        movement_type=MovementType.FLEXION,
        min_angle=0, max_angle=180
    ))
    
    system.add_angular_constraint(AngularConstraint(
        joint_name="glenohumeral",
        movement_type=MovementType.ABDUCTION,
        min_angle=0, max_angle=180
    ))
    
    system.add_angular_constraint(AngularConstraint(
        joint_name="humeroulnar",
        movement_type=MovementType.FLEXION,
        min_angle=0, max_angle=150
    ))
    
    system.add_angular_constraint(AngularConstraint(
        joint_name="hip",
        movement_type=MovementType.FLEXION,
        min_angle=0, max_angle=120
    ))
    
    system.add_angular_constraint(AngularConstraint(
        joint_name="knee",
        movement_type=MovementType.FLEXION,
        min_angle=0, max_angle=140
    ))
    
    # Velocity constraints
    system.add_velocity_constraint(VelocityConstraint(
        joint_name="glenohumeral",
        movement_type=MovementType.FLEXION,
        max_velocity=90.0  # 90 degrees per second
    ))
    
    system.add_velocity_constraint(VelocityConstraint(
        joint_name="knee",
        movement_type=MovementType.FLEXION,
        max_velocity=120.0  # 120 degrees per second
    ))
    
    # Coordination constraints
    def hip_knee_coordination(hip_flexion: float) -> float:
        # When hip flexes, knee should flex proportionally
        return max(0, hip_flexion * 0.8)
    
    system.add_coordination_constraint(CoordinationConstraint(
        primary_joint="hip",
        primary_movement=MovementType.FLEXION,
        secondary_joint="knee",
        secondary_movement=MovementType.FLEXION,
        coordination_function=hip_knee_coordination
    ))
    
    # Balance constraint
    system.set_balance_constraint(BalanceConstraint(
        base_joints=["hip", "knee", "ankle"],
        max_com_displacement=0.15
    ))
    
    return system
