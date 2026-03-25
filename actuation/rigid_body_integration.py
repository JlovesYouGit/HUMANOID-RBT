#!/usr/bin/env python3
"""
Rigid Body Integration with Advanced Actuation System

This module integrates the rigid body control system with the advanced actuation
system, providing seamless coordination between byte-based joint controls and
voltage routing, muscle simulation, and LiDAR mapping.
"""

import asyncio
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
import time
import json

from .rigid_body_control import RigidBodyController, JointType, BodyComponentType
from .advanced_actuation_integration import AdvancedActuationSystem
from .voltage_routing import VoltageSignal, VoltageRoute
from .pseudo_muscle_system import PseudoMuscleSystem
from .neck_head_actuation import NeckMovementType, HeadRotationType
from .limb_actuation import LimbType, LimbMovementType


@dataclass
class RigidBodyActuationMapping:
    """Mapping between rigid body joints and actuation systems"""
    rigid_joint_id: str
    actuation_type: str  # "voltage", "muscle", "neck", "head", "limb"
    actuation_target: str
    conversion_factor: float = 1.0
    inverse_factor: float = 1.0
    
    def convert_to_actuation(self, rigid_angle: float) -> float:
        """Convert rigid body angle to actuation parameter"""
        return rigid_angle * self.conversion_factor
    
    def convert_from_actuation(self, actuation_value: float) -> float:
        """Convert actuation value back to rigid body angle"""
        return actuation_value * self.inverse_factor


@dataclass
class RigidBodyState:
    """Current state of the rigid body system"""
    joint_angles: Dict[str, float] = field(default_factory=dict)
    joint_velocities: Dict[str, float] = field(default_factory=dict)
    joint_torques: Dict[str, float] = field(default_factory=dict)
    tilt_angles: Dict[str, float] = field(default_factory=dict)  # X-axis tilts
    point_angles: Dict[str, float] = field(default_factory=dict)  # Y-axis points
    component_transforms: Dict[str, np.ndarray] = field(default_factory=dict)
    full_body_transform: np.ndarray = field(default_factory=lambda: np.eye(4))
    timestamp: float = field(default_factory=time.time)


class RigidBodyActuationIntegrator:
    """Integrator for rigid body control and advanced actuation"""
    
    def __init__(self, advanced_actuation: AdvancedActuationSystem):
        self.advanced_actuation = advanced_actuation
        self.rigid_controller = RigidBodyController()
        
        # State management
        self.current_state = RigidBodyState()
        self.previous_state = RigidBodyState()
        
        # Mapping configuration
        self.actuation_mappings: Dict[str, RigidBodyActuationMapping] = {}
        
        # Control parameters
        self.update_rate: float = 100.0  # Hz
        self.dt: float = 1.0 / self.update_rate
        self.running: bool = False
        
        # Synchronization parameters
        self.sync_tolerance: float = 0.1  # degrees
        self.max_sync_attempts: int = 3
        
        # Initialize mappings
        self._initialize_actuation_mappings()
    
    def _initialize_actuation_mappings(self):
        """Initialize mappings between rigid body joints and actuation systems"""
        # Neck mappings
        self.actuation_mappings["neck_flexion"] = RigidBodyActuationMapping(
            rigid_joint_id="neck_flexion",
            actuation_type="neck",
            actuation_target="flexion",
            conversion_factor=1.0,
            inverse_factor=1.0
        )
        
        self.actuation_mappings["neck_rotation"] = RigidBodyActuationMapping(
            rigid_joint_id="neck_rotation",
            actuation_type="neck",
            actuation_target="rotation",
            conversion_factor=1.0,
            inverse_factor=1.0
        )
        
        # Head mappings
        self.actuation_mappings["head_nod"] = RigidBodyActuationMapping(
            rigid_joint_id="head_nod",
            actuation_type="head",
            actuation_target="nod",
            conversion_factor=1.0,
            inverse_factor=1.0
        )
        
        self.actuation_mappings["head_shake"] = RigidBodyActuationMapping(
            rigid_joint_id="head_shake",
            actuation_type="head",
            actuation_target="shake",
            conversion_factor=1.0,
            inverse_factor=1.0
        )
        
        # Shoulder mappings
        self.actuation_mappings["shoulder_flexion_left"] = RigidBodyActuationMapping(
            rigid_joint_id="shoulder_flexion_left",
            actuation_type="limb",
            actuation_target="right_arm_flexion",  # Note: mapping to existing actuator
            conversion_factor=1.0,
            inverse_factor=1.0
        )
        
        self.actuation_mappings["shoulder_flexion_right"] = RigidBodyActuationMapping(
            rigid_joint_id="shoulder_flexion_right",
            actuation_type="limb",
            actuation_target="left_arm_flexion",  # Note: mapping to existing actuator
            conversion_factor=1.0,
            inverse_factor=1.0
        )
        
        # Hip mappings
        self.actuation_mappings["hip_flexion_left"] = RigidBodyActuationMapping(
            rigid_joint_id="hip_flexion_left",
            actuation_type="limb",
            actuation_target="right_leg_flexion",
            conversion_factor=1.0,
            inverse_factor=1.0
        )
        
        self.actuation_mappings["hip_flexion_right"] = RigidBodyActuationMapping(
            rigid_joint_id="hip_flexion_right",
            actuation_type="limb",
            actuation_target="left_leg_flexion",
            conversion_factor=1.0,
            inverse_factor=1.0
        )
    
    async def start(self):
        """Start the integration system"""
        print("🔧 Starting Rigid Body-Actuation Integration...")
        
        self.running = True
        
        # Start background synchronization
        asyncio.create_task(self._synchronization_loop())
        
        print("✅ Rigid Body-Actuation Integration started")
    
    async def stop(self):
        """Stop the integration system"""
        print("🛑 Stopping Rigid Body-Actuation Integration...")
        
        self.running = False
        
        print("✅ Rigid Body-Actuation Integration stopped")
    
    async def _synchronization_loop(self):
        """Background loop for synchronizing rigid body and actuation systems"""
        while self.running:
            try:
                # Update rigid body state
                await self._update_rigid_body_state()
                
                # Synchronize with actuation system
                await self._synchronize_with_actuation()
                
                # Update state tracking
                self.previous_state = self.current_state
                
                # Sleep for next cycle
                await asyncio.sleep(self.dt)
                
            except Exception as e:
                print(f"❌ Synchronization loop error: {e}")
                await asyncio.sleep(0.1)
    
    async def _update_rigid_body_state(self):
        """Update rigid body state from controller"""
        # Update joint angles
        for joint_id, joint in self.rigid_controller.joint_registry.items():
            state = joint.current_state
            
            self.current_state.joint_angles[joint_id] = state['angle']
            self.current_state.joint_velocities[joint_id] = state['velocity']
            self.current_state.joint_torques[joint_id] = state['torque']
            self.current_state.tilt_angles[joint_id] = state['tilt_x']
            self.current_state.point_angles[joint_id] = state['point_y']
        
        # Update component transforms
        for component_type, component in self.rigid_controller.components.items():
            self.current_state.component_transforms[component_type.value] = component.get_component_transform()
        
        # Update full body transform
        self.current_state.full_body_transform = self.rigid_controller.get_full_body_transform()
        
        # Update timestamp
        self.current_state.timestamp = time.time()
    
    async def _synchronize_with_actuation(self):
        """Synchronize rigid body state with actuation system"""
        for joint_id, mapping in self.actuation_mappings.items():
            try:
                # Get current rigid body angle
                rigid_angle = self.current_state.joint_angles.get(joint_id, 0.0)
                
                # Convert to actuation parameter
                actuation_value = mapping.convert_to_actuation(rigid_angle)
                
                # Apply to appropriate actuation system
                await self._apply_to_actuation_system(mapping, actuation_value)
                
            except Exception as e:
                print(f"❌ Error synchronizing joint {joint_id}: {e}")
    
    async def _apply_to_actuation_system(self, mapping: RigidBodyActuationMapping, value: float):
        """Apply value to appropriate actuation system"""
        if mapping.actuation_type == "neck":
            await self._apply_neck_actuation(mapping.actuation_target, value)
        elif mapping.actuation_type == "head":
            await self._apply_head_actuation(mapping.actuation_target, value)
        elif mapping.actuation_type == "limb":
            await self._apply_limb_actuation(mapping.actuation_target, value)
        elif mapping.actuation_type == "voltage":
            await self._apply_voltage_actuation(mapping.actuation_target, value)
        elif mapping.actuation_type == "muscle":
            await self._apply_muscle_actuation(mapping.actuation_target, value)
    
    async def _apply_neck_actuation(self, target: str, value: float):
        """Apply neck actuation"""
        neck_system = self.advanced_actuation.neck_head_system
        
        if target == "flexion":
            movement_type = NeckMovementType.FLEXION if value > 0 else NeckMovementType.EXTENSION
            await neck_system.execute_neck_movement(movement_type, abs(value), 0.1)
        elif target == "rotation":
            movement_type = NeckMovementType.ROTATION
            await neck_system.execute_neck_movement(movement_type, value, 0.1)
    
    async def _apply_head_actuation(self, target: str, value: float):
        """Apply head actuation"""
        head_system = self.advanced_actuation.neck_head_system
        
        if target == "nod":
            rotation_type = HeadRotationType.NOD
            await head_system.execute_head_rotation(rotation_type, value, 0.1)
        elif target == "shake":
            rotation_type = HeadRotationType.SHAKE
            await head_system.execute_head_rotation(rotation_type, value, 0.1)
    
    async def _apply_limb_actuation(self, target: str, value: float):
        """Apply limb actuation"""
        limb_system = self.advanced_actuation.limb_system
        
        # Map target to limb type and movement
        if "arm" in target:
            limb_type = LimbType.RIGHT_ARM if "right" in target else LimbType.LEFT_ARM
            movement_type = LimbMovementType.FLEXION if value > 0 else LimbMovementType.EXTENSION
        elif "leg" in target:
            limb_type = LimbType.RIGHT_LEG if "right" in target else LimbType.LEFT_LEG
            movement_type = LimbMovementType.FLEXION if value > 0 else LimbMovementType.EXTENSION
        else:
            return
        
        await limb_system.execute_limb_movement(limb_type, movement_type, abs(value), 0.1)
    
    async def _apply_voltage_actuation(self, target: str, value: float):
        """Apply voltage actuation"""
        voltage_system = self.advanced_actuation.voltage_routing
        
        # Create voltage signal based on value
        voltage = abs(value) * 0.05  # Scale to voltage range
        current = voltage * 0.01     # Scale current
        
        signal = VoltageSignal(
            source_id=f"rigid_body_{target}",
            target_bone=target,
            voltage=voltage,
            current=current,
            frequency=50.0,
            phase=0.0,
            route_type=VoltageRoute.BONE_TO_MUSCLE,
            priority=6
        )
        
        voltage_system.route_voltage_signal(signal)
    
    async def _apply_muscle_actuation(self, target: str, value: float):
        """Apply muscle actuation"""
        muscle_system = self.advanced_actuation.muscle_system
        
        # Convert value to activation level (0-1)
        activation = min(1.0, abs(value) / 180.0)
        
        # Activate muscle group
        muscle_system.activate_muscle_group(target, activation)
    
    def set_joint_angle_bytes(self, joint_id: str, control_bytes: bytes) -> bool:
        """Set joint angle using byte control"""
        # Update rigid body controller
        success = self.rigid_controller.update_joint_from_bytes(joint_id, control_bytes)
        
        if success:
            # Get mapping
            if joint_id in self.actuation_mappings:
                mapping = self.actuation_mappings[joint_id]
                
                # Get current angle
                angle = self.rigid_controller.get_joint_state(joint_id)['angle']
                
                # Convert and apply to actuation
                actuation_value = mapping.convert_to_actuation(angle)
                
                # Schedule async application
                asyncio.create_task(self._apply_to_actuation_system(mapping, actuation_value))
        
        return success
    
    def get_joint_control_bytes(self, joint_id: str) -> Optional[bytes]:
        """Get joint control bytes"""
        return self.rigid_controller.get_joint_control_bytes(joint_id)
    
    def set_joint_angle(self, joint_id: str, angle: float, velocity: float = 0.0,
                       acceleration: float = 0.0, torque_percent: float = 50.0) -> bool:
        """Set joint angle with automatic actuation synchronization"""
        # Set in rigid body controller
        success = self.rigid_controller.set_joint_angle(joint_id, angle, velocity, acceleration, torque_percent)
        
        if success:
            # Get mapping
            if joint_id in self.actuation_mappings:
                mapping = self.actuation_mappings[joint_id]
                
                # Convert and apply to actuation
                actuation_value = mapping.convert_to_actuation(angle)
                
                # Schedule async application
                asyncio.create_task(self._apply_to_actuation_system(mapping, actuation_value))
        
        return success
    
    def set_tilt_angle(self, joint_id: str, tilt_x: float) -> bool:
        """Set tilt X angle for joint"""
        if joint_id not in self.rigid_controller.joint_registry:
            return False
        
        joint = self.rigid_controller.joint_registry[joint_id]
        
        # Check tilt X limits
        if tilt_x < joint.constraints.tilt_x_min or tilt_x > joint.constraints.tilt_x_max:
            return False
        
        # Update tilt angle
        joint.current_state['tilt_x'] = tilt_x
        
        # Also update main angle if needed
        return self.set_joint_angle(joint_id, tilt_x)
    
    def set_point_angle(self, joint_id: str, point_y: float) -> bool:
        """Set point Y angle for joint"""
        if joint_id not in self.rigid_controller.joint_registry:
            return False
        
        joint = self.rigid_controller.joint_registry[joint_id]
        
        # Check point Y limits
        if point_y < joint.constraints.point_y_min or point_y > joint.constraints.point_y_max:
            return False
        
        # Update point angle
        joint.current_state['point_y'] = point_y
        
        # Also update main angle if needed
        return self.set_joint_angle(joint_id, point_y)
    
    def get_component_transform(self, component_type: BodyComponentType) -> np.ndarray:
        """Get component transformation matrix"""
        return self.rigid_controller.get_component_transform(component_type)
    
    def get_full_body_transform(self) -> np.ndarray:
        """Get full body transformation matrix"""
        return self.current_state.full_body_transform
    
    def get_rigid_body_state(self) -> RigidBodyState:
        """Get current rigid body state"""
        return self.current_state
    
    def validate_tilt_limits(self, joint_id: str, tilt_x: float) -> bool:
        """Validate tilt X limits"""
        if joint_id not in self.rigid_controller.joint_registry:
            return False
        
        joint = self.rigid_controller.joint_registry[joint_id]
        return joint.constraints.tilt_x_min <= tilt_x <= joint.constraints.tilt_x_max
    
    def validate_point_limits(self, joint_id: str, point_y: float) -> bool:
        """Validate point Y limits"""
        if joint_id not in self.rigid_controller.joint_registry:
            return False
        
        joint = self.rigid_controller.joint_registry[joint_id]
        return joint.constraints.point_y_min <= point_y <= joint.constraints.point_y_max
    
    def get_joint_limits(self, joint_id: str) -> Optional[Dict[str, float]]:
        """Get all limits for a joint"""
        if joint_id not in self.rigid_controller.joint_registry:
            return None
        
        joint = self.rigid_controller.joint_registry[joint_id]
        constraints = joint.constraints
        
        return {
            "min_angle": constraints.min_angle,
            "max_angle": constraints.max_angle,
            "tilt_x_min": constraints.tilt_x_min,
            "tilt_x_max": constraints.tilt_x_max,
            "point_y_min": constraints.point_y_min,
            "point_y_max": constraints.point_y_max,
            "max_velocity": constraints.max_velocity,
            "max_acceleration": constraints.max_acceleration,
            "max_torque": constraints.max_torque
        }
    
    def configure_angle_limiters(self, enabled: bool = True, threshold: float = 0.95,
                             smoothing: float = 0.1, hysteresis: float = 2.0) -> bool:
        """Configure angle limiters for all joints"""
        return self.rigid_controller.configure_all_angle_limiters(enabled, threshold, smoothing, hysteresis)
    
    def get_angle_limiter_status(self) -> Dict[str, Dict[str, Any]]:
        """Get angle limiter status for all joints"""
        return self.rigid_controller.get_all_limiter_status()
    
    def reset_angle_limiters(self) -> bool:
        """Reset all angle limiters to default state"""
        self.rigid_controller.reset_all_angle_limiters()
        return True
    
    def reset_to_neutral(self):
        """Reset all joints to neutral positions"""
        self.rigid_controller.reset_to_neutral()
        
        # Apply neutral positions to actuation systems
        for joint_id, mapping in self.actuation_mappings.items():
            asyncio.create_task(self._apply_to_actuation_system(mapping, 0.0))
    
    async def execute_complex_rigid_sequence(self, sequence: List[Dict[str, Any]]) -> bool:
        """Execute complex sequence of rigid body movements"""
        tasks = []
        
        for movement in sequence:
            joint_id = movement.get("joint_id")
            angle = movement.get("angle", 0.0)
            velocity = movement.get("velocity", 0.0)
            acceleration = movement.get("acceleration", 0.0)
            torque_percent = movement.get("torque_percent", 50.0)
            delay = movement.get("delay", 0.0)
            
            if delay > 0:
                await asyncio.sleep(delay)
            
            # Create task for movement
            task = asyncio.create_task(
                self._execute_rigid_movement(joint_id, angle, velocity, acceleration, torque_percent)
            )
            tasks.append(task)
        
        # Wait for all movements to complete
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        return all(isinstance(result, bool) and result for result in results)
    
    async def _execute_rigid_movement(self, joint_id: str, angle: float, velocity: float,
                                    acceleration: float, torque_percent: float) -> bool:
        """Execute individual rigid body movement"""
        try:
            # Set joint angle
            success = self.set_joint_angle(joint_id, angle, velocity, acceleration, torque_percent)
            
            if success:
                # Wait for movement to complete (simplified)
                duration = abs(angle) / max(velocity, 1.0) if velocity > 0 else 1.0
                await asyncio.sleep(duration)
            
            return success
            
        except Exception as e:
            print(f"❌ Error executing rigid movement: {e}")
            return False
    
    def get_integration_status(self) -> Dict[str, Any]:
        """Get integration system status"""
        return {
            "running": self.running,
            "update_rate": self.update_rate,
            "rigid_joints": len(self.rigid_controller.joint_registry),
            "actuation_mappings": len(self.actuation_mappings),
            "current_state": {
                "joint_count": len(self.current_state.joint_angles),
                "timestamp": self.current_state.timestamp,
                "sync_tolerance": self.sync_tolerance
            },
            "constraint_validation": self.rigid_controller.validate_all_constraints()
        }
    
    def export_integration_config(self, filepath: str):
        """Export integration configuration"""
        config = {
            "actuation_mappings": {},
            "joint_states": self.current_state.joint_angles,
            "integration_parameters": {
                "update_rate": self.update_rate,
                "sync_tolerance": self.sync_tolerance,
                "max_sync_attempts": self.max_sync_attempts
            }
        }
        
        for joint_id, mapping in self.actuation_mappings.items():
            config["actuation_mappings"][joint_id] = {
                "rigid_joint_id": mapping.rigid_joint_id,
                "actuation_type": mapping.actuation_type,
                "actuation_target": mapping.actuation_target,
                "conversion_factor": mapping.conversion_factor,
                "inverse_factor": mapping.inverse_factor
            }
        
        with open(filepath, 'w') as f:
            json.dump(config, f, indent=2)
        
        print(f"Integration configuration exported to {filepath}")


# Factory function
def create_rigid_body_integrator(advanced_actuation: AdvancedActuationSystem) -> RigidBodyActuationIntegrator:
    """Create rigid body integrator"""
    return RigidBodyActuationIntegrator(advanced_actuation)


# Example usage
async def demo_rigid_body_integration():
    """Demonstrate rigid body integration"""
    print("🦴🔗 Rigid Body-Actuation Integration Demo")
    
    # Create advanced actuation system
    from .advanced_actuation_integration import create_advanced_actuation_system
    advanced_actuation = create_advanced_actuation_system()
    
    # Start advanced actuation
    await advanced_actuation.start()
    
    # Create integrator
    integrator = create_rigid_body_integrator(advanced_actuation)
    
    # Start integrator
    await integrator.start()
    
    print(f"✅ Integration started with {len(integrator.rigid_controller.joint_registry)} joints")
    
    # Demo joint control
    print("\n🎮 Testing joint control:")
    
    # Set neck flexion with tilt limits
    success = integrator.set_tilt_angle("neck_flexion", 25.0)
    print(f"Neck tilt X set to 25°: {'✅' if success else '❌'}")
    
    # Set point Y limits
    success = integrator.set_point_angle("neck_flexion", 30.0)
    print(f"Neck point Y set to 30°: {'✅' if success else '❌'}")
    
    # Test byte control
    control_bytes = integrator.get_joint_control_bytes("neck_flexion")
    if control_bytes:
        success = integrator.set_joint_angle_bytes("neck_flexion", control_bytes)
        print(f"Neck updated from control bytes: {'✅' if success else '❌'}")
    
    # Test limits validation
    print("\n🛡️ Testing limits validation:")
    
    # Valid tilt
    valid = integrator.validate_tilt_limits("neck_flexion", 20.0)
    print(f"Tilt 20° valid: {'✅' if valid else '❌'}")
    
    # Invalid tilt (exceeds limit)
    invalid = integrator.validate_tilt_limits("neck_flexion", 50.0)
    print(f"Tilt 50° valid: {'✅' if invalid else '❌'}")
    
    # Valid point
    valid = integrator.validate_point_limits("neck_flexion", 45.0)
    print(f"Point 45° valid: {'✅' if valid else '❌'}")
    
    # Invalid point (exceeds limit)
    invalid = integrator.validate_point_limits("neck_flexion", 95.0)
    print(f"Point 95° valid: {'✅' if invalid else '❌'}")
    
    # Complex sequence
    print("\n🎬 Testing complex sequence:")
    sequence = [
        {"joint_id": "neck_flexion", "angle": 30.0, "velocity": 45.0, "delay": 0.5},
        {"joint_id": "shoulder_flexion_left", "angle": 90.0, "velocity": 60.0, "delay": 0.5},
        {"joint_id": "hip_flexion_left", "angle": 45.0, "velocity": 30.0, "delay": 0.5},
        {"joint_id": "neck_flexion", "angle": 0.0, "velocity": 30.0, "delay": 1.0},
        {"joint_id": "shoulder_flexion_left", "angle": 0.0, "velocity": 60.0, "delay": 0.5},
        {"joint_id": "hip_flexion_left", "angle": 0.0, "velocity": 30.0, "delay": 0.5}
    ]
    
    success = await integrator.execute_complex_rigid_sequence(sequence)
    print(f"Complex sequence executed: {'✅' if success else '❌'}")
    
    # Show status
    print("\n📊 Integration status:")
    status = integrator.get_integration_status()
    print(f"  Running: {status['running']}")
    print(f"  Update rate: {status['update_rate']} Hz")
    print(f"  Rigid joints: {status['rigid_joints']}")
    print(f"  Actuation mappings: {status['actuation_mappings']}")
    
    # Export configuration
    integrator.export_integration_config("rigid_body_integration_config.json")
    print("\n💾 Integration configuration exported")
    
    # Reset
    integrator.reset_to_neutral()
    print("\n🔄 Reset to neutral position")
    
    # Stop systems
    await integrator.stop()
    await advanced_actuation.stop()
    
    print("\n🎉 Demo completed!")


if __name__ == "__main__":
    asyncio.run(demo_rigid_body_integration())
