#!/usr/bin/env python3
"""
Hardware-Integrated Human Motion System

This version includes:
- MOSFET H-bridge motor control
- Microcontroller interface with BJT switching
- Precision voltage/current regulation
- Hardware-level motion control
- Real-time motor monitoring
- Integration with sensing and AI systems
"""

import asyncio
import argparse
import sys
import os
import time
import signal
import numpy as np
from typing import List
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from models.joint_system import create_anatomical_joints, MovementType
from models.mesh_system import create_basic_human_mesh
from models.mesh_loader import MeshLoader, RiggedCharacter
from animation.continuous_motion import (
    ContinuousMotionController, 
    ContinuousMotionGenerator,
    ContinuousMotionLoop,
    MotionTarget
)
from ai.gemini_controller import GeminiMovementController, MovementLibrary
from constraints.movement_constraints import create_anatomical_constraints
from visualization.web_interface import MotionSystemWebInterface
from robotics.ros_integration import create_robotics_integration
from robotics.kinematics import create_humanoid_kinematics
from sensing.electrode_field import ElectrodeFieldSystem, ElectrodeFieldLoop
from sensing.perception_controller import PerceptionController
from actuation.advanced_actuation_integration import create_advanced_actuation_system
from actuation.rigid_body_integration import create_rigid_body_integrator
from actuation.liquid_mesh_control import create_liquid_mesh_controller
from actuation.liquid_rigid_integration import create_liquid_rigid_integrator
from control.manual_control_registry import create_manual_control_registry
from control.cpu_test_bench import create_cpu_test_bench
from actuation.adaptive_mesh_system import create_adaptive_mesh_system
from ai.humanoid_ai_tester import create_humanoid_ai_tester
from hardware.motor_control import MotorController, HBridgeConfig, MOSFETSpec
from hardware.microcontroller_interface import (
    MicrocontrollerInterface, 
    PrecisionMotorController,
    RegulationCommand
)


class HardwareIntegratedMotionSystem:
    """Hardware-integrated motion system with MOSFET control"""
    
    def __init__(self, gemini_api_key: str = None, use_ros: bool = False, 
                 mesh_file: str = None, update_rate: float = 60.0,
                 enable_hardware: bool = True):
        """Initialize hardware-integrated motion system"""
        print("🚀 Initializing Hardware-Integrated Human Motion System...")
        
        # Core systems
        self.body_system = create_anatomical_joints()
        self.constraint_system = create_anatomical_constraints()
        
        # Mesh system
        if mesh_file and Path(mesh_file).exists():
            print(f"📁 Loading mesh from: {mesh_file}")
            self.body_mesh = self._load_mesh_file(mesh_file)
        else:
            print("🏗️ Creating default humanoid mesh")
            self.body_mesh = create_basic_human_mesh()
        
        print("✅ Core systems initialized")
        
        # Continuous motion controller
        self.motion_controller = ContinuousMotionController(
            self.body_system, update_rate
        )
        self.motion_generator = ContinuousMotionGenerator(self.motion_controller)
        self.motion_loop = ContinuousMotionLoop(self.motion_controller)
        
        print("✅ Continuous motion system initialized")
        
        # Hardware control systems
        if enable_hardware:
            self.motor_controller = MotorController()
            self.mcu_interface = MicrocontrollerInterface()
            self.precision_controller = PrecisionMotorController()
            
            # Initialize motor configurations
            self._initialize_motor_configurations()
            
            print("✅ Hardware control systems initialized")
        else:
            self.motor_controller = None
            self.mcu_interface = None
            self.precision_controller = None
            print("⚠️  Hardware control disabled")
        
        # Sensing systems
        self.electrode_field_system = ElectrodeFieldSystem(
            self.body_mesh, self.body_system
        )
        self.electrode_field_loop = ElectrodeFieldLoop(
            self.electrode_field_system
        )
        
        # Perception controller
        self.perception_controller = PerceptionController(
            self.electrode_field_system,
            self.body_system,
            self.motion_controller
        )
        
        print("✅ Sensing and perception systems initialized")
        
        # AI Controller
        self.gemini_controller = None
        if gemini_api_key:
            self.gemini_controller = GeminiMovementController(gemini_api_key)
            print("✅ Gemini AI controller initialized")
        else:
            print("⚠️  Gemini API key not provided - AI features disabled")
        
        # Robotics Integration
        self.ros_interface, self.urdf_generator, self.kinematics_solver = create_robotics_integration(
            robot_name="hardware_human_robot",
            use_ros=use_ros
        )
        
        # Kinematics Solver
        self.humanoid_kinematics = create_humanoid_kinematics(self.body_system.joints)
        
        print("✅ Robotics and kinematics systems initialized")
        
        # Advanced Actuation System
        self.advanced_actuation = create_advanced_actuation_system(
            motor_controller if enable_hardware else None,
            self.body_mesh
        )
        
        print("✅ Advanced actuation system initialized")
        
        # Rigid Body Integration
        self.rigid_body_integrator = create_rigid_body_integrator(self.advanced_actuation)
        
        print("✅ Rigid body integration initialized")
        
        # Liquid Mesh Control
        self.liquid_mesh_controller = create_liquid_mesh_controller()
        
        print("✅ Liquid mesh controller initialized")
        
        # Liquid-Rigid Integration
        self.liquid_rigid_integrator = create_liquid_rigid_integrator(
            self.liquid_mesh_controller,
            self.rigid_body_integrator.rigid_controller,
            self.advanced_actuation
        )
        
        print("✅ Liquid-rigid integration initialized")
        
        # Manual Control Registry
        self.manual_control_registry = create_manual_control_registry()
        
        print("✅ Manual control registry initialized")
        
        # CPU Test Bench
        self.cpu_test_bench = create_cpu_test_bench(max_workers=2)
        
        print("✅ CPU test bench initialized")
        
        # Adaptive Mesh System
        self.adaptive_mesh_system = create_adaptive_mesh_system()
        
        print("✅ Adaptive mesh system initialized")
        
        # Humanoid AI Tester
        self.humanoid_ai_tester = create_humanoid_ai_tester()
        
        print("✅ Humanoid AI tester initialized")
        
        # Movement Library
        self.movement_library = MovementLibrary()
        
        # System state
        self.running = False
        self.update_task = None
        self.hardware_enabled = enable_hardware
        
        # Hardware monitoring
        self.motor_states = {}
        self.regulation_states = {}
        
        # Setup signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        print("🎯 Hardware-Integrated Human Motion System ready!")
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals"""
        print(f"\n🛑 Received signal {signum}, shutting down gracefully...")
        self.stop()
    
    def _load_mesh_file(self, mesh_file: str):
        """Load mesh from file"""
        if mesh_file.endswith('.blend'):
            rigged_char = MeshLoader.create_rigged_character_from_blend(mesh_file)
            if rigged_char:
                return self._rigged_character_to_mesh(rigged_char)
        
        elif mesh_file.endswith(('.obj', '.fbx')):
            mesh_data = MeshLoader.load_obj_file(mesh_file) if mesh_file.endswith('.obj') else None
            if mesh_data:
                return self._mesh_data_to_body_mesh(mesh_data)
        
        print(f"⚠️  Could not load mesh file: {mesh_file}, using default")
        return create_basic_human_mesh()
    
    def _rigged_character_to_mesh(self, rigged_char: RiggedCharacter):
        """Convert rigged character to body mesh format"""
        from models.mesh_system import BodyMesh, MeshBodyPart
        
        body_mesh = BodyMesh()
        
        mesh_part = MeshBodyPart(
            name="full_body",
            vertices=rigged_char.vertices,
            faces=rigged_char.faces,
            joint_connections={},
            color=(0.8, 0.7, 0.6)
        )
        
        for joint_name in rigged_char.skeleton:
            if joint_name in rigged_char.skinning_weights:
                weights = rigged_char.skinning_weights[joint_name]
                influenced_vertices = np.where(weights > 0.1)[0]
                mesh_part.joint_connections[joint_name] = influenced_vertices
        
        body_mesh.add_part(mesh_part)
        return body_mesh
    
    def _mesh_data_to_body_mesh(self, mesh_data):
        """Convert mesh data to body mesh format"""
        from models.mesh_system import BodyMesh, MeshBodyPart
        
        body_mesh = BodyMesh()
        
        mesh_part = MeshBodyPart(
            name="imported_mesh",
            vertices=mesh_data['vertices'],
            faces=mesh_data['faces'],
            joint_connections={},
            color=(0.7, 0.7, 0.7)
        )
        
        body_mesh.add_part(mesh_part)
        return body_mesh
    
    def _initialize_motor_configurations(self):
        """Initialize motor configurations for major joints"""
        from hardware.motor_control import BridgeConfiguration, MOSFETType
        
        # Get MOSFET specifications
        n_channel_specs = self.mcu_interface.bjt_specs if self.mcu_interface else {}
        
        # Create motor configurations for major joints
        motor_configs = {
            # Right arm
            "right_shoulder": HBridgeConfig(
                bridge_type=BridgeConfiguration.H_BRIDGE,
                high_side_mosfets=[MOSFETSpec(
                    part_number="IRF3205",
                    mosfet_type=MOSFETType.N_CHANNEL,
                    vds_max=55.0,
                    id_max=110.0,
                    rds_on=8.0,
                    vgs_th=3.0,
                    qg=150.0,
                    co_ss=1800.0,
                    power_rating=200.0,
                    thermal_resistance=0.6
                )],
                low_side_mosfets=[MOSFETSpec(
                    part_number="IRLZ44N",
                    mosfet_type=MOSFETType.N_CHANNEL,
                    vds_max=55.0,
                    id_max=47.0,
                    rds_on=22.0,
                    vgs_th=2.0,
                    qg=63.0,
                    co_ss=310.0,
                    power_rating=150.0,
                    thermal_resistance=0.8
                )],
                gate_driver_voltage=12.0,
                dead_time_ns=100.0,
                current_sense_resistor=0.1,
                voltage_rating=24.0
            ),
            
            # Left arm
            "left_shoulder": HBridgeConfig(
                bridge_type=BridgeConfiguration.H_BRIDGE,
                high_side_mosfets=[n_channel_specs.get("IRF3205")],
                low_side_mosfets=[n_channel_specs.get("IRLZ44N")],
                gate_driver_voltage=12.0,
                dead_time_ns=100.0,
                current_sense_resistor=0.1,
                voltage_rating=24.0
            ),
            
            # Right elbow
            "right_elbow": HBridgeConfig(
                bridge_type=BridgeConfiguration.HALF_BRIDGE,
                high_side_mosfets=[n_channel_specs.get("IRF3205")],
                low_side_mosfets=[n_channel_specs.get("IRLZ44N")],
                gate_driver_voltage=12.0,
                dead_time_ns=50.0,
                current_sense_resistor=0.05,
                voltage_rating=12.0
            ),
            
            # Left elbow
            "left_elbow": HBridgeConfig(
                bridge_type=BridgeConfiguration.HALF_BRIDGE,
                high_side_mosfets=[n_channel_specs.get("IRF3205")],
                low_side_mosfets=[n_channel_specs.get("IRLZ44N")],
                gate_driver_voltage=12.0,
                dead_time_ns=50.0,
                current_sense_resistor=0.05,
                voltage_rating=12.0
            ),
            
            # Right wrist
            "right_wrist": HBridgeConfig(
                bridge_type=BridgeConfiguration.HALF_BRIDGE,
                high_side_mosfets=[n_channel_specs.get("IRF3205")],
                low_side_mosfets=[n_channel_specs.get("IRLZ44N")],
                gate_driver_voltage=5.0,
                dead_time_ns=25.0,
                current_sense_resistor=0.02,
                voltage_rating=5.0
            ),
            
            # Left wrist
            "left_wrist": HBridgeConfig(
                bridge_type=BridgeConfiguration.HALF_BRIDGE,
                high_side_mosfets=[n_channel_specs.get("IRF3205")],
                low_side_mosfets=[n_channel_specs.get("IRLZ44N")],
                gate_driver_voltage=5.0,
                dead_time_ns=25.0,
                current_sense_resistor=0.02,
                voltage_rating=5.0
            )
        }
        
        # Add motors to controller
        for motor_id, config in motor_configs.items():
            self.motor_controller.add_motor(motor_id, config)
            
            # Setup precision control for major joints
            if self.precision_controller:
                self.precision_controller.setup_precision_motor_control(
                    motor_id, 
                    voltage_channel=f"{motor_id}_voltage",
                    current_channel=f"{motor_id}_current"
                )
        
        print(f"✅ Initialized {len(motor_configs)} motor configurations")
    
    async def start(self):
        """Start hardware-integrated motion system"""
        print("🎬 Starting hardware-integrated motion system...")
        
        self.running = True
        
        # Start motion loop
        await self.motion_loop.start()
        
        # Start electrode field loop
        await self.electrode_field_loop.start()
        
        # Add perception callback
        self.perception_controller.add_intent_callback(self._on_movement_intent)
        
        # Add hardware monitoring callbacks
        if self.hardware_enabled:
            self.motor_controller.add_update_callback(self._on_motor_update)
            self.mcu_interface.add_update_callback(self._on_regulation_update)
            
            # Start regulation loops
            regulation_task, motor_task = await self.precision_controller.start_regulation_loops()
            
            # Start motor monitoring
            motor_monitor_task = asyncio.create_task(
                self.motor_controller.monitor_motors(update_rate=200.0)
            )
        
        # Start liquid-rigid integration
        await self.liquid_rigid_integrator.start_integration()
        
        # Start manual control registry
        await self.manual_control_registry.start_auto_calibration()
        
        # Start rigid body integration
        await self.rigid_body_integrator.start()
        
        # Start advanced actuation system
        await self.advanced_actuation.start()
        
        print("✅ Hardware-integrated motion system started")
    
    async def stop(self):
        """Stop hardware-integrated motion system"""
        print("🛑 Stopping hardware-integrated motion system...")
        
        self.running = False
        
        # Emergency stop all motors
        if self.hardware_enabled and self.motor_controller:
            self.motor_controller.emergency_stop_all()
        
        # Stop all motions smoothly
        self.motion_controller.stop_all_motions()
        
        # Stop motion loop
        await self.motion_loop.stop()
        
        # Stop electrode field loop
        await self.electrode_field_loop.stop()
        
        # Cleanup hardware
        if self.hardware_enabled:
            if self.precision_controller:
                self.precision_controller.cleanup()
            if self.mcu_interface:
                self.mcu_interface.cleanup()
            if self.motor_controller:
                self.motor_controller.cleanup_all()
        
        # Stop liquid-rigid integration
        await self.liquid_rigid_integrator.stop_integration()
        
        # Stop manual control registry
        self.manual_control_registry.cleanup()
        
        # Stop rigid body integration
        await self.rigid_body_integrator.stop()
        
        # Stop advanced actuation system
        await self.advanced_actuation.stop()
        
        print("✅ Hardware-integrated motion system stopped")
    
    async def _on_movement_intent(self, movement_intent):
        """Handle detected movement intent with hardware execution"""
        print(f"🎯 Detected movement intent: {movement_intent.intent_type.value} "
              f"(confidence: {movement_intent.confidence:.2f})")
        
        # Convert hardware adjustments to motor commands
        await self._execute_hardware_movement(movement_intent)
    
    async def _execute_hardware_movement(self, movement_intent):
        """Execute movement using hardware motor control"""
        if not self.hardware_enabled:
            return
        
        # Map movement intent to motor commands
        motor_commands = []
        
        for adjustment_key, angle_adjustment in movement_intent.required_adjustments.items():
            joint_name, movement_type = adjustment_key.split('_', 1)
            
            # Convert angle adjustment to motor parameters
            if joint_name in ["right_shoulder", "left_shoulder", 
                              "right_elbow", "left_elbow",
                              "right_wrist", "left_wrist"]:
                
                # Calculate voltage and current based on movement
                voltage = self._angle_to_voltage(angle_adjustment, joint_name)
                current = self._angle_to_current(angle_adjustment, joint_name)
                
                # Determine direction
                direction = 1 if angle_adjustment > 0 else -1 if angle_adjustment < 0 else 0
                
                # Create motor command
                from hardware.motor_control import MotorCommand
                motor_command = MotorCommand(
                    motor_id=joint_name,
                    duty_cycle=abs(angle_adjustment) / 180.0,  # Normalize to 0-1
                    direction=direction,
                    brake=(direction == 0),
                    current_limit=current
                )
                
                motor_commands.append(motor_command)
                
                # Set precision regulation
                if self.precision_controller:
                    self.precision_controller.set_precision_motor_command(
                        joint_name, voltage, current, direction
                    )
        
        # Execute motor commands
        for command in motor_commands:
            success = self.motor_controller.set_motor_command(command.motor_id, command)
            if success:
                print(f"⚡ Motor command executed: {command.motor_id} "
                      f"(duty: {command.duty_cycle:.2f}, dir: {command.direction})")
            else:
                print(f"❌ Motor command failed: {command.motor_id}")
    
    def _angle_to_voltage(self, angle: float, joint_name: str) -> float:
        """Convert angle to voltage for motor control"""
        # Voltage mapping based on joint characteristics
        voltage_mappings = {
            "shoulder": 12.0,  # High torque for shoulder
            "elbow": 8.0,     # Medium torque for elbow
            "wrist": 5.0       # Low torque for wrist
        }
        
        base_voltage = 5.0  # Base voltage
        joint_type = joint_name.split('_')[0] if '_' in joint_name else joint_name
        
        for key, voltage in voltage_mappings.items():
            if key in joint_type:
                base_voltage = voltage
                break
        
        # Scale voltage based on angle magnitude
        voltage_scale = min(1.0, abs(angle) / 90.0)  # Normalize to 90°
        return base_voltage * voltage_scale
    
    def _angle_to_current(self, angle: float, joint_name: str) -> float:
        """Convert angle to current limit for motor control"""
        # Current mapping based on joint requirements
        current_mappings = {
            "shoulder": 10.0,  # High current for shoulder
            "elbow": 5.0,      # Medium current for elbow
            "wrist": 2.0        # Low current for wrist
        }
        
        base_current = 2.0  # Base current
        joint_type = joint_name.split('_')[0] if '_' in joint_name else joint_name
        
        for key, current in current_mappings.items():
            if key in joint_type:
                base_current = current
                break
        
        # Scale current based on angle magnitude and speed
        current_scale = min(1.0, abs(angle) / 45.0)  # Normalize to 45°
        return base_current * (0.5 + 0.5 * current_scale)  # Minimum 50% for safety
    
    async def _on_motor_update(self, motor_states):
        """Handle motor state updates"""
        self.motor_states = motor_states
        
        # Check for fault conditions
        for motor_id, state in motor_states.items():
            if state.fault_flags:
                print(f"⚠️  Motor {motor_id} faults: {state.fault_flags}")
                
                # Take corrective action
                await self._handle_motor_fault(motor_id, state)
    
    async def _handle_motor_fault(self, motor_id: str, motor_state):
        """Handle motor fault conditions"""
        if "overcurrent" in motor_state.fault_flags:
            print(f"🛑 Overcurrent fault on {motor_id}, reducing power")
            # Reduce current limit
            if self.precision_controller:
                from hardware.microcontroller_interface import RegulationCommand
                reduction_cmd = RegulationCommand(
                    channel_id=f"{motor_id}_current",
                    target_voltage=12.0,
                    target_current=motor_state.actual_current * 0.8,  # Reduce by 20%
                    regulation_mode="current",
                    enable=True
                )
                self.mcu_interface.set_regulation_command(reduction_cmd)
        
        if "overtemperature" in motor_state.fault_flags:
            print(f"🔥 Overtemperature fault on {motor_id}, shutting down")
            # Emergency stop for this motor
            if self.motor_controller:
                self.motor_controller.motors[motor_id].emergency_stop()
    
    async def _on_regulation_update(self, regulation_data):
        """Handle regulation system updates"""
        self.regulation_states = regulation_data
        
        # Log regulation performance
        for channel_id, data in regulation_data.items():
            if "current_voltage" in data and "target_voltage" in data:
                error = abs(data["current_voltage"] - data["target_voltage"])
                if error > 0.5:  # 0.5V error threshold
                    print(f"⚠️  Regulation error on {channel_id}: {error:.3f}V")
    
    def start_hardware_pattern(self, pattern_name: str):
        """Start predefined hardware movement pattern"""
        if not self.hardware_enabled:
            print("⚠️  Hardware control not enabled")
            return
        
        patterns = {
            "reach": {
                "right_shoulder": {"voltage": 12.0, "current": 8.0, "direction": 1},
                "right_elbow": {"voltage": 8.0, "current": 5.0, "direction": 1},
                "right_wrist": {"voltage": 5.0, "current": 2.0, "direction": 1},
            },
            "retract": {
                "right_shoulder": {"voltage": 12.0, "current": 8.0, "direction": -1},
                "right_elbow": {"voltage": 8.0, "current": 5.0, "direction": -1},
                "right_wrist": {"voltage": 5.0, "current": 2.0, "direction": -1},
            },
            "grasp": {
                "right_wrist": {"voltage": 5.0, "current": 3.0, "direction": 1},
                "left_wrist": {"voltage": 5.0, "current": 3.0, "direction": 1},
            },
            "release": {
                "right_wrist": {"voltage": 5.0, "current": 3.0, "direction": -1},
                "left_wrist": {"voltage": 5.0, "current": 3.0, "direction": -1},
            }
        }
        
        if pattern_name in patterns:
            pattern = patterns[pattern_name]
            
            # Execute pattern commands
            for joint_name, params in pattern.items():
                if self.precision_controller:
                    self.precision_controller.set_precision_motor_command(
                        joint_name, params["voltage"], params["current"], params["direction"]
                    )
            
            print(f"⚡ Hardware pattern executed: {pattern_name}")
    
    async def process_command(self, command: str) -> dict:
        """Process natural language command with hardware execution"""
        if not self.gemini_controller:
            return {
                "success": False,
                "error": "Gemini AI controller not initialized"
            }
        
        result = await self.gemini_controller.process_natural_language_command(command)
        
        if result["success"]:
            # Convert to hardware motion
            await self._convert_result_to_hardware_motion(result)
        
        return result
    
    async def _convert_result_to_hardware_motion(self, result):
        """Convert AI result to hardware motion"""
        if "sequence" in result:
            sequence_data = result["sequence"]
            
            for command in sequence_data.get("commands", []):
                # Map AI commands to hardware patterns
                if "wave" in command.get("movement_type", "").lower():
                    self.start_hardware_pattern("reach")
                    await asyncio.sleep(1.0)
                    self.start_hardware_pattern("retract")
                elif "walk" in command.get("movement_type", "").lower():
                    # Walking would be more complex - simplified for demo
                    self.start_hardware_pattern("reach")
                    await asyncio.sleep(0.5)
                    self.start_hardware_pattern("retract")
    
    def get_system_status(self) -> dict:
        """Get current system status"""
        motion_status = self.motion_controller.get_motion_status()
        
        base_status = {
            "running": self.running,
            "total_joints": len(self.body_system.joints),
            "current_joint_states": self.body_system.get_full_body_state(),
            "motion_status": motion_status,
            "update_rate": self.motion_controller.update_rate,
            "ros_enabled": hasattr(self.ros_interface, 'joint_state_pub'),
            "kinematics_ready": True,
            "hardware_enabled": self.hardware_enabled
        }
        
        # Add hardware status
        if self.hardware_enabled:
            hardware_status = {
                "motors_configured": len(self.motor_controller.motors),
                "motor_states": len(self.motor_states),
                "regulation_channels": len(self.mcu_interface.regulation_channels) if self.mcu_interface else 0,
                "mcu_status": self.mcu_interface.get_system_status() if self.mcu_interface else {}
            }
            base_status["hardware"] = hardware_status
        
        # Add sensing status
        field_status = self.electrode_field_system.get_system_status()
        base_status["electrode_field"] = field_status
        
        perception_status = self.perception_controller.get_perception_status()
        base_status["perception"] = perception_status
        
        return base_status
    
    async def demo_rigid_body_control(self):
        """Demonstrate rigid body control capabilities"""
        print("🦴 Rigid Body Control Demonstration...")
        
        if not self.running:
            await self.start()
        
        # Demo 1: Joint control with byte encoding
        print("\n1. Testing joint control with byte encoding...")
        
        # Set neck flexion with tilt limits
        success = self.rigid_body_integrator.set_tilt_angle("neck_flexion", 25.0)
        print(f"Neck tilt X set to 25°: {'✅' if success else '❌'}")
        
        # Set point Y limits
        success = self.rigid_body_integrator.set_point_angle("neck_flexion", 30.0)
        print(f"Neck point Y set to 30°: {'✅' if success else '❌'}")
        
        # Test byte control
        control_bytes = self.rigid_body_integrator.get_joint_control_bytes("neck_flexion")
        if control_bytes:
            success = self.rigid_body_integrator.set_joint_angle_bytes("neck_flexion", control_bytes)
            print(f"Neck updated from control bytes: {'✅' if success else '❌'}")
        
        await asyncio.sleep(2.0)
        
        # Demo 2: Tilt and point limits validation
        print("\n2. Testing tilt and point limits validation...")
        
        # Valid tilt
        valid = self.rigid_body_integrator.validate_tilt_limits("neck_flexion", 20.0)
        print(f"Tilt 20° valid: {'✅' if valid else '❌'}")
        
        # Invalid tilt (exceeds limit)
        invalid = self.rigid_body_integrator.validate_tilt_limits("neck_flexion", 50.0)
        print(f"Tilt 50° valid: {'✅' if invalid else '❌'}")
        
        # Valid point
        valid = self.rigid_body_integrator.validate_point_limits("neck_flexion", 45.0)
        print(f"Point 45° valid: {'✅' if valid else '❌'}")
        
        # Invalid point (exceeds limit)
        invalid = self.rigid_body_integrator.validate_point_limits("neck_flexion", 95.0)
        print(f"Point 95° valid: {'✅' if invalid else '❌'}")
        
        await asyncio.sleep(2.0)
        
        # Demo 3: Complex rigid body sequence
        print("\n3. Testing complex rigid body sequence...")
        sequence = [
            {"joint_id": "neck_flexion", "angle": 30.0, "velocity": 45.0, "delay": 0.5},
            {"joint_id": "shoulder_flexion_left", "angle": 90.0, "velocity": 60.0, "delay": 0.5},
            {"joint_id": "hip_flexion_left", "angle": 45.0, "velocity": 30.0, "delay": 0.5},
            {"joint_id": "neck_flexion", "angle": 0.0, "velocity": 30.0, "delay": 1.0},
            {"joint_id": "shoulder_flexion_left", "angle": 0.0, "velocity": 60.0, "delay": 0.5},
            {"joint_id": "hip_flexion_left", "angle": 0.0, "velocity": 30.0, "delay": 0.5}
        ]
        
        success = await self.rigid_body_integrator.execute_complex_rigid_sequence(sequence)
        print(f"Complex sequence executed: {'✅' if success else '❌'}")
        
        await asyncio.sleep(3.0)
        
        # Demo 4: Component transforms
        print("\n4. Testing component transforms...")
        from actuation.rigid_body_control import BodyComponentType
        
        # Get component transforms
        neck_transform = self.rigid_body_integrator.get_component_transform(BodyComponentType.NECK)
        torso_transform = self.rigid_body_integrator.get_component_transform(BodyComponentType.TORSO)
        full_transform = self.rigid_body_integrator.get_full_body_transform()
        
        print(f"Neck transform shape: {neck_transform.shape}")
        print(f"Torso transform shape: {torso_transform.shape}")
        print(f"Full body transform shape: {full_transform.shape}")
        
        await asyncio.sleep(2.0)
        
        # Demo 5: Joint limits and constraints
        print("\n5. Testing joint limits and constraints...")
        for joint_id in ["neck_flexion", "shoulder_flexion_left", "hip_flexion_left"]:
            limits = self.rigid_body_integrator.get_joint_limits(joint_id)
            if limits:
                print(f"  {joint_id}:")
                print(f"    Angle range: {limits['min_angle']:.1f}° to {limits['max_angle']:.1f}°")
                print(f"    Tilt X range: {limits['tilt_x_min']:.1f}° to {limits['tilt_x_max']:.1f}°")
                print(f"    Point Y range: {limits['point_y_min']:.1f}° to {limits['point_y_max']:.1f}°")
                print(f"    Max velocity: {limits['max_velocity']:.1f}°/s")
                print(f"    Max torque: {limits['max_torque']:.1f} Nm")
        
        await asyncio.sleep(2.0)
        
        # Demo 6: Data signatures
        print("\n6. Testing data signatures...")
        rigid_controller = self.rigid_body_integrator.rigid_controller
        
        for joint_id, joint in rigid_controller.joint_registry.items():
            signature_hex = joint.signature.signature_bytes.hex()
            print(f"  {joint_id}: {signature_hex}")
            
            # Verify signature
            test_bytes = joint.signature.signature_bytes
            is_valid = joint.signature.verify_signature(test_bytes)
            print(f"    Signature valid: {'✅' if is_valid else '❌'}")
        
        await asyncio.sleep(2.0)
        
        # Show integration status
        status = self.rigid_body_integrator.get_integration_status()
        print("\n📊 Rigid Body Integration Status:")
        print(f"   Running: {status['running']}")
        print(f"   Update rate: {status['update_rate']} Hz")
        print(f"   Rigid joints: {status['rigid_joints']}")
        print(f"   Actuation mappings: {status['actuation_mappings']}")
        print(f"   Constraint validation: {status['constraint_validation']}")
        
        # Export configuration
        self.rigid_body_integrator.export_integration_config("rigid_body_integration_config.json")
        print("\n💾 Integration configuration exported")
        
        # Reset to neutral
        self.rigid_body_integrator.reset_to_neutral()
        print("\n🔄 Reset to neutral position")
        
        print("\n🎉 Rigid Body Control Demonstration Complete!")
    
    def set_rigid_joint_angle(self, joint_id: str, angle: float, velocity: float = 0.0,
                            acceleration: float = 0.0, torque_percent: float = 50.0) -> bool:
        """Set rigid body joint angle"""
        return self.rigid_body_integrator.set_joint_angle(joint_id, angle, velocity, acceleration, torque_percent)
    
    def set_rigid_tilt_angle(self, joint_id: str, tilt_x: float) -> bool:
        """Set rigid body tilt X angle"""
        return self.rigid_body_integrator.set_tilt_angle(joint_id, tilt_x)
    
    def set_rigid_point_angle(self, joint_id: str, point_y: float) -> bool:
        """Set rigid body point Y angle"""
        return self.rigid_body_integrator.set_point_angle(joint_id, point_y)
    
    def get_rigid_joint_state(self, joint_id: str) -> Optional[dict]:
        """Get rigid body joint state"""
        return self.rigid_body_integrator.rigid_controller.get_joint_state(joint_id)
    
    def get_rigid_control_bytes(self, joint_id: str) -> Optional[bytes]:
        """Get rigid body joint control bytes"""
        return self.rigid_body_integrator.get_joint_control_bytes(joint_id)
    
    def set_rigid_joint_from_bytes(self, joint_id: str, control_bytes: bytes) -> bool:
        """Set rigid body joint from control bytes"""
        return self.rigid_body_integrator.set_joint_angle_bytes(joint_id, control_bytes)
    
    def configure_angle_limiters(self, enabled: bool = True, threshold: float = 0.95,
                              smoothing: float = 0.1, hysteresis: float = 2.0) -> bool:
        """Configure angle limiters for all joints"""
        return self.rigid_body_integrator.configure_angle_limiters(enabled, threshold, smoothing, hysteresis)
    
    def get_angle_limiter_status(self) -> Optional[dict]:
        """Get angle limiter status for all joints"""
        return self.rigid_body_integrator.get_angle_limiter_status()
    
    def reset_angle_limiters(self) -> bool:
        """Reset all angle limiters to default state"""
        return self.rigid_body_integrator.reset_angle_limiters()
    
    def apply_liquid_movement(self, region_id: str, movement_vector: List[float], 
                            force_magnitude: float = 100.0) -> bool:
        """Apply external movement to liquid mesh region"""
        import numpy as np
        movement_array = np.array(movement_vector)
        return self.liquid_rigid_integrator.apply_external_movement(region_id, movement_array, force_magnitude)
    
    def set_liquid_properties(self, density: float = 1000.0, viscosity: float = 0.001,
                            mass_distribution_factor: float = 1.2) -> bool:
        """Set liquid properties for all regions"""
        from actuation.liquid_mesh_control import LiquidProperties
        properties = LiquidProperties(
            density=density,
            viscosity=viscosity,
            mass_distribution_factor=mass_distribution_factor
        )
        self.liquid_rigid_integrator.set_liquid_properties(properties)
        return True
    
    def set_skin_properties(self, thickness: float = 0.005, elasticity: float = 1e6,
                          containment_factor: float = 0.95) -> bool:
        """Set skin properties for all regions"""
        from actuation.liquid_mesh_control import SkinLayerProperties
        properties = SkinLayerProperties(
            thickness=thickness,
            elasticity=elasticity,
            containment_factor=containment_factor
        )
        self.liquid_rigid_integrator.set_skin_properties(properties)
        return True
    
    def get_liquid_mesh_status(self) -> Optional[dict]:
        """Get liquid mesh system status"""
        return self.liquid_rigid_integrator.get_integration_status()
    
    def get_region_status(self, region_id: str) -> Optional[dict]:
        """Get detailed status for specific liquid region"""
        return self.liquid_rigid_integrator.get_region_detailed_status(region_id)
    
    async def execute_manual_command(self, command: str, **kwargs) -> dict:
        """Execute manual command through registry"""
        return await self.manual_control_registry.execute_manual_command(command, **kwargs)
    
    def get_manual_control_status(self) -> dict:
        """Get manual control registry status"""
        return self.manual_control_registry.get_registry_status()
    
    async def run_test_suite(self, suite_id: str, parallel: bool = None) -> dict:
        """Run CPU test suite"""
        results = await self.cpu_test_bench.run_test_suite(suite_id, parallel)
        
        # Convert TestResult objects to dictionaries
        return {test_id: {
            'test_name': result.test_name,
            'success': result.success,
            'duration': result.duration,
            'metrics': result.metrics,
            'errors': result.errors,
            'warnings': result.warnings,
            'resource_usage': result.resource_usage
        } for test_id, result in results.items()}
    
    def get_test_statistics(self) -> dict:
        """Get CPU test bench statistics"""
        return self.cpu_test_bench.get_test_statistics()
    
    def export_test_results(self, filepath: str):
        """Export CPU test results"""
        self.cpu_test_bench.export_test_results(filepath)
    
    def export_calibration_data(self, filepath: str):
        """Export manual control calibration data"""
        self.manual_control_registry.export_calibration_data(filepath)
    
    def import_calibration_data(self, filepath: str):
        """Import manual control calibration data"""
        self.manual_control_registry.import_calibration_data(filepath)
    
    async def optimize_adaptive_mesh(self, movement_data: Optional[dict] = None) -> dict:
        """Optimize adaptive mesh system"""
        # Convert movement data format
        mesh_movement_data = {}
        if movement_data:
            mesh_movement_data = {k: v for k, v in movement_data.items() if isinstance(v, dict)}
        
        # Optimize joint endpoints
        optimized_joints = await self.adaptive_mesh_system.optimize_all_joints(mesh_movement_data)
        
        # Optimize body regions
        optimized_regions = await self.adaptive_mesh_system.optimize_body_regions()
        
        return {
            'optimized_joints': len(optimized_joints),
            'optimized_regions': len(optimized_regions),
            'joint_results': {jid: {
                'original_diameter': joint.original_diameter,
                'optimal_diameter': joint.optimal_diameter,
                'improvement': (joint.original_diameter - joint.optimal_diameter) / joint.original_diameter
            } for jid, joint in optimized_joints.items()},
            'region_results': {rid: {
                'movement_efficiency': region.movement_efficiency,
                'coordination_score': region.coordination_score,
                'improvement': region.movement_efficiency - 0.5
            } for rid, region in optimized_regions.items()}
        }
    
    def get_adaptive_mesh_status(self) -> dict:
        """Get adaptive mesh system status"""
        return self.adaptive_mesh_system.get_optimization_results()
    
    def export_mesh_data(self, filepath: str):
        """Export adaptive mesh data"""
        self.adaptive_mesh_system.export_mesh_data(filepath)
    
    async def test_humanoid_ai(self) -> dict:
        """Test humanoid AI actions"""
        print("🤖 Testing Humanoid AI Actions...")
        
        # Run comprehensive AI tests
        test_report = await self.humanoid_ai_tester.test_ai_actions()
        
        return test_report
    
    async def execute_ai_action(self, action_type: str, parameters: dict = None, 
                              precision: float = 1.0, duration: float = 2.0) -> dict:
        """Execute specific AI action"""
        from ai.humanoid_ai_tester import AIAction, ActionType
        
        # Convert action type string to enum
        action_type_map = {
            'move_forward': ActionType.MOVE_FORWARD,
            'move_backward': ActionType.MOVE_BACKWARD,
            'turn_left': ActionType.TURN_LEFT,
            'turn_right': ActionType.TURN_RIGHT,
            'wave_hand': ActionType.WAVE_HAND,
            'nod_head': ActionType.NOD_HEAD,
            'reach_up': ActionType.REACH_UP,
            'squat': ActionType.SQUAT,
            'stand_up': ActionType.STAND_UP,
            'grasp_object': ActionType.GRASP_OBJECT,
            'step_over': ActionType.STEP_OVER,
            'balance': ActionType.BALANCE,
        }
        
        if action_type not in action_type_map:
            raise ValueError(f"Unknown action type: {action_type}")
        
        # Create action
        action = AIAction(
            action_type=action_type_map[action_type],
            parameters=parameters or {},
            precision=precision,
            duration=duration
        )
        
        # Execute action
        response = await self.humanoid_ai_tester._execute_ai_action(action)
        
        return {
            'success': response.success,
            'precision': response.actual_precision,
            'completion_time': response.completion_time,
            'stability_score': response.stability_score,
            'energy_consumption': response.energy_consumption,
            'joint_movements': response.joint_movements,
            'center_of_mass_shift': response.center_of_mass_shift.tolist()
        }
    
    def get_ai_tester_status(self) -> dict:
        """Get humanoid AI tester status"""
        return {
            'current_position': self.humanoid_ai_tester.current_position.tolist(),
            'current_orientation': self.humanoid_ai_tester.current_orientation.tolist(),
            'center_of_mass': self.humanoid_ai_tester.center_of_mass.tolist(),
            'balance_score': self.humanoid_ai_tester.balance_score,
            'total_energy_used': self.humanoid_ai_tester.energy_used,
            'joint_angles': self.humanoid_ai_tester.joint_angles,
            'action_history_count': len(self.humanoid_ai_tester.action_history),
            'last_action': self.humanoid_ai_tester.action_history[-1] if self.humanoid_ai_tester.action_history else None
        }
    
    async def demo_liquid_mesh_control(self):
        """Demonstrate liquid mesh control capabilities"""
        print("🌊 Liquid Mesh Control Demonstration...")
        
        if not self.running:
            await self.start()
        
        # Demo 1: Apply liquid movements
        print("\n1. Testing liquid movement application...")
        
        # Apply movement to torso
        success = self.apply_liquid_movement('torso', [1, 0, 0], 200.0)
        print(f"Applied torso liquid movement: {'✅' if success else '❌'}")
        
        # Apply movement to arms
        success = self.apply_liquid_movement('left_arm', [-1, 1, 0], 150.0)
        print(f"Applied left arm liquid movement: {'✅' if success else '❌'}")
        
        success = self.apply_liquid_movement('right_arm', [1, -1, 0], 150.0)
        print(f"Applied right arm liquid movement: {'✅' if success else '❌'}")
        
        await asyncio.sleep(2.0)
        
        # Demo 2: Custom liquid properties
        print("\n2. Testing custom liquid properties...")
        
        success = self.set_liquid_properties(
            density=1200.0,              # Denser liquid
            viscosity=0.002,              # More viscous
            mass_distribution_factor=1.5  # Better mass distribution
        )
        print(f"Set custom liquid properties: {'✅' if success else '❌'}")
        
        # Apply movement with new properties
        self.apply_liquid_movement('torso', [0, 1, 0], 250.0)
        print("Applied movement with new liquid properties")
        
        await asyncio.sleep(2.0)
        
        # Demo 3: Custom skin properties
        print("\n3. Testing custom skin properties...")
        
        success = self.set_skin_properties(
            thickness=0.008,              # Thicker skin
            elasticity=1.5e6,             # More elastic
            containment_factor=0.98       # Better containment
        )
        print(f"Set custom skin properties: {'✅' if success else '❌'}")
        
        await asyncio.sleep(1.0)
        
        # Demo 4: Region status
        print("\n4. Testing region status...")
        
        for region_id in ['torso', 'neck', 'left_arm', 'right_arm']:
            status = self.get_region_status(region_id)
            if status:
                print(f"  {region_id}:")
                print(f"    COM: {status['center_of_mass']}")
                print(f"    Momentum: {status['momentum_vector']}")
                print(f"    Avg Pressure: {status['average_pressure']:.1f}Pa")
                print(f"    Avg Strain: {status['average_strain']:.4f}")
                print(f"    Skin Deformation: {status['skin_deformation']:.6f}m")
                print(f"    Liquid Volume: {status['total_liquid_volume']:.6f}m³")
        
        await asyncio.sleep(2.0)
        
        # Demo 5: System status
        print("\n5. Testing system status...")
        
        status = self.get_liquid_mesh_status()
        if status:
            print(f"  Running: {status['running']}")
            print(f"  Liquid Regions: {status['liquid_regions']}")
            print(f"  Total Volume: {status['total_liquid_volume']:.6f} m³")
            print(f"  Global COM: {status['global_center_of_mass']}")
            print(f"  Global Momentum: {status['global_momentum']}")
            print(f"  Mass Coupling: {status['coupling_parameters']['mass_coupling_strength']:.3f}")
            print(f"  Momentum Coupling: {status['coupling_parameters']['momentum_coupling_strength']:.3f}")
            print(f"  Liquid-Rigid Mappings: {status['liquid_rigid_mappings']}")
            print(f"  Liquid-Actuation Mappings: {status['liquid_actuation_mappings']}")
        
        await asyncio.sleep(2.0)
        
        # Demo 6: Complex liquid movement sequence
        print("\n6. Testing complex liquid movement sequence...")
        
        sequence = [
            {'region': 'torso', 'vector': [1, 0, 0], 'force': 200, 'delay': 0.0},
            {'region': 'left_arm', 'vector': [-1, 1, 0], 'force': 150, 'delay': 0.5},
            {'region': 'right_arm', 'vector': [1, -1, 0], 'force': 150, 'delay': 1.0},
            {'region': 'neck', 'vector': [0, 0, 1], 'force': 100, 'delay': 1.5},
            {'region': 'left_leg', 'vector': [0, 1, 0], 'force': 180, 'delay': 2.0},
            {'region': 'right_leg', 'vector': [0, 1, 0], 'force': 180, 'delay': 2.5},
        ]
        
        for movement in sequence:
            await asyncio.sleep(movement['delay'])
            success = self.apply_liquid_movement(movement['region'], movement['vector'], movement['force'])
            print(f"  Applied {movement['region']} movement: {'✅' if success else '❌'}")
        
        await asyncio.sleep(3.0)
        
        # Show final effects on rigid body
        print("\n7. Testing effects on rigid body...")
        
        for joint_id, joint in self.rigid_body_integrator.rigid_controller.joint_registry.items():
            print(f"  {joint_id}: angle={joint.current_state['angle']:.2f}°, torque={joint.current_state['torque']:.2f}Nm")
        
        print("\n🎉 Liquid Mesh Control Demonstration Complete!")
    
    async def demo_adaptive_mesh_system(self):
        """Demonstrate adaptive mesh system capabilities"""
        print("🎯 Adaptive Mesh System Demonstration...")
        
        if not self.running:
            await self.start()
        
        # Demo 1: Optimize mesh without movement data
        print("\n1. Testing mesh optimization without movement data...")
        
        optimization_results = await self.optimize_adaptive_mesh()
        
        print(f"  Optimized {optimization_results['optimized_joints']} joints")
        print(f"  Optimized {optimization_results['optimized_regions']} body regions")
        
        # Show joint improvements
        joint_improvements = [v['improvement'] for v in optimization_results['joint_results'].values()]
        avg_joint_improvement = np.mean(joint_improvements) if joint_improvements else 0
        print(f"  Average joint improvement: {avg_joint_improvement:.2%}")
        
        await asyncio.sleep(2.0)
        
        # Demo 2: Optimize with movement data
        print("\n2. Testing mesh optimization with movement data...")
        
        movement_data = {
            "left_wrist": {"velocity": 3.0, "frequency": 4.0},
            "right_wrist": {"velocity": 3.2, "frequency": 3.8},
            "left_ankle": {"velocity": 2.5, "frequency": 2.8},
            "right_ankle": {"velocity": 2.3, "frequency": 2.5},
            "left_elbow": {"velocity": 4.0, "frequency": 2.0},
            "right_elbow": {"velocity": 3.8, "frequency": 1.9}
        }
        
        movement_results = await self.optimize_adaptive_mesh(movement_data)
        
        print(f"  Movement-aware optimization completed")
        print(f"  Joint improvements: {len([v for v in movement_results['joint_results'].values() if v['improvement'] > 0])}")
        print(f"  Region improvements: {len([v for v in movement_results['region_results'].values() if v['improvement'] > 0])}")
        
        await asyncio.sleep(2.0)
        
        # Demo 3: Show specific joint details
        print("\n3. Joint endpoint details (tightened joints):")
        
        status = self.get_adaptive_mesh_status()
        
        # Show wrist and ankle details (most tightened)
        tightened_joints = ["left_wrist", "right_wrist", "left_ankle", "right_ankle"]
        for joint_id in tightened_joints:
            if joint_id in status['joint_endpoints']:
                joint = status['joint_endpoints'][joint_id]
                print(f"  {joint_id}:")
                print(f"    Diameter: {joint['original_diameter']:.3f} → {joint['optimal_diameter']:.3f}m")
                print(f"    Improvement: {joint['improvement']:+.1%}")
        
        await asyncio.sleep(2.0)
        
        # Demo 4: Show body region details
        print("\n4. Body region optimization details:")
        
        important_regions = ["UPPER_ARM", "LOWER_ARM", "UPPER_LEG", "LOWER_LEG"]
        for region_name in important_regions:
            if region_name in status['body_regions']:
                region = status['body_regions'][region_name]
                print(f"  {region_name}:")
                print(f"    Movement efficiency: {region['movement_efficiency']:.3f}")
                print(f"    Coordination score: {region['coordination_score']:.3f}")
                print(f"    Improvement: {region['improvement']:+.3f}")
        
        await asyncio.sleep(2.0)
        
        # Demo 5: Export mesh data
        print("\n5. Exporting mesh data...")
        
        self.export_mesh_data("adaptive_mesh_optimization.json")
        
        await asyncio.sleep(2.0)
        
        # Demo 6: Apply optimized mesh to actuation
        print("\n6. Testing optimized mesh with actuation...")
        
        # Apply liquid movement to see effect of optimized mesh
        self.apply_liquid_movement('torso', [1, 0, 0], 200.0)
        self.apply_liquid_movement('left_arm', [-1, 1, 0], 150.0)
        self.apply_liquid_movement('right_arm', [1, -1, 0], 150.0)
        
        print("  Applied movement to optimized mesh system")
        
        # Check liquid mesh status
        liquid_status = self.get_liquid_mesh_status()
        if liquid_status:
            print(f"  Liquid mesh active: {liquid_status['running']}")
            print(f"  Total liquid volume: {liquid_status['total_liquid_volume']:.6f} m³")
            print(f"  Global COM: {liquid_status['global_center_of_mass']}")
        
        await asyncio.sleep(2.0)
        
        print("\n🎯 Adaptive Mesh System Demonstration Complete!")
    
    async def demo_humanoid_ai_testing(self):
        """Demonstrate humanoid AI testing capabilities"""
        print("🤖 Humanoid AI Testing Demonstration...")
        
        if not self.running:
            await self.start()
        
        # Demo 1: Run comprehensive AI tests
        print("\n1. Running comprehensive AI action tests...")
        
        test_report = await self.test_humanoid_ai()
        
        print(f"  Total actions tested: {test_report['test_summary']['total_actions']}")
        print(f"  Success rate: {test_report['test_summary']['success_rate']:.1%}")
        print(f"  Average precision: {test_report['test_summary']['avg_precision']:.2f}")
        print(f"  Average stability: {test_report['test_summary']['avg_stability']:.2f}")
        
        await asyncio.sleep(2.0)
        
        # Demo 2: Test specific actions
        print("\n2. Testing specific AI actions...")
        
        # Test forward movement
        print("  Testing forward movement...")
        forward_result = await self.execute_ai_action('move_forward', {'distance': 0.3, 'speed': 0.2})
        print(f"    Success: {forward_result['success']}, Precision: {forward_result['precision']:.2f}")
        
        # Test hand wave
        print("  Testing hand wave...")
        wave_result = await self.execute_ai_action('wave_hand', {'hand': 'right', 'amplitude': 30.0})
        print(f"    Success: {wave_result['success']}, Precision: {wave_result['precision']:.2f}")
        
        # Test balance
        print("  Testing balance...")
        balance_result = await self.execute_ai_action('balance', {'duration': 2.0})
        print(f"    Success: {balance_result['success']}, Stability: {balance_result['stability_score']:.2f}")
        
        await asyncio.sleep(2.0)
        
        # Demo 3: Show current AI status
        print("\n3. Current AI system status...")
        
        ai_status = self.get_ai_tester_status()
        
        print(f"  Position: ({ai_status['current_position'][0]:.2f}, {ai_status['current_position'][1]:.2f}, {ai_status['current_position'][2]:.2f})")
        print(f"  Orientation: ({ai_status['current_orientation'][0]:.1f}°, {ai_status['current_orientation'][1]:.1f}°, {ai_status['current_orientation'][2]:.1f}°)")
        print(f"  Center of Mass: ({ai_status['center_of_mass'][0]:.3f}, {ai_status['center_of_mass'][1]:.3f}, {ai_status['center_of_mass'][2]:.3f})")
        print(f"  Balance Score: {ai_status['balance_score']:.2f}")
        print(f"  Total Energy Used: {ai_status['total_energy_used']:.3f}")
        print(f"  Actions Executed: {ai_status['action_history_count']}")
        
        await asyncio.sleep(2.0)
        
        # Demo 4: Show joint angles
        print("\n4. Current joint angles (selected)...")
        
        important_joints = ['head_pitch', 'left_shoulder_pitch', 'right_shoulder_pitch', 
                           'left_hip_pitch', 'right_hip_pitch', 'left_knee_pitch', 'right_knee_pitch']
        
        for joint in important_joints:
            if joint in ai_status['joint_angles']:
                angle = ai_status['joint_angles'][joint]
                print(f"  {joint}: {angle:.1f}°")
        
        await asyncio.sleep(2.0)
        
        # Demo 5: Test precision actions
        print("\n5. Testing precision actions...")
        
        # High precision grasp
        print("  Testing high-precision grasp...")
        grasp_result = await self.execute_ai_action('grasp_object', 
                                                  {'object_position': [0.2, 0.1, 0.8], 'hand': 'right'},
                                                  precision=0.95, duration=2.0)
        print(f"    Success: {grasp_result['success']}, Precision: {grasp_result['precision']:.2f}")
        
        # Medium precision reach
        print("  Testing medium-precision reach...")
        reach_result = await self.execute_ai_action('reach_up', {'height': 1.8, 'hand': 'both'},
                                                  precision=0.85, duration=2.5)
        print(f"    Success: {reach_result['success']}, Precision: {reach_result['precision']:.2f}")
        
        await asyncio.sleep(2.0)
        
        # Demo 6: Test complex sequence
        print("\n6. Testing complex action sequence...")
        
        sequence = [
            ('move_forward', {'distance': 0.2, 'speed': 0.15}),
            ('turn_left', {'angle': 15.0, 'speed': 20.0}),
            ('wave_hand', {'hand': 'left', 'amplitude': 25.0, 'frequency': 2.0})
        ]
        
        sequence_results = []
        for i, (action_type, params) in enumerate(sequence):
            print(f"    Step {i+1}: {action_type}")
            result = await self.execute_ai_action(action_type, params)
            sequence_results.append(result)
            print(f"      Success: {result['success']}, Precision: {result['precision']:.2f}")
            await asyncio.sleep(0.5)
        
        # Calculate sequence performance
        sequence_success_rate = sum(1 for r in sequence_results if r['success']) / len(sequence_results)
        avg_sequence_precision = np.mean([r['precision'] for r in sequence_results])
        avg_sequence_stability = np.mean([r['stability_score'] for r in sequence_results])
        
        print(f"  Sequence Performance:")
        print(f"    Success Rate: {sequence_success_rate:.1%}")
        print(f"    Average Precision: {avg_sequence_precision:.2f}")
        print(f"    Average Stability: {avg_sequence_stability:.2f}")
        
        await asyncio.sleep(2.0)
        
        # Demo 7: Show performance analysis
        print("\n7. Performance analysis...")
        
        action_stats = test_report['action_statistics']
        
        # Best performing actions
        best_precision = max(action_stats.items(), key=lambda x: x[1]['avg_precision'])
        fastest = min(action_stats.items(), key=lambda x: x[1]['avg_time'])
        most_stable = max(action_stats.items(), key=lambda x: x[1]['avg_stability'])
        
        print(f"  Best Precision: {best_precision[0]} ({best_precision[1]['avg_precision']:.2f})")
        print(f"  Fastest Action: {fastest[0]} ({fastest[1]['avg_time']:.2f}s)")
        print(f"  Most Stable: {most_stable[0]} ({most_stable[1]['avg_stability']:.2f})")
        
        await asyncio.sleep(2.0)
        
        # Demo 8: Integration with adaptive mesh
        print("\n8. Testing integration with adaptive mesh system...")
        
        # Optimize mesh based on AI movement patterns
        print("  Optimizing mesh based on AI movement patterns...")
        
        # Extract movement patterns from AI test results
        movement_patterns = {}
        for action_name, stats in action_stats.items():
            if 'move' in action_name or 'walk' in action_name:
                movement_patterns['walking'] = [2.0, 1.8, 2.2, 1.9]
            elif 'reach' in action_name or 'grasp' in action_name:
                movement_patterns['reaching'] = [0.5, 0.8, 0.6, 0.7]
        
        # Optimize mesh
        mesh_results = await self.optimize_adaptive_mesh(movement_patterns)
        
        print(f"  Mesh optimization completed:")
        print(f"    Optimized joints: {mesh_results['optimized_joints']}")
        print(f"    Optimized regions: {mesh_results['optimized_regions']}")
        
        await asyncio.sleep(2.0)
        
        # Demo 9: Final system integration test
        print("\n9. Final system integration test...")
        
        # Test AI action with optimized mesh
        print("  Testing AI action with optimized mesh...")
        
        optimized_result = await self.execute_ai_action('move_forward', {'distance': 0.4, 'speed': 0.25})
        
        print(f"  Optimized system performance:")
        print(f"    Success: {optimized_result['success']}")
        print(f"    Precision: {optimized_result['precision']:.2f}")
        print(f"    Stability: {optimized_result['stability_score']:.2f}")
        print(f"    Energy: {optimized_result['energy_consumption']:.3f}")
        
        await asyncio.sleep(2.0)
        
        print("\n🤖 Humanoid AI Testing Demonstration Complete!")
    
    async def demo_advanced_actuation(self):
        """Demonstrate advanced actuation capabilities"""
        print("🎭 Starting Advanced Actuation Demonstration...")
        
        if not self.running:
            await self.start()
        
        # Demo 1: Voltage routing with sensory input
        print("\n1. Testing voltage routing with sensory input...")
        sensory_data = {
            "head_sensor": 0.7,
            "neck_sensor": 0.5,
            "right_arm_sensor": 0.8,
            "left_leg_sensor": 0.6
        }
        self.advanced_actuation.process_sensory_input(sensory_data)
        await asyncio.sleep(2.0)
        
        # Demo 2: Complex movement sequence
        print("\n2. Testing complex movement sequence...")
        movement_sequence = [
            {"type": "neck", "parameters": {"movement": "flexion", "angle": 30.0, "duration": 1.5}},
            {"type": "head", "parameters": {"rotation": "nod", "angle": 20.0, "duration": 0.8}},
            {"type": "limb", "parameters": {"limb": "right_arm", "movement": "flexion", "angle": 45.0, "duration": 1.0}},
            {"type": "gesture", "parameters": {"name": "wave_right"}}
        ]
        await self.advanced_actuation.execute_complex_movement_sequence(movement_sequence)
        await asyncio.sleep(3.0)
        
        # Demo 3: LiDAR mapping integration
        print("\n3. Testing LiDAR mapping integration...")
        # Generate sample LiDAR points
        num_points = 50
        points = []
        intensities = []
        confidences = []
        
        for i in range(num_points):
            # Generate points around the body
            theta = np.random.uniform(0, 2*np.pi)
            phi = np.random.uniform(0, np.pi)
            r = np.random.uniform(0.5, 2.0)
            
            x = r * np.sin(phi) * np.cos(theta)
            y = r * np.sin(phi) * np.sin(theta) + 1.0  # Offset to body height
            z = r * np.cos(phi)
            
            points.append(np.array([x, y, z]))
            intensities.append(np.random.uniform(0.3, 0.9))
            confidences.append(np.random.uniform(0.7, 1.0))
        
        self.advanced_actuation.add_lidar_data(points, intensities, confidences)
        await asyncio.sleep(2.0)
        
        # Demo 4: Pseudo-muscle system with gel/water physics
        print("\n4. Testing pseudo-muscle system with gel/water physics...")
        # Activate various muscle groups
        self.advanced_actuation.muscle_system.activate_muscle_group("neck_extensors", 0.8)
        self.advanced_actuation.muscle_system.activate_muscle_group("shoulder_flexors", 0.6)
        self.advanced_actuation.muscle_system.activate_muscle_group("elbow_extensors", 0.7)
        await asyncio.sleep(2.0)
        
        # Apply relaxation
        for group_name in ["neck_extensors", "shoulder_flexors", "elbow_extensors"]:
            self.advanced_actuation.muscle_system.apply_muscle_relaxation(group_name, 0.5)
        await asyncio.sleep(2.0)
        
        # Demo 5: NM force maintenance with hold/release
        print("\n5. Testing NM force maintenance with hold/release...")
        await self.advanced_actuation.voltage_routing.maintain_nm_force("neck_flexor", 50.0, 2.0)
        await asyncio.sleep(3.0)
        
        # Demo 6: Emergency stop and recovery
        print("\n6. Testing emergency stop and recovery...")
        await self.advanced_actuation.emergency_stop()
        await asyncio.sleep(1.0)
        self.advanced_actuation.return_to_neutral_position()
        await asyncio.sleep(2.0)
        
        # Show system status
        status = self.advanced_actuation.get_system_status()
        print("\n📊 Advanced Actuation System Status:")
        print(f"   Total Force Output: {status['integrated_state']['total_force_output']:.2f} N")
        print(f"   Voltage Consumption: {status['integrated_state']['total_voltage_consumption']:.2f} V")
        print(f"   Current Consumption: {status['integrated_state']['total_current_consumption']:.3f} A")
        print(f"   System Temperature: {status['integrated_state']['system_temperature']:.1f} °C")
        print(f"   Active Movements: {len(status['integrated_state']['active_movements'])}")
        
        # Performance report
        performance = self.advanced_actuation.get_performance_report()
        if "performance" in performance:
            perf = performance["performance"]
            print(f"\n📈 Performance Metrics:")
            print(f"   Average Update Rate: {perf['average_update_rate']:.1f} Hz")
            print(f"   Average Loop Time: {perf['average_loop_time']*1000:.2f} ms")
            print(f"   Movement Efficiency: {performance['movement']['movement_efficiency']:.2f}")
        
        print("\n� Advanced Actuation Demonstration Complete!")
    
    def get_advanced_system_status(self) -> dict:
        """Get comprehensive system status including advanced actuation"""
        base_status = self.get_system_status()
        
        # Add advanced actuation status
        advanced_status = self.advanced_actuation.get_system_status()
        base_status["advanced_actuation"] = advanced_status
        
        return base_status
    
    async def demo(self):
        """Run comprehensive demonstration"""
        print("� Starting Comprehensive Hardware-Integrated Demonstration...")
        
        if not self.running:
            await self.start()
        
        # Run original demo
        await self._run_original_demo()
        
        # Run advanced actuation demo
        await self.demo_advanced_actuation()
        
        print("\n🎉 Comprehensive Demonstration Complete!")
    
    async def _run_original_demo(self):
        """Run the original hardware demonstration"""
        if not self.hardware_enabled:
            print("⚠️  Hardware not enabled - showing simulation demo")
            await asyncio.sleep(2.0)
            return
        
        # Demo 1: Basic motor control
        print("\n1. Testing basic motor control...")
        self.start_hardware_pattern("reach")
        await asyncio.sleep(2.0)
        self.start_hardware_pattern("retract")
        await asyncio.sleep(2.0)
        
        # Demo 2: Precision voltage regulation
        print("\n2. Testing precision voltage regulation...")
        if self.precision_controller:
            self.precision_controller.set_precision_motor_command(
                "right_shoulder", voltage=6.0, current=4.0, direction=1
            )
            await asyncio.sleep(3.0)
        
        # Demo 3: Sensory-driven hardware motion
        print("\n3. Testing sensory-driven hardware motion...")
        if self.electrode_field_system:
            self.electrode_field_system.activate_electrode_pattern("reach")
            await asyncio.sleep(3.0)
        
        # Demo 4: AI command with hardware execution
        if self.gemini_controller:
            print("\n4. Testing AI command with hardware execution...")
            result = await self.process_command("wave your right hand")
            if result["success"]:
                print(f"   ✅ AI command executed: {result['message']}")
                await asyncio.sleep(3.0)
            else:
                print(f"   ❌ AI command failed: {result.get('error')}")
        
        # Demo 5: Fault handling
        print("\n5. Testing fault handling...")
        if self.precision_controller:
            from hardware.microcontroller_interface import RegulationCommand
            overcurrent_cmd = RegulationCommand(
                channel_id="right_shoulder_current",
                target_voltage=12.0,
                target_current=15.0,  # Exceeds 10A limit
                regulation_mode="current",
                enable=True
            )
            self.mcu_interface.set_regulation_command(overcurrent_cmd)
            await asyncio.sleep(2.0)
            
            # Reset to safe values
            safe_cmd = RegulationCommand(
                channel_id="right_shoulder_current",
                target_voltage=12.0,
                target_current=5.0,
                regulation_mode="current",
                enable=True
            )
            self.mcu_interface.set_regulation_command(safe_cmd)
        
        print("\n� Original Hardware Demo Complete!")
    
    def start_web_interface(self, host='127.0.0.1', port=8050):
        """Start web interface with hardware support"""
        interface = MotionSystemWebInterface(
            gemini_api_key=self.gemini_controller.model.api_key if self.gemini_controller else None
        )
        
        print(f"🌐 Starting web interface at http://{host}:{port}")
        interface.run(host=host, port=port, debug=False)


async def main():
    parser = argparse.ArgumentParser(description="Hardware-Integrated Human Motion System")
    parser.add_argument("--gemini-api-key", help="Gemini API key for AI features")
    parser.add_argument("--web", action="store_true", help="Start web interface")
    parser.add_argument("--host", default="127.0.0.1", help="Web interface host")
    parser.add_argument("--port", type=int, default=8050, help="Web interface port")
    parser.add_argument("--demo", action="store_true", help="Run hardware demonstration")
    parser.add_argument("--command", help="Process a single movement command")
    parser.add_argument("--mesh", help="Path to mesh file (Blender, OBJ, FBX)")
    parser.add_argument("--ros", action="store_true", help="Enable ROS integration")
    parser.add_argument("--update-rate", type=float, default=60.0, 
                       help="Motion update rate (Hz)")
    parser.add_argument("--no-hardware", action="store_true", 
                       help="Disable hardware control")
    parser.add_argument("--hardware-pattern", help="Execute hardware pattern")
    parser.add_argument("--advanced-demo", action="store_true", 
                       help="Run advanced actuation demonstration")
    parser.add_argument("--complex-movement", help="Execute complex movement sequence (JSON format)")
    parser.add_argument("--sensory-input", help="Provide sensory input (JSON format)")
    parser.add_argument("--lidar-data", action="store_true",
                       help="Generate and process sample LiDAR data")
    parser.add_argument("--rigid-demo", action="store_true", 
                       help="Run rigid body control demonstration")
    parser.add_argument("--rigid-joint", help="Control specific rigid joint (format: joint_id:angle)")
    parser.add_argument("--rigid-tilt", help="Set rigid tilt angle (format: joint_id:tilt_x)")
    parser.add_argument("--rigid-point", help="Set rigid point angle (format: joint_id:point_y)")
    parser.add_argument("--rigid-bytes", help="Set rigid joint from bytes (format: joint_id:hex_bytes)")
    parser.add_argument("--rigid-limiter", help="Configure angle limiter (format: enabled:threshold:smoothing:hysteresis)")
    parser.add_argument("--limiter-status", action="store_true", help="Show angle limiter status")
    parser.add_argument("--reset-limiter", action="store_true", help="Reset all angle limiters")
    parser.add_argument("--liquid-demo", action="store_true", help="Run liquid mesh control demonstration")
    parser.add_argument("--liquid-movement", help="Apply liquid movement (format: region:x,y,z:force)")
    parser.add_argument("--liquid-properties", help="Set liquid properties (format: density:viscosity:mass_factor)")
    parser.add_argument("--skin-properties", help="Set skin properties (format: thickness:elasticity:containment)")
    parser.add_argument("--liquid-status", action="store_true", help="Show liquid mesh system status")
    parser.add_argument("--region-status", help="Show specific region status")
    parser.add_argument("--manual-command", help="Execute manual command (format: command:param1=value1,param2=value2)")
    parser.add_argument("--manual-status", action="store_true", help="Show manual control registry status")
    parser.add_argument("--test-suite", help="Run CPU test suite (functional, performance, integration, stress, benchmark)")
    parser.add_argument("--test-parallel", action="store_true", help="Run tests in parallel")
    parser.add_argument("--test-statistics", action="store_true", help="Show CPU test statistics")
    parser.add_argument("--export-tests", help="Export CPU test results to file")
    parser.add_argument("--export-calibration", help="Export calibration data to file")
    parser.add_argument("--import-calibration", help="Import calibration data from file")
    parser.add_argument("--mesh-demo", action="store_true", help="Run adaptive mesh system demonstration")
    parser.add_argument("--optimize-mesh", action="store_true", help="Optimize adaptive mesh system")
    parser.add_argument("--mesh-status", action="store_true", help="Show adaptive mesh system status")
    parser.add_argument("--export-mesh", help="Export mesh optimization data to file")
    parser.add_argument("--ai-demo", action="store_true", help="Run humanoid AI testing demonstration")
    parser.add_argument("--test-ai", action="store_true", help="Test humanoid AI actions")
    parser.add_argument("--ai-action", help="Execute specific AI action")
    parser.add_argument("--ai-precision", type=float, default=1.0, help="AI action precision (0.0-1.0)")
    parser.add_argument("--ai-duration", type=float, default=2.0, help="AI action duration (seconds)")
    parser.add_argument("--ai-status", action="store_true", help="Show humanoid AI tester status")
    
    args = parser.parse_args()
    
    # Initialize hardware-integrated motion system
    system = HardwareIntegratedMotionSystem(
        gemini_api_key=args.gemini_api_key,
        use_ros=args.ros,
        mesh_file=args.mesh,
        update_rate=args.update_rate,
        enable_hardware=not args.no_hardware
    )
    
    try:
        if args.demo:
            await system.demo()
        
        elif args.hardware_pattern:
            await system.start()
            system.start_hardware_pattern(args.hardware_pattern)
            print("🔄 Hardware pattern running. Press Ctrl+C to stop.")
            
            # Keep running
            while system.running:
                await asyncio.sleep(1.0)
        
        elif args.command:
            await system.start()
            result = await system.process_command(args.command)
            print(f"Result: {result}")
            
            # Keep running for a bit to see hardware motion
            await asyncio.sleep(5.0)
        
        if args.advanced_demo:
            await system.demo_advanced_actuation()
        
        elif args.complex_movement:
            await system.start()
            import json
            try:
                movement_sequence = json.loads(args.complex_movement)
                success = await system.advanced_actuation.execute_complex_movement_sequence(movement_sequence)
                print(f"Complex movement {'completed' if success else 'failed'}")
                await asyncio.sleep(5.0)
            except json.JSONDecodeError:
                print("Invalid JSON format for complex movement")
        
        elif args.sensory_input:
            await system.start()
            import json
            try:
                sensory_data = json.loads(args.sensory_input)
                success = system.advanced_actuation.process_sensory_input(sensory_data)
                print(f"Sensory input {'processed' if success else 'failed'}")
                await asyncio.sleep(3.0)
            except json.JSONDecodeError:
                print("Invalid JSON format for sensory input")
        
        elif args.lidar_data:
            await system.start()
            # Generate sample LiDAR data
            num_points = 100
            points = []
            intensities = []
            confidences = []
            
            for i in range(num_points):
                theta = np.random.uniform(0, 2*np.pi)
                phi = np.random.uniform(0, np.pi)
                r = np.random.uniform(0.5, 2.0)
                
                x = r * np.sin(phi) * np.cos(theta)
                y = r * np.sin(phi) * np.sin(theta) + 1.0
                z = r * np.cos(phi)
                
                points.append(np.array([x, y, z]))
                intensities.append(np.random.uniform(0.3, 0.9))
                confidences.append(np.random.uniform(0.7, 1.0))
            
            success = system.advanced_actuation.add_lidar_data(points, intensities, confidences)
            print(f"LiDAR data {'processed' if success else 'failed'}")
            await asyncio.sleep(3.0)
        
        elif args.rigid_demo:
            await system.demo_rigid_body_control()
        
        elif args.rigid_joint:
            await system.start()
            try:
                joint_id, angle_str = args.rigid_joint.split(":")
                angle = float(angle_str)
                success = system.set_rigid_joint_angle(joint_id, angle)
                print(f"Rigid joint {joint_id} set to {angle}°: {'✅' if success else '❌'}")
                await asyncio.sleep(2.0)
            except (ValueError, IndexError):
                print("Invalid format for --rigid-joint. Use: joint_id:angle")
        
        elif args.rigid_tilt:
            await system.start()
            try:
                joint_id, tilt_str = args.rigid_tilt.split(":")
                tilt_x = float(tilt_str)
                success = system.set_rigid_tilt_angle(joint_id, tilt_x)
                print(f"Rigid tilt {joint_id} set to {tilt_x}°: {'✅' if success else '❌'}")
                await asyncio.sleep(2.0)
            except (ValueError, IndexError):
                print("Invalid format for --rigid-tilt. Use: joint_id:tilt_x")
        
        elif args.rigid_point:
            await system.start()
            try:
                joint_id, point_str = args.rigid_point.split(":")
                point_y = float(point_str)
                success = system.set_rigid_point_angle(joint_id, point_y)
                print(f"Rigid point {joint_id} set to {point_y}°: {'✅' if success else '❌'}")
                await asyncio.sleep(2.0)
            except (ValueError, IndexError):
                print("Invalid format for --rigid-point. Use: joint_id:point_y")
        
        elif args.rigid_bytes:
            await system.start()
            try:
                joint_id, bytes_str = args.rigid_bytes.split(":")
                control_bytes = bytes.fromhex(bytes_str)
                success = system.set_rigid_joint_from_bytes(joint_id, control_bytes)
                print(f"Rigid joint {joint_id} set from bytes: {'✅' if success else '❌'}")
                await asyncio.sleep(2.0)
            except (ValueError, IndexError):
                print("Invalid format for --rigid-bytes. Use: joint_id:hex_bytes")
        
        elif args.rigid_limiter:
            await system.start()
            try:
                params = args.rigid_limiter.split(":")
                enabled = params[0].lower() == "true"
                threshold = float(params[1]) if len(params) > 1 else 0.95
                smoothing = float(params[2]) if len(params) > 2 else 0.1
                hysteresis = float(params[3]) if len(params) > 3 else 2.0
                
                success = system.configure_angle_limiters(enabled, threshold, smoothing, hysteresis)
                print(f"Angle limiter configured: enabled={enabled}, threshold={threshold}, smoothing={smoothing}, hysteresis={hysteresis} {'✅' if success else '❌'}")
                await asyncio.sleep(2.0)
            except (ValueError, IndexError):
                print("Invalid format for --rigid-limiter. Use: enabled:threshold:smoothing:hysteresis")
        
        elif args.limiter_status:
            await system.start()
            status = system.get_angle_limiter_status()
            if status:
                print("\n🛡️ Angle Limiter Status:")
                for joint_id, limiter in status.items():
                    print(f"  {joint_id}:")
                    print(f"    Enabled: {limiter['enabled']}")
                    print(f"    Active: {limiter['active']}")
                    print(f"    Limited Angle: {limiter['limited_angle']:.2f}°")
                    print(f"    Target Angle: {limiter['target_angle']:.2f}°")
                    print(f"    Threshold: {limiter['threshold']:.2f}°")
                    print(f"    Hysteresis: {limiter['hysteresis']:.2f}°")
                    print(f"    Distance to Max: {limiter['distance_to_max']:.2f}°")
                    print(f"    Distance to Min: {limiter['distance_to_min']:.2f}°")
            else:
                print("No angle limiter data available")
        
        elif args.reset_limiter:
            await system.start()
            success = system.reset_angle_limiters()
            print(f"Angle limiters reset: {'✅' if success else '❌'}")
            await asyncio.sleep(2.0)
        
        elif args.liquid_demo:
            await system.demo_liquid_mesh_control()
        
        elif args.liquid_movement:
            await system.start()
            try:
                parts = args.liquid_movement.split(":")
                region = parts[0]
                vector = list(map(float, parts[1].split(",")))
                force = float(parts[2]) if len(parts) > 2 else 100.0
                
                success = system.apply_liquid_movement(region, vector, force)
                print(f"Liquid movement applied: {'✅' if success else '❌'}")
                await asyncio.sleep(3.0)
            except (ValueError, IndexError):
                print("Invalid format for --liquid-movement. Use: region:x,y,z:force")
        
        elif args.liquid_properties:
            await system.start()
            try:
                parts = args.liquid_properties.split(":")
                density = float(parts[0])
                viscosity = float(parts[1])
                mass_factor = float(parts[2]) if len(parts) > 2 else 1.2
                
                success = system.set_liquid_properties(density, viscosity, mass_factor)
                print(f"Liquid properties set: {'✅' if success else '❌'}")
                await asyncio.sleep(2.0)
            except (ValueError, IndexError):
                print("Invalid format for --liquid-properties. Use: density:viscosity:mass_factor")
        
        elif args.skin_properties:
            await system.start()
            try:
                parts = args.skin_properties.split(":")
                thickness = float(parts[0])
                elasticity = float(parts[1])
                containment = float(parts[2]) if len(parts) > 2 else 0.95
                
                success = system.set_skin_properties(thickness, elasticity, containment)
                print(f"Skin properties set: {'✅' if success else '❌'}")
                await asyncio.sleep(2.0)
            except (ValueError, IndexError):
                print("Invalid format for --skin-properties. Use: thickness:elasticity:containment")
        
        elif args.liquid_status:
            await system.start()
            status = system.get_liquid_mesh_status()
            if status:
                print("\n🌊 Liquid Mesh System Status:")
                print(f"  Running: {status['running']}")
                print(f"  Liquid Regions: {status['liquid_regions']}")
                print(f"  Total Volume: {status['total_liquid_volume']:.6f} m³")
                print(f"  Global COM: {status['global_center_of_mass']}")
                print(f"  Global Momentum: {status['global_momentum']}")
                print(f"  Mass Coupling: {status['coupling_parameters']['mass_coupling_strength']:.3f}")
                print(f"  Momentum Coupling: {status['coupling_parameters']['momentum_coupling_strength']:.3f}")
                print(f"  Pressure Coupling: {status['coupling_parameters']['pressure_coupling_strength']:.3f}")
                print(f"  Liquid-Rigid Mappings: {status['liquid_rigid_mappings']}")
                print(f"  Liquid-Actuation Mappings: {status['liquid_actuation_mappings']}")
            else:
                print("No liquid mesh status available")
        
        elif args.region_status:
            await system.start()
            status = system.get_region_status(args.region_status)
            if status:
                print(f"\n🌊 Region Status: {args.region_status}")
                print(f"  Region Type: {status['region_type']}")
                print(f"  Total Volume: {status['total_liquid_volume']:.6f} m³")
                print(f"  COM: {status['center_of_mass']}")
                print(f"  Momentum: {status['momentum_vector']}")
                print(f"  Avg Pressure: {status['average_pressure']:.1f}Pa")
                print(f"  Avg Strain: {status['average_strain']:.4f}")
                print(f"  Skin Deformation: {status['skin_deformation']:.6f}m")
                print(f"  Strands: {status['num_strands']}")
                print(f"  Polygons: {status['num_polygons']}")
                print(f"  Containment Efficiency: {status['containment_efficiency']:.3f}")
                
                if 'integration' in status:
                    integration = status['integration']
                    if 'rigid_joints' in integration:
                        print(f"  Rigid Joints: {integration['rigid_joints']}")
                    if 'actuation_targets' in integration:
                        print(f"  Actuation Targets: {integration['actuation_targets']}")
            else:
                print(f"Region '{args.region_status}' not found")
        
        elif args.manual_command:
            await system.start()
            try:
                # Parse command and parameters
                parts = args.manual_command.split(":", 1)
                command = parts[0]
                params = {}
                
                if len(parts) > 1:
                    param_str = parts[1]
                    for param_pair in param_str.split(","):
                        if "=" in param_pair:
                            key, value = param_pair.split("=", 1)
                            # Try to convert to appropriate type
                            try:
                                if "." in value:
                                    params[key] = float(value)
                                else:
                                    params[key] = int(value)
                            except ValueError:
                                params[key] = value
                
                # Execute manual command
                result = await system.execute_manual_command(command, **params)
                print(f"Manual command '{command}': {'✅' if result['success'] else '❌'}")
                if not result['success']:
                    print(f"  Error: {result.get('error', 'Unknown error')}")
                elif 'result' in result:
                    print(f"  Result: {result['result']}")
                
            except Exception as e:
                print(f"❌ Error executing manual command: {e}")
        
        elif args.manual_status:
            await system.start()
            status = system.get_manual_control_status()
            print("\n🔧 Manual Control Registry Status:")
            print(f"  Initialized: {status['initialized']}")
            print(f"  Ready for AI: {status['ready_for_ai']}")
            print(f"  Current Phase: {status['current_phase']}")
            print(f"  Completed Phases: {', '.join(status['completed_phases'])}")
            print(f"  Active Mode: {status['active_mode']}")
            print(f"  Emergency Stop: {status['emergency_stop']}")
            print(f"  Auto-Calibration: {status['auto_calibration_active']}")
            print(f"  Calibration Profiles: {status['calibration_profiles']}")
            print(f"  Completed Benchmarks: {status['completed_benchmarks']}")
            print(f"  Command History Size: {status['command_history_size']}")
            print(f"  System Monitoring: {status['system_monitoring']}")
            
            if 'latest_metrics' in status:
                print("  Latest System Metrics:")
                for metric, value in status['latest_metrics'].items():
                    print(f"    {metric}: {value:.1f}")
        
        elif args.test_suite:
            await system.start()
            print(f"🧪 Running test suite: {args.test_suite}")
            
            results = await system.run_test_suite(args.test_suite, args.test_parallel)
            
            print(f"\n📊 Test Suite Results:")
            for test_id, result in results.items():
                status_icon = "✅" if result['success'] else "❌"
                print(f"  {result['test_name']}: {status_icon} ({result['duration']:.2f}s)")
                
                if result['metrics']:
                    for metric, value in result['metrics'].items():
                        print(f"    {metric}: {value:.3f}")
                
                if result['errors']:
                    print(f"    Errors: {', '.join(result['errors'][:2])}")
                
                if result['warnings']:
                    print(f"    Warnings: {', '.join(result['warnings'][:2])}")
        
        elif args.test_statistics:
            await system.start()
            stats = system.get_test_statistics()
            print("\n📈 CPU Test Bench Statistics:")
            for key, value in stats.items():
                if isinstance(value, float):
                    print(f"  {key}: {value:.3f}")
                else:
                    print(f"  {key}: {value}")
        
        elif args.export_tests:
            await system.start()
            filepath = args.export_tests
            system.export_test_results(filepath)
            print(f"📁 Test results exported to {filepath}")
        
        elif args.export_calibration:
            await system.start()
            filepath = args.export_calibration
            system.export_calibration_data(filepath)
            print(f"📁 Calibration data exported to {filepath}")
        
        elif args.import_calibration:
            await system.start()
            filepath = args.import_calibration
            system.import_calibration_data(filepath)
            print(f"📁 Calibration data imported from {filepath}")
        
        elif args.mesh_demo:
            await system.demo_adaptive_mesh_system()
        
        elif args.optimize_mesh:
            await system.start()
            print("🎯 Optimizing adaptive mesh system...")
            
            # Optimize with default movement data
            results = await system.optimize_adaptive_mesh()
            
            print(f"✅ Optimization completed:")
            print(f"  Optimized joints: {results['optimized_joints']}")
            print(f"  Optimized regions: {results['optimized_regions']}")
            
            # Show improvements
            joint_improvements = [v['improvement'] for v in results['joint_results'].values()]
            avg_joint_improvement = np.mean(joint_improvements) if joint_improvements else 0
            print(f"  Average joint improvement: {avg_joint_improvement:.2%}")
            
            region_improvements = [v['improvement'] for v in results['region_results'].values()]
            avg_region_improvement = np.mean(region_improvements) if region_improvements else 0
            print(f"  Average region improvement: {avg_region_improvement:.2%}")
            
            await asyncio.sleep(2.0)
        
        elif args.mesh_status:
            await system.start()
            status = system.get_adaptive_mesh_status()
            
            print("\n🎯 Adaptive Mesh System Status:")
            print(f"  Joint endpoints: {len(status['joint_endpoints'])}")
            print(f"  Body regions: {len(status['body_regions'])}")
            print(f"  Total optimizations: {status['optimization_stats']['total_optimizations']}")
            print(f"  CPU cache size: {status['optimization_stats']['cpu_cache_size']}")
            
            # Show joint improvements
            print("\n📊 Joint Endpoint Improvements:")
            for joint_id, joint in list(status['joint_endpoints'].items())[:5]:
                print(f"  {joint_id}: {joint['improvement']:+.1%}")
            
            # Show region improvements
            print("\n📐 Body Region Improvements:")
            for region_id, region in list(status['body_regions'].items())[:5]:
                print(f"  {region_id}: {region['movement_efficiency']:.3f} efficiency, {region['coordination_score']:.3f} coordination")
        
        elif args.export_mesh:
            await system.start()
            filepath = args.export_mesh
            system.export_mesh_data(filepath)
            print(f"📁 Mesh optimization data exported to {filepath}")
        
        elif args.ai_demo:
            await system.demo_humanoid_ai_testing()
        
        elif args.test_ai:
            await system.start()
            print("🤖 Testing Humanoid AI Actions...")
            
            # Run comprehensive AI tests
            test_report = await system.test_humanoid_ai()
            
            print(f"✅ AI Testing Completed:")
            print(f"  Total actions: {test_report['test_summary']['total_actions']}")
            print(f"  Success rate: {test_report['test_summary']['success_rate']:.1%}")
            print(f"  Average precision: {test_report['test_summary']['avg_precision']:.2f}")
            print(f"  Average stability: {test_report['test_summary']['avg_stability']:.2f}")
            
            await asyncio.sleep(2.0)
        
        elif args.ai_action:
            await system.start()
            action_type = args.ai_action
            precision = args.ai_precision
            duration = args.ai_duration
            
            print(f"🤖 Executing AI action: {action_type}")
            print(f"  Precision: {precision}")
            print(f"  Duration: {duration}s")
            
            try:
                result = await system.execute_ai_action(action_type, precision=precision, duration=duration)
                
                print(f"✅ Action completed:")
                print(f"  Success: {result['success']}")
                print(f"  Precision: {result['precision']:.2f}")
                print(f"  Completion time: {result['completion_time']:.2f}s")
                print(f"  Stability score: {result['stability_score']:.2f}")
                print(f"  Energy consumption: {result['energy_consumption']:.3f}")
                print(f"  Joint movements: {len(result['joint_movements'])} joints")
                
            except ValueError as e:
                print(f"❌ Error: {e}")
                print("Available actions: move_forward, move_backward, turn_left, turn_right,")
                print("                wave_hand, nod_head, reach_up, squat, stand_up,")
                print("                grasp_object, step_over, balance")
        
        elif args.ai_status:
            await system.start()
            status = system.get_ai_tester_status()
            
            print("\n🤖 Humanoid AI Tester Status:")
            print(f"  Position: ({status['current_position'][0]:.2f}, {status['current_position'][1]:.2f}, {status['current_position'][2]:.2f})")
            print(f"  Orientation: ({status['current_orientation'][0]:.1f}°, {status['current_orientation'][1]:.1f}°, {status['current_orientation'][2]:.1f}°)")
            print(f"  Center of Mass: ({status['center_of_mass'][0]:.3f}, {status['center_of_mass'][1]:.3f}, {status['center_of_mass'][2]:.3f})")
            print(f"  Balance Score: {status['balance_score']:.2f}")
            print(f"  Total Energy Used: {status['total_energy_used']:.3f}")
            print(f"  Actions Executed: {status['action_history_count']}")
            
            if status['last_action']:
                last_action = status['last_action']
                print(f"  Last Action: {last_action['action'].action_type.value}")
                print(f"    Success: {last_action['response'].success}")
                print(f"    Precision: {last_action['response'].actual_precision:.2f}")
                print(f"    Time: {last_action['response'].completion_time:.2f}s")
            
            # Show key joint angles
            print("\n📐 Key Joint Angles:")
            important_joints = ['head_pitch', 'left_shoulder_pitch', 'right_shoulder_pitch', 
                               'left_hip_pitch', 'right_hip_pitch', 'left_knee_pitch', 'right_knee_pitch']
            for joint in important_joints:
                if joint in status['joint_angles']:
                    angle = status['joint_angles'][joint]
                    print(f"  {joint}: {angle:.1f}°")
        
        else:
            # Default: show system status
            status = system.get_system_status()
            print("\n📊 Hardware-Integrated System Status:")
            print(f"   Running: {status['running']}")
            print(f"   Total Joints: {status['total_joints']}")
            print(f"   Update Rate: {status['update_rate']} Hz")
            print(f"   Hardware Enabled: {status['hardware_enabled']}")
            print(f"   ROS Enabled: {status['ros_enabled']}")
            print(f"   Kinematics Ready: {status['kinematics_ready']}")
            
            if status["hardware_enabled"]:
                hardware = status.get("hardware", {})
                print(f"   Motors Configured: {hardware.get('motors_configured', 0)}")
                print(f"   Regulation Channels: {hardware.get('regulation_channels', 0)}")
            
            if "electrode_field" in status:
                field = status["electrode_field"]
                print(f"   Electrodes: {field.get('total_electrodes', 0)} total, "
                      f"{field.get('active_electrodes', 0)} active")
            
            print("\n💡 Hardware-Integrated Usage Examples:")
            print("   python main_hardware.py --demo")
            print("   python main_hardware.py --advanced-demo")
            print("   python main_hardware.py --rigid-demo")
            print("   python main_hardware.py --liquid-demo")
            print("   python main_hardware.py --mesh-demo")
            print("   python main_hardware.py --hardware-pattern reach")
            print("   python main_hardware.py --command 'wave your hand' --gemini-api-key YOUR_KEY")
            print("   python main_hardware.py --complex-movement '[{\"type\":\"neck\",\"parameters\":{\"movement\":\"flexion\",\"angle\":30}}]'")
            print("   python main_hardware.py --sensory-input '{\"head_sensor\":0.7,\"neck_sensor\":0.5}'")
            print("   python main_hardware.py --lidar-data")
            print("   python main_hardware.py --rigid-joint neck_flexion:30")
            print("   python main_hardware.py --rigid-tilt neck_flexion:25")
            print("   python main_hardware.py --rigid-point neck_flexion:35")
            print("   python main_hardware.py --rigid-bytes neck_flexion:12345678")
            print("   python main_hardware.py --rigid-limiter true:0.95:0.1:2.0")
            print("   python main_hardware.py --rigid-limiter false:0.9:0.2:1.5")
            print("   python main_hardware.py --limiter-status")
            print("   python main_hardware.py --reset-limiter")
            print("   python main_hardware.py --liquid-movement torso:1,0,0:200")
            print("   python main_hardware.py --liquid-movement left_arm:-1,1,0:150")
            print("   python main_hardware.py --liquid-properties 1200:0.002:1.5")
            print("   python main_hardware.py --skin-properties 0.008:1.5e6:0.98")
            print("   python main_hardware.py --liquid-status")
            print("   python main_hardware.py --region-status torso")
            print("   python main_hardware.py --manual-command set_joint_angle:joint_id=neck_flexion,angle=30,velocity=45")
            print("   python main_hardware.py --manual-command apply_liquid_force:region=torso,force_vector=1,0,0,magnitude=150")
            print("   python main_hardware.py --manual-command set_voltage:target=voltage_routing,voltage=12,current=2.5")
            print("   python main_hardware.py --manual-command emergency_stop")
            print("   python main_hardware.py --manual-command reset_system")
            print("   python main_hardware.py --manual-command run_calibration")
            print("   python main_hardware.py --manual-status")
            print("   python main_hardware.py --test-suite functional")
            print("   python main_hardware.py --test-suite performance --test-parallel")
            print("   python main_hardware.py --test-suite integration")
            print("   python main_hardware.py --test-suite stress")
            print("   python main_hardware.py --test-suite benchmark")
            print("   python main_hardware.py --test-statistics")
            print("   python main_hardware.py --export-tests cpu_test_results.json")
            print("   python main_hardware.py --export-calibration calibration_data.json")
            print("   python main_hardware.py --import-calibration calibration_data.json")
            print("   python main_hardware.py --optimize-mesh")
            print("   python main_hardware.py --mesh-status")
            print("   python main_hardware.py --export-mesh mesh_optimization.json")
            print("   python main_hardware.py --ai-demo")
            print("   python main_hardware.py --test-ai")
            print("   python main_hardware.py --ai-action move_forward --ai-precision 0.9")
            print("   python main_hardware.py --ai-action wave_hand --ai-duration 3.0")
            print("   python main_hardware.py --ai-action grasp_object --ai-precision 0.95")
            print("   python main_hardware.py --ai-status")
            print("   python main_hardware.py --no-hardware --advanced-demo")
            print("   python main_hardware.py --no-hardware --rigid-demo")
            print("   python main_hardware.py --no-hardware --liquid-demo")
            print("   python main_hardware.py --no-hardware --mesh-demo")
            print("   python main_hardware.py --no-hardware --ai-demo")
            print("   python main_hardware.py --no-hardware --test-suite functional")
            print("   python main_hardware.py --web --mesh 'character.blend'")
            print("   python main_hardware.py --hardware-pattern grasp --ros")
    
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)
    finally:
        if system.running:
            await system.stop()


if __name__ == "__main__":
    asyncio.run(main())
