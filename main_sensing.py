#!/usr/bin/env python3
"""
Enhanced Human Motion System with Electrode Field Sensing

This version includes:
- 2Gamma electrode field system
- Low voltage sensory input
- Mesh-electrode interaction
- Perception-driven movement adjustments
- Neural network-based learning
- Real-time field-body interaction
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


class SensingMotionSystem:
    """Enhanced motion system with electrode field sensing"""
    
    def __init__(self, gemini_api_key: str = None, use_ros: bool = False, 
                 mesh_file: str = None, update_rate: float = 60.0,
                 enable_sensing: bool = True):
        """Initialize sensing motion system"""
        print("🚀 Initializing Sensing Human Motion System...")
        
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
        
        # Electrode field system
        if enable_sensing:
            self.electrode_field_system = ElectrodeFieldSystem(
                self.body_mesh, self.body_system
            )
            self.electrode_field_loop = ElectrodeFieldLoop(
                self.electrode_field_system, update_rate
            )
            
            # Perception controller
            self.perception_controller = PerceptionController(
                self.electrode_field_system,
                self.body_system,
                self.motion_controller
            )
            
            print("✅ Electrode field and perception systems initialized")
        else:
            self.electrode_field_system = None
            self.electrode_field_loop = None
            self.perception_controller = None
            print("⚠️  Sensing systems disabled")
        
        # AI Controller
        self.gemini_controller = None
        if gemini_api_key:
            self.gemini_controller = GeminiMovementController(gemini_api_key)
            print("✅ Gemini AI controller initialized")
        else:
            print("⚠️  Gemini API key not provided - AI features disabled")
        
        # Robotics Integration
        self.ros_interface, self.urdf_generator, self.kinematics_solver = create_robotics_integration(
            robot_name="sensing_human_robot",
            use_ros=use_ros
        )
        
        # Kinematics Solver
        self.humanoid_kinematics = create_humanoid_kinematics(self.body_system.joints)
        
        print("✅ Robotics and kinematics systems initialized")
        
        # Movement Library
        self.movement_library = MovementLibrary()
        
        # System state
        self.running = False
        self.update_task = None
        self.sensing_enabled = enable_sensing
        
        # Setup signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        print("🎯 Sensing Human Motion System ready!")
    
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
    
    async def start(self):
        """Start the sensing motion system"""
        print("🎬 Starting sensing motion system...")
        
        self.running = True
        
        # Start motion loop
        await self.motion_loop.start()
        
        # Start electrode field loop if enabled
        if self.electrode_field_loop:
            await self.electrode_field_loop.start()
            
            # Add perception callback
            self.perception_controller.add_intent_callback(self._on_movement_intent)
        
        print("✅ Sensing motion system started")
    
    async def stop(self):
        """Stop the sensing motion system"""
        print("🛑 Stopping sensing motion system...")
        
        self.running = False
        
        # Stop all motions smoothly
        self.motion_controller.stop_all_motions()
        
        # Stop motion loop
        await self.motion_loop.stop()
        
        # Stop electrode field loop if enabled
        if self.electrode_field_loop:
            await self.electrode_field_loop.stop()
        
        print("✅ Sensing motion system stopped")
    
    async def _on_movement_intent(self, movement_intent):
        """Handle detected movement intent"""
        print(f"🎯 Detected movement intent: {movement_intent.intent_type.value} "
              f"(confidence: {movement_intent.confidence:.2f})")
        
        # Execute the detected intent
        await self.perception_controller.execute_movement_intent(movement_intent)
    
    def start_electrode_pattern(self, pattern_name: str):
        """Start predefined electrode pattern"""
        if self.electrode_field_system:
            self.electrode_field_system.activate_electrode_pattern(pattern_name)
            print(f"⚡ Activated electrode pattern: {pattern_name}")
    
    def set_electrode_field_strength(self, field_strength: float):
        """Set 2Gamma field strength"""
        if self.electrode_field_system:
            self.electrode_field_system.field_strength_2gamma = field_strength
            print(f"⚡ Set field strength to: {field_strength}")
    
    def adjust_electrode_sensitivity(self, sensitivity: float):
        """Adjust electrode sensitivity"""
        if self.electrode_field_system:
            self.electrode_field_system.adjustment_sensitivity = sensitivity
            print(f"🔍 Set electrode sensitivity to: {sensitivity}")
    
    def start_continuous_motion(self, targets: List[MotionTarget], blend: bool = True):
        """Start continuous motion with targets"""
        return self.motion_controller.start_continuous_motion(targets, blend)
    
    def start_sinusoidal_motion(self, joint_name: str, movement_type: MovementType,
                               amplitude: float, frequency: float, duration: float):
        """Start sinusoidal motion"""
        targets = self.motion_generator.generate_sinusoidal_motion(
            joint_name, movement_type, amplitude, frequency, duration
        )
        return self.start_continuous_motion(targets)
    
    async def process_command(self, command: str) -> dict:
        """Process natural language command"""
        if not self.gemini_controller:
            return {
                "success": False,
                "error": "Gemini AI controller not initialized"
            }
        
        result = await self.gemini_controller.process_natural_language_command(command)
        
        if result["success"]:
            # Convert to continuous motion targets
            await self._convert_result_to_continuous_motion(result)
        
        return result
    
    async def _convert_result_to_continuous_motion(self, result):
        """Convert AI result to continuous motion"""
        if "sequence" in result:
            sequence_data = result["sequence"]
            
            for command in sequence_data.get("commands", []):
                target = MotionTarget(
                    joint_name=command["joint_name"],
                    movement_type=MovementType(command["movement_type"]),
                    target_angle=command["angle"],
                    duration=command.get("duration", 1.0)
                )
                
                self.start_continuous_motion([target], blend=True)
    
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
            "sensing_enabled": self.sensing_enabled
        }
        
        # Add sensing system status
        if self.electrode_field_system:
            field_status = self.electrode_field_system.get_system_status()
            base_status["electrode_field"] = field_status
        
        if self.perception_controller:
            perception_status = self.perception_controller.get_perception_status()
            base_status["perception"] = perception_status
        
        return base_status
    
    async def demo(self):
        """Run sensing motion demonstration"""
        print("🎬 Starting sensing motion demonstration...")
        
        if not self.running:
            await self.start()
        
        # Demo 1: Basic electrode field interaction
        print("\n1. Testing electrode field interaction...")
        if self.electrode_field_system:
            self.set_electrode_field_strength(2.0)
            self.start_electrode_pattern("reach")
            await asyncio.sleep(3.0)
        
        # Demo 2: Sensory-driven motion
        print("\n2. Testing sensory-driven motion...")
        if self.electrode_field_system:
            # Activate reaching pattern to generate sensory input
            self.start_electrode_pattern("reach")
            
            # Start some motion to generate field interactions
            self.start_sinusoidal_motion(
                "glenohumeral", MovementType.ABDUCTION,
                amplitude=30, frequency=0.5, duration=4.0
            )
            await asyncio.sleep(4.0)
        
        # Demo 3: Perception-driven adjustments
        print("\n3. Testing perception-driven adjustments...")
        if self.perception_controller:
            # Simulate field changes that would trigger perception
            if self.electrode_field_system:
                self.electrode_field_system.set_electrode_parameters(
                    "right_shoulder", voltage=8.0, frequency=60.0
                )
                self.electrode_field_system.set_electrode_parameters(
                    "right_elbow", voltage=6.0, frequency=50.0
                )
            
            await asyncio.sleep(3.0)
        
        # Demo 4: Learning from feedback
        print("\n4. Testing adaptive learning...")
        if self.perception_controller:
            # Simulate successful movement feedback
            from sensing.perception_controller import MovementIntent, IntentType
            
            mock_intent = MovementIntent(
                intent_type=IntentType.REACHING,
                target_position=np.array([0.3, 1.2, 0.1]),
                confidence=0.8,
                urgency=0.5,
                predicted_trajectory=[],
                required_adjustments={"right_shoulder_abduction": 45.0},
                timestamp=time.time()
            )
            
            self.perception_controller.learn_from_feedback(
                mock_intent, success=True, 
                actual_adjustments={"right_shoulder_abduction": 43.0}
            )
            
            await asyncio.sleep(2.0)
        
        # Demo 5: AI command processing with sensing
        if self.gemini_controller:
            print("\n5. Testing AI command processing with sensing...")
            result = await self.process_command("reach for the object with your right hand")
            if result["success"]:
                print(f"   ✅ AI command processed: {result['message']}")
                await asyncio.sleep(3.0)
            else:
                print(f"   ❌ AI command failed: {result.get('error')}")
        
        print("\n🎉 Sensing motion demonstration complete!")
    
    def start_web_interface(self, host='127.0.0.1', port=8050):
        """Start web interface with sensing support"""
        interface = MotionSystemWebInterface(
            gemini_api_key=self.gemini_controller.model.api_key if self.gemini_controller else None
        )
        
        print(f"🌐 Starting web interface at http://{host}:{port}")
        interface.run(host=host, port=port, debug=False)


async def main():
    parser = argparse.ArgumentParser(description="Sensing Human Motion System")
    parser.add_argument("--gemini-api-key", help="Gemini API key for AI features")
    parser.add_argument("--web", action="store_true", help="Start web interface")
    parser.add_argument("--host", default="127.0.0.1", help="Web interface host")
    parser.add_argument("--port", type=int, default=8050, help="Web interface port")
    parser.add_argument("--demo", action="store_true", help="Run sensing motion demonstration")
    parser.add_argument("--command", help="Process a single movement command")
    parser.add_argument("--mesh", help="Path to mesh file (Blender, OBJ, FBX)")
    parser.add_argument("--ros", action="store_true", help="Enable ROS integration")
    parser.add_argument("--update-rate", type=float, default=60.0, 
                       help="Motion update rate (Hz)")
    parser.add_argument("--no-sensing", action="store_true", 
                       help="Disable electrode field sensing")
    parser.add_argument("--field-strength", type=float, default=2.0,
                       help="2Gamma field strength")
    parser.add_argument("--continuous", action="store_true", 
                       help="Run in continuous mode")
    
    args = parser.parse_args()
    
    # Initialize sensing motion system
    system = SensingMotionSystem(
        gemini_api_key=args.gemini_api_key,
        use_ros=args.ros,
        mesh_file=args.mesh,
        update_rate=args.update_rate,
        enable_sensing=not args.no_sensing
    )
    
    try:
        if args.demo:
            await system.demo()
        
        elif args.continuous:
            await system.start()
            print("🔄 Running in continuous sensing mode. Press Ctrl+C to stop.")
            
            # Set field strength
            system.set_electrode_field_strength(args.field_strength)
            
            # Start some default sensing patterns
            if system.electrode_field_system:
                system.start_electrode_pattern("balance")
            
            # Keep running
            while system.running:
                await asyncio.sleep(1.0)
                
                # Print status periodically
                status = system.get_system_status()
                if status["sensing_enabled"]:
                    field_status = status.get("electrode_field", {})
                    perception_status = status.get("perception", {})
                    
                    print(f"\r⚡ Field: {field_status.get('active_electrodes', 0)} active | "
                          f"🧠 Perception: {perception_status.get('current_intent', 'None')} | "
                          f"Confidence: {perception_status.get('confidence', 0):.2f}", end="")
        
        elif args.command:
            await system.start()
            result = await system.process_command(args.command)
            print(f"Result: {result}")
            
            # Keep running for a bit to see the motion
            await asyncio.sleep(5.0)
        
        elif args.web:
            await system.start()
            system.start_web_interface(args.host, args.port)
            
            # Keep running
            while system.running:
                await asyncio.sleep(1.0)
        
        else:
            # Default: show system status
            status = system.get_system_status()
            print("\n📊 Sensing System Status:")
            print(f"   Running: {status['running']}")
            print(f"   Total Joints: {status['total_joints']}")
            print(f"   Update Rate: {status['update_rate']} Hz")
            print(f"   Sensing Enabled: {status['sensing_enabled']}")
            print(f"   ROS Enabled: {status['ros_enabled']}")
            print(f"   Kinematics Ready: {status['kinematics_ready']}")
            
            if status["sensing_enabled"]:
                field_status = status.get("electrode_field", {})
                perception_status = status.get("perception", {})
                
                print(f"   Electrodes: {field_status.get('total_electrodes', 0)} total, "
                      f"{field_status.get('active_electrodes', 0)} active")
                print(f"   Learned Patterns: {perception_status.get('learned_patterns', 0)}")
                print(f"   Current Intent: {perception_status.get('current_intent', 'None')}")
            
            print("\n💡 Sensing Usage Examples:")
            print("   python main_sensing.py --demo --mesh 'character.blend'")
            print("   python main_sensing.py --continuous --field-strength 3.0")
            print("   python main_sensing.py --command 'reach for the object' --gemini-api-key YOUR_KEY")
            print("   python main_sensing.py --web --mesh 'your_character.blend'")
            print("   python main_sensing.py --continuous --ros --update-rate 120")
    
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
