#!/usr/bin/env python3
"""
Continuous Human Motion System

This version focuses on continuous, smooth movements with:
- Real-time continuous motion control
- Smooth trajectory generation
- Motion blending and interpolation
- Advanced mesh integration
- Enhanced robotics capabilities
"""

import asyncio
import argparse
import sys
import os
import time
import signal
from typing import List
from pathlib import Path
import numpy as np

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


class ContinuousMotionSystem:
    """Continuous motion system with real-time capabilities"""
    
    def __init__(self, gemini_api_key: str = None, use_ros: bool = False, 
                 mesh_file: str = None, update_rate: float = 60.0):
        """Initialize continuous motion system"""
        print("🚀 Initializing Continuous Human Motion System...")
        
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
        
        # AI Controller
        self.gemini_controller = None
        if gemini_api_key:
            self.gemini_controller = GeminiMovementController(gemini_api_key)
            print("✅ Gemini AI controller initialized")
        else:
            print("⚠️  Gemini API key not provided - AI features disabled")
        
        # Robotics Integration
        self.ros_interface, self.urdf_generator, self.kinematics_solver = create_robotics_integration(
            robot_name="continuous_human_robot",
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
        
        # Setup signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        print("🎯 Continuous Human Motion System ready!")
    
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
        """Start the continuous motion system"""
        print("🎬 Starting continuous motion system...")
        
        self.running = True
        
        # Start motion loop
        await self.motion_loop.start()
        
        # Add motion update callback
        self.motion_controller.add_motion_callback(self._on_motion_update)
        
        print("✅ Continuous motion system started")
    
    async def stop(self):
        """Stop the continuous motion system"""
        print("🛑 Stopping continuous motion system...")
        
        self.running = False
        
        # Stop all motions smoothly
        self.motion_controller.stop_all_motions()
        
        # Stop motion loop
        await self.motion_loop.stop()
        
        print("✅ Continuous motion system stopped")
    
    def _on_motion_update(self, positions):
        """Callback for motion updates"""
        # Publish to ROS if available
        if hasattr(self.ros_interface, 'publish_joint_states'):
            self.ros_interface.publish_joint_states(positions)
    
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
    
    def start_walking_motion(self, step_length: float = 0.5, step_height: float = 0.1,
                           duration: float = 5.0):
        """Start continuous walking motion"""
        targets = self.motion_generator.generate_walking_cycle(
            step_length, step_height, duration
        )
        return self.start_continuous_motion(targets)
    
    def start_reaching_motion(self, arm: str, target_position, duration: float = 2.0):
        """Start reaching motion"""
        import numpy as np
        targets = self.motion_generator.generate_reaching_motion(
            arm, np.array(target_position), duration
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
        
        return {
            "running": self.running,
            "total_joints": len(self.body_system.joints),
            "current_joint_states": self.body_system.get_full_body_state(),
            "motion_status": motion_status,
            "update_rate": self.motion_controller.update_rate,
            "ros_enabled": hasattr(self.ros_interface, 'joint_state_pub'),
            "kinematics_ready": True
        }
    
    async def demo(self):
        """Run continuous motion demonstration"""
        print("🎬 Starting continuous motion demonstration...")
        
        if not self.running:
            await self.start()
        
        # Demo 1: Smooth shoulder motion
        print("\n1. Testing smooth shoulder motion...")
        self.start_sinusoidal_motion(
            "glenohumeral", MovementType.ABDUCTION, 
            amplitude=45, frequency=0.5, duration=3.0
        )
        await asyncio.sleep(3.0)
        
        # Demo 2: Continuous walking
        print("\n2. Testing continuous walking motion...")
        self.start_walking_motion(step_length=0.3, step_height=0.05, duration=5.0)
        await asyncio.sleep(5.0)
        
        # Demo 3: Reaching motion
        print("\n3. Testing reaching motion...")
        self.start_reaching_motion("right", [0.3, 1.2, 0.1], duration=2.0)
        await asyncio.sleep(2.0)
        
        # Demo 4: Blended motions
        print("\n4. Testing motion blending...")
        self.start_sinusoidal_motion(
            "glenohumeral", MovementType.FLEXION,
            amplitude=30, frequency=0.3, duration=4.0
        )
        self.start_sinusoidal_motion(
            "humeroulnar", MovementType.FLEXION,
            amplitude=45, frequency=0.5, duration=4.0
        )
        await asyncio.sleep(4.0)
        
        # Demo 5: AI command processing (if available)
        if self.gemini_controller:
            print("\n5. Testing AI command processing...")
            result = await self.process_command("wave your hand continuously")
            if result["success"]:
                print(f"   ✅ AI command processed: {result['message']}")
                await asyncio.sleep(3.0)
            else:
                print(f"   ❌ AI command failed: {result.get('error')}")
        
        print("\n🎉 Continuous motion demonstration complete!")
    
    def start_web_interface(self, host='127.0.0.1', port=8050):
        """Start web interface with continuous motion support"""
        # This would need to be enhanced to support continuous motion
        interface = MotionSystemWebInterface(
            gemini_api_key=self.gemini_controller.model.api_key if self.gemini_controller else None
        )
        
        print(f"🌐 Starting web interface at http://{host}:{port}")
        interface.run(host=host, port=port, debug=False)


async def main():
    parser = argparse.ArgumentParser(description="Continuous Human Motion System")
    parser.add_argument("--gemini-api-key", help="Gemini API key for AI features")
    parser.add_argument("--web", action="store_true", help="Start web interface")
    parser.add_argument("--host", default="127.0.0.1", help="Web interface host")
    parser.add_argument("--port", type=int, default=8050, help="Web interface port")
    parser.add_argument("--demo", action="store_true", help="Run continuous motion demonstration")
    parser.add_argument("--command", help="Process a single movement command")
    parser.add_argument("--mesh", help="Path to mesh file (Blender, OBJ, FBX)")
    parser.add_argument("--ros", action="store_true", help="Enable ROS integration")
    parser.add_argument("--update-rate", type=float, default=60.0, 
                       help="Motion update rate (Hz)")
    parser.add_argument("--continuous", action="store_true", 
                       help="Run in continuous mode")
    
    args = parser.parse_args()
    
    # Initialize continuous motion system
    system = ContinuousMotionSystem(
        gemini_api_key=args.gemini_api_key,
        use_ros=args.ros,
        mesh_file=args.mesh,
        update_rate=args.update_rate
    )
    
    try:
        if args.demo:
            await system.demo()
        
        elif args.continuous:
            await system.start()
            print("🔄 Running in continuous mode. Press Ctrl+C to stop.")
            
            # Start some default continuous motions
            system.start_sinusoidal_motion(
                "glenohumeral", MovementType.ABDUCTION,
                amplitude=20, frequency=0.2, duration=10.0
            )
            
            # Keep running
            while system.running:
                await asyncio.sleep(1.0)
        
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
            print("\n📊 Continuous System Status:")
            print(f"   Running: {status['running']}")
            print(f"   Total Joints: {status['total_joints']}")
            print(f"   Update Rate: {status['update_rate']} Hz")
            print(f"   Active Motions: {status['motion_status']['active_motions']}")
            print(f"   ROS Enabled: {status['ros_enabled']}")
            print(f"   Kinematics Ready: {status['kinematics_ready']}")
            
            print("\n💡 Continuous Usage Examples:")
            print("   python main_continuous.py --demo")
            print("   python main_continuous.py --continuous --update-rate 120")
            print("   python main_continuous.py --command 'wave your hand continuously'")
            print("   python main_continuous.py --web --mesh 'mesh.blend'")
            print("   python main_continuous.py --continuous --ros")
    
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
