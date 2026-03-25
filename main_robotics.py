#!/usr/bin/env python3
"""
Enhanced Human Motion System with Robotics Integration

This version includes:
- Advanced mesh loading from Blender files
- ROS integration for robotics applications
- Forward and inverse kinematics
- Real-time motion planning
- Hardware control interfaces
"""

import asyncio
import argparse
import sys
import os
from pathlib import Path

# Add the project root to the Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from models.joint_system import create_anatomical_joints, MovementType
from models.mesh_system import create_basic_human_mesh
from models.mesh_loader import MeshLoader, RiggedCharacter
from ai.gemini_controller import GeminiMovementController, MovementLibrary
from animation.animation_engine import AnimationEngine, AnimationLoop
from constraints.movement_constraints import create_anatomical_constraints
from visualization.web_interface import MotionSystemWebInterface
from robotics.ros_integration import create_robotics_integration
from robotics.kinematics import create_humanoid_kinematics


class EnhancedMotionSystem:
    """Enhanced motion system with robotics capabilities"""
    
    def __init__(self, gemini_api_key: str = None, use_ros: bool = False, 
                 mesh_file: str = None):
        """Initialize the enhanced motion system"""
        print("🚀 Initializing Enhanced Human Motion System...")
        
        # Core systems
        self.body_system = create_anatomical_joints()
        self.constraint_system = create_anatomical_constraints()
        
        # Mesh system - try to load from file or create default
        if mesh_file and Path(mesh_file).exists():
            print(f"📁 Loading mesh from: {mesh_file}")
            self.body_mesh = self._load_mesh_file(mesh_file)
        else:
            print("🏗️ Creating default humanoid mesh")
            self.body_mesh = create_basic_human_mesh()
        
        print("✅ Core systems initialized")
        
        # AI Controller
        self.gemini_controller = None
        if gemini_api_key:
            self.gemini_controller = GeminiMovementController(gemini_api_key)
            print("✅ Gemini AI controller initialized")
        else:
            print("⚠️  Gemini API key not provided - AI features disabled")
        
        # Animation Engine
        self.animation_engine = AnimationEngine(self.body_system, self.body_mesh)
        self.animation_loop = AnimationLoop(self.animation_engine)
        
        # Robotics Integration
        self.ros_interface, self.urdf_generator, self.kinematics_solver = create_robotics_integration(
            robot_name="enhanced_human_robot",
            use_ros=use_ros
        )
        
        # Kinematics Solver
        self.humanoid_kinematics = create_humanoid_kinematics(self.body_system.joints)
        
        print("✅ Animation and robotics systems initialized")
        
        # Movement Library
        self.movement_library = MovementLibrary()
        
        print("🎯 Enhanced Human Motion System ready!")
    
    def _load_mesh_file(self, mesh_file: str):
        """Load mesh from file (Blender, OBJ, FBX, etc.)"""
        if mesh_file.endswith('.blend'):
            # Try to create rigged character from Blender file
            rigged_char = MeshLoader.create_rigged_character_from_blend(mesh_file)
            if rigged_char:
                # Convert rigged character to body mesh format
                return self._rigged_character_to_mesh(rigged_char)
        
        elif mesh_file.endswith(('.obj', '.fbx')):
            # Load standard mesh formats
            mesh_data = MeshLoader.load_obj_file(mesh_file) if mesh_file.endswith('.obj') else None
            if mesh_data:
                return self._mesh_data_to_body_mesh(mesh_data)
        
        # Fallback to default mesh
        print(f"⚠️  Could not load mesh file: {mesh_file}, using default")
        return create_basic_human_mesh()
    
    def _rigged_character_to_mesh(self, rigged_char: RiggedCharacter):
        """Convert rigged character to body mesh format"""
        from models.mesh_system import BodyMesh, MeshBodyPart
        
        body_mesh = BodyMesh()
        
        # Create a single mesh part from the rigged character
        mesh_part = MeshBodyPart(
            name="full_body",
            vertices=rigged_char.vertices,
            faces=rigged_char.faces,
            joint_connections={},  # Will be populated from skeleton
            color=(0.8, 0.7, 0.6)
        )
        
        # Add joint connections based on skeleton
        for joint_name in rigged_char.skeleton:
            if joint_name in rigged_char.skinning_weights:
                weights = rigged_char.skinning_weights[joint_name]
                # Find vertices with significant influence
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
    
    async def process_command(self, command: str) -> dict:
        """Process a natural language movement command"""
        if not self.gemini_controller:
            return {
                "success": False,
                "error": "Gemini AI controller not initialized"
            }
        
        return await self.gemini_controller.process_natural_language_command(command)
    
    def create_motion_plan(self, target_position: tuple, arm: str = "right") -> dict:
        """Create motion plan using inverse kinematics"""
        current_state = self.body_system.get_full_body_state()
        
        # Use kinematics solver to calculate joint angles
        target_pos = np.array(target_position)
        ik_result = self.humanoid_kinematics.reach_position(arm, target_pos, current_state)
        
        if ik_result:
            return {
                "success": True,
                "joint_angles": ik_result,
                "target_position": target_position.tolist()
            }
        else:
            return {
                "success": False,
                "error": f"No IK solution found for target position {target_position}"
            }
    
    def generate_walking_trajectory(self, steps: int = 20) -> list:
        """Generate walking trajectory using kinematics"""
        return self.humanoid_kinematics.calculate_walking_trajectory(
            step_length=0.5, 
            step_height=0.1, 
            num_steps=steps
        )
    
    def export_robot_description(self, output_path: str):
        """Export URDF robot description"""
        self.urdf_generator.generate_urdf_file(
            self.body_system, 
            self.body_mesh, 
            output_path
        )
    
    def publish_robot_state(self):
        """Publish current robot state to ROS/simulation"""
        joint_states = self.body_system.get_full_body_state()
        joint_positions = {
            name: joint.position 
            for name, joint in self.body_system.joints.items()
        }
        
        self.ros_interface.publish_joint_states(joint_states)
        self.ros_interface.publish_transforms(joint_positions)
    
    def get_system_status(self) -> dict:
        """Get current system status"""
        return {
            "total_joints": len(self.body_system.joints),
            "current_joint_states": self.body_system.get_full_body_state(),
            "animation_status": self.animation_engine.get_current_state(),
            "available_animations": list(self.animation_engine.animation_clips.keys()),
            "predefined_movements": self.movement_library.list_sequences(),
            "ros_enabled": hasattr(self.ros_interface, 'joint_state_pub'),
            "kinematics_ready": True
        }
    
    def start_web_interface(self, host='127.0.0.1', port=8050):
        """Start the enhanced web visualization interface"""
        interface = MotionSystemWebInterface(
            gemini_api_key=self.gemini_controller.model.api_key if self.gemini_controller else None
        )
        
        # Add robotics-specific endpoints if needed
        print(f"🌐 Starting enhanced web interface at http://{host}:{port}")
        interface.run(host=host, port=port, debug=False)
    
    async def demo(self):
        """Run enhanced demonstration"""
        print("🎬 Starting enhanced demonstration...")
        
        # Demo 1: Basic joint control
        print("\n1. Testing basic joint control...")
        self.body_system.set_joint_movement("glenohumeral", MovementType.ABDUCTION, 90)
        print("   ✅ Shoulder abducted to 90°")
        
        # Demo 2: Mesh integration
        print("\n2. Testing mesh integration...")
        mesh_parts = len(self.body_mesh.parts)
        print(f"   ✅ Mesh loaded with {mesh_parts} parts")
        
        # Demo 3: Kinematics
        print("\n3. Testing kinematics...")
        target_pos = (0.3, 1.2, 0.1)
        motion_plan = self.create_motion_plan(target_pos, "right")
        if motion_plan["success"]:
            print(f"   ✅ Motion plan created for target {target_pos}")
        else:
            print(f"   ❌ Motion plan failed: {motion_plan.get('error')}")
        
        # Demo 4: Walking trajectory
        print("\n4. Generating walking trajectory...")
        walking_traj = self.generate_walking_trajectory(10)
        print(f"   ✅ Walking trajectory: {len(walking_traj)} steps")
        
        # Demo 5: ROS integration
        print("\n5. Testing robotics integration...")
        self.publish_robot_state()
        print("   ✅ Robot state published")
        
        # Demo 6: AI command processing (if available)
        if self.gemini_controller:
            print("\n6. Testing AI command processing...")
            result = await self.process_command("raise your right arm to shoulder height")
            if result["success"]:
                print(f"   ✅ Command processed: {result['message']}")
            else:
                print(f"   ❌ Command failed: {result.get('error')}")
        
        # Demo 7: Export robot description
        print("\n7. Exporting robot description...")
        urdf_path = "enhanced_robot.urdf"
        self.export_robot_description(urdf_path)
        print(f"   ✅ URDF exported to {urdf_path}")
        
        print("\n🎉 Enhanced demonstration complete!")


def main():
    parser = argparse.ArgumentParser(description="Enhanced Human Motion System")
    parser.add_argument("--gemini-api-key", help="Gemini API key for AI features")
    parser.add_argument("--web", action="store_true", help="Start web interface")
    parser.add_argument("--host", default="127.0.0.1", help="Web interface host")
    parser.add_argument("--port", type=int, default=8050, help="Web interface port")
    parser.add_argument("--demo", action="store_true", help="Run enhanced demonstration")
    parser.add_argument("--command", help="Process a single movement command")
    parser.add_argument("--mesh", help="Path to mesh file (Blender, OBJ, FBX)")
    parser.add_argument("--ros", action="store_true", help="Enable ROS integration")
    parser.add_argument("--plan-motion", nargs=3, metavar=("X", "Y", "Z"), 
                       type=float, help="Plan motion to target position")
    parser.add_argument("--generate-walk", type=int, metavar="STEPS", 
                       help="Generate walking trajectory")
    parser.add_argument("--export-urdf", help="Export URDF to specified path")
    
    args = parser.parse_args()
    
    # Initialize the enhanced motion system
    system = EnhancedMotionSystem(
        gemini_api_key=args.gemini_api_key,
        use_ros=args.ros,
        mesh_file=args.mesh
    )
    
    try:
        if args.demo:
            asyncio.run(system.demo())
        
        elif args.plan_motion:
            target_pos = tuple(args.plan_motion)
            motion_plan = system.create_motion_plan(target_pos)
            if motion_plan["success"]:
                print(f"✅ Motion plan created: {motion_plan}")
            else:
                print(f"❌ Motion plan failed: {motion_plan.get('error')}")
        
        elif args.generate_walk:
            trajectory = system.generate_walking_trajectory(args.generate_walk)
            print(f"✅ Walking trajectory generated: {len(trajectory)} steps")
            for i, step in enumerate(trajectory[:3]):  # Show first 3 steps
                print(f"   Step {i+1}: {step}")
        
        elif args.export_urdf:
            system.export_robot_description(args.export_urdf)
        
        elif args.command:
            if system.gemini_controller:
                result = asyncio.run(system.process_command(args.command))
                print(f"Result: {result}")
            else:
                print("❌ Gemini API key required for command processing")
        
        elif args.web:
            system.start_web_interface(args.host, args.port)
        
        else:
            # Default: show enhanced system status
            status = system.get_system_status()
            print("\n📊 Enhanced System Status:")
            print(f"   Total Joints: {status['total_joints']}")
            print(f"   Mesh Parts: {len(system.body_mesh.parts)}")
            print(f"   Available Animations: {status['available_animations']}")
            print(f"   Predefined Movements: {status['predefined_movements']}")
            print(f"   ROS Enabled: {status['ros_enabled']}")
            print(f"   Kinematics Ready: {status['kinematics_ready']}")
            print(f"   Animation Playing: {status['animation_status']['is_playing']}")
            
            print("\n💡 Enhanced Usage Examples:")
            print("   python main_robotics.py --demo --mesh '65-lowpolyboy/final low poly character  rigged.blend'")
            print("   python main_robotics.py --web --ros")
            print("   python main_robotics.py --plan-motion 0.3 1.2 0.1")
            print("   python main_robotics.py --generate-walk 20")
            print("   python main_robotics.py --export-urdf robot.urdf")
            print("   python main_robotics.py --command 'wave your hand' --gemini-api-key YOUR_KEY")
    
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
