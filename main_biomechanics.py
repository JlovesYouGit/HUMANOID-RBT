#!/usr/bin/env python3
"""
Biomechanics-Integrated Human Motion System

This version includes:
- Gel-based muscle physics with water-like properties
- Voltage-based sensory routing to bone rig locations
- NM (nanometer) force application and maintenance
- Pseudo-model actuation logic
- LiDAR-based weight mapping to mesh
- Head rotation and neck movement control
- Arm and leg lower area actuation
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
from biomechanics.muscle_gel_system import MuscleGelSystem, BiomechanicsLoop
from biomechanics.pseudo_actuation import PseudoActuationSystem, ActuationLoop, BodyRegion


class BiomechanicsMotionSystem:
    """Biomechanics-integrated motion system with gel physics"""
    
    def __init__(self, gemini_api_key: str = None, use_ros: bool = False, 
                 mesh_file: str = None, update_rate: float = 60.0,
                 enable_biomechanics: bool = True):
        """Initialize biomechanics motion system"""
        print("🚀 Initializing Biomechanics-Integrated Human Motion System...")
        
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
        
        # Biomechanics systems
        if enable_biomechanics:
            self.muscle_gel_system = MuscleGelSystem(self.body_system, self.body_mesh)
            self.biomechanics_loop = BiomechanicsLoop(self.muscle_gel_system, update_rate=1000.0)
            
            self.pseudo_actuation_system = PseudoActuationSystem(self.muscle_gel_system)
            self.actuation_loop = ActuationLoop(self.pseudo_actuation_system, update_rate=500.0)
            
            print("✅ Biomechanics systems initialized")
        else:
            self.muscle_gel_system = None
            self.biomechanics_loop = None
            self.pseudo_actuation_system = None
            self.actuation_loop = None
            print("⚠️  Biomechanics systems disabled")
        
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
            robot_name="biomechanics_human_robot",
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
        self.biomechanics_enabled = enable_biomechanics
        
        # LiDAR simulation
        self.lidar_update_rate = 10.0  # 10 Hz LiDAR updates
        
        # Setup signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        print("🎯 Biomechanics-Integrated Human Motion System ready!")
    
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
        """Start biomechanics motion system"""
        print("🎬 Starting biomechanics motion system...")
        
        self.running = True
        
        # Start motion loop
        await self.motion_loop.start()
        
        # Start electrode field loop
        await self.electrode_field_loop.start()
        
        # Add perception callback
        self.perception_controller.add_intent_callback(self._on_movement_intent)
        
        # Start biomechanics loops if enabled
        if self.biomechanics_enabled:
            await self.biomechanics_loop.start()
            await self.actuation_loop.start()
            
            # Start LiDAR simulation
            lidar_task = asyncio.create_task(self._lidar_simulation_loop())
        
        print("✅ Biomechanics motion system started")
    
    async def stop(self):
        """Stop biomechanics motion system"""
        print("🛑 Stopping biomechanics motion system...")
        
        self.running = False
        
        # Stop all motions smoothly
        self.motion_controller.stop_all_motions()
        
        # Stop motion loop
        await self.motion_loop.stop()
        
        # Stop electrode field loop
        await self.electrode_field_loop.stop()
        
        # Stop biomechanics loops if enabled
        if self.biomechanics_enabled:
            await self.biomechanics_loop.stop()
            await self.actuation_loop.stop()
        
        print("✅ Biomechanics motion system stopped")
    
    async def _on_movement_intent(self, movement_intent):
        """Handle detected movement intent with biomechanics"""
        print(f"🎯 Detected movement intent: {movement_intent.intent_type.value} "
              f"(confidence: {movement_intent.confidence:.2f})")
        
        # Convert to biomechanics actuation
        await self._execute_biomechanics_movement(movement_intent)
    
    async def _execute_biomechanics_movement(self, movement_intent):
        """Execute movement using biomechanics actuation"""
        if not self.biomechanics_enabled:
            return
        
        # Map movement intent to biomechanics patterns
        intent_patterns = {
            "reaching": "reach_grasp",
            "walking": "natural_walk",
            "balancing": "balance_adjust",
            "manipulation": "reach_grasp",
            "gesture": "head_look"
        }
        
        pattern_name = intent_patterns.get(movement_intent.intent_type.value, "balance_adjust")
        
        # Execute pattern with intensity based on confidence
        success = self.pseudo_actuation_system.execute_pattern(
            pattern_name, movement_intent.confidence
        )
        
        if success:
            print(f"🧬 Biomechanics pattern executed: {pattern_name}")
    
    async def _lidar_simulation_loop(self):
        """Simulate LiDAR scanning for weight mapping"""
        dt = 1.0 / self.lidar_update_rate
        
        while self.running:
            try:
                # Generate LiDAR points
                lidar_points = self.muscle_gel_system.create_lidar_scan(num_points=500)
                
                # Update weight mapping
                self.muscle_gel_system.update_lidar_mapping(lidar_points)
                
                await asyncio.sleep(dt)
                
            except Exception as e:
                print(f"❌ Error in LiDAR simulation: {e}")
                await asyncio.sleep(0.1)
    
    def execute_head_rotation(self, rotation_type: str, angle_degrees: float, 
                            precision: float = 0.8) -> bool:
        """Execute precise head rotation"""
        if not self.biomechanics_enabled:
            print("⚠️  Biomechanics not enabled")
            return False
        
        return self.pseudo_actuation_system.execute_head_rotation(
            rotation_type, angle_degrees, precision
        )
    
    def execute_arm_actuation(self, arm_side: str, action: str, 
                           force_level: float, precision: float = 0.9) -> bool:
        """Execute arm actuation with gel physics"""
        if not self.biomechanics_enabled:
            print("⚠️  Biomechanics not enabled")
            return False
        
        return self.pseudo_actuation_system.execute_arm_actuation(
            arm_side, action, force_level, precision
        )
    
    def execute_leg_actuation(self, leg_side: str, action: str, 
                           force_level: float, precision: float = 0.85) -> bool:
        """Execute leg actuation with gel physics"""
        if not self.biomechanics_enabled:
            print("⚠️  Biomechanics not enabled")
            return False
        
        return self.pseudo_actuation_system.execute_leg_actuation(
            leg_side, action, force_level, precision
        )
    
    def apply_sensory_voltage(self, sensory_input: str, voltage: float):
        """Apply sensory voltage with gel physics response"""
        if self.muscle_gel_system:
            self.muscle_gel_system.apply_sensory_voltage(sensory_input, voltage)
    
    async def process_command(self, command: str) -> dict:
        """Process natural language command with biomechanics execution"""
        if not self.gemini_controller:
            return {
                "success": False,
                "error": "Gemini AI controller not initialized"
            }
        
        result = await self.gemini_controller.process_natural_language_command(command)
        
        if result["success"]:
            # Convert to biomechanics actuation
            await self._convert_result_to_biomechanics(result)
        
        return result
    
    async def _convert_result_to_biomechanics(self, result):
        """Convert AI result to biomechanics actuation"""
        if "sequence" in result:
            sequence_data = result["sequence"]
            
            for command in sequence_data.get("commands", []):
                # Map AI commands to biomechanics patterns
                if "head" in command.get("joint_name", "").lower():
                    if "nod" in command.get("movement_type", "").lower():
                        self.execute_head_rotation("flexion", command.get("angle", 30))
                    elif "shake" in command.get("movement_type", "").lower():
                        self.execute_head_rotation("rotation", command.get("angle", 45))
                    elif "tilt" in command.get("movement_type", "").lower():
                        self.execute_head_rotation("lateral_flexion", command.get("angle", 20))
                
                elif "arm" in command.get("joint_name", "").lower():
                    arm_side = "right" if "right" in command.get("joint_name", "") else "left"
                    if "raise" in command.get("movement_type", "").lower():
                        self.execute_arm_actuation(arm_side, "raise", 0.7)
                    elif "flex" in command.get("movement_type", "").lower():
                        self.execute_arm_actuation(arm_side, "flex", 0.8)
                    elif "extend" in command.get("movement_type", "").lower():
                        self.execute_arm_actuation(arm_side, "extend", 0.6)
                
                elif "leg" in command.get("joint_name", "").lower():
                    leg_side = "right" if "right" in command.get("joint_name", "") else "left"
                    if "extend" in command.get("movement_type", "").lower():
                        self.execute_leg_actuation(leg_side, "extend", 0.8)
                    elif "flex" in command.get("movement_type", "").lower():
                        self.execute_leg_actuation(leg_side, "flex", 0.7)
    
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
            "biomechanics_enabled": self.biomechanics_enabled
        }
        
        # Add biomechanics status
        if self.biomechanics_enabled:
            biomechanics_status = self.muscle_gel_system.get_biomechanical_status()
            actuation_status = self.pseudo_actuation_system.get_actuation_status()
            
            base_status["biomechanics"] = biomechanics_status
            base_status["actuation"] = actuation_status
        
        # Add sensing status
        field_status = self.electrode_field_system.get_system_status()
        base_status["electrode_field"] = field_status
        
        perception_status = self.perception_controller.get_perception_status()
        base_status["perception"] = perception_status
        
        return base_status
    
    async def demo(self):
        """Run biomechanics demonstration"""
        print("🎬 Starting biomechanics demonstration...")
        
        if not self.running:
            await self.start()
        
        if not self.biomechanics_enabled:
            print("⚠️  Biomechanics not enabled - showing simulation demo")
            await asyncio.sleep(2.0)
            return
        
        # Demo 1: Gel physics simulation
        print("\n1. Testing gel-based muscle physics...")
        self.apply_sensory_voltage("arm_reach", 3.0)
        await asyncio.sleep(2.0)
        self.apply_sensory_voltage("arm_reach", 0.0)
        await asyncio.sleep(1.0)
        
        # Demo 2: Head rotation with bone rig control
        print("\n2. Testing head rotation with bone rig control...")
        self.execute_head_rotation("flexion", 30, precision=0.9)
        await asyncio.sleep(2.0)
        self.execute_head_rotation("rotation", 45, precision=0.8)
        await asyncio.sleep(2.0)
        self.execute_head_rotation("lateral_flexion", 20, precision=0.85)
        await asyncio.sleep(2.0)
        
        # Demo 3: Arm actuation with gel physics
        print("\n3. Testing arm actuation with gel physics...")
        self.execute_arm_actuation("right", "raise", force_level=0.7, precision=0.9)
        await asyncio.sleep(2.0)
        self.execute_arm_actuation("right", "flex", force_level=0.8, precision=0.85)
        await asyncio.sleep(2.0)
        self.execute_arm_actuation("left", "extend", force_level=0.6, precision=0.9)
        await asyncio.sleep(2.0)
        
        # Demo 4: Leg actuation with lower area control
        print("\n4. Testing leg actuation with lower area control...")
        self.execute_leg_actuation("right", "extend", force_level=0.8, precision=0.85)
        await asyncio.sleep(2.0)
        self.execute_leg_actuation("left", "flex", force_level=0.7, precision=0.9)
        await asyncio.sleep(2.0)
        self.execute_leg_actuation("right", "push", force_level=0.9, precision=0.8)
        await asyncio.sleep(2.0)
        
        # Demo 5: NM force application and maintenance
        print("\n5. Testing NM force application and maintenance...")
        # Apply voltage with hold and release
        self.apply_sensory_voltage("neck_stabilize", 2.5)
        await asyncio.sleep(1.0)  # Hold
        await asyncio.sleep(1.0)  # Release
        self.apply_sensory_voltage("neck_stabilize", 0.0)
        await asyncio.sleep(1.0)
        
        # Demo 6: LiDAR weight mapping
        print("\n6. Testing LiDAR weight mapping...")
        # LiDAR is already running in background, show status
        biomechanics_status = self.muscle_gel_system.get_biomechanical_status()
        print(f"   📡 LiDAR points: {biomechanics_status.get('lidar_points', 0)}")
        print(f"   ⚖️  Weighted vertices: {biomechanics_status.get('weighted_vertices', 0)}")
        print(f"   🧬 Total muscle force: {biomechanics_status.get('total_force', 0):.2f}N")
        await asyncio.sleep(2.0)
        
        # Demo 7: AI command with biomechanics execution
        if self.gemini_controller:
            print("\n7. Testing AI command with biomechanics execution...")
            result = await self.process_command("nod your head and raise your right arm")
            if result["success"]:
                print(f"   ✅ AI command executed: {result['message']}")
                await asyncio.sleep(3.0)
            else:
                print(f"   ❌ AI command failed: {result.get('error')}")
        
        # Demo 8: Pseudo-actuation patterns
        print("\n8. Testing pseudo-actuation patterns...")
        self.pseudo_actuation_system.execute_pattern("natural_walk", intensity=0.5)
        await asyncio.sleep(3.0)
        self.pseudo_actuation_system.execute_pattern("reach_grasp", intensity=0.7)
        await asyncio.sleep(3.0)
        self.pseudo_actuation_system.execute_pattern("head_look", intensity=0.6)
        await asyncio.sleep(3.0)
        
        print("\n🎉 Biomechanics demonstration complete!")
    
    def start_web_interface(self, host='127.0.0.1', port=8050):
        """Start web interface with biomechanics support"""
        interface = MotionSystemWebInterface(
            gemini_api_key=self.gemini_controller.model.api_key if self.gemini_controller else None
        )
        
        print(f"🌐 Starting web interface at http://{host}:{port}")
        interface.run(host=host, port=port, debug=False)


async def main():
    parser = argparse.ArgumentParser(description="Biomechanics-Integrated Human Motion System")
    parser.add_argument("--gemini-api-key", help="Gemini API key for AI features")
    parser.add_argument("--web", action="store_true", help="Start web interface")
    parser.add_argument("--host", default="127.0.0.1", help="Web interface host")
    parser.add_argument("--port", type=int, default=8050, help="Web interface port")
    parser.add_argument("--demo", action="store_true", help="Run biomechanics demonstration")
    parser.add_argument("--command", help="Process a single movement command")
    parser.add_argument("--mesh", help="Path to mesh file (Blender, OBJ, FBX)")
    parser.add_argument("--ros", action="store_true", help="Enable ROS integration")
    parser.add_argument("--update-rate", type=float, default=60.0, 
                       help="Motion update rate (Hz)")
    parser.add_argument("--no-biomechanics", action="store_true", 
                       help="Disable biomechanics simulation")
    parser.add_argument("--head-rotation", nargs=2, metavar=("TYPE", "ANGLE"),
                       help="Execute head rotation (type angle)")
    parser.add_argument("--arm-actuation", nargs=3, metavar=("SIDE", "ACTION", "FORCE"),
                       help="Execute arm actuation (side action force)")
    parser.add_argument("--leg-actuation", nargs=3, metavar=("SIDE", "ACTION", "FORCE"),
                       help="Execute leg actuation (side action force)")
    parser.add_argument("--pattern", help="Execute biomechanics pattern")
    parser.add_argument("--voltage", nargs=2, metavar=("INPUT", "VOLTAGE"),
                       help="Apply sensory voltage (input voltage)")
    
    args = parser.parse_args()
    
    # Initialize biomechanics motion system
    system = BiomechanicsMotionSystem(
        gemini_api_key=args.gemini_api_key,
        use_ros=args.ros,
        mesh_file=args.mesh,
        update_rate=args.update_rate,
        enable_biomechanics=not args.no_biomechanics
    )
    
    try:
        if args.demo:
            await system.demo()
        
        elif args.head_rotation:
            await system.start()
            rotation_type, angle = args.head_rotation
            success = system.execute_head_rotation(rotation_type, float(angle))
            if success:
                print("✅ Head rotation executed")
                await asyncio.sleep(3.0)
            else:
                print("❌ Head rotation failed")
        
        elif args.arm_actuation:
            await system.start()
            side, action, force = args.arm_actuation
            success = system.execute_arm_actuation(side, action, float(force))
            if success:
                print("✅ Arm actuation executed")
                await asyncio.sleep(3.0)
            else:
                print("❌ Arm actuation failed")
        
        elif args.leg_actuation:
            await system.start()
            side, action, force = args.leg_actuation
            success = system.execute_leg_actuation(side, action, float(force))
            if success:
                print("✅ Leg actuation executed")
                await asyncio.sleep(3.0)
            else:
                print("❌ Leg actuation failed")
        
        elif args.pattern:
            await system.start()
            success = system.pseudo_actuation_system.execute_pattern(args.pattern)
            if success:
                print(f"✅ Pattern {args.pattern} executed")
                await asyncio.sleep(5.0)
            else:
                print(f"❌ Pattern {args.pattern} failed")
        
        elif args.voltage:
            await system.start()
            sensory_input, voltage = args.voltage
            system.apply_sensory_voltage(sensory_input, float(voltage))
            print(f"⚡ Applied {voltage}V to {sensory_input}")
            await asyncio.sleep(3.0)
        
        elif args.command:
            await system.start()
            result = await system.process_command(args.command)
            print(f"Result: {result}")
            
            # Keep running for a bit to see biomechanics motion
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
            print("\n📊 Biomechanics-Integrated System Status:")
            print(f"   Running: {status['running']}")
            print(f"   Total Joints: {status['total_joints']}")
            print(f"   Update Rate: {status['update_rate']} Hz")
            print(f"   Biomechanics Enabled: {status['biomechanics_enabled']}")
            print(f"   ROS Enabled: {status['ros_enabled']}")
            print(f"   Kinematics Ready: {status['kinematics_ready']}")
            
            if status["biomechanics_enabled"]:
                biomechanics = status.get("biomechanics", {})
                actuation = status.get("actuation", {})
                
                print(f"   Muscle Fibers: {biomechanics.get('muscle_count', 0)}")
                print(f"   Active Muscles: {biomechanics.get('active_muscles', 0)}")
                print(f"   Total Force: {biomechanics.get('total_force', 0):.2f}N")
                print(f"   Average Temperature: {biomechanics.get('average_temperature', 37):.1f}°C")
                print(f"   LiDAR Points: {biomechanics.get('lidar_points', 0)}")
                print(f"   Weighted Vertices: {biomechanics.get('weighted_vertices', 0)}")
                print(f"   Active Commands: {actuation.get('active_commands', 0)}")
                print(f"   Holding Forces: {actuation.get('holding_forces', 0)}")
            
            print("\n💡 Biomechanics Usage Examples:")
            print("   python main_biomechanics.py --demo")
            print("   python main_biomechanics.py --head-rotation flexion 30")
            print("   python main_biomechanics.py --arm-actuation right raise 0.7")
            print("   python main_biomechanics.py --leg-actuation left extend 0.8")
            print("   python main_biomechanics.py --pattern natural_walk")
            print("   python main_biomechanics.py --voltage arm_reach 3.0")
            print("   python main_biomechanics.py --command 'nod your head' --gemini-api-key YOUR_KEY")
            print("   python main_biomechanics.py --web --mesh 'character.blend'")
    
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
