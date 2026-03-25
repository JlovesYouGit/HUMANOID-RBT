#!/usr/bin/env python3
"""
Human Motion System - Main Entry Point

This system integrates anatomical joint movements, mesh deformation, 
AI-powered movement interpretation, and constraint validation.

Features:
- Anatomically accurate joint movement system
- 3D mesh body representation
- Gemini AI integration for natural language movement commands
- Real-time animation engine with interpolation
- Movement constraint validation and correction
- Web-based visualization interface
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
from ai.gemini_controller import GeminiMovementController, MovementLibrary
from animation.animation_engine import AnimationEngine, AnimationLoop
from constraints.movement_constraints import create_anatomical_constraints
from visualization.web_interface import MotionSystemWebInterface


class MotionSystem:
    def __init__(self, gemini_api_key: str = None):
        """Initialize the complete motion system."""
        print("🚀 Initializing Human Motion System...")
        
        # Core systems
        self.body_system = create_anatomical_joints()
        self.body_mesh = create_basic_human_mesh()
        self.constraint_system = create_anatomical_constraints()
        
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
        
        print("✅ Animation engine initialized")
        
        # Movement Library
        self.movement_library = MovementLibrary()
        
        print("🎯 Human Motion System ready!")
    
    async def process_command(self, command: str) -> dict:
        """Process a natural language movement command."""
        if not self.gemini_controller:
            return {
                "success": False,
                "error": "Gemini AI controller not initialized"
            }
        
        return await self.gemini_controller.process_natural_language_command(command)
    
    def create_animation_from_command(self, command: str, animation_name: str) -> bool:
        """Create an animation from a natural language command."""
        if not self.gemini_controller:
            print("❌ Gemini AI controller not available")
            return False
        
        try:
            # Run the async command processing
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            result = loop.run_until_complete(self.process_command(command))
            
            if result["success"]:
                # Create animation clip from the sequence
                from ai.gemini_controller import MovementSequence
                sequence_data = result["sequence"]
                sequence = MovementSequence(**sequence_data)
                
                clip = self.animation_engine.create_clip_from_sequence(sequence, animation_name)
                self.animation_engine.add_clip(clip)
                
                print(f"✅ Animation '{animation_name}' created successfully")
                return True
            else:
                print(f"❌ Failed to process command: {result.get('error')}")
                return False
                
        except Exception as e:
            print(f"❌ Error creating animation: {e}")
            return False
    
    def play_animation(self, animation_name: str, loop: bool = False) -> bool:
        """Play a specific animation."""
        return self.animation_engine.play_clip(animation_name, loop)
    
    def stop_animation(self) -> None:
        """Stop the current animation."""
        self.animation_engine.stop()
    
    def get_system_status(self) -> dict:
        """Get current system status."""
        return {
            "total_joints": len(self.body_system.joints),
            "current_joint_states": self.body_system.get_full_body_state(),
            "animation_status": self.animation_engine.get_current_state(),
            "available_animations": list(self.animation_engine.animation_clips.keys()),
            "predefined_movements": self.movement_library.list_sequences()
        }
    
    def start_web_interface(self, host='127.0.0.1', port=8050):
        """Start the web visualization interface."""
        interface = MotionSystemWebInterface(
            gemini_api_key=self.gemini_controller.model.api_key if self.gemini_controller else None
        )
        
        print(f"🌐 Starting web interface at http://{host}:{port}")
        interface.run(host=host, port=port, debug=False)
    
    async def demo(self):
        """Run a demonstration of the system capabilities."""
        print("🎬 Starting demonstration...")
        
        # Demo 1: Manual joint control
        print("\n1. Testing manual joint control...")
        self.body_system.set_joint_movement("glenohumeral", MovementType.ABDUCTION, 90)
        print("   ✅ Shoulder abducted to 90°")
        
        self.body_system.set_joint_movement("humeroulnar", MovementType.FLEXION, 45)
        print("   ✅ Elbow flexed to 45°")
        
        # Demo 2: Predefined movements
        print("\n2. Loading predefined movements...")
        wave_sequence = self.movement_library.get_sequence("wave")
        if wave_sequence:
            wave_clip = self.animation_engine.create_clip_from_sequence(wave_sequence, "wave_demo")
            self.animation_engine.add_clip(wave_clip)
            print("   ✅ Wave animation loaded")
        
        walk_sequence = self.movement_library.get_sequence("walk_cycle")
        if walk_sequence:
            walk_clip = self.animation_engine.create_clip_from_sequence(walk_sequence, "walk_demo")
            self.animation_engine.add_clip(walk_clip)
            print("   ✅ Walk animation loaded")
        
        # Demo 3: AI command processing (if API key available)
        if self.gemini_controller:
            print("\n3. Testing AI command processing...")
            result = await self.process_command("raise your right arm to shoulder height")
            if result["success"]:
                print(f"   ✅ Command processed: {result['message']}")
            else:
                print(f"   ❌ Command failed: {result.get('error')}")
        
        # Demo 4: Constraint validation
        print("\n4. Testing constraint validation...")
        joint_positions = {name: joint.position for name, joint in self.body_system.joints.items()}
        joint_states = self.body_system.get_full_body_state()
        
        violations = self.constraint_system.check_all_constraints(joint_states, joint_positions, 0)
        if violations:
            print(f"   ⚠️  Found {len(violations)} constraint violations")
        else:
            print("   ✅ No constraint violations")
        
        print("\n🎉 Demonstration complete!")


def main():
    parser = argparse.ArgumentParser(description="Human Motion System")
    parser.add_argument("--gemini-api-key", help="Gemini API key for AI features")
    parser.add_argument("--web", action="store_true", help="Start web interface")
    parser.add_argument("--host", default="127.0.0.1", help="Web interface host")
    parser.add_argument("--port", type=int, default=8050, help="Web interface port")
    parser.add_argument("--demo", action="store_true", help="Run demonstration")
    parser.add_argument("--command", help="Process a single movement command")
    parser.add_argument("--create-animation", nargs=2, metavar=("COMMAND", "NAME"), 
                       help="Create animation from command")
    
    args = parser.parse_args()
    
    # Initialize the motion system
    system = MotionSystem(gemini_api_key=args.gemini_api_key)
    
    try:
        if args.demo:
            asyncio.run(system.demo())
        
        elif args.create_animation:
            command, name = args.create_animation
            system.create_animation_from_command(command, name)
        
        elif args.command:
            if system.gemini_controller:
                result = asyncio.run(system.process_command(args.command))
                print(f"Result: {result}")
            else:
                print("❌ Gemini API key required for command processing")
        
        elif args.web:
            system.start_web_interface(args.host, args.port)
        
        else:
            # Default: show system status
            status = system.get_system_status()
            print("\n📊 System Status:")
            print(f"   Total Joints: {status['total_joints']}")
            print(f"   Available Animations: {status['available_animations']}")
            print(f"   Predefined Movements: {status['predefined_movements']}")
            print(f"   Animation Playing: {status['animation_status']['is_playing']}")
            
            print("\n💡 Usage Examples:")
            print("   python main.py --demo")
            print("   python main.py --web")
            print("   python main.py --command 'wave your hand'")
            print("   python main.py --create-animation 'raise your arm' 'raise_arm'")
            print("   python main.py --gemini-api-key YOUR_KEY --web")
    
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
