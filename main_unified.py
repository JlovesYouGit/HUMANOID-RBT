#!/usr/bin/env python3
"""
Unified Main Entry Point - C# KRNL-based Python System

This is the unified main entry point that integrates all robotic components
using the C# KRNL-inspired architecture with registry algorithm rhythm.
"""

import asyncio
import sys
import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Any, Optional

# Import unified system
from unified.unified_system import create_unified_system

# Import legacy modules for compatibility
try:
    from main import main as legacy_main
    from main_sensing import main as legacy_sensing
    from main_robotics import main as legacy_robotics
    from main_hardware import main as legacy_hardware
    from main_continuous import main as legacy_continuous
    from main_biomechanics import main as legacy_biomechanics
except ImportError:
    print("⚠️ Legacy modules not available, using unified system only")

# Import component modules for direct access
try:
    from visualization.web_interface import MotionSystemWebInterface
    from ai.gemini_controller import GeminiMovementController
    from hardware.microcontroller_interface import MicrocontrollerInterface
    from hardware.motor_control import MotorController
    from mcp.demo_gemini_control import main as mcp_demo
    from mcp.gemini_mcp_bridge import main as mcp_bridge
    from robotics.kinematics import main as kinematics_main
    from robotics.ros_integration import main as ros_main
    from sensing.electrode_field import main as electrode_main
    from sensing.lidar_mapping import main as lidar_main
except ImportError as e:
    print(f"⚠️ Some component modules not available: {e}")


class UnifiedMainSystem:
    """Unified main system coordinator"""
    
    def __init__(self):
        self.unified_system = None
        self.legacy_mode = False
        self.component_mode = False
        self.start_time = time.time()
        
        # Component registry
        self.components = {}
        self.active_components = set()
        
        print("🚀 Unified Main System Initialized")
    
    async def start_unified(self, **kwargs):
        """Start unified system"""
        print("🎬 Starting Unified System...")
        
        # Create unified system
        self.unified_system = create_unified_system()
        
        # Start system
        await self.unified_system.start()
        
        print("✅ Unified System Started")
        
        # Run unified demo if requested
        if kwargs.get('demo', False):
            await self.run_unified_demo()
    
    async def run_unified_demo(self):
        """Run unified system demonstration"""
        print("\n🎭 Running Unified System Demo...")
        
        # Execute unified commands
        commands = [
            ("sense", {}),
            ("actuate", {"voltage": 12.0, "current": 2.5, "target": "muscle_1"}),
            ("move", {"joint_angles": {"joint1": 45.0, "joint2": 30.0}}),
            ("think", {"prompt": "Analyze current system state and suggest actions"}),
            ("visualize", {}),
            ("status", {})
        ]
        
        for command, params in commands:
            print(f"\n  Executing: {command}")
            result = self.unified_system.execute_unified_command(command, **params)
            
            if isinstance(result, dict):
                if 'success' in result:
                    print(f"    Result: {'✅' if result['success'] else '❌'}")
                elif 'confidence' in result:
                    print(f"    Confidence: {result['confidence']:.2f}")
                elif len(result) > 0:
                    print(f"    Data points: {len(result)}")
            else:
                print(f"    Result: {result}")
            
            await asyncio.sleep(1.0)
        
        print("\n🎉 Unified Demo Complete!")
    
    async def start_legacy(self, module_name: str, **kwargs):
        """Start legacy module"""
        print(f"🔄 Starting Legacy Module: {module_name}")
        
        legacy_modules = {
            'main': legacy_main,
            'sensing': legacy_sensing,
            'robotics': legacy_robotics,
            'hardware': legacy_hardware,
            'continuous': legacy_continuous,
            'biomechanics': legacy_biomechanics
        }
        
        if module_name in legacy_modules:
            try:
                if asyncio.iscoroutinefunction(legacy_modules[module_name]):
                    await legacy_modules[module_name]()
                else:
                    legacy_modules[module_name]()
                print(f"✅ Legacy Module {module_name} Completed")
            except Exception as e:
                print(f"❌ Legacy Module {module_name} Error: {e}")
        else:
            print(f"❌ Legacy Module {module_name} Not Found")
    
    async def start_component(self, component_name: str, **kwargs):
        """Start individual component"""
        print(f"🔧 Starting Component: {component_name}")
        
        component_modules = {
            'web_interface': self._start_web_interface,
            'gemini_controller': self._start_gemini_controller,
            'microcontroller': self._start_microcontroller,
            'motor_control': self._start_motor_control,
            'mcp_demo': self._start_mcp_demo,
            'mcp_bridge': self._start_mcp_bridge,
            'kinematics': self._start_kinematics,
            'ros_integration': self._start_ros_integration,
            'electrode_field': self._start_electrode_field,
            'lidar_mapping': self._start_lidar_mapping
        }
        
        if component_name in component_modules:
            try:
                await component_modules[component_name](**kwargs)
                self.active_components.add(component_name)
                print(f"✅ Component {component_name} Started")
            except Exception as e:
                print(f"❌ Component {component_name} Error: {e}")
        else:
            print(f"❌ Component {component_name} Not Found")
    
    async def _start_web_interface(self, **kwargs):
        """Start web interface component"""
        # This would integrate with the unified system's visualization
        if self.unified_system:
            viz_data = self.unified_system.visualization_system.get_visualization_data()
            print(f"    Web Interface Data: {len(viz_data)} visualization points")
    
    async def _start_gemini_controller(self, **kwargs):
        """Start Gemini controller component"""
        if self.unified_system:
            ai_response = self.unified_system.ai_controller.send_gemini_request(
                "Initialize AI control system",
                context={"mode": "startup"}
            )
            print(f"    AI Response: {ai_response['confidence']:.2f} confidence")
    
    async def _start_microcontroller(self, **kwargs):
        """Start microcontroller component"""
        if self.unified_system:
            actuation_result = self.unified_system.actuation_system.send_command(
                "motor_control",
                motor_id="mcu_motor_1",
                angle=0.0,
                velocity=10.0
            )
            print(f"    Microcontroller Control: {'✅' if actuation_result else '❌'}")
    
    async def _start_motor_control(self, **kwargs):
        """Start motor control component"""
        if self.unified_system:
            motor_result = self.unified_system.actuation_system.send_command(
                "voltage_routing",
                voltage=6.0,
                current=1.5,
                target="motor_1"
            )
            print(f"    Motor Control: {'✅' if motor_result else '❌'}")
    
    async def _start_mcp_demo(self, **kwargs):
        """Start MCP demo component"""
        if self.unified_system:
            mcp_result = self.unified_system.ai_controller.execute_mcp_command(
                "execute_movement",
                target="joint_1",
                angle=45.0
            )
            print(f"    MCP Demo: {'✅' if mcp_result else '❌'}")
    
    async def _start_mcp_bridge(self, **kwargs):
        """Start MCP bridge component"""
        if self.unified_system:
            bridge_result = self.unified_system.ai_controller.execute_mcp_command(
                "update_sensory_input",
                sensor_data={"temperature": 25.0, "humidity": 60.0}
            )
            print(f"    MCP Bridge: {'✅' if bridge_result else '❌'}")
    
    async def _start_kinematics(self, **kwargs):
        """Start kinematics component"""
        if self.unified_system:
            # Test forward kinematics
            transform = self.unified_system.krnl_core.execute_algorithm(
                "forward_kinematics",
                joint_angles={"joint1": 30.0, "joint2": 45.0}
            )
            print(f"    Kinematics: {transform.shape} transformation matrix")
    
    async def _start_ros_integration(self, **kwargs):
        """Start ROS integration component"""
        if self.unified_system:
            # Simulate ROS node
            ros_data = {
                'node_name': 'unified_robotics_node',
                'topics': ['/joint_states', '/robot_pose', '/sensor_data'],
                'timestamp': time.time()
            }
            print(f"    ROS Integration: {len(ros_data['topics'])} topics")
    
    async def _start_electrode_field(self, **kwargs):
        """Start electrode field component"""
        if self.unified_system:
            sensor_data = self.unified_system.sensing_system.get_sensor_data()
            print(f"    Electrode Field: {len(sensor_data)} sensor types")
    
    async def _start_lidar_mapping(self, **kwargs):
        """Start LiDAR mapping component"""
        if self.unified_system:
            sensor_data = self.unified_system.sensing_system.get_sensor_data()
            if 'lidar' in sensor_data:
                points = sensor_data['lidar']['points']
                print(f"    LiDAR Mapping: {len(points)} points")
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get comprehensive system status"""
        status = {
            'uptime': time.time() - self.start_time,
            'unified_system': self.unified_system is not None,
            'active_components': list(self.active_components),
            'component_count': len(self.active_components)
        }
        
        if self.unified_system:
            unified_status = self.unified_system.get_system_status()
            status['unified_status'] = unified_status
        
        return status
    
    async def stop(self):
        """Stop unified system"""
        print("🛑 Stopping Unified System...")
        
        if self.unified_system:
            await self.unified_system.stop()
        
        # Clear active components
        self.active_components.clear()
        
        print("✅ Unified System Stopped")


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Unified C# KRNL-based Python Robotic System")
    
    # Main mode selection
    parser.add_argument("--mode", choices=["unified", "legacy", "component"], 
                       default="unified", help="System mode")
    
    # Unified system options
    parser.add_argument("--demo", action="store_true", help="Run unified system demo")
    parser.add_argument("--unified-command", help="Execute unified command")
    parser.add_argument("--unified-params", help="Parameters for unified command (JSON format)")
    
    # Legacy system options
    parser.add_argument("--legacy-module", choices=["main", "sensing", "robotics", "hardware", "continuous", "biomechanics"],
                       help="Run legacy module")
    
    # Component system options
    parser.add_argument("--component", choices=[
        "web_interface", "gemini_controller", "microcontroller", "motor_control",
        "mcp_demo", "mcp_bridge", "kinematics", "ros_integration",
        "electrode_field", "lidar_mapping"
    ], help="Start individual component")
    
    # Common options
    parser.add_argument("--status", action="store_true", help="Show system status")
    parser.add_argument("--config", help="Configuration file path")
    parser.add_argument("--verbose", action="store_true", help="Verbose output")
    
    return parser.parse_args()


async def main():
    """Main entry point"""
    print("🚀 C# KRNL-based Python Robotic System")
    print("=" * 50)
    
    # Parse arguments
    args = parse_arguments()
    
    # Create unified main system
    unified_main = UnifiedMainSystem()
    
    try:
        if args.mode == "unified":
            # Unified system mode
            if args.demo:
                await unified_main.start_unified(demo=True)
            elif args.unified_command:
                await unified_main.start_unified()
                
                # Parse parameters
                params = {}
                if args.unified_params:
                    try:
                        params = json.loads(args.unified_params)
                    except json.JSONDecodeError as e:
                        print(f"❌ Invalid parameters: {e}")
                        return
                
                # Execute command
                result = unified_main.unified_system.execute_unified_command(args.unified_command, **params)
                print(f"Command Result: {result}")
            else:
                await unified_main.start_unified()
                
                # Keep running
                try:
                    while True:
                        await asyncio.sleep(1.0)
                        if args.verbose:
                            status = unified_main.get_system_status()
                            print(f"Uptime: {status['uptime']:.1f}s, Components: {status['component_count']}")
                except KeyboardInterrupt:
                    pass
        
        elif args.mode == "legacy":
            # Legacy system mode
            if args.legacy_module:
                await unified_main.start_legacy(args.legacy_module)
            else:
                print("❌ Please specify --legacy-module")
                return
        
        elif args.mode == "component":
            # Component system mode
            if args.component:
                await unified_main.start_component(args.component)
            else:
                print("❌ Please specify --component")
                return
        
        # Show status if requested
        if args.status:
            status = unified_main.get_system_status()
            print("\n📊 System Status:")
            print(f"  Mode: {args.mode}")
            print(f"  Uptime: {status['uptime']:.2f}s")
            print(f"  Unified System: {'✅' if status['unified_system'] else '❌'}")
            print(f"  Active Components: {status['active_components']}")
            
            if 'unified_status' in status:
                unified = status['unified_status']
                print(f"  KRNL Registry: {unified['krnl_core']['registry_size']} components")
                print(f"  Algorithms: {unified['krnl_core']['algorithm_count']}")
                print(f"  Active Rhythms: {unified['rhythm_controller']['active_rhythms']}")
    
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
    except Exception as e:
        print(f"❌ Error: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
    finally:
        await unified_main.stop()


if __name__ == "__main__":
    asyncio.run(main())
