#!/usr/bin/env python3
"""
Gemini-MCP Robotic Control Example

This example demonstrates how to use the Gemini-MCP integration to control
a robotic system with natural language commands and autonomous decision making.
"""

import asyncio
import json
import logging
from pathlib import Path
import argparse

# Local imports
from mcp.gemini_api_integration import create_gemini_mcp_integration, GeminiControlMode
from main_hardware import HardwareIntegratedMotionSystem


def setup_logging():
    """Setup logging for the example"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


def load_config(config_path: str) -> dict:
    """Load configuration from JSON file"""
    try:
        with open(config_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Config file not found: {config_path}")
        return {}
    except json.JSONDecodeError as e:
        print(f"Error parsing config file: {e}")
        return {}


async def demo_autonomous_control(integration):
    """Demonstrate autonomous control mode"""
    print("\n🤖 Demonstrating Autonomous Control Mode")
    
    # Set control mode to autonomous
    integration.gemini_controller.set_control_mode(GeminiControlMode.AUTONOMOUS)
    
    # Let the system run autonomously for a period
    print("Running in autonomous mode for 30 seconds...")
    await asyncio.sleep(30.0)
    
    # Show statistics
    status = integration.get_status()
    print(f"Autonomous mode statistics:")
    print(f"  Total decisions: {status['gemini_controller']['total_decisions']}")
    print(f"  Success rate: {status['gemini_controller']['recent_success_rate']:.2%}")
    print(f"  Current temperature: {status['gemini_controller']['current_context']['system_temperature']:.1f}°C")
    print(f"  Energy level: {status['gemini_controller']['current_context']['energy_level']:.1f}%")


async def demo_assisted_control(integration):
    """Demonstrate assisted control with natural language commands"""
    print("\n🎮 Demonstrating Assisted Control Mode")
    
    # Set control mode to assisted
    integration.gemini_controller.set_control_mode(GeminiControlMode.ASSISTED)
    
    # Test commands
    commands = [
        "wave your right hand",
        "nod your head",
        "look to the left",
        "reach forward with your left arm",
        "take a small step forward",
        "make a fist with your right hand",
        "tilt your head to the right",
        "bend your right elbow",
        "return to neutral position"
    ]
    
    for i, command in enumerate(commands, 1):
        print(f"\n{i}. Processing command: '{command}'")
        
        try:
            result = await integration.process_command(command)
            
            if result["status"] == "success":
                print(f"✅ Command executed successfully")
                print(f"   Decision ID: {result.get('decision_id', 'N/A')}")
                if "execution_result" in result:
                    execution = result["execution_result"]
                    if execution.get("status") == "success":
                        print(f"   Movement completed in {execution.get('execution_time', 0):.2f}s")
                    else:
                        print(f"   Execution error: {execution.get('error', 'Unknown')}")
            else:
                print(f"❌ Command failed: {result.get('message', 'Unknown error')}")
            
            # Wait between commands
            await asyncio.sleep(3.0)
            
        except Exception as e:
            print(f"❌ Error processing command: {e}")
            await asyncio.sleep(1.0)


async def demo_visual_input_processing(integration):
    """Demonstrate visual input processing"""
    print("\n👁️ Demonstrating Visual Input Processing")
    
    # Simulate visual data
    visual_scenarios = [
        {
            "description": "Object detected on the right",
            "data": {
                "objects_detected": [
                    {"type": "cup", "position": {"x": 0.5, "y": 1.0, "z": 0.3}, "confidence": 0.9}
                ],
                "movement_vectors": [{"direction": "right", "magnitude": 0.2}],
                "focus_point": {"x": 0.5, "y": 1.0, "z": 0.3}
            }
        },
        {
            "description": "Person approaching from the left",
            "data": {
                "objects_detected": [
                    {"type": "person", "position": {"x": -0.8, "y": 1.6, "z": 1.2}, "confidence": 0.95}
                ],
                "movement_vectors": [{"direction": "forward_left", "magnitude": 0.5}],
                "focus_point": {"x": -0.8, "y": 1.6, "z": 1.2}
            }
        },
        {
            "description": "Obstacle directly ahead",
            "data": {
                "objects_detected": [
                    {"type": "obstacle", "position": {"x": 0.0, "y": 0.5, "z": 0.8}, "confidence": 0.85}
                ],
                "movement_vectors": [{"direction": "stop", "magnitude": 1.0}],
                "focus_point": {"x": 0.0, "y": 0.5, "z": 0.8}
            }
        }
    ]
    
    for i, scenario in enumerate(visual_scenarios, 1):
        print(f"\n{i}. Visual scenario: {scenario['description']}")
        
        try:
            # Process visual input
            decision = await integration.gemini_controller.process_visual_input(scenario["data"])
            
            if decision:
                print(f"🧠 Model decision: {decision.decision_type}")
                print(f"   Confidence: {decision.confidence:.2f}")
                print(f"   Reasoning: {decision.reasoning}")
                print(f"   Parameters: {json.dumps(decision.parameters, indent=4)}")
                
                # Execute the decision
                await integration.gemini_controller.execute_decision(decision)
                print(f"✅ Decision executed")
            else:
                print("❌ No decision made")
            
            await asyncio.sleep(2.0)
            
        except Exception as e:
            print(f"❌ Error processing visual input: {e}")
            await asyncio.sleep(1.0)


async def demo_sensory_integration(integration):
    """Demonstrate multi-sensory integration"""
    print("\n🎯 Demonstrating Multi-Sensory Integration")
    
    # Simulate coordinated sensory input
    sensory_scenarios = [
        {
            "description": "Tactile feedback while grasping",
            "tactile": {
                "pressure_points": [
                    {"location": "right_hand", "pressure": 2.5, "contact": True},
                    {"location": "right_fingers", "pressure": 1.8, "contact": True}
                ],
                "texture_map": {"surface": "smooth", "confidence": 0.8}
            },
            "proprioceptive": {
                "joint_positions": {
                    "right_shoulder": {"flexion": 45.0, "abduction": 30.0},
                    "right_elbow": {"flexion": 60.0},
                    "right_wrist": {"flexion": 15.0}
                },
                "muscle_tensions": {
                    "right_biceps": 8.5,
                    "right_triceps": 2.1,
                    "right_forearm": 4.2
                }
            }
        },
        {
            "description": "Balance correction during movement",
            "proprioceptive": {
                "body_orientation": {"pitch": 5.2, "roll": -2.1, "yaw": 0.0},
                "center_of_mass_shift": {"x": 0.05, "y": 0.02, "z": 0.0}
            },
            "electrode": {
                "balance_sensors": {"left_ankle": 0.7, "right_ankle": 0.3},
                "posture_muscles": {"lower_back": 0.8, "abdominals": 0.6}
            }
        }
    ]
    
    for i, scenario in enumerate(sensory_scenarios, 1):
        print(f"\n{i}. Sensory scenario: {scenario['description']}")
        
        try:
            # Update sensory context
            if integration.gemini_controller.current_context:
                if "tactile" in scenario:
                    integration.gemini_controller.current_context.tactile_data.update(scenario["tactile"])
                if "proprioceptive" in scenario:
                    integration.gemini_controller.current_context.proprioceptive_data.update(scenario["proprioceptive"])
                if "electrode" in scenario:
                    integration.gemini_controller.current_context.electrode_data.update(scenario["electrode"])
            
            # Make decision based on updated context
            decision = await integration.gemini_controller.make_decision()
            
            if decision:
                print(f"🧠 Adaptive decision: {decision.decision_type}")
                print(f"   Reasoning: {decision.reasoning}")
                print(f"   Parameters: {json.dumps(decision.parameters, indent=4)}")
                
                # Execute decision
                await integration.gemini_controller.execute_decision(decision)
                print(f"✅ Adaptive action executed")
            else:
                print("ℹ️ No immediate action required")
            
            await asyncio.sleep(3.0)
            
        except Exception as e:
            print(f"❌ Error in sensory integration: {e}")
            await asyncio.sleep(1.0)


async def demo_learning_and_adaptation(integration):
    """Demonstrate learning and adaptation capabilities"""
    print("\n🧠 Demonstrating Learning and Adaptation")
    
    # Set control mode to learning
    integration.gemini_controller.set_control_mode(GeminiControlMode.LEARNING)
    
    # Simulate learning scenarios
    learning_scenarios = [
        {
            "description": "Learning optimal movement parameters",
            "training_data": {
                "movement_type": "reach",
                "attempts": [
                    {"angle": 45, "success": True, "time": 1.2, "energy": 5.2},
                    {"angle": 50, "success": True, "time": 1.1, "energy": 5.5},
                    {"angle": 40, "success": False, "time": 0.9, "energy": 4.8},
                    {"angle": 48, "success": True, "time": 1.0, "energy": 5.1}
                ]
            },
            "model_parameters": {
                "optimal_angle": 47.0,
                "confidence_adjustment": 0.05
            }
        },
        {
            "description": "Adapting to new object properties",
            "training_data": {
                "object_type": "fragile_cup",
                "properties": {
                    "weight": 0.2,
                    "fragility": 0.9,
                    "grip_force_optimal": 2.5
                },
                "grasp_attempts": [
                    {"force": 5.0, "result": "broken"},
                    {"force": 3.0, "result": "stable"},
                    {"force": 2.5, "result": "optimal"},
                    {"force": 2.0, "result": "slipped"}
                ]
            },
            "model_parameters": {
                "fragile_object_grip_multiplier": 0.5,
                "safety_margin_increase": 0.1
            }
        }
    ]
    
    for i, scenario in enumerate(learning_scenarios, 1):
        print(f"\n{i}. Learning scenario: {scenario['description']}")
        
        try:
            # Create learning decision
            from mcp.gemini_api_integration import ModelDecision
            decision = ModelDecision(
                decision_id=f"learning_{i}",
                decision_type="learning",
                parameters={
                    "learning_type": "movement_optimization" if i == 1 else "behavioral",
                    "training_data": scenario["training_data"],
                    "model_parameters": scenario["model_parameters"]
                },
                confidence=0.8,
                reasoning=f"Learning from {scenario['description']}"
            )
            
            # Execute learning decision
            await integration.gemini_controller.execute_decision(decision)
            
            print(f"✅ Learning update completed")
            
            # Show adaptation parameters
            adaptation = integration.gemini_controller.adaptation_parameters
            print(f"   Current adaptation parameters:")
            for param, value in adaptation.items():
                print(f"     {param}: {value:.3f}")
            
            await asyncio.sleep(2.0)
            
        except Exception as e:
            print(f"❌ Error in learning scenario: {e}")
            await asyncio.sleep(1.0)


async def demo_emergency_situations(integration):
    """Demonstrate emergency handling"""
    print("\n🚨 Demonstrating Emergency Handling")
    
    emergency_scenarios = [
        {
            "description": "Overheating detected",
            "conditions": {
                "temperature": 58.0,
                "warning": "HIGH_TEMPERATURE"
            }
        },
        {
            "description": "Unexpected obstacle",
            "conditions": {
                "proximity_alert": 0.1,
                "collision_risk": "HIGH"
            }
        },
        {
            "description": "Joint limit exceeded",
            "conditions": {
                "joint_angle": 185.0,
                "joint_name": "right_shoulder_flexion"
            }
        }
    ]
    
    for i, scenario in enumerate(emergency_scenarios, 1):
        print(f"\n{i}. Emergency scenario: {scenario['description']}")
        
        try:
            # Create emergency decision
            from mcp.gemini_api_integration import ModelDecision
            decision = ModelDecision(
                decision_id=f"emergency_{i}",
                decision_type="emergency",
                parameters={
                    "reason": scenario["description"],
                    "reset_after": 3.0
                },
                confidence=1.0,  # Emergency decisions have highest confidence
                reasoning=f"Safety protocol activated: {scenario['description']}"
            )
            
            print(f"🚨 Emergency decision: {decision.reasoning}")
            
            # Execute emergency decision
            await integration.gemini_controller.execute_decision(decision)
            
            print(f"✅ Emergency protocol executed")
            
            # Wait for reset
            await asyncio.sleep(4.0)
            
        except Exception as e:
            print(f"❌ Error in emergency handling: {e}")
            await asyncio.sleep(1.0)


async def run_interactive_mode(integration):
    """Run interactive command mode"""
    print("\n💬 Interactive Command Mode")
    print("Enter natural language commands (type 'exit' to quit, 'help' for commands):")
    
    help_commands = [
        "wave [left/right] hand",
        "nod/shake/tilt head",
        "look [left/right/up/down]",
        "reach [forward/left/right] with [left/right] arm",
        "grasp/release with [left/right] hand",
        "step [forward/back/left/right]",
        "bend [left/right] elbow/knee",
        "return to neutral",
        "emergency stop",
        "show status",
        "switch mode [autonomous/assisted/monitoring/learning]"
    ]
    
    while True:
        try:
            command = input("\n> ").strip()
            
            if command.lower() == 'exit':
                break
            elif command.lower() == 'help':
                print("\nAvailable commands:")
                for cmd in help_commands:
                    print(f"  • {cmd}")
                continue
            elif command.lower() == 'show status':
                status = integration.get_status()
                print(f"\n📊 System Status:")
                print(f"  Control Mode: {status['gemini_controller']['control_mode']}")
                print(f"  Total Decisions: {status['gemini_controller']['total_decisions']}")
                print(f"  Success Rate: {status['gemini_controller']['recent_success_rate']:.2%}")
                print(f"  Temperature: {status['gemini_controller']['current_context']['system_temperature']:.1f}°C")
                print(f"  Energy Level: {status['gemini_controller']['current_context']['energy_level']:.1f}%")
                continue
            elif command.lower().startswith('switch mode'):
                mode_str = command.lower().replace('switch mode', '').strip()
                mode_map = {
                    'autonomous': GeminiControlMode.AUTONOMOUS,
                    'assisted': GeminiControlMode.ASSISTED,
                    'monitoring': GeminiControlMode.MONITORING,
                    'learning': GeminiControlMode.LEARNING
                }
                
                if mode_str in mode_map:
                    integration.gemini_controller.set_control_mode(mode_map[mode_str])
                    print(f"✅ Switched to {mode_str} mode")
                else:
                    print(f"❌ Unknown mode: {mode_str}")
                continue
            elif not command:
                continue
            
            # Process the command
            print(f"🔄 Processing: '{command}'")
            result = await integration.process_command(command)
            
            if result["status"] == "success":
                print(f"✅ Command executed successfully")
            else:
                print(f"❌ Command failed: {result.get('message', 'Unknown error')}")
            
        except KeyboardInterrupt:
            print("\nExiting interactive mode...")
            break
        except Exception as e:
            print(f"❌ Error: {e}")


async def main():
    """Main demonstration function"""
    parser = argparse.ArgumentParser(description="Gemini-MCP Robotic Control Demo")
    parser.add_argument("--config", default="mcp/config.json", help="Configuration file path")
    parser.add_argument("--api-key", help="Gemini API key (overrides config)")
    parser.add_argument("--demo", choices=["all", "autonomous", "assisted", "visual", "sensory", "learning", "emergency", "interactive"], 
                       default="all", help="Demo to run")
    parser.add_argument("--no-hardware", action="store_true", help="Run without hardware")
    parser.add_argument("--gemini-key", help="Gemini API key")
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Get API key
    api_key = args.gemini_key or args.api_key or config.get("gemini_api", {}).get("api_key")
    
    if not api_key or api_key == "your-gemini-api-key-here":
        print("❌ Please provide a valid Gemini API key")
        print("   Use --gemini-key YOUR_KEY or set it in config.json")
        return
    
    print("🚀 Starting Gemini-MCP Robotic Control Demo")
    print(f"📝 Using config: {args.config}")
    print(f"🤖 API Key: {api_key[:10]}...{api_key[-10:]}")
    
    try:
        # Create hardware system
        hardware_system = HardwareIntegratedMotionSystem(enable_hardware=not args.no_hardware)
        
        # Create integration
        integration = create_gemini_mcp_integration(api_key, hardware_system)
        
        # Start the integration
        print("🔧 Starting integration systems...")
        await integration.start()
        
        # Run selected demo
        if args.demo == "all":
            await demo_assisted_control(integration)
            await demo_autonomous_control(integration)
            await demo_visual_input_processing(integration)
            await demo_sensory_integration(integration)
            await demo_learning_and_adaptation(integration)
            await demo_emergency_situations(integration)
            await run_interactive_mode(integration)
        
        elif args.demo == "autonomous":
            await demo_autonomous_control(integration)
        
        elif args.demo == "assisted":
            await demo_assisted_control(integration)
        
        elif args.demo == "visual":
            await demo_visual_input_processing(integration)
        
        elif args.demo == "sensory":
            await demo_sensory_integration(integration)
        
        elif args.demo == "learning":
            await demo_learning_and_adaptation(integration)
        
        elif args.demo == "emergency":
            await demo_emergency_situations(integration)
        
        elif args.demo == "interactive":
            await run_interactive_mode(integration)
        
        print("\n🎉 Demo completed successfully!")
        
    except KeyboardInterrupt:
        print("\n👋 Demo interrupted by user")
    except Exception as e:
        print(f"\n❌ Demo error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        try:
            if 'integration' in locals():
                print("🛑 Shutting down integration...")
                await integration.stop()
        except Exception as e:
            print(f"❌ Error during shutdown: {e}")


if __name__ == "__main__":
    setup_logging()
    asyncio.run(main())
