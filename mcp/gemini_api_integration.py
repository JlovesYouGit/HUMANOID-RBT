#!/usr/bin/env python3
"""
Gemini API Integration with MCP Server

This module provides the integration between the Gemini API and the MCP server,
allowing the Gemini model to control the robotic system through MCP tools and resources.
"""

import asyncio
import json
import logging
from typing import Dict, List, Any, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum
import time
from pathlib import Path

# Gemini API imports
import google.generativeai as genai
from google.generativeai.types import HarmCategory, HarmBlockThreshold

# MCP Client imports (hypothetical - would need actual MCP client library)
from mcp.client import Client
from mcp.client.stdio import stdio_client

# Local imports
from mcp.gemini_mcp_bridge import GeminiMCPBridge, MCPActionType


class GeminiControlMode(Enum):
    """Control modes for Gemini model"""
    AUTONOMOUS = "autonomous"  # Model makes decisions independently
    ASSISTED = "assisted"      # Model assists human operator
    MONITORING = "monitoring"  # Model monitors and provides suggestions
    LEARNING = "learning"      # Model focuses on learning and adaptation


@dataclass
class GeminiModelConfig:
    """Configuration for Gemini model"""
    model_name: str = "gemini-1.5-pro"
    api_key: str = ""
    temperature: float = 0.7
    max_output_tokens: int = 2048
    top_p: float = 0.9
    top_k: int = 40
    
    # Safety settings
    harm_threshold: HarmBlockThreshold = HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE
    
    # Control settings
    control_mode: GeminiControlMode = GeminiControlMode.ASSISTED
    decision_confidence_threshold: float = 0.7
    learning_rate: float = 0.01
    adaptation_rate: float = 0.05


@dataclass
class ModelDecision:
    """Decision made by Gemini model"""
    decision_id: str
    decision_type: str
    parameters: Dict[str, Any]
    confidence: float
    reasoning: str
    timestamp: float = field(default_factory=time.time)
    executed: bool = False
    execution_result: Optional[Dict[str, Any]] = None


@dataclass
class SensoryContext:
    """Sensory context for model decision making"""
    visual_data: Dict[str, Any]
    tactile_data: Dict[str, Any]
    proprioceptive_data: Dict[str, Any]
    lidar_data: Dict[str, Any]
    electrode_data: Dict[str, Any]
    system_state: Dict[str, Any]
    timestamp: float = field(default_factory=time.time)


class GeminiAPIController:
    """Controller for Gemini API integration with MCP"""
    
    def __init__(self, config: GeminiModelConfig, mcp_bridge: GeminiMCPBridge):
        self.config = config
        self.mcp_bridge = mcp_bridge
        
        # Initialize Gemini model
        self.model = self.initialize_gemini_model()
        
        # MCP client
        self.mcp_client: Optional[Client] = None
        
        # Decision history
        self.decision_history: List[ModelDecision] = []
        self.current_context: Optional[SensoryContext] = None
        
        # Learning and adaptation
        self.performance_history: List[Dict[str, Any]] = []
        self.adaptation_parameters: Dict[str, float] = {
            "movement_smoothing": 0.8,
            "safety_margin": 0.1,
            "energy_conservation": 0.7,
            "response_speed": 0.9
        }
        
        # Control loop
        self.control_loop_active: bool = False
        self.control_task: Optional[asyncio.Task] = None
        
        # Setup logging
        self.setup_logging()
    
    def setup_logging(self):
        """Setup logging for the Gemini controller"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger("GeminiAPIController")
    
    def initialize_gemini_model(self) -> genai.GenerativeModel:
        """Initialize the Gemini model with configuration"""
        # Configure API key
        genai.configure(api_key=self.config.api_key)
        
        # Create model with safety settings
        safety_settings = {
            HarmCategory.HARM_CATEGORY_HARASSMENT: self.config.harm_threshold,
            HarmCategory.HARM_CATEGORY_HATE_SPEECH: self.config.harm_threshold,
            HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: self.config.harm_threshold,
            HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: self.config.harm_threshold,
        }
        
        generation_config = genai.types.GenerationConfig(
            temperature=self.config.temperature,
            max_output_tokens=self.config.max_output_tokens,
            top_p=self.config.top_p,
            top_k=self.config.top_k,
        )
        
        model = genai.GenerativeModel(
            model_name=self.config.model_name,
            generation_config=generation_config,
            safety_settings=safety_settings
        )
        
        return model
    
    async def initialize_mcp_client(self):
        """Initialize MCP client connection"""
        try:
            # Connect to MCP server
            self.mcp_client = await stdio_client()
            
            # Initialize the client
            await self.mcp_client.initialize()
            
            self.logger.info("MCP client initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize MCP client: {e}")
            raise
    
    async def start_control_loop(self):
        """Start the main control loop"""
        if self.control_loop_active:
            return
        
        self.control_loop_active = True
        self.control_task = asyncio.create_task(self.control_loop())
        
        self.logger.info("Gemini control loop started")
    
    async def stop_control_loop(self):
        """Stop the main control loop"""
        self.control_loop_active = False
        
        if self.control_task:
            self.control_task.cancel()
            try:
                await self.control_task
            except asyncio.CancelledError:
                pass
        
        self.logger.info("Gemini control loop stopped")
    
    async def control_loop(self):
        """Main control loop for decision making"""
        while self.control_loop_active:
            try:
                # Collect sensory context
                await self.update_sensory_context()
                
                # Make decision based on context
                decision = await self.make_decision()
                
                if decision:
                    # Execute decision
                    await self.execute_decision(decision)
                
                # Adapt and learn
                await self.adapt_parameters()
                
                # Sleep based on control mode
                sleep_time = self.get_control_loop_sleep_time()
                await asyncio.sleep(sleep_time)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Control loop error: {e}")
                await asyncio.sleep(1.0)
    
    async def update_sensory_context(self):
        """Update sensory context from MCP resources"""
        try:
            # Get body state
            body_state_response = await self.mcp_client.read_resource("data://robotic/body_state")
            body_state = json.loads(body_state_response[0].text)
            
            # Get sensory data
            sensory_data_response = await self.mcp_client.read_resource("data://robotic/sensory_data")
            sensory_data = json.loads(sensory_data_response[0].text)
            
            # Get system status
            system_status_response = await self.mcp_client.read_resource("data://robotic/system_status")
            system_status = json.loads(system_status_response[0].text)
            
            # Create sensory context
            self.current_context = SensoryContext(
                visual_data=sensory_data.get("visual", {}),
                tactile_data=sensory_data.get("tactile", {}),
                proprioceptive_data=sensory_data.get("proprioceptive", {}),
                lidar_data=sensory_data.get("lidar", {}),
                electrode_data=sensory_data.get("electrode", {}),
                system_state=system_status
            )
            
        except Exception as e:
            self.logger.error(f"Error updating sensory context: {e}")
    
    async def make_decision(self) -> Optional[ModelDecision]:
        """Make decision based on current context"""
        if not self.current_context:
            return None
        
        try:
            # Create prompt for Gemini model
            prompt = self.create_decision_prompt()
            
            # Generate response
            response = self.model.generate_content(prompt)
            
            # Parse decision
            decision = self.parse_gemini_response(response.text)
            
            if decision and decision.confidence >= self.config.decision_confidence_threshold:
                return decision
            else:
                self.logger.info(f"Decision confidence {decision.confidence if decision else 0} below threshold")
                return None
                
        except Exception as e:
            self.logger.error(f"Error making decision: {e}")
            return None
    
    def create_decision_prompt(self) -> str:
        """Create prompt for Gemini model decision making"""
        if not self.current_context:
            return ""
        
        prompt = f"""
You are controlling an advanced robotic system. Based on the current sensory context, 
make a decision about what action to take next.

CURRENT CONTEXT:
Body State: {json.dumps(self.current_context.system_state.get('integrated_state', {}), indent=2)}
Visual Data: {json.dumps(self.current_context.visual_data, indent=2)}
Proprioceptive Data: {json.dumps(self.current_context.proprioceptive_data, indent=2)}
System Status: {json.dumps(self.current_context.system_state.get('subsystem_statuses', {}), indent=2)}

CONTROL MODE: {self.config.control_mode.value}
SAFETY CONSTRAINTS: 
- Joint angles must be within anatomical limits
- Forces must not exceed maximum safe limits
- Temperature must remain within safe range
- Energy consumption should be minimized

AVAILABLE ACTIONS:
1. Execute movement (complex_sequence, limb, neck, head, gesture, full_body)
2. Update sensory input processing
3. Emergency stop (if dangerous situation detected)
4. Calibrate system
5. Update learning model

Please analyze the current state and decide on the most appropriate action.
Respond with a JSON object containing:
{{
    "decision_type": "movement|sensory|emergency|calibration|learning",
    "parameters": {{
        // Specific parameters for the decision type
    }},
    "confidence": 0.0-1.0,
    "reasoning": "Explanation of why this decision was made"
}}

Example responses:
{{
    "decision_type": "movement",
    "parameters": {{
        "movement_type": "limb",
        "limb": "right_arm",
        "movement": "flexion",
        "angle": 45.0,
        "duration": 1.0
    }},
    "confidence": 0.85,
    "reasoning": "The visual data shows an object to grasp, and the right arm is in a good position to reach it."
}}

{{
    "decision_type": "sensory",
    "parameters": {{
        "sensor_type": "visual",
        "sensor_data": {{"focus_mode": "object_detection"}},
        "processing_mode": "real_time"
    }},
    "confidence": 0.72,
    "reasoning": "Need better visual processing to identify the object clearly."
}}
"""
        
        return prompt
    
    def parse_gemini_response(self, response_text: str) -> Optional[ModelDecision]:
        """Parse Gemini response into decision object"""
        try:
            # Extract JSON from response
            start_idx = response_text.find('{')
            end_idx = response_text.rfind('}') + 1
            
            if start_idx == -1 or end_idx == 0:
                self.logger.error("No JSON found in Gemini response")
                return None
            
            json_str = response_text[start_idx:end_idx]
            decision_data = json.loads(json_str)
            
            # Create decision object
            decision = ModelDecision(
                decision_id=f"decision_{int(time.time() * 1000)}",
                decision_type=decision_data.get("decision_type"),
                parameters=decision_data.get("parameters", {}),
                confidence=decision_data.get("confidence", 0.0),
                reasoning=decision_data.get("reasoning", "")
            )
            
            return decision
            
        except json.JSONDecodeError as e:
            self.logger.error(f"Error parsing Gemini response JSON: {e}")
            return None
        except Exception as e:
            self.logger.error(f"Error parsing Gemini response: {e}")
            return None
    
    async def execute_decision(self, decision: ModelDecision):
        """Execute decision through MCP tools"""
        try:
            # Map decision type to MCP tool
            if decision.decision_type == "movement":
                result = await self.execute_movement_decision(decision)
            elif decision.decision_type == "sensory":
                result = await self.execute_sensory_decision(decision)
            elif decision.decision_type == "emergency":
                result = await self.execute_emergency_decision(decision)
            elif decision.decision_type == "calibration":
                result = await self.execute_calibration_decision(decision)
            elif decision.decision_type == "learning":
                result = await self.execute_learning_decision(decision)
            else:
                self.logger.error(f"Unknown decision type: {decision.decision_type}")
                return
            
            # Update decision with execution result
            decision.executed = True
            decision.execution_result = result
            
            # Add to history
            self.decision_history.append(decision)
            
            # Keep only recent decisions
            if len(self.decision_history) > 1000:
                self.decision_history.pop(0)
            
            self.logger.info(f"Executed decision {decision.decision_id}: {decision.decision_type}")
            
        except Exception as e:
            self.logger.error(f"Error executing decision: {e}")
            decision.executed = True
            decision.execution_result = {"error": str(e)}
    
    async def execute_movement_decision(self, decision: ModelDecision) -> Dict[str, Any]:
        """Execute movement decision"""
        parameters = decision.parameters
        
        # Call MCP movement tool
        tool_args = {
            "movement_type": parameters.get("movement_type", "limb"),
            "parameters": parameters,
            "priority": 7,
            "confidence": decision.confidence
        }
        
        response = await self.mcp_client.call_tool("execute_movement", tool_args)
        result = json.loads(response[0].text)
        
        return result
    
    async def execute_sensory_decision(self, decision: ModelDecision) -> Dict[str, Any]:
        """Execute sensory decision"""
        parameters = decision.parameters
        
        # Call MCP sensory tool
        tool_args = {
            "sensor_type": parameters.get("sensor_type"),
            "sensor_data": parameters.get("sensor_data", {}),
            "processing_mode": parameters.get("processing_mode", "real_time")
        }
        
        response = await self.mcp_client.call_tool("update_sensory_input", tool_args)
        result = json.loads(response[0].text)
        
        return result
    
    async def execute_emergency_decision(self, decision: ModelDecision) -> Dict[str, Any]:
        """Execute emergency decision"""
        parameters = decision.parameters
        
        # Call MCP emergency stop tool
        tool_args = {
            "reason": decision.reasoning,
            "reset_after": parameters.get("reset_after", 0)
        }
        
        response = await self.mcp_client.call_tool("emergency_stop", tool_args)
        result = json.loads(response[0].text)
        
        return result
    
    async def execute_calibration_decision(self, decision: ModelDecision) -> Dict[str, Any]:
        """Execute calibration decision"""
        parameters = decision.parameters
        
        # Call MCP calibration tool
        tool_args = {
            "calibration_type": parameters.get("calibration_type", "full_system"),
            "parameters": parameters.get("parameters", {})
        }
        
        response = await self.mcp_client.call_tool("calibrate_system", tool_args)
        result = json.loads(response[0].text)
        
        return result
    
    async def execute_learning_decision(self, decision: ModelDecision) -> Dict[str, Any]:
        """Execute learning decision"""
        parameters = decision.parameters
        
        # Call MCP learning tool
        tool_args = {
            "learning_type": parameters.get("learning_type", "movement_optimization"),
            "training_data": parameters.get("training_data", {}),
            "model_parameters": parameters.get("model_parameters", {})
        }
        
        response = await self.mcp_client.call_tool("update_learning_model", tool_args)
        result = json.loads(response[0].text)
        
        return result
    
    def get_control_loop_sleep_time(self) -> float:
        """Get sleep time based on control mode"""
        sleep_times = {
            GeminiControlMode.AUTONOMOUS: 0.1,    # 10Hz for autonomous control
            GeminiControlMode.ASSISTED: 0.2,      # 5Hz for assisted control
            GeminiControlMode.MONITORING: 1.0,    # 1Hz for monitoring
            GeminiControlMode.LEARNING: 0.5       # 2Hz for learning mode
        }
        
        return sleep_times.get(self.config.control_mode, 0.2)
    
    async def adapt_parameters(self):
        """Adapt control parameters based on performance"""
        if len(self.decision_history) < 10:
            return
        
        try:
            # Calculate recent performance
            recent_decisions = self.decision_history[-20:]
            success_rate = sum(1 for d in recent_decisions if d.execution_result and "error" not in d.execution_result) / len(recent_decisions)
            avg_confidence = sum(d.confidence for d in recent_decisions) / len(recent_decisions)
            
            # Adapt parameters
            if success_rate < 0.7:
                # Increase safety margin
                self.adaptation_parameters["safety_margin"] = min(0.3, self.adaptation_parameters["safety_margin"] + 0.01)
                # Decrease response speed
                self.adaptation_parameters["response_speed"] = max(0.5, self.adaptation_parameters["response_speed"] - 0.01)
            
            elif success_rate > 0.9:
                # Decrease safety margin (more aggressive)
                self.adaptation_parameters["safety_margin"] = max(0.05, self.adaptation_parameters["safety_margin"] - 0.005)
                # Increase response speed
                self.adaptation_parameters["response_speed"] = min(1.0, self.adaptation_parameters["response_speed"] + 0.005)
            
            # Update learning rate based on performance
            if avg_confidence < 0.6:
                self.config.learning_rate = min(0.1, self.config.learning_rate * 1.1)
            elif avg_confidence > 0.8:
                self.config.learning_rate = max(0.001, self.config.learning_rate * 0.9)
            
            # Store performance data
            performance_data = {
                "timestamp": time.time(),
                "success_rate": success_rate,
                "avg_confidence": avg_confidence,
                "adaptation_parameters": self.adaptation_parameters.copy()
            }
            
            self.performance_history.append(performance_data)
            
            # Keep only recent performance data
            if len(self.performance_history) > 1000:
                self.performance_history.pop(0)
            
        except Exception as e:
            self.logger.error(f"Error adapting parameters: {e}")
    
    async def process_visual_input(self, visual_data: Dict[str, Any]) -> Optional[ModelDecision]:
        """Process visual input and make decision"""
        # Update sensory context with new visual data
        if self.current_context:
            self.current_context.visual_data.update(visual_data)
        
        # Make immediate decision for visual input
        return await self.make_decision()
    
    async def process_command(self, command: str) -> Dict[str, Any]:
        """Process natural language command"""
        try:
            # Create prompt for command processing
            prompt = f"""
Process this command and convert it to appropriate robotic actions:

COMMAND: {command}

CURRENT STATE: {json.dumps(self.current_context.system_state.get('integrated_state', {}), indent=2) if self.current_context else {}}

Convert the command to a decision in JSON format:
{{
    "decision_type": "movement|sensory|emergency|calibration|learning",
    "parameters": {{
        // Specific parameters for executing the command
    }},
    "confidence": 0.0-1.0,
    "reasoning": "How the command was interpreted"
}}
"""
            
            # Generate response
            response = self.model.generate_content(prompt)
            
            # Parse decision
            decision = self.parse_gemini_response(response.text)
            
            if decision:
                # Execute decision
                await self.execute_decision(decision)
                
                return {
                    "status": "success",
                    "decision_id": decision.decision_id,
                    "execution_result": decision.execution_result
                }
            else:
                return {"status": "error", "message": "Failed to parse command"}
                
        except Exception as e:
            self.logger.error(f"Error processing command: {e}")
            return {"status": "error", "message": str(e)}
    
    def get_control_status(self) -> Dict[str, Any]:
        """Get current control status"""
        return {
            "control_mode": self.config.control_mode.value,
            "control_loop_active": self.control_loop_active,
            "total_decisions": len(self.decision_history),
            "recent_success_rate": self.calculate_recent_success_rate(),
            "adaptation_parameters": self.adaptation_parameters,
            "learning_rate": self.config.learning_rate,
            "current_context": {
                "timestamp": self.current_context.timestamp if self.current_context else None,
                "system_temperature": self.current_context.system_state.get("integrated_state", {}).get("system_temperature", 37.0) if self.current_context else 37.0,
                "energy_level": self.current_context.system_state.get("integrated_state", {}).get("energy_level", 100.0) if self.current_context else 100.0
            }
        }
    
    def calculate_recent_success_rate(self) -> float:
        """Calculate success rate of recent decisions"""
        if len(self.decision_history) < 10:
            return 1.0
        
        recent_decisions = self.decision_history[-20:]
        successful = sum(1 for d in recent_decisions if d.execution_result and "error" not in d.execution_result)
        
        return successful / len(recent_decisions)
    
    def set_control_mode(self, mode: GeminiControlMode):
        """Set control mode"""
        self.config.control_mode = mode
        self.logger.info(f"Control mode changed to: {mode.value}")


# Integration class for easy usage
class GeminiMCPIntegration:
    """High-level integration class for Gemini-MCP system"""
    
    def __init__(self, api_key: str, hardware_system):
        # Create configuration
        self.config = GeminiModelConfig(api_key=api_key)
        
        # Create MCP bridge
        self.mcp_bridge = create_gemini_mcp_bridge(hardware_system)
        
        # Create Gemini controller
        self.gemini_controller = GeminiAPIController(self.config, self.mcp_bridge)
        
        self.logger = logging.getLogger("GeminiMCPIntegration")
    
    async def start(self):
        """Start the integration system"""
        try:
            # Start MCP bridge
            await self.mcp_bridge.start_background_tasks()
            
            # Initialize MCP client
            await self.gemini_controller.initialize_mcp_client()
            
            # Start control loop
            await self.gemini_controller.start_control_loop()
            
            self.logger.info("Gemini-MCP integration started successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to start integration: {e}")
            raise
    
    async def stop(self):
        """Stop the integration system"""
        try:
            # Stop control loop
            await self.gemini_controller.stop_control_loop()
            
            # Stop background tasks
            await self.mcp_bridge.stop_background_tasks()
            
            self.logger.info("Gemini-MCP integration stopped")
            
        except Exception as e:
            self.logger.error(f"Error stopping integration: {e}")
    
    async def process_command(self, command: str) -> Dict[str, Any]:
        """Process natural language command"""
        return await self.gemini_controller.process_command(command)
    
    def get_status(self) -> Dict[str, Any]:
        """Get system status"""
        return {
            "gemini_controller": self.gemini_controller.get_control_status(),
            "mcp_bridge": self.mcp_bridge.get_system_status(),
            "integration": {
                "active": self.gemini_controller.control_loop_active,
                "control_mode": self.config.control_mode.value
            }
        }


# Factory function
def create_gemini_mcp_integration(api_key: str, hardware_system) -> GeminiMCPIntegration:
    """Create Gemini-MCP integration"""
    return GeminiMCPIntegration(api_key, hardware_system)


# Example usage
async def main():
    """Example usage of Gemini-MCP integration"""
    # Import hardware system
    from main_hardware import HardwareIntegratedMotionSystem
    
    # Create hardware system
    hardware_system = HardwareIntegratedMotionSystem(enable_hardware=False)
    
    # Create integration (replace with your actual API key)
    integration = create_gemini_mcp_integration("your-gemini-api-key", hardware_system)
    
    try:
        # Start integration
        await integration.start()
        
        # Process some commands
        commands = [
            "wave your right hand",
            "look to the left",
            "take a step forward",
            "grasp the red object"
        ]
        
        for command in commands:
            print(f"Processing command: {command}")
            result = await integration.process_command(command)
            print(f"Result: {result}")
            await asyncio.sleep(2.0)
        
        # Get status
        status = integration.get_status()
        print(f"System status: {json.dumps(status, indent=2)}")
        
        # Keep running
        while True:
            await asyncio.sleep(1.0)
            
    except KeyboardInterrupt:
        print("Shutting down...")
    finally:
        await integration.stop()


if __name__ == "__main__":
    asyncio.run(main())
