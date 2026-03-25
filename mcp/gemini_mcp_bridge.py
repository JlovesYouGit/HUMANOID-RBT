#!/usr/bin/env python3
"""
MCP Server for Gemini API Integration

This MCP server creates a bidirectional communication channel between the Gemini model
and the robotic actuation system, allowing the model to control and update the
robotic body in real-time while receiving sensory feedback.
"""

import asyncio
import json
import logging
from typing import Dict, List, Any, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum
import time
from pathlib import Path

# MCP Server imports (hypothetical - would need actual MCP library)
from mcp.server import Server, Resource, Tool
from mcp.server.models import InitializationOptions
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, ImageContent, EmbeddedResource

# Local imports
from main_hardware import HardwareIntegratedMotionSystem
from actuation.advanced_actuation_integration import AdvancedActuationSystem


class MCPActionType(Enum):
    """Types of MCP actions for model control"""
    MOVEMENT = "movement"
    SENSORY_UPDATE = "sensory_update"
    SYSTEM_STATE = "system_state"
    EMERGENCY_STOP = "emergency_stop"
    CALIBRATION = "calibration"
    LEARNING_UPDATE = "learning_update"


@dataclass
class ModelAction:
    """Action from the Gemini model"""
    action_id: str
    action_type: MCPActionType
    parameters: Dict[str, Any]
    confidence: float
    timestamp: float = field(default_factory=time.time)
    priority: int = 5  # 1-10, higher is more important


@dataclass
class SensoryFeedback:
    """Sensory feedback to the model"""
    feedback_id: str
    sensor_type: str
    data: Dict[str, Any]
    timestamp: float = field(default_factory=time.time)
    processed: bool = False


@dataclass
class BodyState:
    """Current state of the robotic body"""
    position: Dict[str, float]
    orientation: Dict[str, float]
    joint_angles: Dict[str, Dict[str, float]]
    forces: Dict[str, float]
    velocities: Dict[str, float]
    temperature: float
    energy_level: float
    timestamp: float = field(default_factory=time.time)


class GeminiMCPBridge:
    """Bridge between Gemini model and robotic body via MCP"""
    
    def __init__(self, hardware_system: HardwareIntegratedMotionSystem):
        self.hardware_system = hardware_system
        self.advanced_actuation = hardware_system.advanced_actuation
        
        # MCP Server configuration
        self.server = Server("gemini-robotic-bridge")
        self.setup_mcp_resources()
        self.setup_mcp_tools()
        
        # State management
        self.current_body_state = BodyState(
            position={"x": 0.0, "y": 0.0, "z": 0.0},
            orientation={"roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            joint_angles={},
            forces={},
            velocities={},
            temperature=37.0,
            energy_level=100.0
        )
        
        # Action and feedback queues
        self.pending_actions: List[ModelAction] = []
        self.sensory_feedback: List[SensoryFeedback] = []
        self.action_history: List[ModelAction] = []
        
        # Learning and adaptation
        self.learning_data: Dict[str, Any] = {}
        self.performance_metrics: Dict[str, float] = {}
        
        # Control parameters
        self.max_actions_per_second: int = 10
        self.action_cooldown: float = 0.1  # seconds
        self.last_action_time: float = 0.0
        
        # Safety parameters
        self.emergency_stop_active: bool = False
        self.safety_limits: Dict[str, Dict[str, float]] = {
            "joint_angles": {"min": -180.0, "max": 180.0},
            "forces": {"max": 1000.0},
            "velocities": {"max": 360.0},
            "temperature": {"max": 60.0}
        }
        
        # Setup logging
        self.setup_logging()
        
        # Start background tasks
        self.background_tasks: List[asyncio.Task] = []
        self.running: bool = False
    
    def setup_logging(self):
        """Setup logging for the MCP bridge"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger("GeminiMCPBridge")
    
    def setup_mcp_resources(self):
        """Setup MCP resources for model access"""
        
        @self.server.list_resources()
        async def list_resources() -> List[Resource]:
            """List available resources for the model"""
            return [
                Resource(
                    uri="data://robotic/body_state",
                    name="Robotic Body State",
                    description="Current state of the robotic body including position, orientation, and joint angles",
                    mimeType="application/json"
                ),
                Resource(
                    uri="data://robotic/sensory_data",
                    name="Sensory Data",
                    description="Real-time sensory data from all sensors",
                    mimeType="application/json"
                ),
                Resource(
                    uri="data://robotic/system_status",
                    name="System Status",
                    description="Overall system status and performance metrics",
                    mimeType="application/json"
                ),
                Resource(
                    uri="data://robotic/learning_data",
                    name="Learning Data",
                    description="Machine learning data and adaptation parameters",
                    mimeType="application/json"
                ),
                Resource(
                    uri="data://robotic/safety_limits",
                    name="Safety Limits",
                    description="Current safety limits and constraints",
                    mimeType="application/json"
                )
            ]
        
        @self.server.read_resource()
        async def read_resource(uri: str) -> str:
            """Read resource data for the model"""
            try:
                if uri == "data://robotic/body_state":
                    await self.update_body_state()
                    return json.dumps(self._body_state_to_dict(), indent=2)
                
                elif uri == "data://robotic/sensory_data":
                    sensory_data = await self.collect_sensory_data()
                    return json.dumps(sensory_data, indent=2)
                
                elif uri == "data://robotic/system_status":
                    status = await self.get_system_status()
                    return json.dumps(status, indent=2)
                
                elif uri == "data://robotic/learning_data":
                    return json.dumps(self.learning_data, indent=2)
                
                elif uri == "data://robotic/safety_limits":
                    return json.dumps(self.safety_limits, indent=2)
                
                else:
                    return json.dumps({"error": "Resource not found"}, indent=2)
                    
            except Exception as e:
                self.logger.error(f"Error reading resource {uri}: {e}")
                return json.dumps({"error": str(e)}, indent=2)
    
    def setup_mcp_tools(self):
        """Setup MCP tools for model control"""
        
        @self.server.list_tools()
        async def list_tools() -> List[Tool]:
            """List available tools for the model"""
            return [
                Tool(
                    name="execute_movement",
                    description="Execute movement commands for the robotic body",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "movement_type": {
                                "type": "string",
                                "enum": ["complex_sequence", "limb", "neck", "head", "gesture", "full_body"],
                                "description": "Type of movement to execute"
                            },
                            "parameters": {
                                "type": "object",
                                "description": "Movement parameters specific to the movement type"
                            },
                            "priority": {
                                "type": "integer",
                                "minimum": 1,
                                "maximum": 10,
                                "default": 5,
                                "description": "Priority of the movement (1-10)"
                            },
                            "confidence": {
                                "type": "number",
                                "minimum": 0.0,
                                "maximum": 1.0,
                                "default": 0.8,
                                "description": "Confidence level of the movement decision"
                            }
                        },
                        "required": ["movement_type", "parameters"]
                    }
                ),
                Tool(
                    name="update_sensory_input",
                    description="Update sensory input parameters and processing",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "sensor_type": {
                                "type": "string",
                                "enum": ["visual", "tactile", "proprioceptive", "lidar", "electrode"],
                                "description": "Type of sensor to update"
                            },
                            "sensor_data": {
                                "type": "object",
                                "description": "New sensor data or configuration"
                            },
                            "processing_mode": {
                                "type": "string",
                                "enum": ["real_time", "batch", "adaptive"],
                                "default": "real_time",
                                "description": "Processing mode for the sensor"
                            }
                        },
                        "required": ["sensor_type", "sensor_data"]
                    }
                ),
                Tool(
                    name="emergency_stop",
                    description="Immediately stop all robotic movements",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "reason": {
                                "type": "string",
                                "description": "Reason for emergency stop"
                            },
                            "reset_after": {
                                "type": "number",
                                "minimum": 0,
                                "description": "Time in seconds after which to attempt reset (0 = no reset)"
                            }
                        },
                        "required": []
                    }
                ),
                Tool(
                    name="calibrate_system",
                    description="Calibrate the robotic system components",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "calibration_type": {
                                "type": "string",
                                "enum": ["joints", "sensors", "actuators", "full_system"],
                                "description": "Type of calibration to perform"
                            },
                            "parameters": {
                                "type": "object",
                                "description": "Calibration parameters"
                            }
                        },
                        "required": ["calibration_type"]
                    }
                ),
                Tool(
                    name="update_learning_model",
                    description="Update the learning model with new data",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "learning_type": {
                                "type": "string",
                                "enum": ["movement_optimization", "sensory_adaptation", "behavioral", "safety"],
                                "description": "Type of learning to update"
                            },
                            "training_data": {
                                "type": "object",
                                "description": "Training data for the model"
                            },
                            "model_parameters": {
                                "type": "object",
                                "description": "New model parameters"
                            }
                        },
                        "required": ["learning_type", "training_data"]
                    }
                ),
                Tool(
                    name="query_body_capabilities",
                    description="Query current capabilities and constraints of the robotic body",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "capability_type": {
                                "type": "string",
                                "enum": ["movement_range", "force_limits", "sensor_accuracy", "energy_status", "all"],
                                "default": "all",
                                "description": "Type of capability to query"
                            }
                        }
                    }
                )
            ]
        
        @self.server.call_tool()
        async def call_tool(name: str, arguments: Dict[str, Any]) -> List[TextContent]:
            """Execute tool calls from the model"""
            try:
                if name == "execute_movement":
                    result = await self.execute_movement_tool(arguments)
                elif name == "update_sensory_input":
                    result = await self.update_sensory_input_tool(arguments)
                elif name == "emergency_stop":
                    result = await self.emergency_stop_tool(arguments)
                elif name == "calibrate_system":
                    result = await self.calibrate_system_tool(arguments)
                elif name == "update_learning_model":
                    result = await self.update_learning_model_tool(arguments)
                elif name == "query_body_capabilities":
                    result = await self.query_body_capabilities_tool(arguments)
                else:
                    result = {"error": f"Unknown tool: {name}"}
                
                return [TextContent(type="text", text=json.dumps(result, indent=2))]
                
            except Exception as e:
                self.logger.error(f"Error executing tool {name}: {e}")
                return [TextContent(type="text", text=json.dumps({"error": str(e)}, indent=2))]
    
    async def execute_movement_tool(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Execute movement command from the model"""
        movement_type = arguments.get("movement_type")
        parameters = arguments.get("parameters", {})
        priority = arguments.get("priority", 5)
        confidence = arguments.get("confidence", 0.8)
        
        # Check safety and cooldown
        if self.emergency_stop_active:
            return {"error": "Emergency stop is active", "status": "blocked"}
        
        current_time = time.time()
        if current_time - self.last_action_time < self.action_cooldown:
            return {"error": "Action cooldown active", "status": "blocked"}
        
        # Create action
        action = ModelAction(
            action_id=f"movement_{int(current_time * 1000)}",
            action_type=MCPActionType.MOVEMENT,
            parameters={
                "movement_type": movement_type,
                "parameters": parameters
            },
            confidence=confidence,
            priority=priority
        )
        
        # Validate movement parameters
        validation_result = self.validate_movement_parameters(movement_type, parameters)
        if not validation_result["valid"]:
            return {"error": "Invalid movement parameters", "details": validation_result["errors"]}
        
        # Execute movement
        try:
            success = await self.execute_movement(movement_type, parameters)
            
            if success:
                self.action_history.append(action)
                self.last_action_time = current_time
                
                # Update learning data
                self.update_movement_learning(action, success)
                
                return {
                    "status": "success",
                    "action_id": action.action_id,
                    "execution_time": time.time() - current_time,
                    "body_state": await self.get_current_body_state()
                }
            else:
                return {"error": "Movement execution failed", "status": "failed"}
                
        except Exception as e:
            self.logger.error(f"Movement execution error: {e}")
            return {"error": str(e), "status": "error"}
    
    async def update_sensory_input_tool(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Update sensory input from the model"""
        sensor_type = arguments.get("sensor_type")
        sensor_data = arguments.get("sensor_data", {})
        processing_mode = arguments.get("processing_mode", "real_time")
        
        try:
            # Process sensory data based on type
            if sensor_type == "visual":
                result = await self.process_visual_sensory_data(sensor_data, processing_mode)
            elif sensor_type == "tactile":
                result = await self.process_tactile_sensory_data(sensor_data, processing_mode)
            elif sensor_type == "proprioceptive":
                result = await self.process_proprioceptive_sensory_data(sensor_data, processing_mode)
            elif sensor_type == "lidar":
                result = await self.process_lidar_sensory_data(sensor_data, processing_mode)
            elif sensor_type == "electrode":
                result = await self.process_electrode_sensory_data(sensor_data, processing_mode)
            else:
                result = {"error": f"Unknown sensor type: {sensor_type}"}
            
            # Create sensory feedback
            feedback = SensoryFeedback(
                feedback_id=f"sensory_{int(time.time() * 1000)}",
                sensor_type=sensor_type,
                data=result
            )
            self.sensory_feedback.append(feedback)
            
            return {
                "status": "success",
                "feedback_id": feedback.feedback_id,
                "processed_data": result
            }
            
        except Exception as e:
            self.logger.error(f"Sensory processing error: {e}")
            return {"error": str(e)}
    
    async def emergency_stop_tool(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Execute emergency stop from the model"""
        reason = arguments.get("reason", "Model requested emergency stop")
        reset_after = arguments.get("reset_after", 0)
        
        self.emergency_stop_active = True
        
        try:
            # Execute emergency stop on all systems
            await self.advanced_actuation.emergency_stop()
            
            self.logger.warning(f"Emergency stop activated by model: {reason}")
            
            # Schedule reset if requested
            if reset_after > 0:
                asyncio.create_task(self.schedule_emergency_reset(reset_after))
            
            return {
                "status": "success",
                "reason": reason,
                "reset_scheduled": reset_after > 0,
                "reset_time": reset_after if reset_after > 0 else None
            }
            
        except Exception as e:
            self.logger.error(f"Emergency stop error: {e}")
            return {"error": str(e)}
    
    async def calibrate_system_tool(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Calibrate system components"""
        calibration_type = arguments.get("calibration_type")
        parameters = arguments.get("parameters", {})
        
        try:
            if calibration_type == "joints":
                result = await self.calibrate_joints(parameters)
            elif calibration_type == "sensors":
                result = await self.calibrate_sensors(parameters)
            elif calibration_type == "actuators":
                result = await self.calibrate_actuators(parameters)
            elif calibration_type == "full_system":
                result = await self.calibrate_full_system(parameters)
            else:
                result = {"error": f"Unknown calibration type: {calibration_type}"}
            
            return {
                "status": "success",
                "calibration_type": calibration_type,
                "result": result
            }
            
        except Exception as e:
            self.logger.error(f"Calibration error: {e}")
            return {"error": str(e)}
    
    async def update_learning_model_tool(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Update learning model with new data"""
        learning_type = arguments.get("learning_type")
        training_data = arguments.get("training_data", {})
        model_parameters = arguments.get("model_parameters", {})
        
        try:
            # Update learning data based on type
            if learning_type == "movement_optimization":
                result = self.update_movement_learning_data(training_data, model_parameters)
            elif learning_type == "sensory_adaptation":
                result = self.update_sensory_learning_data(training_data, model_parameters)
            elif learning_type == "behavioral":
                result = self.update_behavioral_learning_data(training_data, model_parameters)
            elif learning_type == "safety":
                result = self.update_safety_learning_data(training_data, model_parameters)
            else:
                result = {"error": f"Unknown learning type: {learning_type}"}
            
            return {
                "status": "success",
                "learning_type": learning_type,
                "result": result
            }
            
        except Exception as e:
            self.logger.error(f"Learning update error: {e}")
            return {"error": str(e)}
    
    async def query_body_capabilities_tool(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Query body capabilities and constraints"""
        capability_type = arguments.get("capability_type", "all")
        
        try:
            if capability_type == "movement_range":
                result = await self.get_movement_range_capabilities()
            elif capability_type == "force_limits":
                result = await self.get_force_limit_capabilities()
            elif capability_type == "sensor_accuracy":
                result = await self.get_sensor_accuracy_capabilities()
            elif capability_type == "energy_status":
                result = await self.get_energy_status()
            elif capability_type == "all":
                result = await self.get_all_capabilities()
            else:
                result = {"error": f"Unknown capability type: {capability_type}"}
            
            return {
                "status": "success",
                "capability_type": capability_type,
                "capabilities": result
            }
            
        except Exception as e:
            self.logger.error(f"Capability query error: {e}")
            return {"error": str(e)}
    
    # Movement execution methods
    
    async def execute_movement(self, movement_type: str, parameters: Dict[str, Any]) -> bool:
        """Execute movement based on type and parameters"""
        try:
            if movement_type == "complex_sequence":
                return await self.advanced_actuation.execute_complex_movement_sequence(parameters)
            elif movement_type == "limb":
                return await self.execute_limb_movement(parameters)
            elif movement_type == "neck":
                return await self.execute_neck_movement(parameters)
            elif movement_type == "head":
                return await self.execute_head_movement(parameters)
            elif movement_type == "gesture":
                return await self.execute_gesture(parameters)
            elif movement_type == "full_body":
                return await self.execute_full_body_movement(parameters)
            else:
                self.logger.error(f"Unknown movement type: {movement_type}")
                return False
                
        except Exception as e:
            self.logger.error(f"Movement execution error: {e}")
            return False
    
    async def execute_limb_movement(self, parameters: Dict[str, Any]) -> bool:
        """Execute limb movement"""
        from actuation.limb_actuation import LimbType, LimbMovementType
        
        limb_str = parameters.get("limb", "right_arm")
        movement_str = parameters.get("movement", "flexion")
        angle = parameters.get("angle", 45.0)
        duration = parameters.get("duration", 1.0)
        
        try:
            limb_type = LimbType(limb_str)
            movement_type = LimbMovementType(movement_str)
            return await self.advanced_actuation.limb_system.execute_limb_movement(
                limb_type, movement_type, angle, duration
            )
        except ValueError:
            return False
    
    async def execute_neck_movement(self, parameters: Dict[str, Any]) -> bool:
        """Execute neck movement"""
        from actuation.neck_head_actuation import NeckMovementType
        
        movement_str = parameters.get("movement", "flexion")
        angle = parameters.get("angle", 30.0)
        duration = parameters.get("duration", 1.0)
        
        try:
            movement_type = NeckMovementType(movement_str)
            return await self.advanced_actuation.neck_head_system.execute_neck_movement(
                movement_type, angle, duration
            )
        except ValueError:
            return False
    
    async def execute_head_movement(self, parameters: Dict[str, Any]) -> bool:
        """Execute head rotation"""
        from actuation.neck_head_actuation import HeadRotationType
        
        rotation_str = parameters.get("rotation", "nod")
        angle = parameters.get("angle", 20.0)
        duration = parameters.get("duration", 0.8)
        
        try:
            rotation_type = HeadRotationType(rotation_str)
            return await self.advanced_actuation.neck_head_system.execute_head_rotation(
                rotation_type, angle, duration
            )
        except ValueError:
            return False
    
    async def execute_gesture(self, parameters: Dict[str, Any]) -> bool:
        """Execute predefined gesture"""
        gesture_name = parameters.get("name", "wave_right")
        return self.advanced_actuation.limb_system.execute_gesture(gesture_name)
    
    async def execute_full_body_movement(self, parameters: Dict[str, Any]) -> bool:
        """Execute full body movement"""
        # This would coordinate multiple subsystems
        # For now, implement a simple standing movement
        tasks = [
            self.advanced_actuation.limb_system.execute_limb_movement(
                LimbType.RIGHT_LEG, LimbMovementType.FLEXION, 10.0, 1.0
            ),
            self.advanced_actuation.limb_system.execute_limb_movement(
                LimbType.LEFT_LEG, LimbMovementType.FLEXION, 10.0, 1.0
            )
        ]
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        return all(isinstance(result, bool) and result for result in results)
    
    # Sensory processing methods
    
    async def process_visual_sensory_data(self, sensor_data: Dict[str, Any], 
                                       processing_mode: str) -> Dict[str, Any]:
        """Process visual sensory data"""
        # This would integrate with computer vision systems
        # For now, simulate visual processing
        
        processed_data = {
            "objects_detected": [],
            "movement_vectors": [],
            "depth_map": {},
            "confidence_map": {},
            "processing_mode": processing_mode
        }
        
        # Add to hardware system sensory processing
        if hasattr(self.hardware_system, 'perception_controller'):
            # Update perception controller with new visual data
            pass
        
        return processed_data
    
    async def process_tactile_sensory_data(self, sensor_data: Dict[str, Any], 
                                        processing_mode: str) -> Dict[str, Any]:
        """Process tactile sensory data"""
        processed_data = {
            "pressure_points": [],
            "texture_map": {},
            "contact_forces": {},
            "processing_mode": processing_mode
        }
        
        return processed_data
    
    async def process_proprioceptive_sensory_data(self, sensor_data: Dict[str, Any], 
                                               processing_mode: str) -> Dict[str, Any]:
        """Process proprioceptive sensory data"""
        # Get current body state
        await self.update_body_state()
        
        processed_data = {
            "joint_positions": self.current_body_state.joint_angles,
            "muscle_tensions": self.current_body_state.forces,
            "body_orientation": self.current_body_state.orientation,
            "processing_mode": processing_mode
        }
        
        return processed_data
    
    async def process_lidar_sensory_data(self, sensor_data: Dict[str, Any], 
                                       processing_mode: str) -> Dict[str, Any]:
        """Process LiDAR sensory data"""
        # Extract points from sensor data
        points = sensor_data.get("points", [])
        intensities = sensor_data.get("intensities", [])
        confidences = sensor_data.get("confidences", [])
        
        # Add to LiDAR mapper
        success = self.advanced_actuation.add_lidar_data(points, intensities, confidences)
        
        processed_data = {
            "points_processed": len(points),
            "mesh_deformation": self.advanced_actuation.lidar_mapper.get_mesh_deformation(),
            "processing_success": success,
            "processing_mode": processing_mode
        }
        
        return processed_data
    
    async def process_electrode_sensory_data(self, sensor_data: Dict[str, Any], 
                                           processing_mode: str) -> Dict[str, Any]:
        """Process electrode sensory data"""
        # Convert to format expected by electrode field system
        sensory_input = {}
        for sensor_id, value in sensor_data.items():
            sensory_input[sensor_id] = value
        
        # Process through voltage routing
        success = self.advanced_actuation.process_sensory_input(sensory_input)
        
        processed_data = {
            "electrode_signals": sensory_input,
            "voltage_signals_generated": len(self.advanced_actuation.voltage_routing.voltage_signals),
            "processing_success": success,
            "processing_mode": processing_mode
        }
        
        return processed_data
    
    # Calibration methods
    
    async def calibrate_joints(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Calibrate joint positions and limits"""
        # This would implement joint calibration procedures
        return {"joints_calibrated": True, "calibration_time": time.time()}
    
    async def calibrate_sensors(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Calibrate sensor readings and offsets"""
        return {"sensors_calibrated": True, "calibration_time": time.time()}
    
    async def calibrate_actuators(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Calibrate actuator responses and force curves"""
        return {"actuators_calibrated": True, "calibration_time": time.time()}
    
    async def calibrate_full_system(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Perform full system calibration"""
        return {"full_system_calibrated": True, "calibration_time": time.time()}
    
    # Learning methods
    
    def update_movement_learning_data(self, training_data: Dict[str, Any], 
                                    model_parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Update movement learning data"""
        if "movement_optimization" not in self.learning_data:
            self.learning_data["movement_optimization"] = {}
        
        self.learning_data["movement_optimization"].update({
            "training_data": training_data,
            "model_parameters": model_parameters,
            "last_update": time.time()
        })
        
        return {"learning_updated": True, "data_points": len(training_data)}
    
    def update_sensory_learning_data(self, training_data: Dict[str, Any], 
                                   model_parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Update sensory learning data"""
        if "sensory_adaptation" not in self.learning_data:
            self.learning_data["sensory_adaptation"] = {}
        
        self.learning_data["sensory_adaptation"].update({
            "training_data": training_data,
            "model_parameters": model_parameters,
            "last_update": time.time()
        })
        
        return {"learning_updated": True, "data_points": len(training_data)}
    
    def update_behavioral_learning_data(self, training_data: Dict[str, Any], 
                                      model_parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Update behavioral learning data"""
        if "behavioral" not in self.learning_data:
            self.learning_data["behavioral"] = {}
        
        self.learning_data["behavioral"].update({
            "training_data": training_data,
            "model_parameters": model_parameters,
            "last_update": time.time()
        })
        
        return {"learning_updated": True, "data_points": len(training_data)}
    
    def update_safety_learning_data(self, training_data: Dict[str, Any], 
                                  model_parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Update safety learning data"""
        if "safety" not in self.learning_data:
            self.learning_data["safety"] = {}
        
        self.learning_data["safety"].update({
            "training_data": training_data,
            "model_parameters": model_parameters,
            "last_update": time.time()
        })
        
        # Update safety limits based on learning
        self.update_safety_limits_from_learning(model_parameters)
        
        return {"learning_updated": True, "data_points": len(training_data)}
    
    def update_safety_limits_from_learning(self, model_parameters: Dict[str, Any]):
        """Update safety limits based on learning data"""
        if "joint_limits" in model_parameters:
            self.safety_limits["joint_angles"].update(model_parameters["joint_limits"])
        
        if "force_limits" in model_parameters:
            self.safety_limits["forces"].update(model_parameters["force_limits"])
        
        if "velocity_limits" in model_parameters:
            self.safety_limits["velocities"].update(model_parameters["velocity_limits"])
    
    # State management methods
    
    async def update_body_state(self):
        """Update current body state from hardware system"""
        try:
            # Get joint states from hardware system
            joint_states = self.hardware_system.body_system.get_full_body_state()
            
            # Update current body state
            self.current_body_state.joint_angles = joint_states
            
            # Get forces from advanced actuation
            actuation_status = self.advanced_actuation.get_system_status()
            self.current_body_state.forces = {
                "total_force": actuation_status["integrated_state"]["total_force_output"]
            }
            
            # Update temperature
            self.current_body_state.temperature = actuation_status["integrated_state"]["system_temperature"]
            
            # Calculate energy level (simplified)
            power_consumption = (actuation_status["integrated_state"]["total_voltage_consumption"] * 
                               actuation_status["integrated_state"]["total_current_consumption"])
            self.current_body_state.energy_level = max(0.0, 100.0 - power_consumption * 0.1)
            
            self.current_body_state.timestamp = time.time()
            
        except Exception as e:
            self.logger.error(f"Error updating body state: {e}")
    
    def _body_state_to_dict(self) -> Dict[str, Any]:
        """Convert body state to dictionary"""
        return {
            "position": self.current_body_state.position,
            "orientation": self.current_body_state.orientation,
            "joint_angles": self.current_body_state.joint_angles,
            "forces": self.current_body_state.forces,
            "velocities": self.current_body_state.velocities,
            "temperature": self.current_body_state.temperature,
            "energy_level": self.current_body_state.energy_level,
            "timestamp": self.current_body_state.timestamp
        }
    
    async def collect_sensory_data(self) -> Dict[str, Any]:
        """Collect all sensory data"""
        sensory_data = {
            "visual": await self.process_visual_sensory_data({}, "real_time"),
            "tactile": await self.process_tactile_sensory_data({}, "real_time"),
            "proprioceptive": await self.process_proprioceptive_sensory_data({}, "real_time"),
            "lidar": await self.process_lidar_sensory_data({}, "real_time"),
            "electrode": await self.process_electrode_sensory_data({}, "real_time")
        }
        
        return sensory_data
    
    async def get_system_status(self) -> Dict[str, Any]:
        """Get comprehensive system status"""
        return self.hardware_system.get_advanced_system_status()
    
    async def get_current_body_state(self) -> Dict[str, Any]:
        """Get current body state"""
        await self.update_body_state()
        return self._body_state_to_dict()
    
    # Validation methods
    
    def validate_movement_parameters(self, movement_type: str, 
                                   parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Validate movement parameters against safety limits"""
        errors = []
        
        # Check movement-specific parameters
        if "angle" in parameters:
            angle = parameters["angle"]
            if abs(angle) > self.safety_limits["joint_angles"]["max"]:
                errors.append(f"Angle {angle} exceeds maximum {self.safety_limits['joint_angles']['max']}")
        
        if "force" in parameters:
            force = parameters["force"]
            if force > self.safety_limits["forces"]["max"]:
                errors.append(f"Force {force} exceeds maximum {self.safety_limits['forces']['max']}")
        
        if "velocity" in parameters:
            velocity = parameters["velocity"]
            if velocity > self.safety_limits["velocities"]["max"]:
                errors.append(f"Velocity {velocity} exceeds maximum {self.safety_limits['velocities']['max']}")
        
        return {
            "valid": len(errors) == 0,
            "errors": errors
        }
    
    # Capability query methods
    
    async def get_movement_range_capabilities(self) -> Dict[str, Any]:
        """Get movement range capabilities"""
        return {
            "joint_ranges": self.safety_limits["joint_angles"],
            "limb_ranges": {
                "arms": {"flexion": 180, "extension": 0, "abduction": 180, "adduction": 0},
                "legs": {"flexion": 120, "extension": 0, "abduction": 45, "adduction": 0},
                "neck": {"flexion": 45, "extension": 55, "rotation": 80, "lateral_flexion": 40}
            }
        }
    
    async def get_force_limit_capabilities(self) -> Dict[str, Any]:
        """Get force limit capabilities"""
        return {
            "max_forces": self.safety_limits["forces"],
            "actuator_forces": {
                "arms": {"shoulder": 50, "elbow": 30, "wrist": 8},
                "legs": {"hip": 150, "knee": 80, "ankle": 20},
                "neck": {"flexion": 60, "extension": 60, "rotation": 30}
            }
        }
    
    async def get_sensor_accuracy_capabilities(self) -> Dict[str, Any]:
        """Get sensor accuracy capabilities"""
        return {
            "visual": {"resolution": "1920x1080", "fps": 30, "accuracy": 0.95},
            "lidar": {"range": 10.0, "accuracy": 0.98, "points_per_second": 10000},
            "tactile": {"pressure_range": "0-10N", "accuracy": 0.90},
            "proprioceptive": {"angle_accuracy": 0.1, "force_accuracy": 0.05}
        }
    
    async def get_energy_status(self) -> Dict[str, Any]:
        """Get energy status"""
        return {
            "current_level": self.current_body_state.energy_level,
            "consumption_rate": 2.5,  # watts per second
            "estimated_runtime": self.current_body_state.energy_level / 2.5,
            "charging_status": "discharging"
        }
    
    async def get_all_capabilities(self) -> Dict[str, Any]:
        """Get all capabilities"""
        return {
            "movement_range": await self.get_movement_range_capabilities(),
            "force_limits": await self.get_force_limit_capabilities(),
            "sensor_accuracy": await self.get_sensor_accuracy_capabilities(),
            "energy_status": await self.get_energy_status()
        }
    
    # Utility methods
    
    async def schedule_emergency_reset(self, delay: float):
        """Schedule emergency reset after delay"""
        await asyncio.sleep(delay)
        
        try:
            # Attempt to reset systems
            self.advanced_actuation.return_to_neutral_position()
            self.emergency_stop_active = False
            
            self.logger.info("Emergency reset completed")
            
        except Exception as e:
            self.logger.error(f"Emergency reset failed: {e}")
    
    def update_movement_learning(self, action: ModelAction, success: bool):
        """Update learning data from movement action"""
        if "movement_performance" not in self.learning_data:
            self.learning_data["movement_performance"] = []
        
        performance_data = {
            "action_id": action.action_id,
            "movement_type": action.parameters.get("movement_type"),
            "parameters": action.parameters.get("parameters"),
            "confidence": action.confidence,
            "success": success,
            "timestamp": action.timestamp
        }
        
        self.learning_data["movement_performance"].append(performance_data)
        
        # Keep only recent performance data
        if len(self.learning_data["movement_performance"]) > 1000:
            self.learning_data["movement_performance"].pop(0)
    
    async def start_background_tasks(self):
        """Start background monitoring tasks"""
        self.running = True
        
        # Start body state monitoring
        self.background_tasks.append(
            asyncio.create_task(self.monitor_body_state())
        )
        
        # Start sensory data collection
        self.background_tasks.append(
            asyncio.create_task(self.collect_background_sensory_data())
        )
        
        # Start performance monitoring
        self.background_tasks.append(
            asyncio.create_task(self.monitor_performance())
        )
    
    async def stop_background_tasks(self):
        """Stop background monitoring tasks"""
        self.running = False
        
        for task in self.background_tasks:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        
        self.background_tasks.clear()
    
    async def monitor_body_state(self):
        """Monitor body state in background"""
        while self.running:
            try:
                await self.update_body_state()
                await asyncio.sleep(0.1)  # 10Hz update rate
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Body state monitoring error: {e}")
                await asyncio.sleep(1.0)
    
    async def collect_background_sensory_data(self):
        """Collect sensory data in background"""
        while self.running:
            try:
                # Collect proprioceptive data
                proprioceptive_data = await self.process_proprioceptive_sensory_data({}, "real_time")
                
                # Create feedback
                feedback = SensoryFeedback(
                    feedback_id=f"background_{int(time.time() * 1000)}",
                    sensor_type="proprioceptive",
                    data=proprioceptive_data
                )
                self.sensory_feedback.append(feedback)
                
                # Keep only recent feedback
                if len(self.sensory_feedback) > 100:
                    self.sensory_feedback.pop(0)
                
                await asyncio.sleep(0.05)  # 20Hz sensory update
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Sensory data collection error: {e}")
                await asyncio.sleep(1.0)
    
    async def monitor_performance(self):
        """Monitor system performance"""
        while self.running:
            try:
                # Get performance metrics
                performance = self.advanced_actuation.get_performance_report()
                
                # Update performance metrics
                self.performance_metrics = {
                    "update_rate": performance.get("performance", {}).get("average_update_rate", 0),
                    "loop_time": performance.get("performance", {}).get("average_loop_time", 0),
                    "movement_efficiency": performance.get("movement", {}).get("movement_efficiency", 0),
                    "temperature": performance.get("thermal", {}).get("average_temperature", 37.0)
                }
                
                await asyncio.sleep(1.0)  # 1Hz performance update
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Performance monitoring error: {e}")
                await asyncio.sleep(1.0)
    
    async def run_server(self):
        """Run the MCP server"""
        # Start background tasks
        await self.start_background_tasks()
        
        # Start the hardware system
        await self.hardware_system.start()
        
        try:
            # Run the MCP server
            async with stdio_server() as (read_stream, write_stream):
                await self.server.run(
                    read_stream,
                    write_stream,
                    InitializationOptions(
                        server_name="gemini-robotic-bridge",
                        server_version="1.0.0",
                        capabilities=self.server.get_capabilities(
                            notification_options=None,
                            experimental_capabilities=None
                        )
                    )
                )
        finally:
            # Cleanup
            await self.stop_background_tasks()
            await self.hardware_system.stop()


def create_gemini_mcp_bridge(hardware_system: HardwareIntegratedMotionSystem) -> GeminiMCPBridge:
    """Create Gemini MCP bridge"""
    return GeminiMCPBridge(hardware_system)


# Main execution
async def main():
    """Main execution function"""
    # Create hardware system
    hardware_system = HardwareIntegratedMotionSystem(
        enable_hardware=False  # Start in simulation mode
    )
    
    # Create MCP bridge
    mcp_bridge = create_gemini_mcp_bridge(hardware_system)
    
    # Run the server
    await mcp_bridge.run_server()


if __name__ == "__main__":
    asyncio.run(main())
