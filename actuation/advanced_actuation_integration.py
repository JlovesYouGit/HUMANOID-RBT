#!/usr/bin/env python3
"""
Advanced Actuation Integration System

This module integrates all the advanced actuation systems (voltage routing,
pseudo-muscle system, LiDAR mapping, neck/head actuation, and limb actuation)
with the main hardware system for comprehensive robotic control.
"""

import asyncio
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import time

from actuation.voltage_routing import VoltageRoutingSystem, VoltageSignal, VoltageRoute
from actuation.pseudo_muscle_system import PseudoMuscleSystem
from sensing.lidar_mapping import LiDARMeshMapper, LiDARPointType
from actuation.neck_head_actuation import NeckHeadActuationSystem, NeckMovementType, HeadRotationType
from actuation.limb_actuation import LimbActuationSystem, LimbType, LimbMovementType
from hardware.motor_control import MotorController


@dataclass
class IntegratedActuationState:
    """State of the integrated actuation system"""
    voltage_routing_active: bool = False
    muscle_system_active: bool = False
    lidar_mapping_active: bool = False
    neck_head_active: bool = False
    limb_actuation_active: bool = False
    
    # System performance metrics
    total_force_output: float = 0.0
    total_voltage_consumption: float = 0.0
    total_current_consumption: float = 0.0
    system_temperature: float = 37.0
    
    # Movement tracking
    active_movements: List[str] = None
    movement_completion_rate: float = 0.0
    
    def __post_init__(self):
        if self.active_movements is None:
            self.active_movements = []


class AdvancedActuationSystem:
    """Integrated advanced actuation system"""
    
    def __init__(self, motor_controller: Optional[MotorController] = None, mesh_system=None):
        self.motor_controller = motor_controller
        self.mesh_system = mesh_system
        
        # Initialize subsystems
        self.voltage_routing = VoltageRoutingSystem(motor_controller)
        self.muscle_system = PseudoMuscleSystem()
        self.lidar_mapper = LiDARMeshMapper(mesh_system)
        self.neck_head_system = NeckHeadActuationSystem(self.voltage_routing, self.muscle_system)
        self.limb_system = LimbActuationSystem(self.voltage_routing, self.muscle_system)
        
        # System state
        self.state = IntegratedActuationState()
        
        # Control parameters
        self.update_rate: float = 100.0  # Hz
        self.dt: float = 1.0 / self.update_rate
        self.running: bool = False
        self.update_task: Optional[asyncio.Task] = None
        
        # Performance monitoring
        self.performance_history: List[Dict] = []
        self.max_history_size: int = 1000
        
        # Integration parameters
        self.voltage_to_motor_gain: float = 0.8
        self.muscle_to_voltage_gain: float = 1.2
        self.lidar_to_weight_threshold: float = 0.3
    
    async def start(self):
        """Start the integrated actuation system"""
        print("🚀 Starting Advanced Actuation System...")
        
        self.running = True
        
        # Start update loop
        self.update_task = asyncio.create_task(self._update_loop())
        
        # Activate subsystems
        self.state.voltage_routing_active = True
        self.state.muscle_system_active = True
        self.state.lidar_mapping_active = True
        self.state.neck_head_active = True
        self.state.limb_actuation_active = True
        
        print("✅ Advanced Actuation System started")
    
    async def stop(self):
        """Stop the integrated actuation system"""
        print("🛑 Stopping Advanced Actuation System...")
        
        self.running = False
        
        if self.update_task:
            self.update_task.cancel()
            try:
                await self.update_task
            except asyncio.CancelledError:
                pass
        
        # Emergency stop all movements
        await self.emergency_stop()
        
        print("✅ Advanced Actuation System stopped")
    
    async def _update_loop(self):
        """Main update loop for the integrated system"""
        while self.running:
            start_time = time.time()
            
            # Update all subsystems
            self.voltage_routing.update_actuation(self.dt)
            self.muscle_system.simulate_step()
            self.neck_head_system.update_movement_state(self.dt)
            self.limb_system.update_limb_states(self.dt)
            
            # Update system state
            self._update_system_state()
            
            # Integrate with hardware
            await self._integrate_with_hardware()
            
            # Performance monitoring
            self._update_performance_metrics(time.time() - start_time)
            
            # Sleep to maintain update rate
            await asyncio.sleep(self.dt)
    
    def _update_system_state(self):
        """Update integrated system state"""
        # Get subsystem statuses
        voltage_status = self.voltage_routing.get_actuation_status()
        muscle_status = self.muscle_system.get_system_status()
        lidar_status = self.lidar_mapper.get_system_status()
        neck_status = self.neck_head_system.get_system_status()
        limb_status = self.limb_system.get_system_status()
        
        # Update force output
        self.state.total_force_output = voltage_status.get("total_force_applied", 0.0)
        
        # Update power consumption
        self.state.total_voltage_consumption = sum(
            signal.voltage for signal in self.voltage_routing.voltage_signals
        )
        self.state.total_current_consumption = sum(
            signal.current for signal in self.voltage_routing.voltage_signals
        )
        
        # Update temperature (simplified thermal model)
        power_dissipation = self.state.total_voltage_consumption * self.state.total_current_consumption
        self.state.system_temperature = 37.0 + power_dissipation * 0.1  # Simplified thermal model
        
        # Update active movements
        self.state.active_movements = []
        
        # Check neck movements
        neck_pos = neck_status.get("neck_position", {})
        if neck_pos.get("is_moving", False):
            self.state.active_movements.append("neck_movement")
        
        # Check limb movements
        for limb_name, limb_state in limb_status.get("limb_states", {}).items():
            if limb_state.get("is_moving", False):
                self.state.active_movements.append(f"{limb_name}_movement")
    
    async def _integrate_with_hardware(self):
        """Integrate actuation with hardware motor control"""
        if not self.motor_controller:
            return
        
        # Map voltage signals to motor commands
        for signal in self.voltage_routing.voltage_signals:
            # Find corresponding motor
            motor_id = self._map_signal_to_motor(signal)
            if motor_id and motor_id in self.motor_controller.motors:
                # Convert voltage to motor command
                motor_command = self._voltage_to_motor_command(signal, motor_id)
                
                # Send command to motor
                self.motor_controller.set_motor_command(motor_id, motor_command)
    
    def _map_signal_to_motor(self, signal: VoltageSignal) -> Optional[str]:
        """Map voltage signal to motor ID"""
        # Simple mapping based on target bone
        bone_to_motor_mapping = {
            "skull": "head_motor",
            "cervical_vertebrae": "neck_motor",
            "humerus_right": "right_shoulder_motor",
            "humerus_left": "left_shoulder_motor",
            "radius_right": "right_elbow_motor",
            "radius_left": "left_elbow_motor",
            "femur_right": "right_hip_motor",
            "femur_left": "left_hip_motor",
            "tibia_right": "right_knee_motor",
            "tibia_left": "left_knee_motor"
        }
        
        return bone_to_motor_mapping.get(signal.target_bone)
    
    def _voltage_to_motor_command(self, signal: VoltageSignal, motor_id: str):
        """Convert voltage signal to motor command"""
        from hardware.motor_control import MotorCommand
        
        # Calculate duty cycle from voltage
        duty_cycle = min(1.0, signal.voltage / 5.0)  # Normalize to 5V
        
        # Determine direction from phase
        direction = 1 if np.sin(signal.phase) > 0 else -1
        
        # Calculate current limit
        current_limit = signal.current * 1000  # Convert to mA
        
        # Create motor command
        command = MotorCommand(
            motor_id=motor_id,
            duty_cycle=duty_cycle * self.voltage_to_motor_gain,
            direction=direction,
            brake=False,
            current_limit=current_limit
        )
        
        return command
    
    def _update_performance_metrics(self, loop_time: float):
        """Update performance metrics"""
        metrics = {
            "timestamp": time.time(),
            "loop_time": loop_time,
            "update_rate": 1.0 / loop_time if loop_time > 0 else 0.0,
            "force_output": self.state.total_force_output,
            "voltage_consumption": self.state.total_voltage_consumption,
            "current_consumption": self.state.total_current_consumption,
            "temperature": self.state.system_temperature,
            "active_movements": len(self.state.active_movements)
        }
        
        self.performance_history.append(metrics)
        
        # Limit history size
        if len(self.performance_history) > self.max_history_size:
            self.performance_history.pop(0)
    
    # High-level movement interfaces
    
    async def execute_complex_movement_sequence(self, sequence: List[Dict]) -> bool:
        """Execute complex movement sequence involving all systems"""
        tasks = []
        
        for movement in sequence:
            movement_type = movement.get("type")
            parameters = movement.get("parameters", {})
            delay = movement.get("delay", 0.0)
            
            # Wait for delay
            if delay > 0:
                await asyncio.sleep(delay)
            
            # Route to appropriate subsystem
            if movement_type == "neck":
                task = self._execute_neck_movement(parameters)
            elif movement_type == "head":
                task = self._execute_head_movement(parameters)
            elif movement_type == "limb":
                task = self._execute_limb_movement(parameters)
            elif movement_type == "gesture":
                task = self._execute_gesture(parameters)
            elif movement_type == "full_body":
                task = self._execute_full_body_movement(parameters)
            else:
                continue
            
            if task:
                tasks.append(task)
        
        # Execute all tasks
        if tasks:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            return all(isinstance(result, bool) and result for result in results)
        
        return True
    
    async def _execute_neck_movement(self, parameters: Dict) -> bool:
        """Execute neck movement"""
        movement_str = parameters.get("movement", "flexion")
        angle = parameters.get("angle", 30.0)
        duration = parameters.get("duration", 1.0)
        
        try:
            movement_type = NeckMovementType(movement_str)
            return await self.neck_head_system.execute_neck_movement(movement_type, angle, duration)
        except ValueError:
            return False
    
    async def _execute_head_movement(self, parameters: Dict) -> bool:
        """Execute head rotation"""
        rotation_str = parameters.get("rotation", "nod")
        angle = parameters.get("angle", 20.0)
        duration = parameters.get("duration", 0.8)
        
        try:
            rotation_type = HeadRotationType(rotation_str)
            return await self.neck_head_system.execute_head_rotation(rotation_type, angle, duration)
        except ValueError:
            return False
    
    async def _execute_limb_movement(self, parameters: Dict) -> bool:
        """Execute limb movement"""
        limb_str = parameters.get("limb", "right_arm")
        movement_str = parameters.get("movement", "flexion")
        angle = parameters.get("angle", 45.0)
        duration = parameters.get("duration", 1.0)
        
        try:
            limb_type = LimbType(limb_str)
            movement_type = LimbMovementType(movement_str)
            return await self.limb_system.execute_limb_movement(limb_type, movement_type, angle, duration)
        except ValueError:
            return False
    
    async def _execute_gesture(self, parameters: Dict) -> bool:
        """Execute predefined gesture"""
        gesture_name = parameters.get("name", "wave_right")
        return self.limb_system.execute_gesture(gesture_name)
    
    async def _execute_full_body_movement(self, parameters: Dict) -> bool:
        """Execute full body movement"""
        # This would coordinate multiple subsystems
        # For now, implement a simple standing-to-sitting movement
        
        tasks = [
            self.limb_system.execute_limb_movement(LimbType.RIGHT_LEG, LimbMovementType.FLEXION, 90.0, 1.5),
            self.limb_system.execute_limb_movement(LimbType.LEFT_LEG, LimbMovementType.FLEXION, 90.0, 1.5),
            self.neck_head_system.execute_neck_movement(NeckMovementType.FLEXION, 20.0, 1.0)
        ]
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        return all(isinstance(result, bool) and result for result in results)
    
    # Sensory integration
    
    def process_sensory_input(self, sensory_data: Dict[str, float]) -> bool:
        """Process sensory input and generate appropriate responses"""
        # Generate voltage signals from sensory data
        voltage_signals = self.voltage_routing.process_sensory_input(sensory_data)
        
        # Route voltage signals
        for signal in voltage_signals:
            self.voltage_routing.route_voltage_signal(signal)
        
        return True
    
    def add_lidar_data(self, points: List[np.ndarray], intensities: List[float],
                      confidences: List[float]) -> bool:
        """Add LiDAR data for mesh mapping"""
        # Determine point types (simplified)
        point_types = []
        for intensity in intensities:
            if intensity > 0.8:
                point_types.append(LiDARPointType.REFLECTIVE)
            elif intensity > 0.5:
                point_types.append(LiDARPointType.SURFACE)
            else:
                point_types.append(LiDARPointType.EDGE)
        
        # Add to LiDAR mapper
        return self.lidar_mapper.add_lidar_points(points, intensities, confidences, point_types)
    
    # Control and monitoring
    
    async def emergency_stop(self):
        """Emergency stop all movements"""
        print("🚨 EMERGENCY STOP ACTIVATED")
        
        # Stop all voltage signals
        self.voltage_routing.voltage_signals.clear()
        
        # Relax all muscles
        for group_name in self.muscle_system.muscle_groups.keys():
            self.muscle_system.apply_muscle_relaxation(group_name, 1.0)
        
        # Return neck to neutral
        self.neck_head_system.return_to_neutral()
        
        # Stop hardware motors
        if self.motor_controller:
            self.motor_controller.emergency_stop_all()
        
        # Clear active movements
        self.state.active_movements.clear()
    
    def return_to_neutral_position(self) -> bool:
        """Return all limbs to neutral position"""
        # Return neck to neutral
        self.neck_head_system.return_to_neutral()
        
        # Return limbs to neutral (simplified)
        for limb_type in LimbType:
            limb_state = self.limb_system.get_limb_status(limb_type)
            for movement_key in limb_state["current_angles"]:
                target_angle = 0.0
                asyncio.create_task(
                    self.limb_system.execute_limb_movement(
                        limb_type, 
                        LimbMovementType.FLEXION, 
                        target_angle, 
                        1.0
                    )
                )
        
        return True
    
    def get_system_status(self) -> Dict:
        """Get comprehensive system status"""
        return {
            "integrated_state": {
                "voltage_routing_active": self.state.voltage_routing_active,
                "muscle_system_active": self.state.muscle_system_active,
                "lidar_mapping_active": self.state.lidar_mapping_active,
                "neck_head_active": self.state.neck_head_active,
                "limb_actuation_active": self.state.limb_actuation_active,
                "total_force_output": self.state.total_force_output,
                "total_voltage_consumption": self.state.total_voltage_consumption,
                "total_current_consumption": self.state.total_current_consumption,
                "system_temperature": self.state.system_temperature,
                "active_movements": self.state.active_movements.copy()
            },
            "subsystem_statuses": {
                "voltage_routing": self.voltage_routing.get_actuation_status(),
                "muscle_system": self.muscle_system.get_system_status(),
                "lidar_mapping": self.lidar_mapper.get_system_status(),
                "neck_head": self.neck_head_system.get_system_status(),
                "limb_actuation": self.limb_system.get_system_status()
            },
            "performance_metrics": {
                "current_update_rate": self.performance_history[-1]["update_rate"] if self.performance_history else 0.0,
                "average_loop_time": np.mean([m["loop_time"] for m in self.performance_history[-100:]]),
                "peak_force_output": max([m["force_output"] for m in self.performance_history[-100:]] + [0.0]),
                "peak_temperature": max([m["temperature"] for m in self.performance_history[-100:]] + [37.0])
            },
            "hardware_integration": {
                "motor_controller_available": self.motor_controller is not None,
                "motors_configured": len(self.motor_controller.motors) if self.motor_controller else 0,
                "mesh_system_available": self.mesh_system is not None
            }
        }
    
    def get_performance_report(self) -> Dict:
        """Get detailed performance report"""
        if not self.performance_history:
            return {"error": "No performance data available"}
        
        recent_metrics = self.performance_history[-100:]  # Last 100 samples
        
        return {
            "summary": {
                "total_samples": len(self.performance_history),
                "recent_samples": len(recent_metrics),
                "time_range": {
                    "start": self.performance_history[0]["timestamp"],
                    "end": self.performance_history[-1]["timestamp"]
                }
            },
            "performance": {
                "average_update_rate": np.mean([m["update_rate"] for m in recent_metrics]),
                "min_update_rate": np.min([m["update_rate"] for m in recent_metrics]),
                "max_update_rate": np.max([m["update_rate"] for m in recent_metrics]),
                "average_loop_time": np.mean([m["loop_time"] for m in recent_metrics]),
                "max_loop_time": np.max([m["loop_time"] for m in recent_metrics])
            },
            "power_consumption": {
                "average_voltage": np.mean([m["voltage_consumption"] for m in recent_metrics]),
                "average_current": np.mean([m["current_consumption"] for m in recent_metrics]),
                "peak_power": np.max([m["voltage_consumption"] * m["current_consumption"] for m in recent_metrics])
            },
            "thermal": {
                "average_temperature": np.mean([m["temperature"] for m in recent_metrics]),
                "max_temperature": np.max([m["temperature"] for m in recent_metrics]),
                "temperature_range": np.max([m["temperature"] for m in recent_metrics]) - np.min([m["temperature"] for m in recent_metrics])
            },
            "movement": {
                "average_active_movements": np.mean([m["active_movements"] for m in recent_metrics]),
                "max_concurrent_movements": np.max([m["active_movements"] for m in recent_metrics]),
                "movement_efficiency": np.mean([m["force_output"] / (m["voltage_consumption"] + 0.001) for m in recent_metrics])
            }
        }


def create_advanced_actuation_system(motor_controller: Optional[MotorController] = None,
                                   mesh_system=None) -> AdvancedActuationSystem:
    """Create integrated advanced actuation system"""
    return AdvancedActuationSystem(motor_controller, mesh_system)
