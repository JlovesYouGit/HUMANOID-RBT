"""
Pseudo-Model Actuation Logic

This module provides:
- Pseudo-model actuation for realistic movement
- Voltage-based sensory routing with bone rig locations
- NM force application and maintenance
- Gel-based muscle physics integration
- Head rotation and neck movement logic
- Arm and leg lower area actuation
"""

import numpy as np
import asyncio
from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
import time
import math
from scipy.spatial.transform import Rotation
from biomechanics.muscle_gel_system import MuscleGelSystem, MuscleState, LiDARPoint


class ActuationMode(Enum):
    PRECISE = "precise"
    SMOOTH = "smooth"
    NATURAL = "natural"
    RESPONSIVE = "responsive"


class BodyRegion(Enum):
    HEAD = "head"
    NECK = "neck"
    SHOULDERS = "shoulders"
    ARMS = "arms"
    HANDS = "hands"
    TORSO = "torso"
    HIPS = "hips"
    LEGS = "legs"
    FEET = "feet"


@dataclass
class ActuationCommand:
    """Pseudo-actuation command"""
    region: BodyRegion
    action: str
    voltage: float
    duration: float
    force_magnitude: float
    precision_level: float  # 0-1
    nm_force_applied: float = 0.0
    hold_time: float = 0.0
    release_factor: float = 0.0


@dataclass
class BoneRigLocation:
    """Bone rig location for force application"""
    bone_name: str
    position: np.ndarray
    orientation: np.ndarray
    connected_muscles: List[str]
    weight_distribution: Dict[str, float]
    force_application_point: np.ndarray


@dataclass
class SensoryVoltageRoute:
    """Voltage route from sensory input to bone rig"""
    sensory_input: str
    target_bones: List[str]
    voltage_map: Dict[str, float]
    activation_sequence: List[str]
    timing_offsets: Dict[str, float]


class PseudoActuationSystem:
    """Advanced pseudo-model actuation system"""
    
    def __init__(self, muscle_gel_system: MuscleGelSystem):
        self.muscle_gel_system = muscle_gel_system
        
        # Actuation parameters
        self.actuation_mode = ActuationMode.NATURAL
        self.voltage_precision: float = 0.1  # Volts
        self.force_precision: float = 0.01  # Newtons
        self.nm_force_scale: float = 1e-9  # Nanometer scale
        
        # Bone rig locations
        self.bone_rigs: Dict[str, BoneRigLocation] = {}
        
        # Sensory voltage routing
        self.voltage_routes: Dict[str, SensoryVoltageRoute] = {}
        
        # Actuation state
        self.active_commands: Dict[str, ActuationCommand] = {}
        self.holding_forces: Dict[str, float] = {}
        self.releasing_forces: Dict[str, float] = {}
        
        # Head and neck specific parameters
        self.head_rotation_limits: Dict[str, Tuple[float, float]] = {
            "flexion": (-45, 45),      # degrees
            "extension": (-30, 30),
            "rotation": (-80, 80),
            "lateral_flexion": (-40, 40)
        }
        
        self.neck_stiffness: float = 0.8
        self.head_inertia: float = 1.2  # kg·m²
        
        # Initialize system
        self._initialize_bone_rigs()
        self._initialize_voltage_routes()
        self._initialize_actuation_patterns()
        
        print("✅ Pseudo-Model Actuation System initialized")
    
    def _initialize_bone_rigs(self):
        """Initialize bone rig locations for force application"""
        # Major bone rig locations with anatomical accuracy
        bone_configs = [
            # Head and neck
            {
                "name": "skull",
                "position": np.array([0.0, 1.7, 0.0]),
                "orientation": np.array([0.0, 0.0, 1.0]),
                "muscles": ["sternocleidomastoid", "splenius_capitis"],
                "weights": {"sternocleidomastoid": 0.6, "splenius_capitis": 0.4}
            },
            {
                "name": "cervical_1",
                "position": np.array([0.0, 1.65, 0.0]),
                "orientation": np.array([0.0, 0.0, 1.0]),
                "muscles": ["sternocleidomastoid", "trapezius"],
                "weights": {"sternocleidomastoid": 0.5, "trapezius": 0.5}
            },
            {
                "name": "cervical_7",
                "position": np.array([0.0, 1.45, 0.0]),
                "orientation": np.array([0.0, 0.0, 1.0]),
                "muscles": ["trapezius", "splenius_capitis"],
                "weights": {"trapezius": 0.7, "splenius_capitis": 0.3}
            },
            
            # Shoulders and arms
            {
                "name": "clavicle",
                "position": np.array([0.15, 1.4, 0.0]),
                "orientation": np.array([1.0, 0.0, 0.0]),
                "muscles": ["deltoid_anterior", "trapezius"],
                "weights": {"deltoid_anterior": 0.6, "trapezius": 0.4}
            },
            {
                "name": "scapula",
                "position": np.array([0.12, 1.35, 0.1]),
                "orientation": np.array([0.8, 0.2, 0.0]),
                "muscles": ["deltoid_middle", "deltoid_posterior", "trapezius"],
                "weights": {"deltoid_middle": 0.4, "deltoid_posterior": 0.3, "trapezius": 0.3}
            },
            {
                "name": "humerus",
                "position": np.array([0.3, 1.2, 0.0]),
                "orientation": np.array([1.0, 0.0, 0.0]),
                "muscles": ["deltoid_anterior", "biceps_brachii", "triceps_brachii"],
                "weights": {"deltoid_anterior": 0.3, "biceps_brachii": 0.4, "triceps_brachii": 0.3}
            },
            {
                "name": "radius",
                "position": np.array([0.35, 1.0, 0.0]),
                "orientation": np.array([1.0, 0.0, 0.0]),
                "muscles": ["biceps_brachii"],
                "weights": {"biceps_brachii": 1.0}
            },
            {
                "name": "ulna",
                "position": np.array([0.35, 1.0, -0.05]),
                "orientation": np.array([1.0, 0.0, 0.0]),
                "muscles": ["triceps_brachii"],
                "weights": {"triceps_brachii": 1.0}
            },
            
            # Lower body
            {
                "name": "pelvis",
                "position": np.array([0.0, 1.0, 0.0]),
                "orientation": np.array([0.0, 0.0, 1.0]),
                "muscles": ["gluteus_maximus", "quadriceps_femoris"],
                "weights": {"gluteus_maximus": 0.5, "quadriceps_femoris": 0.5}
            },
            {
                "name": "femur",
                "position": np.array([0.1, 0.6, 0.0]),
                "orientation": np.array([0.0, -1.0, 0.0]),
                "muscles": ["quadriceps_femoris", "hamstrings"],
                "weights": {"quadriceps_femoris": 0.6, "hamstrings": 0.4}
            },
            {
                "name": "tibia",
                "position": np.array([0.1, 0.3, 0.0]),
                "orientation": np.array([0.0, -1.0, 0.0]),
                "muscles": ["quadriceps_femoris", "gastrocnemius"],
                "weights": {"quadriceps_femoris": 0.5, "gastrocnemius": 0.5}
            },
            {
                "name": "calcaneus",
                "position": np.array([0.1, 0.05, 0.0]),
                "orientation": np.array([0.0, 0.0, 1.0]),
                "muscles": ["gastrocnemius"],
                "weights": {"gastrocnemius": 1.0}
            }
        ]
        
        for config in bone_configs:
            bone_rig = BoneRigLocation(
                bone_name=config["name"],
                position=config["position"],
                orientation=config["orientation"],
                connected_muscles=config["muscles"],
                weight_distribution=config["weights"],
                force_application_point=config["position"]
            )
            
            self.bone_rigs[config["name"]] = bone_rig
        
        print(f"✅ Initialized {len(self.bone_rigs)} bone rig locations")
    
    def _initialize_voltage_routes(self):
        """Initialize sensory voltage routing to bone rigs"""
        route_configs = [
            # Head and neck movements
            {
                "input": "head_nod",
                "bones": ["skull", "cervical_1"],
                "voltages": {"sternocleidomastoid": 3.0, "splenius_capitis": 2.0},
                "sequence": ["sternocleidomastoid", "splenius_capitis"],
                "offsets": {"sternocleidomastoid": 0.0, "splenius_capitis": 0.05}
            },
            {
                "input": "head_shake",
                "bones": ["cervical_1", "cervical_7"],
                "voltages": {"sternocleidomastoid": 2.5, "trapezius": 1.5},
                "sequence": ["trapezius", "sternocleidomastoid"],
                "offsets": {"trapezius": 0.0, "sternocleidomastoid": 0.03}
            },
            {
                "input": "head_tilt",
                "bones": ["cervical_7"],
                "voltages": {"splenius_capitis": 2.0, "trapezius": 1.0},
                "sequence": ["splenius_capitis", "trapezius"],
                "offsets": {"splenius_capitis": 0.0, "trapezius": 0.02}
            },
            
            # Arm movements
            {
                "input": "arm_raise",
                "bones": ["clavicle", "scapula", "humerus"],
                "voltages": {"deltoid_anterior": 4.0, "deltoid_middle": 3.0, "trapezius": 2.0},
                "sequence": ["trapezius", "deltoid_anterior", "deltoid_middle"],
                "offsets": {"trapezius": 0.0, "deltoid_anterior": 0.02, "deltoid_middle": 0.04}
            },
            {
                "input": "arm_extend",
                "bones": ["humerus", "radius"],
                "voltages": {"triceps_brachii": 3.5, "deltoid_posterior": 2.0},
                "sequence": ["deltoid_posterior", "triceps_brachii"],
                "offsets": {"deltoid_posterior": 0.0, "triceps_brachii": 0.03}
            },
            {
                "input": "arm_flex",
                "bones": ["humerus", "radius"],
                "voltages": {"biceps_brachii": 4.0, "deltoid_anterior": 2.0},
                "sequence": ["deltoid_anterior", "biceps_brachii"],
                "offsets": {"deltoid_anterior": 0.0, "biceps_brachii": 0.02}
            },
            
            # Leg movements
            {
                "input": "leg_extend",
                "bones": ["pelvis", "femur", "tibia"],
                "voltages": {"quadriceps_femoris": 4.5, "gluteus_maximus": 3.0},
                "sequence": ["gluteus_maximus", "quadriceps_femoris"],
                "offsets": {"gluteus_maximus": 0.0, "quadriceps_femoris": 0.05}
            },
            {
                "input": "leg_flex",
                "bones": ["pelvis", "femur", "tibia"],
                "voltages": {"hamstrings": 4.0, "gastrocnemius": 2.0},
                "sequence": ["hamstrings", "gastrocnemius"],
                "offsets": {"hamstrings": 0.0, "gastrocnemius": 0.03}
            },
            {
                "input": "leg_push",
                "bones": ["tibia", "calcaneus"],
                "voltages": {"gastrocnemius": 3.5, "quadriceps_femoris": 2.0},
                "sequence": ["quadriceps_femoris", "gastrocnemius"],
                "offsets": {"quadriceps_femoris": 0.0, "gastrocnemius": 0.02}
            }
        ]
        
        for config in route_configs:
            route = SensoryVoltageRoute(
                sensory_input=config["input"],
                target_bones=config["bones"],
                voltage_map=config["voltages"],
                activation_sequence=config["sequence"],
                timing_offsets=config["offsets"]
            )
            
            self.voltage_routes[config["input"]] = route
        
        print(f"✅ Initialized {len(self.voltage_routes)} voltage routes")
    
    def _initialize_actuation_patterns(self):
        """Initialize predefined actuation patterns"""
        # These patterns define natural movement sequences
        self.actuation_patterns = {
            "natural_walk": [
                {"input": "leg_push", "voltage": 3.0, "duration": 0.3},
                {"input": "leg_extend", "voltage": 2.5, "duration": 0.4},
                {"input": "arm_raise", "voltage": 1.5, "duration": 0.2},
                {"input": "arm_flex", "voltage": 1.0, "duration": 0.3},
            ],
            "reach_grasp": [
                {"input": "arm_raise", "voltage": 4.0, "duration": 0.5},
                {"input": "arm_extend", "voltage": 3.0, "duration": 0.4},
                {"input": "arm_flex", "voltage": 2.0, "duration": 0.3},
            ],
            "head_look": [
                {"input": "head_nod", "voltage": 2.0, "duration": 0.2},
                {"input": "head_shake", "voltage": 1.5, "duration": 0.3},
                {"input": "head_tilt", "voltage": 1.0, "duration": 0.2},
            ],
            "balance_adjust": [
                {"input": "neck_stabilize", "voltage": 2.5, "duration": 0.1},
                {"input": "leg_extend", "voltage": 2.0, "duration": 0.2},
                {"input": "arm_raise", "voltage": 1.5, "duration": 0.15},
            ]
        }
    
    def execute_actuation_command(self, command: ActuationCommand) -> bool:
        """Execute pseudo-actuation command"""
        try:
            # Convert command to sensory voltage routes
            sensory_input = self._command_to_sensory_input(command)
            
            if sensory_input in self.voltage_routes:
                route = self.voltage_routes[sensory_input]
                
                # Apply voltages with timing
                self._apply_voltage_sequence(route, command)
                
                # Store active command
                self.active_commands[command.region.value + "_" + command.action] = command
                
                return True
            else:
                print(f"❌ No voltage route found for {sensory_input}")
                return False
                
        except Exception as e:
            print(f"❌ Error executing actuation command: {e}")
            return False
    
    def _command_to_sensory_input(self, command: ActuationCommand) -> str:
        """Convert actuation command to sensory input"""
        mapping = {
            (BodyRegion.HEAD, "nod"): "head_nod",
            (BodyRegion.HEAD, "shake"): "head_shake",
            (BodyRegion.HEAD, "tilt"): "head_tilt",
            (BodyRegion.NECK, "flex"): "head_nod",
            (BodyRegion.NECK, "extend"): "head_tilt",
            (BodyRegion.NECK, "rotate"): "head_shake",
            (BodyRegion.ARMS, "raise"): "arm_raise",
            (BodyRegion.ARMS, "extend"): "arm_extend",
            (BodyRegion.ARMS, "flex"): "arm_flex",
            (BodyRegion.LEGS, "extend"): "leg_extend",
            (BodyRegion.LEGS, "flex"): "leg_flex",
            (BodyRegion.LEGS, "push"): "leg_push",
        }
        
        key = (command.region, command.action)
        return mapping.get(key, "balance_adjust")
    
    def _apply_voltage_sequence(self, route: SensoryVoltageRoute, command: ActuationCommand):
        """Apply voltage sequence to muscles with timing"""
        for muscle_name in route.activation_sequence:
            # Get voltage with timing offset
            base_voltage = route.voltage_map.get(muscle_name, 0.0)
            timing_offset = route.timing_offsets.get(muscle_name, 0.0)
            
            # Apply precision scaling
            precise_voltage = base_voltage * command.precision_level
            
            # Apply to muscle gel system
            self.muscle_gel_system.apply_sensory_voltage(muscle_name, precise_voltage)
            
            # Calculate NM force
            nm_force = self._calculate_nm_force(precise_voltage, command.force_magnitude)
            
            # Apply NM force with hold and release logic
            self._apply_nm_force_with_timing(
                muscle_name, nm_force, command, timing_offset
            )
    
    def _calculate_nm_force(self, voltage: float, force_magnitude: float) -> float:
        """Calculate nanometer-scale force"""
        # Convert voltage to force with NM scaling
        voltage_to_force = voltage * 10.0  # N/V conversion
        nm_force = voltage_to_force * force_magnitude * self.nm_force_scale
        
        return nm_force
    
    def _apply_nm_force_with_timing(self, muscle_name: str, nm_force: float, 
                                  command: ActuationCommand, timing_offset: float):
        """Apply NM force with hold and release logic"""
        # Start with initial force
        initial_force = nm_force
        
        # Hold force with slight variations
        if command.hold_time > 0:
            hold_force = initial_force * 0.9  # Slight reduction for hold
            self.holding_forces[muscle_name] = hold_force
        else:
            self.holding_forces[muscle_name] = initial_force
        
        # Release force gradually
        if command.release_factor > 0:
            release_force = initial_force * (1.0 - command.release_factor)
            self.releasing_forces[muscle_name] = release_force
        else:
            self.releasing_forces[muscle_name] = initial_force * 0.1  # Default slight release
        
        # Apply to muscle
        if muscle_name in self.muscle_gel_system.muscle_fibers:
            muscle = self.muscle_gel_system.muscle_fibers[muscle_name]
            muscle.nm_force = initial_force
    
    def execute_head_rotation(self, rotation_type: str, angle_degrees: float, 
                            precision: float = 0.8) -> bool:
        """Execute precise head rotation with bone rig control"""
        try:
            # Check rotation limits
            if rotation_type in self.head_rotation_limits:
                min_angle, max_angle = self.head_rotation_limits[rotation_type]
                angle_degrees = np.clip(angle_degrees, min_angle, max_angle)
            
            # Create actuation command for head rotation
            if rotation_type == "flexion":
                command = ActuationCommand(
                    region=BodyRegion.HEAD,
                    action="nod",
                    voltage=2.0 + abs(angle_degrees) / 45.0,
                    duration=0.3,
                    force_magnitude=1.0,
                    precision_level=precision,
                    hold_time=0.1,
                    release_factor=0.2
                )
            elif rotation_type == "rotation":
                command = ActuationCommand(
                    region=BodyRegion.HEAD,
                    action="shake",
                    voltage=2.0 + abs(angle_degrees) / 80.0,
                    duration=0.4,
                    force_magnitude=1.0,
                    precision_level=precision,
                    hold_time=0.15,
                    release_factor=0.3
                )
            else:  # lateral_flexion
                command = ActuationCommand(
                    region=BodyRegion.HEAD,
                    action="tilt",
                    voltage=2.0 + abs(angle_degrees) / 40.0,
                    duration=0.35,
                    force_magnitude=1.0,
                    precision_level=precision,
                    hold_time=0.12,
                    release_factor=0.25
                )
            
            # Apply neck stiffness compensation
            command.force_magnitude *= self.neck_stiffness
            
            # Execute with bone rig precision
            success = self.execute_actuation_command(command)
            
            if success:
                print(f"🔄 Head {rotation_type}: {angle_degrees:.1f}° (precision: {precision:.2f})")
            
            return success
            
        except Exception as e:
            print(f"❌ Error executing head rotation: {e}")
            return False
    
    def execute_arm_actuation(self, arm_side: str, action: str, 
                           force_level: float, precision: float = 0.9) -> bool:
        """Execute arm actuation with lower area muscle control"""
        try:
            # Map arm side to bone rig
            if arm_side == "right":
                bone_prefix = "right_"
            else:
                bone_prefix = "left_"
            
            # Create actuation command
            command = ActuationCommand(
                region=BodyRegion.ARMS,
                action=action,
                voltage=3.0 + force_level * 2.0,
                duration=0.4,
                force_magnitude=force_level,
                precision_level=precision,
                hold_time=0.2,
                release_factor=0.15
            )
            
            # Execute with muscle-specific control
            success = self.execute_actuation_command(command)
            
            if success:
                print(f"💪 {arm_side.capitalize()} arm {action}: force {force_level:.2f}")
            
            return success
            
        except Exception as e:
            print(f"❌ Error executing arm actuation: {e}")
            return False
    
    def execute_leg_actuation(self, leg_side: str, action: str, 
                           force_level: float, precision: float = 0.85) -> bool:
        """Execute leg actuation with lower area muscle control"""
        try:
            # Map leg side to bone rig
            if leg_side == "right":
                bone_prefix = "right_"
            else:
                bone_prefix = "left_"
            
            # Create actuation command with higher force for legs
            command = ActuationCommand(
                region=BodyRegion.LEGS,
                action=action,
                voltage=4.0 + force_level * 2.5,
                duration=0.5,
                force_magnitude=force_level * 1.2,  # Legs need more force
                precision_level=precision,
                hold_time=0.25,
                release_factor=0.2
            )
            
            # Execute with muscle-specific control
            success = self.execute_actuation_command(command)
            
            if success:
                print(f🦵 {leg_side.capitalize()} leg {action}: force {force_level:.2f}")
            
            return success
            
        except Exception as e:
            print(f"❌ Error executing leg actuation: {e}")
            return False
    
    def execute_pattern(self, pattern_name: str, intensity: float = 1.0) -> bool:
        """Execute predefined actuation pattern"""
        try:
            if pattern_name not in self.actuation_patterns:
                print(f"❌ Pattern {pattern_name} not found")
                return False
            
            pattern = self.actuation_patterns[pattern_name]
            
            # Execute pattern steps
            for step in pattern:
                sensory_input = step["input"]
                voltage = step["voltage"] * intensity
                duration = step["duration"]
                
                # Apply to muscle gel system
                self.muscle_gel_system.apply_sensory_voltage(sensory_input, voltage)
                
                print(f"🎭 Pattern step: {sensory_input} at {voltage:.2f}V for {duration:.2f}s")
                
                # Wait for duration (in real implementation, would be async)
                time.sleep(0.01)  # Minimal sleep for demo
            
            print(f"✅ Pattern {pattern_name} executed with intensity {intensity:.2f}")
            return True
            
        except Exception as e:
            print(f"❌ Error executing pattern {pattern_name}: {e}")
            return False
    
    def update_actuation_state(self, dt: float):
        """Update actuation state with force maintenance"""
        # Update holding forces
        for muscle_name, force in self.holding_forces.items():
            if muscle_name in self.muscle_gel_system.muscle_fibers:
                muscle = self.muscle_gel_system.muscle_fibers[muscle_name]
                
                # Apply slight variations to holding force
                variation = math.sin(time.time() * 5.0) * 0.05  # 5Hz variation
                adjusted_force = force * (1.0 + variation)
                
                muscle.nm_force = adjusted_force
        
        # Update releasing forces
        for muscle_name, force in self.releasing_forces.items():
            if muscle_name in self.muscle_gel_system.muscle_fibers:
                muscle = self.muscle_gel_system.muscle_fibers[muscle_name]
                
                # Gradual release
                release_rate = 0.95  # 5% reduction per update
                current_force = muscle.nm_force
                new_force = current_force * release_rate
                
                muscle.nm_force = max(force * 0.1, new_force)  # Minimum 10% of release force
        
        # Clean up completed commands
        completed_commands = []
        for command_id, command in self.active_commands.items():
            command.duration -= dt
            if command.duration <= 0:
                completed_commands.append(command_id)
        
        for command_id in completed_commands:
            del self.active_commands[command_id]
    
    def get_actuation_status(self) -> Dict:
        """Get current actuation system status"""
        return {
            "active_commands": len(self.active_commands),
            "holding_forces": len(self.holding_forces),
            "releasing_forces": len(self.releasing_forces),
            "bone_rigs": len(self.bone_rigs),
            "voltage_routes": len(self.voltage_routes),
            "actuation_mode": self.actuation_mode.value,
            "nm_force_scale": self.nm_force_scale,
            "neck_stiffness": self.neck_stiffness
        }


class ActuationLoop:
    """Async loop for pseudo-actuation updates"""
    
    def __init__(self, actuation_system: PseudoActuationSystem, update_rate: float = 500.0):
        self.actuation_system = actuation_system
        self.update_rate = update_rate
        self.dt = 1.0 / update_rate
        self.running = False
        self.task = None
    
    async def start(self):
        """Start actuation update loop"""
        self.running = True
        self.task = asyncio.create_task(self._actuation_loop())
    
    async def stop(self):
        """Stop actuation update loop"""
        self.running = False
        if self.task:
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass
    
    async def _actuation_loop(self):
        """Main actuation update loop"""
        while self.running:
            try:
                # Update actuation state
                self.actuation_system.update_actuation_state(self.dt)
                
                # Sleep for update rate
                await asyncio.sleep(self.dt)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"❌ Error in actuation loop: {e}")
                await asyncio.sleep(0.002)
