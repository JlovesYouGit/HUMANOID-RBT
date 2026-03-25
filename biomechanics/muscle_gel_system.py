"""
Muscle Gel Physics System

This module provides:
- Gel-based muscle simulation with water-like physics
- Voltage-based sensory routing to bone rig locations
- NM (nanometer) force application and maintenance
- Pseudo-model actuation logic
- LiDAR-based weight mapping to mesh
- Realistic biomechanical constraints
"""

import numpy as np
import asyncio
from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
import time
import math
from scipy.spatial.distance import cdist
from scipy.interpolate import interp1d
from models.joint_system import HumanBodySystem, MovementType
from models.mesh_system import BodyMesh, MeshBodyPart


class MuscleType(Enum):
    SKELETAL = "skeletal"
    SMOOTH = "smooth"
    CARDIAC = "cardiac"
    GEL = "gel"


class MuscleState(Enum):
    RELAXED = "relaxed"
    CONTRACTING = "contracting"
    HOLDING = "holding"
    RELEASING = "releasing"


@dataclass
class GelProperties:
    """Gel-like muscle properties"""
    viscosity: float = 0.8  # Water-like viscosity (0-1)
    elasticity: float = 0.6  # Elastic modulus
    density: float = 1000.0  # kg/m³ (water density)
    surface_tension: float = 0.072  # N/m (water surface tension)
    flow_rate: float = 0.5  # Flow rate coefficient
    damping: float = 0.3  # Damping coefficient
    thermal_conductivity: float = 0.6  # W/(m·K)


@dataclass
class MuscleFiber:
    """Individual muscle fiber with gel properties"""
    fiber_id: str
    bone_attachment_start: str  # Bone rig location
    bone_attachment_end: str    # Bone rig location
    muscle_type: MuscleType
    gel_properties: GelProperties
    current_length: float
    rest_length: float
    max_force: float  # Newtons
    current_force: float = 0.0
    activation_level: float = 0.0  # 0-1
    state: MuscleState = MuscleState.RELAXED
    voltage_input: float = 0.0
    nm_force: float = 0.0  # Nanometer-scale force
    temperature: float = 37.0  # Body temperature


@dataclass
class LiDARPoint:
    """LiDAR point with weight mapping"""
    position: np.ndarray
    intensity: float
    distance: float
    weight_value: float = 0.0
    mesh_vertex_index: int = -1
    timestamp: float = 0.0


@dataclass
class BiomechanicalState:
    """Current biomechanical state"""
    total_muscle_force: float
    center_of_mass: np.ndarray
    total_weight: float
    muscle_activation_pattern: Dict[str, float]
    gel_flow_velocity: np.ndarray
    thermal_state: float
    timestamp: float


class MuscleGelSystem:
    """Advanced muscle gel physics system"""
    
    def __init__(self, body_system: HumanBodySystem, body_mesh: BodyMesh):
        self.body_system = body_system
        self.body_mesh = body_mesh
        
        # Muscle fibers
        self.muscle_fibers: Dict[str, MuscleFiber] = {}
        
        # Gel physics parameters
        self.gel_properties = GelProperties()
        self.water_density = 1000.0  # kg/m³
        self.nm_force_scale = 1e-9  # Nanometer force scale
        
        # Voltage routing
        self.voltage_routes: Dict[str, List[str]] = {}  # sensory -> muscles
        self.sensory_inputs: Dict[str, float] = {}
        
        # LiDAR integration
        self.lidar_points: List[LiDARPoint] = []
        self.mesh_weights: Dict[int, float] = {}  # vertex -> weight
        self.weight_distribution: Dict[str, float] = {}  # body part -> weight
        
        # Biomechanical state
        self.current_state: Optional[BiomechanicalState] = None
        self.state_history: List[BiomechanicalState] = []
        
        # Physics simulation
        self.dt: float = 0.001  # 1ms time step
        self.gravity: np.ndarray = np.array([0.0, -9.81, 0.0])
        self.air_resistance: float = 0.1
        
        # Initialize system
        self._initialize_muscle_fibers()
        self._initialize_voltage_routes()
        self._initialize_lidar_system()
        
        print("✅ Muscle Gel Physics System initialized")
    
    def _initialize_muscle_fibers(self):
        """Initialize muscle fibers with bone attachments"""
        # Major muscle groups with bone attachments
        muscle_configs = [
            # Arm muscles
            {
                "id": "deltoid_anterior",
                "start_bone": "clavicle",
                "end_bone": "humerus",
                "type": MuscleType.GEL,
                "max_force": 500.0,
                "rest_length": 0.15
            },
            {
                "id": "deltoid_middle",
                "start_bone": "scapula",
                "end_bone": "humerus",
                "type": MuscleType.GEL,
                "max_force": 600.0,
                "rest_length": 0.12
            },
            {
                "id": "deltoid_posterior",
                "start_bone": "scapula",
                "end_bone": "humerus",
                "type": MuscleType.GEL,
                "max_force": 400.0,
                "rest_length": 0.18
            },
            {
                "id": "biceps_brachii",
                "start_bone": "scapula",
                "end_bone": "radius",
                "type": MuscleType.GEL,
                "max_force": 800.0,
                "rest_length": 0.30
            },
            {
                "id": "triceps_brachii",
                "start_bone": "scapula",
                "end_bone": "ulna",
                "type": MuscleType.GEL,
                "max_force": 900.0,
                "rest_length": 0.35
            },
            
            # Leg muscles
            {
                "id": "gluteus_maximus",
                "start_bone": "pelvis",
                "end_bone": "femur",
                "type": MuscleType.GEL,
                "max_force": 1200.0,
                "rest_length": 0.25
            },
            {
                "id": "quadriceps_femoris",
                "start_bone": "pelvis",
                "end_bone": "tibia",
                "type": MuscleType.GEL,
                "max_force": 1500.0,
                "rest_length": 0.40
            },
            {
                "id": "hamstrings",
                "start_bone": "pelvis",
                "end_bone": "tibia",
                "type": MuscleType.GEL,
                "max_force": 1300.0,
                "rest_length": 0.38
            },
            {
                "id": "gastrocnemius",
                "start_bone": "femur",
                "end_bone": "calcaneus",
                "type": MuscleType.GEL,
                "max_force": 800.0,
                "rest_length": 0.45
            },
            
            # Neck and head muscles
            {
                "id": "sternocleidomastoid",
                "start_bone": "sternum",
                "end_bone": "temporal",
                "type": MuscleType.GEL,
                "max_force": 200.0,
                "rest_length": 0.20
            },
            {
                "id": "trapezius",
                "start_bone": "spine",
                "end_bone": "scapula",
                "type": MuscleType.GEL,
                "max_force": 600.0,
                "rest_length": 0.15
            },
            {
                "id": "splenius_capitis",
                "start_bone": "spine",
                "end_bone": "occipital",
                "type": MuscleType.GEL,
                "max_force": 300.0,
                "rest_length": 0.10
            }
        ]
        
        for config in muscle_configs:
            fiber = MuscleFiber(
                fiber_id=config["id"],
                bone_attachment_start=config["start_bone"],
                bone_attachment_end=config["end_bone"],
                muscle_type=config["type"],
                gel_properties=GelProperties(),
                current_length=config["rest_length"],
                rest_length=config["rest_length"],
                max_force=config["max_force"]
            )
            
            self.muscle_fibers[config["id"]] = fiber
        
        print(f"✅ Initialized {len(self.muscle_fibers)} muscle fibers")
    
    def _initialize_voltage_routes(self):
        """Initialize voltage routing from sensory inputs to muscles"""
        # Sensory input to muscle routing
        self.voltage_routes = {
            # Arm sensory inputs
            "arm_reach": ["deltoid_anterior", "biceps_brachii"],
            "arm_lift": ["deltoid_middle", "triceps_brachii"],
            "arm_pull": ["deltoid_posterior", "triceps_brachii"],
            "elbow_flex": ["biceps_brachii"],
            "elbow_extend": ["triceps_brachii"],
            
            # Leg sensory inputs
            "leg_extend": ["quadriceps_femoris", "gluteus_maximus"],
            "leg_flex": ["hamstrings", "gastrocnemius"],
            "hip_extend": ["gluteus_maximus"],
            "hip_flex": ["quadriceps_femoris"],
            "knee_extend": ["quadriceps_femoris"],
            "knee_flex": ["hamstrings"],
            
            # Neck and head sensory inputs
            "head_flex": ["sternocleidomastoid"],
            "head_extend": ["splenius_capitis"],
            "head_rotate": ["sternocleidomastoid", "trapezius"],
            "neck_stabilize": ["trapezius", "splenius_capitis"],
            
            # Full body movements
            "balance": ["trapezius", "gluteus_maximus", "gastrocnemius"],
            "posture": ["trapezius", "splenius_capitis", "gluteus_maximus"]
        }
        
        print(f"✅ Initialized {len(self.voltage_routes)} voltage routes")
    
    def _initialize_lidar_system(self):
        """Initialize LiDAR system for weight mapping"""
        # Create LiDAR scan points around the body
        self.lidar_points = []
        self.mesh_weights = {}
        self.weight_distribution = {}
        
        # Initialize weight distribution for body parts
        body_part_weights = {
            "head": 5.0,
            "torso": 45.0,
            "left_arm": 6.0,
            "right_arm": 6.0,
            "left_leg": 18.0,
            "right_leg": 18.0,
            "neck": 2.0
        }
        
        total_weight = sum(body_part_weights.values())
        
        # Normalize to percentages
        for part, weight in body_part_weights.items():
            self.weight_distribution[part] = (weight / total_weight) * 100.0
        
        print(f"✅ Initialized LiDAR system with weight distribution")
    
    def apply_sensory_voltage(self, sensory_input: str, voltage: float):
        """Apply voltage to sensory input and route to muscles"""
        self.sensory_inputs[sensory_input] = voltage
        
        if sensory_input in self.voltage_routes:
            for muscle_id in self.voltage_routes[sensory_input]:
                if muscle_id in self.muscle_fibers:
                    muscle = self.muscle_fibers[muscle_id]
                    muscle.voltage_input = voltage
                    
                    # Convert voltage to activation level
                    muscle.activation_level = min(1.0, max(0.0, voltage / 5.0))
                    
                    # Update muscle state
                    if muscle.activation_level > 0.8:
                        muscle.state = MuscleState.CONTRACTING
                    elif muscle.activation_level > 0.3:
                        muscle.state = MuscleState.HOLDING
                    elif muscle.activation_level > 0.0:
                        muscle.state = MuscleState.RELEASING
                    else:
                        muscle.state = MuscleState.RELAXED
        
        print(f"⚡ Applied voltage {voltage:.2f}V to {sensory_input}")
    
    def update_gel_physics(self, dt: float):
        """Update gel-based muscle physics"""
        for muscle in self.muscle_fibers.values():
            # Calculate gel flow dynamics
            self._update_gel_flow(muscle, dt)
            
            # Calculate muscle force based on gel properties
            self._calculate_muscle_force(muscle, dt)
            
            # Apply nanometer-scale forces
            self._apply_nm_forces(muscle, dt)
            
            # Update muscle temperature
            self._update_muscle_temperature(muscle, dt)
    
    def _update_gel_flow(self, muscle: MuscleFiber, dt: float):
        """Update gel flow dynamics for muscle"""
        gel = muscle.gel_properties
        
        # Calculate flow velocity based on activation
        if muscle.state == MuscleState.CONTRACTING:
            # Gel flows towards center during contraction
            flow_velocity = muscle.activation_level * gel.flow_rate
        elif muscle.state == MuscleState.RELEASING:
            # Gel flows outward during release
            flow_velocity = -muscle.activation_level * gel.flow_rate * 0.5
        else:
            # Minimal flow during holding/relaxed
            flow_velocity = 0.0
        
        # Apply viscosity damping
        flow_velocity *= (1.0 - gel.viscosity * dt)
        
        # Update muscle length based on gel flow
        length_change = flow_velocity * dt
        muscle.current_length = max(
            muscle.rest_length * 0.5,
            min(muscle.rest_length * 1.5, muscle.current_length + length_change)
        )
    
    def _calculate_muscle_force(self, muscle: MuscleFiber, dt: float):
        """Calculate muscle force based on gel properties"""
        gel = muscle.gel_properties
        
        # Length-tension relationship (Hill's muscle model adapted for gel)
        length_ratio = muscle.current_length / muscle.rest_length
        
        # Optimal length for maximum force
        optimal_length = 1.0
        length_factor = math.exp(-((length_ratio - optimal_length) ** 2) / 0.1)
        
        # Force-velocity relationship
        if muscle.state == MuscleState.CONTRACTING:
            # Force decreases with increasing contraction speed
            velocity_factor = 1.0 - muscle.activation_level * 0.3
        elif muscle.state == MuscleState.RELEASING:
            # Force can be higher during eccentric contraction
            velocity_factor = 1.0 + muscle.activation_level * 0.2
        else:
            velocity_factor = 1.0
        
        # Calculate total force
        activation_force = muscle.activation_level * muscle.max_force
        length_force = activation_force * length_factor
        velocity_force = length_force * velocity_factor
        
        # Apply gel-specific properties
        gel_force = velocity_force * gel.elasticity
        damping_force = -gel.damping * muscle.current_force * dt
        
        muscle.current_force = max(0, gel_force + damping_force)
    
    def _apply_nm_forces(self, muscle: MuscleFiber, dt: float):
        """Apply nanometer-scale forces for fine control"""
        # Calculate NM-scale force based on activation
        nm_force = muscle.activation_level * muscle.max_force * self.nm_force_scale
        
        # Apply holding force with slight release
        if muscle.state == MuscleState.HOLDING:
            # Maintain force with slight variations
            variation = math.sin(time.time() * 10.0) * 0.1  # 10Hz variation
            nm_force *= (1.0 + variation)
        elif muscle.state == MuscleState.RELEASING:
            # Slight release of NM force
            nm_force *= 0.8
        
        muscle.nm_force = nm_force
        
        # Apply to bone rig locations
        self._apply_force_to_bones(muscle, nm_force)
    
    def _apply_force_to_bones(self, muscle: MuscleFiber, force: float):
        """Apply force to bone rig locations"""
        # Get bone positions from joint system
        start_joint = self.body_system.get_joint(muscle.bone_attachment_start)
        end_joint = self.body_system.get_joint(muscle.bone_attachment_end)
        
        if start_joint and end_joint:
            # Calculate force direction
            start_pos = start_joint.position
            end_pos = end_joint.position
            force_direction = end_pos - start_pos
            force_direction = force_direction / np.linalg.norm(force_direction)
            
            # Apply force to joints
            force_vector = force_direction * force
            
            # This would integrate with the joint system to apply forces
            # For now, we store the force for visualization
            pass
    
    def _update_muscle_temperature(self, muscle: MuscleFiber, dt: float):
        """Update muscle temperature based on activity"""
        # Heat generation from muscle activity
        heat_generation = muscle.activation_level * muscle.current_force * 0.001
        
        # Heat dissipation based on gel properties
        heat_dissipation = (muscle.temperature - 37.0) * muscle.gel_properties.thermal_conductivity * dt
        
        # Update temperature
        muscle.temperature += heat_generation - heat_dissipation
        muscle.temperature = max(35.0, min(41.0, muscle.temperature))  # Safe range
    
    def update_lidar_mapping(self, lidar_points: List[LiDARPoint]):
        """Update LiDAR point mapping to mesh with weights"""
        self.lidar_points = lidar_points
        
        # Clear previous weights
        self.mesh_weights.clear()
        
        # Map LiDAR points to mesh vertices
        for point in lidar_points:
            # Find closest mesh vertex
            min_distance = float('inf')
            closest_vertex = -1
            
            for part_name, part in self.body_mesh.parts.items():
                vertices = part.vertices
                
                for i, vertex in enumerate(vertices):
                    distance = np.linalg.norm(vertex - point.position)
                    if distance < min_distance:
                        min_distance = distance
                        closest_vertex = i
                
                # Apply weight to vertex
                if closest_vertex >= 0:
                    weight_value = self._calculate_weight_value(point)
                    self.mesh_weights[closest_vertex] = weight_value
        
        # Update weight distribution for body parts
        self._update_body_part_weights()
        
        print(f"📡 Updated LiDAR mapping: {len(lidar_points)} points, {len(self.mesh_weights)} weighted vertices")
    
    def _calculate_weight_value(self, point: LiDARPoint) -> float:
        """Calculate weight value for LiDAR point"""
        # Base weight from intensity
        base_weight = point.intensity * 0.5
        
        # Distance-based weighting
        distance_factor = math.exp(-point.distance / 2.0)
        
        # Apply body part weighting
        body_part = self._classify_point_location(point)
        part_weight = self.weight_distribution.get(body_part, 10.0)
        
        total_weight = base_weight * distance_factor * part_weight
        return total_weight
    
    def _classify_point_location(self, point: LiDARPoint) -> str:
        """Classify LiDAR point to body part"""
        x, y, z = point.position
        
        # Simple height-based classification
        if y > 1.6:
            return "head"
        elif y > 1.4:
            return "neck"
        elif y > 0.8:
            if abs(x) < 0.2:
                return "torso"
            elif x > 0:
                return "right_arm"
            else:
                return "left_arm"
        else:
            if abs(x) < 0.2:
                return "torso"
            elif x > 0:
                return "right_leg"
            else:
                return "left_leg"
    
    def _update_body_part_weights(self):
        """Update weight distribution for body parts"""
        part_weights = {}
        
        for vertex_idx, weight in self.mesh_weights.items():
            # Find which body part this vertex belongs to
            body_part = self._classify_vertex_location(vertex_idx)
            
            if body_part not in part_weights:
                part_weights[body_part] = 0.0
            
            part_weights[body_part] += weight
        
        # Normalize weights
        total_weight = sum(part_weights.values())
        if total_weight > 0:
            for part, weight in part_weights.items():
                self.weight_distribution[part] = (weight / total_weight) * 100.0
    
    def _classify_vertex_location(self, vertex_idx: int) -> str:
        """Classify mesh vertex to body part"""
        # Find vertex position
        for part_name, part in self.body_mesh.parts.items():
            if vertex_idx < len(part.vertices):
                vertex = part.vertices[vertex_idx]
                point = LiDARPoint(
                    position=vertex,
                    intensity=1.0,
                    distance=0.0
                )
                return self._classify_point_location(point)
        
        return "torso"  # Default
    
    def simulate_biomechanics(self, dt: float):
        """Run complete biomechanics simulation"""
        # Update gel physics
        self.update_gel_physics(dt)
        
        # Calculate center of mass
        center_of_mass = self._calculate_center_of_mass()
        
        # Calculate total muscle force
        total_force = sum(muscle.current_force for muscle in self.muscle_fibers.values())
        
        # Calculate muscle activation pattern
        activation_pattern = {
            muscle_id: muscle.activation_level 
            for muscle_id, muscle in self.muscle_fibers.items()
        }
        
        # Calculate gel flow velocity
        gel_flow_velocity = self._calculate_gel_flow_velocity()
        
        # Calculate average temperature
        avg_temperature = np.mean([
            muscle.temperature for muscle in self.muscle_fibers.values()
        ])
        
        # Create biomechanical state
        self.current_state = BiomechanicalState(
            total_muscle_force=total_force,
            center_of_mass=center_of_mass,
            total_weight=sum(self.weight_distribution.values()),
            muscle_activation_pattern=activation_pattern,
            gel_flow_velocity=gel_flow_velocity,
            thermal_state=avg_temperature,
            timestamp=time.time()
        )
        
        # Add to history
        self.state_history.append(self.current_state)
        
        # Limit history size
        if len(self.state_history) > 1000:
            self.state_history.pop(0)
    
    def _calculate_center_of_mass(self) -> np.ndarray:
        """Calculate center of mass from weighted mesh"""
        if not self.mesh_weights:
            return np.array([0.0, 1.0, 0.0])  # Default
        
        weighted_sum = np.zeros(3)
        total_weight = 0.0
        
        for vertex_idx, weight in self.mesh_weights.items():
            # Find vertex position
            for part_name, part in self.body_mesh.parts.items():
                if vertex_idx < len(part.vertices):
                    vertex = part.vertices[vertex_idx]
                    weighted_sum += vertex * weight
                    total_weight += weight
                    break
        
        if total_weight > 0:
            return weighted_sum / total_weight
        else:
            return np.array([0.0, 1.0, 0.0])
    
    def _calculate_gel_flow_velocity(self) -> np.ndarray:
        """Calculate overall gel flow velocity"""
        total_velocity = np.zeros(3)
        
        for muscle in self.muscle_fibers.values():
            # Calculate flow direction based on muscle orientation
            if muscle.state == MuscleState.CONTRACTING:
                # Flow towards center
                flow_direction = np.array([0.0, -1.0, 0.0])  # Simplified
            elif muscle.state == MuscleState.RELEASING:
                # Flow outward
                flow_direction = np.array([0.0, 1.0, 0.0])  # Simplified
            else:
                flow_direction = np.zeros(3)
            
            # Scale by activation and gel properties
            velocity = flow_direction * muscle.activation_level * muscle.gel_properties.flow_rate
            total_velocity += velocity
        
        return total_velocity
    
    def get_biomechanical_status(self) -> Dict:
        """Get current biomechanical system status"""
        if not self.current_state:
            return {
                "muscle_count": len(self.muscle_fibers),
                "lidar_points": len(self.lidar_points),
                "weighted_vertices": len(self.mesh_weights),
                "simulation_running": False
            }
        
        return {
            "muscle_count": len(self.muscle_fibers),
            "active_muscles": sum(1 for m in self.muscle_fibers.values() if m.activation_level > 0.1),
            "total_force": self.current_state.total_muscle_force,
            "center_of_mass": self.current_state.center_of_mass.tolist(),
            "total_weight": self.current_state.total_weight,
            "average_temperature": self.current_state.thermal_state,
            "lidar_points": len(self.lidar_points),
            "weighted_vertices": len(self.mesh_weights),
            "gel_flow_velocity": self.current_state.gel_flow_velocity.tolist(),
            "simulation_running": True
        }
    
    def create_lidar_scan(self, num_points: int = 1000) -> List[LiDARPoint]:
        """Create simulated LiDAR scan points"""
        points = []
        
        for i in range(num_points):
            # Generate random points around the body
            theta = np.random.uniform(0, 2 * np.pi)
            phi = np.random.uniform(0, np.pi)
            radius = np.random.uniform(0.5, 2.0)
            
            # Convert to Cartesian coordinates
            x = radius * np.sin(phi) * np.cos(theta)
            y = radius * np.cos(phi) + 1.0  # Offset for height
            z = radius * np.sin(phi) * np.sin(theta)
            
            position = np.array([x, y, z])
            
            # Calculate distance from body center
            distance = np.linalg.norm(position - np.array([0.0, 1.0, 0.0]))
            
            # Random intensity
            intensity = np.random.uniform(0.3, 1.0)
            
            point = LiDARPoint(
                position=position,
                intensity=intensity,
                distance=distance,
                timestamp=time.time()
            )
            
            points.append(point)
        
        return points


class BiomechanicsLoop:
    """Async loop for biomechanics simulation"""
    
    def __init__(self, biomechanics_system: MuscleGelSystem, update_rate: float = 1000.0):
        self.biomechanics_system = biomechanics_system
        self.update_rate = update_rate
        self.dt = 1.0 / update_rate
        self.running = False
        self.task = None
    
    async def start(self):
        """Start biomechanics simulation loop"""
        self.running = True
        self.task = asyncio.create_task(self._simulation_loop())
    
    async def stop(self):
        """Stop biomechanics simulation loop"""
        self.running = False
        if self.task:
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass
    
    async def _simulation_loop(self):
        """Main simulation loop"""
        while self.running:
            try:
                # Run biomechanics simulation
                self.biomechanics_system.simulate_biomechanics(self.dt)
                
                # Sleep for update rate
                await asyncio.sleep(self.dt)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"❌ Error in biomechanics loop: {e}")
                await asyncio.sleep(0.001)
