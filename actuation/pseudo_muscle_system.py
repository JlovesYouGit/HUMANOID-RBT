#!/usr/bin/env python3
"""
Pseudo-Model Actuation Logic with Gel/Water Muscle Simulation

This system implements advanced muscle physics treating muscles as gel-like
substances with water-like properties for realistic motion simulation.
"""

import numpy as np
import asyncio
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum
import time
from scipy.spatial.distance import cdist
from models.joint_system import Joint, MovementType


class MuscleState(Enum):
    """Muscle physiological states"""
    RELAXED = "relaxed"
    CONTRACTING = "contracting"
    HOLDING = "holding"
    STRETCHING = "stretching"
    FATIGUED = "fatigued"


class FluidProperty(Enum):
    """Fluid properties for muscle simulation"""
    VISCOSITY = "viscosity"
    ELASTICITY = "elasticity"
    DENSITY = "density"
    SURFACE_TENSION = "surface_tension"
    FLOW_RATE = "flow_rate"


@dataclass
class GelProperties:
    """Gel-like properties for muscle simulation"""
    viscosity: float = 0.7  # 0-1, higher = more viscous
    elasticity: float = 0.6  # 0-1, higher = more elastic
    shear_modulus: float = 1000.0  # Pa
    bulk_modulus: float = 2000.0  # Pa
    yield_stress: float = 100.0  # Pa
    thixotropy_factor: float = 0.3  # Time-dependent viscosity change


@dataclass
class WaterProperties:
    """Water-like properties for muscle simulation"""
    density: float = 1000.0  # kg/m³
    flow_rate: float = 0.8  # 0-1, higher = faster flow
    surface_tension: float = 0.072  # N/m
    compressibility: float = 4.5e-10  # 1/Pa
    reynolds_number: float = 100.0  # Dimensionless
    diffusion_coefficient: float = 1e-9  # m²/s


@dataclass
class MuscleFiber:
    """Individual muscle fiber with fluid properties"""
    fiber_id: str
    muscle_group: str
    position: np.ndarray
    orientation: np.ndarray
    length: float
    cross_section_area: float
    gel_props: GelProperties
    water_props: WaterProperties
    activation_level: float = 0.0
    current_tension: float = 0.0
    state: MuscleState = MuscleState.RELAXED
    fatigue_level: float = 0.0
    last_activation_time: float = 0.0


@dataclass
class FluidDynamics:
    """Fluid dynamics state for muscle group"""
    velocity_field: np.ndarray
    pressure_field: np.ndarray
    stress_tensor: np.ndarray
    strain_rate: float
    vorticity: float
    reynolds_stress: float


class PseudoMuscleSystem:
    """Advanced pseudo-model muscle system with gel/water physics"""
    
    def __init__(self, joint_system=None):
        self.joint_system = joint_system
        
        # Muscle groups and fibers
        self.muscle_groups: Dict[str, List[MuscleFiber]] = {}
        self.muscle_dynamics: Dict[str, FluidDynamics] = {}
        
        # Physics parameters
        self.dt: float = 0.01  # Time step (10ms)
        self.gravity: np.ndarray = np.array([0, -9.81, 0])  # m/s²
        self.temperature: float = 37.0  # °C (body temperature)
        
        # Gel/water interaction parameters
        self.gel_water_coupling: float = 0.5  # Coupling strength
        self.phase_transition_threshold: float = 0.6  # Gel to water transition
        
        # Initialize muscle system
        self._initialize_muscle_groups()
        self._initialize_fluid_dynamics()
    
    def _initialize_muscle_groups(self):
        """Initialize muscle groups with gel/water properties"""
        # Define major muscle groups
        muscle_configs = {
            "neck_extensors": {
                "position": np.array([0.0, 1.5, 0.0]),
                "orientation": np.array([0.0, 1.0, 0.0]),
                "fiber_count": 50,
                "gel_viscosity": 0.8,
                "water_flow": 0.6
            },
            "neck_flexors": {
                "position": np.array([0.0, 1.4, 0.0]),
                "orientation": np.array([0.0, -1.0, 0.0]),
                "fiber_count": 40,
                "gel_viscosity":": 0.7,
                "water_flow": 0.7
            },
            "head_rotators": {
                "position": np.array([0.0, 1.65, 0.0]),
                "orientation": np.array([1.0, 0.0, 0.0]),
                "fiber_count": 30,
                "gel_viscosity": 0.6,
                "water_flow": 0.8
            },
            "shoulder_flexors": {
                "position": np.array([0.3, 1.3, 0.0]),
                "orientation": np.array([0.0, 1.0, 0.0]),
                "fiber_count": 60,
                "gel_viscosity": 0.75,
                "water_flow": 0.65
            },
            "elbow_extensors": {
                "position": np.array([0.4, 1.0, 0.0]),
                "orientation": np.array([1.0, 0.0, 0.0]),
                "fiber_count": 45,
                "gel_viscosity": 0.7,
                "water_flow": 0.7
            },
            "hip_extensors": {
                "position": np.array([0.15, 0.8, 0.0]),
                "orientation": np.array([0.0, 1.0, 0.0]),
                "fiber_count": 80,
                "gel_viscosity": 0.85,
                "water_flow": 0.5
            },
            "knee_extensors": {
                "position": np.array([0.15, 0.5, 0.0]),
                "orientation": np.array([0.0, 1.0, 0.0]),
                "fiber_count": 70,
                "gel_viscosity": 0.8,
                "water_flow": 0.6
            }
        }
        
        for group_name, config in muscle_configs.items():
            fibers = self._create_muscle_fibers(group_name, config)
            self.muscle_groups[group_name] = fibers
    
    def _create_muscle_fibers(self, group_name: str, config: Dict) -> List[MuscleFiber]:
        """Create muscle fibers for a muscle group"""
        fibers = []
        base_pos = config["position"]
        base_orient = config["orientation"]
        fiber_count = config["fiber_count"]
        
        # Gel and water properties
        gel_props = GelProperties(
            viscosity=config["gel_viscosity"],
            elasticity=1.0 - config["gel_viscosity"],
            shear_modulus=1000.0 * config["gel_viscosity"],
            bulk_modulus=2000.0 * (1.0 - config["gel_viscosity"])
        )
        
        water_props = WaterProperties(
            flow_rate=config["water_flow"],
            density=1000.0 * (1.0 + config["water_flow"] * 0.1),
            surface_tension=0.072 * (1.0 + config["water_flow"] * 0.2)
        )
        
        for i in range(fiber_count):
            # Add some randomness to fiber positions
            offset = np.random.normal(0, 0.02, 3)
            position = base_pos + offset
            
            # Slight variation in orientation
            orient_offset = np.random.normal(0, 0.1, 3)
            orientation = base_orient + orient_offset
            orientation = orientation / np.linalg.norm(orientation)
            
            # Fiber dimensions
            length = np.random.uniform(0.08, 0.15)  # 8-15cm
            cross_section = np.random.uniform(1e-4, 5e-4)  # mm²
            
            fiber = MuscleFiber(
                fiber_id=f"{group_name}_fiber_{i}",
                muscle_group=group_name,
                position=position,
                orientation=orientation,
                length=length,
                cross_section_area=cross_section,
                gel_props=gel_props,
                water_props=water_props
            )
            
            fibers.append(fiber)
        
        return fibers
    
    def _initialize_fluid_dynamics(self):
        """Initialize fluid dynamics for each muscle group"""
        for group_name in self.muscle_groups.keys():
            # Create 3D grid for fluid dynamics
            grid_size = 10  # 10x10x10 grid
            velocity_field = np.zeros((grid_size, grid_size, grid_size, 3))
            pressure_field = np.zeros((grid_size, grid_size, grid_size))
            stress_tensor = np.zeros((grid_size, grid_size, grid_size, 3, 3))
            
            dynamics = FluidDynamics(
                velocity_field=velocity_field,
                pressure_field=pressure_field,
                stress_tensor=stress_tensor,
                strain_rate=0.0,
                vorticity=0.0,
                reynolds_stress=0.0
            )
            
            self.muscle_dynamics[group_name] = dynamics
    
    def activate_muscle_group(self, group_name: str, activation_level: float,
                            target_force: Optional[float] = None) -> bool:
        """Activate a muscle group with gel/water physics"""
        if group_name not in self.muscle_groups:
            return False
        
        fibers = self.muscle_groups[group_name]
        dynamics = self.muscle_dynamics[group_name]
        
        # Update fiber activation
        for fiber in fibers:
            # Apply activation with gel-like response
            gel_response = self._calculate_gel_response(fiber, activation_level)
            water_response = self._calculate_water_response(fiber, activation_level)
            
            # Combined response
            total_response = (gel_response * self.gel_water_coupling + 
                            water_response * (1.0 - self.gel_water_coupling))
            
            # Update activation level
            fiber.activation_level = min(1.0, fiber.activation_level + total_response * self.dt)
            
            # Update muscle state
            if fiber.activation_level > 0.8:
                fiber.state = MuscleState.CONTRACTING
            elif fiber.activation_level > 0.3:
                fiber.state = MuscleState.HOLDING
            elif fiber.activation_level > 0.1:
                fiber.state = MuscleState.RELAXED
            else:
                fiber.state = MuscleState.RELAXED
            
            # Calculate tension based on activation and properties
            fiber.current_tension = self._calculate_fiber_tension(fiber)
            
            # Update fatigue
            if fiber.activation_level > 0.5:
                fiber.fatigue_level += 0.001 * self.dt
                fiber.fatigue_level = min(1.0, fiber.fatigue_level)
            
            fiber.last_activation_time = time.time()
        
        # Update fluid dynamics
        self._update_fluid_dynamics(group_name, activation_level)
        
        return True
    
    def _calculate_gel_response(self, fiber: MuscleFiber, activation: float) -> float:
        """Calculate gel-like response to activation"""
        gel = fiber.gel_props
        
        # Thixotropic behavior: viscosity decreases with shear
        shear_rate = activation * 10.0  # Simplified shear rate
        effective_viscosity = gel.viscosity * (1.0 - gel.thixotropy_factor * np.tanh(shear_rate))
        
        # Viscoelastic response
        elastic_response = gel.elasticity * activation
        viscous_response = effective_viscosity * activation * 0.5
        
        # Yield stress behavior
        if activation > 0.3:  # Above yield threshold
            flow_response = (activation - 0.3) * (1.0 / gel.yield_stress) * 100
        else:
            flow_response = 0.0
        
        return elastic_response + viscous_response + flow_response
    
    def _calculate_water_response(self, fiber: MuscleFiber, activation: float) -> float:
        """Calculate water-like response to activation"""
        water = fiber.water_props
        
        # Flow rate response
        flow_response = water.flow_rate * activation
        
        # Pressure-driven flow
        pressure_gradient = activation * 1000.0  # Pa/m
        pressure_flow = pressure_gradient / (water.density * water.compressibility)
        
        # Surface tension effects
        surface_response = water.surface_tension * np.sin(activation * np.pi) * 10
        
        # Reynolds number effects (turbulence at high activation)
        if activation > 0.7:
            turbulent_factor = 1.0 + (activation - 0.7) * 2.0
        else:
            turbulent_factor = 1.0
        
        total_response = (flow_response + pressure_flow + surface_response) * turbulent_factor
        
        return total_response
    
    def _calculate_fiber_tension(self, fiber: MuscleFiber) -> float:
        """Calculate tension in individual fiber"""
        # Base tension from activation
        base_tension = fiber.activation_level * fiber.gel_props.shear_modulus * fiber.cross_section_area
        
        # Length-tension relationship
        optimal_length = 0.12  # 12cm optimal length
        length_factor = np.exp(-((fiber.length - optimal_length) / optimal_length) ** 2)
        
        # Velocity-tension relationship (Hill's equation simplified)
        velocity_factor = 1.0 / (1.0 + abs(fiber.activation_level * 0.1))
        
        # Fatigue reduction
        fatigue_factor = 1.0 - fiber.fatigue_level * 0.5
        
        # Temperature effects
        temp_factor = 1.0 + (self.temperature - 37.0) * 0.02
        
        total_tension = base_tension * length_factor * velocity_factor * fatigue_factor * temp_factor
        
        return max(0.0, total_tension)
    
    def _update_fluid_dynamics(self, group_name: str, activation_level: float):
        """Update fluid dynamics for muscle group"""
        if group_name not in self.muscle_dynamics:
            return
        
        dynamics = self.muscle_dynamics[group_name]
        fibers = self.muscle_groups[group_name]
        
        # Calculate average properties from fibers
        avg_viscosity = np.mean([f.gel_props.viscosity for f in fibers])
        avg_flow_rate = np.mean([f.water_props.flow_rate for f in fibers])
        avg_density = np.mean([f.water_props.density for f in fibers])
        
        # Update velocity field (simplified Navier-Stokes)
        for i in range(dynamics.velocity_field.shape[0]):
            for j in range(dynamics.velocity_field.shape[1]):
                for k in range(dynamics.velocity_field.shape[2]):
                    # Position in muscle
                    pos = np.array([i, j, k]) / dynamics.velocity_field.shape[0] - 0.5
                    
                    # Calculate velocity based on activation and fiber positions
                    velocity = np.zeros(3)
                    for fiber in fibers:
                        fiber_pos = fiber.position - np.mean([f.position for f in fibers], axis=0)
                        distance = np.linalg.norm(pos - fiber_pos * 10)
                        
                        if distance < 0.2:  # Influence radius
                            influence = np.exp(-distance / 0.05)
                            fiber_velocity = fiber.orientation * fiber.activation_level * avg_flow_rate
                            velocity += fiber_velocity * influence
                    
                    dynamics.velocity_field[i, j, k] = velocity * avg_viscosity
        
        # Update pressure field
        dynamics.pressure_field = activation_level * avg_density * 9.81 * 0.1  # Hydrostatic pressure
        
        # Calculate strain rate
        velocity_gradients = np.gradient(dynamics.velocity_field, axis=(0, 1, 2))
        strain_rate_tensor = 0.5 * (velocity_gradients[0] + velocity_gradients[0].transpose(0, 1, 3, 2))
        dynamics.strain_rate = np.mean(np.abs(strain_rate_tensor))
        
        # Calculate vorticity
        vorticity_field = np.cross(
            np.gradient(dynamics.velocity_field[..., 0], axis=(0, 1, 2)),
            np.gradient(dynamics.velocity_field[..., 1], axis=(0, 1, 2)),
            axisa=0, axisb=0, axisc=0
        )
        dynamics.vorticity = np.mean(np.abs(vorticity_field))
    
    def get_muscle_force(self, group_name: str) -> float:
        """Get total force from muscle group"""
        if group_name not in self.muscle_groups:
            return 0.0
        
        fibers = self.muscle_groups[group_name]
        total_force = sum(fiber.current_tension for fiber in fibers)
        
        return total_force
    
    def get_muscle_stiffness(self, group_name: str) -> float:
        """Get effective stiffness of muscle group"""
        if group_name not in self.muscle_groups:
            return 0.0
        
        fibers = self.muscle_groups[group_name]
        
        # Calculate effective stiffness from gel and water properties
        gel_stiffness = np.mean([f.gel_props.shear_modulus * f.cross_section_area / f.length 
                                 for f in fibers])
        water_stiffness = np.mean([f.water_props.density * f.water_props.flow_rate 
                                  for f in fibers])
        
        effective_stiffness = (gel_stiffness * self.gel_water_coupling + 
                              water_stiffness * (1.0 - self.gel_water_coupling))
        
        return effective_stiffness
    
    def apply_muscle_relaxation(self, group_name: str, relaxation_rate: float = 0.1):
        """Apply relaxation to muscle group"""
        if group_name not in self.muscle_groups:
            return
        
        fibers = self.muscle_groups[group_name]
        
        for fiber in fibers:
            # Gradual relaxation
            fiber.activation_level *= (1.0 - relaxation_rate * self.dt)
            fiber.current_tension *= (1.0 - relaxation_rate * self.dt * 0.5)
            
            # Update state
            if fiber.activation_level < 0.1:
                fiber.state = MuscleState.RELAXED
            elif fiber.activation_level < 0.3:
                fiber.state = MuscleState.STRETCHING
            
            # Recovery from fatigue
            if fiber.fatigue_level > 0:
                fiber.fatigue_level *= (1.0 - 0.01 * self.dt)
    
    def simulate_step(self):
        """Simulate one time step of the muscle system"""
        # Update all muscle groups
        for group_name in self.muscle_groups.keys():
            # Natural relaxation
            self.apply_muscle_relaxation(group_name, 0.05)
            
            # Update fluid dynamics
            self._update_fluid_dynamics(group_name, 0.0)  # No external activation
        
        # Apply gravity effects
        self._apply_gravity_effects()
    
    def _apply_gravity_effects(self):
        """Apply gravitational effects on muscle system"""
        for group_name, fibers in self.muscle_groups.items():
            for fiber in fibers:
                # Gravity-induced tension
                gravity_force = fiber.water_props.density * fiber.cross_section_area * fiber.length * 9.81
                
                # Add small gravity component to tension
                fiber.current_tension += gravity_force * 0.001  # Small effect
    
    def get_system_status(self) -> Dict:
        """Get current muscle system status"""
        status = {
            "muscle_groups": len(self.muscle_groups),
            "total_fibers": sum(len(fibers) for fibers in self.muscle_groups.values()),
            "active_fibers": len([f for fibers in self.muscle_groups.values() 
                                for f in fibers if f.activation_level > 0.1]),
            "average_fatigue": np.mean([f.fatigue_level for fibers in self.muscle_groups.values() 
                                       for f in fibers]),
            "gel_water_coupling": self.gel_water_coupling,
            "temperature": self.temperature
        }
        
        # Add group-specific status
        for group_name, fibers in self.muscle_groups.items():
            group_force = self.get_muscle_force(group_name)
            group_stiffness = self.get_muscle_stiffness(group_name)
            avg_activation = np.mean([f.activation_level for f in fibers])
            
            status[f"{group_name}_force"] = group_force
            status[f"{group_name}_stiffness"] = group_stiffness
            status[f"{group_name}_activation"] = avg_activation
        
        return status


def create_pseudo_muscle_system(joint_system=None) -> PseudoMuscleSystem:
    """Create pseudo-model muscle system with gel/water physics"""
    return PseudoMuscleSystem(joint_system)
