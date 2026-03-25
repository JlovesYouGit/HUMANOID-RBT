#!/usr/bin/env python3
"""
Liquid Mesh and Muscle Control System with Skin Layer Polygon Simulation

This system simulates liquid-filled muscle strands trapped within skin layers,
providing controlled mass distribution under momentum for realistic movement.
"""

import numpy as np
import asyncio
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from enum import Enum
import time
from scipy.spatial import Delaunay
from scipy.interpolate import griddata


class BodyRegion(Enum):
    """Body regions for liquid mesh simulation"""
    TORSO = "torso"
    NECK = "neck"
    LEFT_ARM = "left_arm"
    RIGHT_ARM = "right_arm"
    LEFT_LEG = "left_leg"
    RIGHT_LEG = "right_leg"
    HEAD = "head"


class LiquidState(Enum):
    """States of liquid in mesh"""
    FLUID = "fluid"
    VISCOUS = "viscous"
    GEL = "gel"
    SOLID = "solid"


@dataclass
class LiquidProperties:
    """Physical properties of liquid substance"""
    density: float = 1000.0          # kg/m³ (water-like)
    viscosity: float = 0.001         # Pa·s (dynamic viscosity)
    surface_tension: float = 0.072   # N/m (water at 20°C)
    bulk_modulus: float = 2.2e9      # Pa (compressibility)
    thermal_expansion: float = 0.0002 # 1/K
    
    # Flow properties
    flow_resistance: float = 0.1
    momentum_damping: float = 0.8
    mass_distribution_factor: float = 1.2
    
    # State transitions
    solidification_temp: float = 0.0   # °C
    gelation_temp: float = 20.0        # °C
    viscosity_temp_factor: float = 0.02  # 1/°C


@dataclass
class SkinLayerProperties:
    """Properties of skin layer polygon simulation"""
    thickness: float = 0.005          # m (5mm)
    elasticity: float = 1e6            # Pa (Young's modulus)
    poisson_ratio: float = 0.45        # Nearly incompressible
    damping_ratio: float = 0.1         # Structural damping
    
    # Mesh properties
    polygon_density: int = 100         # polygons per region
    strain_limit: float = 0.3          # Maximum strain
    stress_limit: float = 1e6          # Pa (maximum stress)
    
    # Trapping efficiency
    containment_factor: float = 0.95   # How well liquid is trapped
    permeability: float = 1e-12         # m² (very low permeability)


@dataclass
class MuscleStrand:
    """Individual muscle strand with liquid core"""
    strand_id: str
    origin: np.ndarray
    insertion: np.ndarray
    length: float
    cross_section_area: float
    liquid_volume: float
    
    # Liquid state
    liquid_state: LiquidState = LiquidState.FLUID
    liquid_pressure: float = 101325.0   # Pa (atmospheric)
    liquid_temperature: float = 37.0     # °C (body temperature)
    
    # Mechanical properties
    tension: float = 0.0
    strain: float = 0.0
    stress: float = 0.0
    
    # Mass distribution
    mass_distribution: np.ndarray = field(default_factory=lambda: np.zeros(10))
    momentum_vector: np.ndarray = field(default_factory=lambda: np.zeros(3))
    
    def __post_init__(self):
        """Initialize mass distribution along strand"""
        # Create mass distribution points along strand
        self.mass_distribution = np.linspace(0, 1, 10)
        self.update_momentum_vector()
    
    def update_momentum_vector(self):
        """Update momentum vector based on mass distribution"""
        direction = self.insertion - self.origin
        direction = direction / np.linalg.norm(direction)
        
        # Momentum based on mass distribution and velocity
        avg_mass = self.liquid_volume * self.liquid_properties.density / 10
        self.momentum_vector = direction * avg_mass * self.strain * 100.0  # Simplified momentum


@dataclass
class SkinPolygon:
    """Individual skin polygon for containment"""
    polygon_id: str
    vertices: np.ndarray
    normal: np.ndarray
    area: float
    thickness: float
    
    # Containment properties
    trapped_liquid_volume: float = 0.0
    internal_pressure: float = 101325.0
    strain_tensor: np.ndarray = field(default_factory=lambda: np.eye(3))
    stress_tensor: np.ndarray = field(default_factory=lambda: np.eye(3))
    
    # Deformation
    deformation: float = 0.0
    stretching_factor: float = 1.0
    
    def calculate_containment_force(self) -> np.ndarray:
        """Calculate force exerted by trapped liquid"""
        # Pressure force on polygon
        pressure_force = self.normal * self.internal_pressure * self.area
        
        # Surface tension contribution
        perimeter = self.calculate_perimeter()
        tension_force = self.normal * self.thickness * 0.072 * perimeter  # Surface tension
        
        return pressure_force + tension_force
    
    def calculate_perimeter(self) -> float:
        """Calculate polygon perimeter"""
        perimeter = 0.0
        n_vertices = len(self.vertices)
        
        for i in range(n_vertices):
            next_i = (i + 1) % n_vertices
            edge_length = np.linalg.norm(self.vertices[next_i] - self.vertices[i])
            perimeter += edge_length
        
        return perimeter


@dataclass
class LiquidMeshRegion:
    """Region of body with liquid mesh and muscle strands"""
    region_id: str
    region_type: BodyRegion
    center_position: np.ndarray
    bounding_box: Tuple[np.ndarray, np.ndarray]
    
    # Components
    muscle_strands: Dict[str, MuscleStrand] = field(default_factory=dict)
    skin_polygons: Dict[str, SkinPolygon] = field(default_factory=dict)
    
    # Liquid properties
    total_liquid_volume: float = 0.0
    liquid_properties: LiquidProperties = field(default_factory=LiquidProperties)
    skin_properties: SkinLayerProperties = field(default_factory=SkinLayerProperties)
    
    # Dynamic state
    center_of_mass: np.ndarray = field(default_factory=lambda: np.zeros(3))
    momentum_vector: np.ndarray = field(default_factory=lambda: np.zeros(3))
    angular_momentum: np.ndarray = field(default_factory=lambda: np.zeros(3))
    
    # Simulation parameters
    time_step: float = 0.01
    damping_factor: float = 0.95
    
    def __post_init__(self):
        """Initialize region"""
        self.center_of_mass = self.center_position.copy()
        self.initialize_muscle_strands()
        self.initialize_skin_polygons()
    
    def initialize_muscle_strands(self):
        """Initialize muscle strands for this region"""
        strand_configs = self.get_strand_configurations()
        
        for i, config in enumerate(strand_configs):
            strand_id = f"{self.region_id}_strand_{i}"
            
            strand = MuscleStrand(
                strand_id=strand_id,
                origin=config['origin'],
                insertion=config['insertion'],
                length=np.linalg.norm(config['insertion'] - config['origin']),
                cross_section_area=config['area'],
                liquid_volume=config['volume']
            )
            
            self.muscle_strands[strand_id] = strand
            self.total_liquid_volume += config['volume']
    
    def initialize_skin_polygons(self):
        """Initialize skin polygon mesh for containment"""
        # Create polygon mesh around the region
        vertices = self.generate_polygon_vertices()
        triangles = Delaunay(vertices)
        
        for i, simplex in enumerate(triangles.simplices):
            polygon_id = f"{self.region_id}_polygon_{i}"
            
            triangle_vertices = vertices[simplex]
            normal = self.calculate_polygon_normal(triangle_vertices)
            area = self.calculate_polygon_area(triangle_vertices)
            
            polygon = SkinPolygon(
                polygon_id=polygon_id,
                vertices=triangle_vertices,
                normal=normal,
                area=area,
                thickness=self.skin_properties.thickness
            )
            
            self.skin_polygons[polygon_id] = polygon
    
    def get_strand_configurations(self) -> List[Dict[str, Any]]:
        """Get strand configurations based on region type"""
        configs = []
        center = self.center_position
        
        if self.region_type == BodyRegion.TORSO:
            # Torso strands - vertical and diagonal
            for angle in np.linspace(0, 2*np.pi, 8, endpoint=False):
                radius = 0.15
                origin = center + np.array([radius * np.cos(angle), radius * np.sin(angle), -0.2])
                insertion = center + np.array([radius * np.cos(angle), radius * np.sin(angle), 0.2])
                
                configs.append({
                    'origin': origin,
                    'insertion': insertion,
                    'area': 0.001,  # m²
                    'volume': 0.0002  # m³
                })
        
        elif self.region_type == BodyRegion.NECK:
            # Neck strands - vertical support
            for angle in np.linspace(0, 2*np.pi, 6, endpoint=False):
                radius = 0.08
                origin = center + np.array([radius * np.cos(angle), radius * np.sin(angle), -0.1])
                insertion = center + np.array([radius * np.cos(angle), radius * np.sin(angle), 0.1])
                
                configs.append({
                    'origin': origin,
                    'insertion': insertion,
                    'area': 0.0005,
                    'volume': 0.00005
                })
        
        elif self.region_type in [BodyRegion.LEFT_ARM, BodyRegion.RIGHT_ARM]:
            # Arm strands - longitudinal
            side = 1 if self.region_type == BodyRegion.RIGHT_ARM else -1
            for i in range(3):
                offset = (i - 1) * 0.05
                origin = center + np.array([side * 0.05, offset, -0.15])
                insertion = center + np.array([side * 0.05, offset, 0.15])
                
                configs.append({
                    'origin': origin,
                    'insertion': insertion,
                    'area': 0.0008,
                    'volume': 0.00012
                })
        
        elif self.region_type in [BodyRegion.LEFT_LEG, BodyRegion.RIGHT_LEG]:
            # Leg strands - powerful longitudinal
            side = 1 if self.region_type == BodyRegion.RIGHT_LEG else -1
            for i in range(4):
                offset = (i - 1.5) * 0.06
                origin = center + np.array([side * 0.08, offset, -0.25])
                insertion = center + np.array([side * 0.08, offset, 0.25])
                
                configs.append({
                    'origin': origin,
                    'insertion': insertion,
                    'area': 0.0015,
                    'volume': 0.0003
                })
        
        return configs
    
    def generate_polygon_vertices(self) -> np.ndarray:
        """Generate vertices for skin polygon mesh"""
        center = self.center_position
        vertices = []
        
        # Create spherical or cylindrical mesh based on region
        if self.region_type in [BodyRegion.TORSO, BodyRegion.NECK]:
            # Cylindrical mesh
            height = 0.4 if self.region_type == BodyRegion.TORSO else 0.2
            radius = 0.2 if self.region_type == BodyRegion.TORSO else 0.1
            
            # Top and bottom circles
            for z in [-height/2, height/2]:
                for angle in np.linspace(0, 2*np.pi, 12, endpoint=False):
                    x = radius * np.cos(angle)
                    y = radius * np.sin(angle)
                    vertices.append(center + np.array([x, y, z]))
        
        else:
            # Ellipsoidal mesh for limbs
            length = 0.3
            radius = 0.08
            
            # Create ellipsoid surface
            for u in np.linspace(0, np.pi, 8):
                for v in np.linspace(0, 2*np.pi, 8):
                    x = radius * np.sin(u) * np.cos(v)
                    y = radius * np.sin(u) * np.sin(v)
                    z = length/2 * np.cos(u)
                    
                    # Offset based on region
                    if self.region_type in [BodyRegion.LEFT_ARM, BodyRegion.RIGHT_ARM]:
                        side = 1 if self.region_type == BodyRegion.RIGHT_ARM else -1
                        x = side * abs(x)
                    elif self.region_type in [BodyRegion.LEFT_LEG, BodyRegion.RIGHT_LEG]:
                        side = 1 if self.region_type == BodyRegion.RIGHT_LEG else -1
                        x = side * abs(x)
                    
                    vertices.append(center + np.array([x, y, z]))
        
        return np.array(vertices)
    
    def calculate_polygon_normal(self, vertices: np.ndarray) -> np.ndarray:
        """Calculate normal vector for polygon"""
        if len(vertices) < 3:
            return np.array([0, 0, 1])
        
        v1 = vertices[1] - vertices[0]
        v2 = vertices[2] - vertices[0]
        normal = np.cross(v1, v2)
        
        if np.linalg.norm(normal) > 0:
            normal = normal / np.linalg.norm(normal)
        else:
            normal = np.array([0, 0, 1])
        
        return normal
    
    def calculate_polygon_area(self, vertices: np.ndarray) -> float:
        """Calculate area of polygon"""
        if len(vertices) < 3:
            return 0.0
        
        # Triangle area calculation
        v1 = vertices[1] - vertices[0]
        v2 = vertices[2] - vertices[0]
        area = 0.5 * np.linalg.norm(np.cross(v1, v2))
        
        return area
    
    def calculate_mass_distribution(self) -> np.ndarray:
        """Calculate mass distribution based on liquid and strand positions"""
        total_mass = self.total_liquid_volume * self.liquid_properties.density
        mass_points = []
        
        for strand in self.muscle_strands.values():
            # Distribute mass along strand
            for i, mass_ratio in enumerate(strand.mass_distribution):
                point = strand.origin + mass_ratio * (strand.insertion - strand.origin)
                mass_at_point = total_mass * mass_ratio / len(self.muscle_strands)
                mass_points.append((point, mass_at_point))
        
        # Calculate center of mass
        if mass_points:
            weighted_sum = sum(point * mass for point, mass in mass_points)
            total_mass_sum = sum(mass for point, mass in mass_points)
            self.center_of_mass = weighted_sum / total_mass_sum
        
        return self.center_of_mass
    
    def calculate_momentum_distribution(self) -> np.ndarray:
        """Calculate momentum distribution under movement"""
        total_momentum = np.zeros(3)
        
        for strand in self.muscle_strands.values():
            # Update strand momentum
            strand.update_momentum_vector()
            
            # Apply mass distribution factor
            weighted_momentum = (strand.momentum_vector * 
                                self.liquid_properties.mass_distribution_factor *
                                strand.liquid_volume)
            
            total_momentum += weighted_momentum
        
        # Apply damping
        self.momentum_vector = total_momentum * self.damping_factor
        
        return self.momentum_vector
    
    def apply_external_force(self, force: np.ndarray, application_point: np.ndarray):
        """Apply external force to liquid mesh"""
        # Distribute force to nearby strands
        for strand in self.muscle_strands.values():
            strand_center = (strand.origin + strand.insertion) / 2
            distance = np.linalg.norm(application_point - strand_center)
            
            # Force distribution based on distance
            if distance < 0.1:  # Within 10cm
                force_factor = np.exp(-distance / 0.05)
                strand_force = force * force_factor
                
                # Update strand tension
                strand.tension += np.linalg.norm(strand_force)
                strand.strain = strand.tension / (strand.cross_section_area * 1e6)  # Simplified
                
                # Update liquid pressure
                strand.liquid_pressure += force_factor * 1000  # Pa
    
    def update_skin_containment(self):
        """Update skin polygon containment forces"""
        for polygon in self.skin_polygons.values():
            # Calculate internal pressure from trapped liquid
            nearby_strands = []
            
            for strand in self.muscle_strands.values():
                strand_center = (strand.origin + strand.insertion) / 2
                distance = np.linalg.norm(strand_center - polygon.vertices.mean(axis=0))
                
                if distance < 0.05:  # Within 5cm
                    nearby_strands.append(strand)
            
            if nearby_strands:
                # Average pressure from nearby strands
                avg_pressure = np.mean([s.liquid_pressure for s in nearby_strands])
                polygon.internal_pressure = avg_pressure * self.skin_properties.containment_factor
                
                # Calculate strain on polygon
                containment_force = polygon.calculate_containment_force()
                polygon.strain = np.linalg.norm(containment_force) / (polygon.area * self.skin_properties.elasticity)
                
                # Limit strain
                polygon.strain = min(polygon.strain, self.skin_properties.strain_limit)
                
                # Update deformation
                polygon.deformation = polygon.strain * polygon.thickness
    
    def simulate_time_step(self, dt: float):
        """Simulate one time step of liquid mesh dynamics"""
        # Update mass distribution
        self.calculate_mass_distribution()
        
        # Update momentum distribution
        self.calculate_momentum_distribution()
        
        # Update skin containment
        self.update_skin_containment()
        
        # Apply damping to momentum
        self.momentum_vector *= self.damping_factor
        
        # Update liquid states based on temperature and pressure
        for strand in self.muscle_strands.values():
            # Simple state transition based on temperature
            if strand.liquid_temperature < self.liquid_properties.solidification_temp:
                strand.liquid_state = LiquidState.SOLID
            elif strand.liquid_temperature < self.liquid_properties.gelation_temp:
                strand.liquid_state = LiquidState.GEL
            else:
                strand.liquid_state = LiquidState.FLUID
            
            # Update viscosity based on state
            if strand.liquid_state == LiquidState.SOLID:
                effective_viscosity = 1e6  # Very high
            elif strand.liquid_state == LiquidState.GEL:
                effective_viscosity = 1.0
            else:
                effective_viscosity = self.liquid_properties.viscosity
            
            # Apply viscous damping
            strand.tension *= (1 - effective_viscosity * dt)
    
    def get_region_status(self) -> Dict[str, Any]:
        """Get comprehensive status of the region"""
        return {
            'region_id': self.region_id,
            'region_type': self.region_type.value,
            'total_liquid_volume': self.total_liquid_volume,
            'num_strands': len(self.muscle_strands),
            'num_polygons': len(self.skin_polygons),
            'center_of_mass': self.center_of_mass.tolist(),
            'momentum_vector': self.momentum_vector.tolist(),
            'liquid_state_distribution': {
                state.value: sum(1 for s in self.muscle_strands.values() if s.liquid_state == state)
                for state in LiquidState
            },
            'average_strain': np.mean([s.strain for s in self.muscle_strands.values()]),
            'average_pressure': np.mean([s.liquid_pressure for s in self.muscle_strands.values()]),
            'skin_deformation': np.mean([p.deformation for p in self.skin_polygons.values()]),
            'containment_efficiency': self.skin_properties.containment_factor
        }


class LiquidMeshController:
    """Main controller for liquid mesh and muscle system"""
    
    def __init__(self):
        self.regions: Dict[str, LiquidMeshRegion] = {}
        self.global_liquid_properties = LiquidProperties()
        self.global_skin_properties = SkinLayerProperties()
        
        # Simulation parameters
        self.time_step: float = 0.01
        self.gravity: np.ndarray = np.array([0, 0, -9.81])
        self.running: bool = False
        
        # Initialize body regions
        self._initialize_body_regions()
    
    def _initialize_body_regions(self):
        """Initialize all body regions with liquid mesh"""
        # Define region positions and sizes
        region_configs = {
            'torso': {
                'type': BodyRegion.TORSO,
                'center': np.array([0, 0, 0.4]),
                'bounds': (np.array([-0.3, -0.3, 0.1]), np.array([0.3, 0.3, 0.7]))
            },
            'neck': {
                'type': BodyRegion.NECK,
                'center': np.array([0, 0, 0.75]),
                'bounds': (np.array([-0.1, -0.1, 0.65]), np.array([0.1, 0.1, 0.85]))
            },
            'left_arm': {
                'type': BodyRegion.LEFT_ARM,
                'center': np.array([-0.35, 0, 0.4]),
                'bounds': (np.array([-0.45, -0.1, 0.25]), np.array([-0.25, 0.1, 0.55]))
            },
            'right_arm': {
                'type': BodyRegion.RIGHT_ARM,
                'center': np.array([0.35, 0, 0.4]),
                'bounds': (np.array([0.25, -0.1, 0.25]), np.array([0.45, 0.1, 0.55]))
            },
            'left_leg': {
                'type': BodyRegion.LEFT_LEG,
                'center': np.array([-0.15, 0, -0.1]),
                'bounds': (np.array([-0.25, -0.15, -0.4]), np.array([-0.05, 0.15, 0.2]))
            },
            'right_leg': {
                'type': BodyRegion.RIGHT_LEG,
                'center': np.array([0.15, 0, -0.1]),
                'bounds': (np.array([0.05, -0.15, -0.4]), np.array([0.25, 0.15, 0.2]))
            }
        }
        
        for region_id, config in region_configs.items():
            region = LiquidMeshRegion(
                region_id=region_id,
                region_type=config['type'],
                center_position=config['center'],
                bounding_box=config['bounds'],
                liquid_properties=self.global_liquid_properties,
                skin_properties=self.global_skin_properties
            )
            
            self.regions[region_id] = region
    
    async def start_simulation(self):
        """Start liquid mesh simulation"""
        print("🌊 Starting Liquid Mesh Simulation...")
        
        self.running = True
        
        # Start simulation loop
        asyncio.create_task(self._simulation_loop())
        
        print("✅ Liquid Mesh Simulation started")
    
    async def stop_simulation(self):
        """Stop liquid mesh simulation"""
        print("🛑 Stopping Liquid Mesh Simulation...")
        
        self.running = False
        
        print("✅ Liquid Mesh Simulation stopped")
    
    async def _simulation_loop(self):
        """Main simulation loop"""
        while self.running:
            try:
                # Simulate all regions
                for region in self.regions.values():
                    region.simulate_time_step(self.time_step)
                
                # Apply gravity
                self.apply_gravity_forces()
                
                # Update inter-region interactions
                self.update_region_interactions()
                
                # Sleep for next time step
                await asyncio.sleep(self.time_step)
                
            except Exception as e:
                print(f"❌ Simulation loop error: {e}")
                await asyncio.sleep(0.1)
    
    def apply_gravity_forces(self):
        """Apply gravitational forces to all liquid masses"""
        for region in self.regions.values():
            # Calculate gravity force on center of mass
            mass = region.total_liquid_volume * self.global_liquid_properties.density
            gravity_force = mass * self.gravity
            
            # Apply to region
            region.apply_external_force(gravity_force, region.center_of_mass)
    
    def update_region_interactions(self):
        """Update interactions between adjacent regions"""
        region_list = list(self.regions.values())
        
        for i, region1 in enumerate(region_list):
            for region2 in region_list[i+1:]:
                # Check if regions are adjacent
                distance = np.linalg.norm(region1.center_position - region2.center_position)
                
                if distance < 0.5:  # Within interaction range
                    # Calculate interaction forces
                    self.calculate_interaction_forces(region1, region2)
    
    def calculate_interaction_forces(self, region1: LiquidMeshRegion, region2: LiquidMeshRegion):
        """Calculate interaction forces between two regions"""
        # Momentum transfer
        momentum_diff = region2.momentum_vector - region1.momentum_vector
        distance = np.linalg.norm(region2.center_position - region1.center_position)
        
        if distance > 0:
            # Force proportional to momentum difference and inversely to distance
            interaction_force = momentum_diff * 0.1 / distance
            
            # Apply forces
            region1.apply_external_force(interaction_force, region1.center_position)
            region2.apply_external_force(-interaction_force, region2.center_position)
    
    def apply_movement_force(self, region_id: str, force: np.ndarray, point: np.ndarray) -> bool:
        """Apply movement force to specific region"""
        if region_id not in self.regions:
            return False
        
        self.regions[region_id].apply_external_force(force, point)
        return True
    
    def set_liquid_properties(self, properties: LiquidProperties):
        """Set global liquid properties"""
        self.global_liquid_properties = properties
        
        # Update all regions
        for region in self.regions.values():
            region.liquid_properties = properties
    
    def set_skin_properties(self, properties: SkinLayerProperties):
        """Set global skin properties"""
        self.global_skin_properties = properties
        
        # Update all regions
        for region in self.regions.values():
            region.skin_properties = properties
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get comprehensive system status"""
        return {
            'running': self.running,
            'time_step': self.time_step,
            'num_regions': len(self.regions),
            'total_liquid_volume': sum(r.total_liquid_volume for r in self.regions.values()),
            'total_strands': sum(len(r.muscle_strands) for r in self.regions.values()),
            'total_polygons': sum(len(r.skin_polygons) for r in self.regions.values()),
            'global_center_of_mass': self.calculate_global_center_of_mass().tolist(),
            'global_momentum': self.calculate_global_momentum().tolist(),
            'region_statuses': {rid: region.get_region_status() for rid, region in self.regions.items()}
        }
    
    def calculate_global_center_of_mass(self) -> np.ndarray:
        """Calculate global center of mass"""
        total_mass = 0
        weighted_sum = np.zeros(3)
        
        for region in self.regions.values():
            mass = region.total_liquid_volume * self.global_liquid_properties.density
            weighted_sum += region.center_of_mass * mass
            total_mass += mass
        
        if total_mass > 0:
            return weighted_sum / total_mass
        else:
            return np.zeros(3)
    
    def calculate_global_momentum(self) -> np.ndarray:
        """Calculate global momentum"""
        total_momentum = np.zeros(3)
        
        for region in self.regions.values():
            total_momentum += region.momentum_vector
        
        return total_momentum
    
    def export_configuration(self, filepath: str):
        """Export system configuration"""
        config = {
            'global_liquid_properties': {
                'density': self.global_liquid_properties.density,
                'viscosity': self.global_liquid_properties.viscosity,
                'surface_tension': self.global_liquid_properties.surface_tension,
                'bulk_modulus': self.global_liquid_properties.bulk_modulus,
                'mass_distribution_factor': self.global_liquid_properties.mass_distribution_factor
            },
            'global_skin_properties': {
                'thickness': self.global_skin_properties.thickness,
                'elasticity': self.global_skin_properties.elasticity,
                'poisson_ratio': self.global_skin_properties.poisson_ratio,
                'containment_factor': self.global_skin_properties.containment_factor,
                'permeability': self.global_skin_properties.permeability
            },
            'regions': {}
        }
        
        for region_id, region in self.regions.items():
            config['regions'][region_id] = {
                'region_type': region.region_type.value,
                'center_position': region.center_position.tolist(),
                'total_liquid_volume': region.total_liquid_volume,
                'num_strands': len(region.muscle_strands),
                'num_polygons': len(region.skin_polygons)
            }
        
        import json
        with open(filepath, 'w') as f:
            json.dump(config, f, indent=2)
        
        print(f"Configuration exported to {filepath}")


# Factory function
def create_liquid_mesh_controller() -> LiquidMeshController:
    """Create liquid mesh controller with default configuration"""
    return LiquidMeshController()


# Example usage
async def demo_liquid_mesh_system():
    """Demonstrate liquid mesh system"""
    print("🌊 Liquid Mesh and Muscle Control System Demo")
    
    # Create controller
    controller = create_liquid_mesh_controller()
    
    print(f"✅ Controller initialized with {len(controller.regions)} regions")
    
    # Start simulation
    await controller.start_simulation()
    
    # Demo 1: Apply movement forces
    print("\n1. Testing movement forces...")
    
    # Apply force to torso
    torso_force = np.array([50, 0, 0])  # N
    success = controller.apply_movement_force('torso', torso_force, np.array([0, 0, 0.4]))
    print(f"Applied torso force: {'✅' if success else '❌'}")
    
    # Apply force to arms
    left_arm_force = np.array([-30, 20, 0])
    right_arm_force = np.array([30, -20, 0])
    
    controller.apply_movement_force('left_arm', left_arm_force, np.array([-0.35, 0, 0.4]))
    controller.apply_movement_force('right_arm', right_arm_force, np.array([0.35, 0, 0.4]))
    print("Applied arm forces")
    
    await asyncio.sleep(2.0)
    
    # Demo 2: Check mass distribution
    print("\n2. Testing mass distribution...")
    
    for region_id, region in controller.regions.items():
        region.calculate_mass_distribution()
        print(f"  {region_id}: COM = {region.center_of_mass}")
    
    global_com = controller.calculate_global_center_of_mass()
    print(f"Global COM: {global_com}")
    
    await asyncio.sleep(1.0)
    
    # Demo 3: Check momentum distribution
    print("\n3. Testing momentum distribution...")
    
    for region_id, region in controller.regions.items():
        momentum = region.calculate_momentum_distribution()
        print(f"  {region_id}: Momentum = {momentum}")
    
    global_momentum = controller.calculate_global_momentum()
    print(f"Global Momentum: {global_momentum}")
    
    await asyncio.sleep(1.0)
    
    # Demo 4: Test skin containment
    print("\n4. Testing skin containment...")
    
    for region_id, region in controller.regions.items():
        region.update_skin_containment()
        avg_deformation = np.mean([p.deformation for p in region.skin_polygons.values()])
        avg_pressure = np.mean([s.liquid_pressure for s in region.muscle_strands.values()])
        print(f"  {region_id}: Deformation = {avg_deformation:.6f}m, Pressure = {avg_pressure:.1f}Pa")
    
    await asyncio.sleep(1.0)
    
    # Demo 5: System status
    print("\n5. System status:")
    status = controller.get_system_status()
    print(f"  Running: {status['running']}")
    print(f"  Total liquid volume: {status['total_liquid_volume']:.6f} m³")
    print(f"  Total strands: {status['total_strands']}")
    print(f"  Total polygons: {status['total_polygons']}")
    print(f"  Global COM: {status['global_center_of_mass']}")
    print(f"  Global momentum: {status['global_momentum']}")
    
    # Demo 6: Configuration export
    controller.export_configuration("liquid_mesh_config.json")
    print("\n💾 Configuration exported")
    
    # Stop simulation
    await controller.stop_simulation()
    
    print("\n🎉 Demo completed!")


if __name__ == "__main__":
    asyncio.run(demo_liquid_mesh_system())
