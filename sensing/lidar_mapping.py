#!/usr/bin/env python3
"""
LiDAR Dot Mapping System with Weight Values for Mesh Integration

This system maps LiDAR dots to mesh vertices and applies weight values
to create dynamic mesh deformation based on sensor data.
"""

import numpy as np
import asyncio
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass, field
from enum import Enum
import time
from scipy.spatial import KDTree
from scipy.interpolate import RBFInterpolator


class LiDARPointType(Enum):
    """Types of LiDAR points"""
    SURFACE = "surface"
    EDGE = "edge"
    CORNER = "corner"
    OCCLUDED = "occluded"
    REFLECTIVE = "reflective"


@dataclass
class MeshWeight:
    """Weight value for mesh vertex"""
    vertex_index: int
    weight_value: float
    influence_radius: float
    decay_factor: float
    temporal_factor: float = 1.0
    last_updated: float = field(default_factory=time.time)


@dataclass
class LiDARPoint:
    """Enhanced LiDAR point with mesh mapping"""
    position: np.ndarray
    intensity: float
    confidence: float
    point_type: LiDARPointType
    timestamp: float = field(default_factory=time.time)
    mesh_weights: List[MeshWeight] = field(default_factory=list)
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    acceleration: np.ndarray = field(default_factory=lambda: np.zeros(3))


@dataclass
class WeightMap:
    """Weight map for mesh deformation"""
    mesh_name: str
    vertex_weights: Dict[int, float]
    weight_field: np.ndarray  # Continuous weight field
    field_bounds: Tuple[np.ndarray, np.ndarray]  # Min/max bounds
    resolution: np.ndarray  # Grid resolution
    last_updated: float = field(default_factory=time.time)


class LiDARMeshMapper:
    """LiDAR to mesh weight mapping system"""
    
    def __init__(self, mesh_system=None):
        self.mesh_system = mesh_system
        self.lidar_points: List[LiDARPoint] = []
        self.weight_maps: Dict[str, WeightMap] = {}
        self.spatial_index: Optional[KDTree] = None
        self.mesh_vertices: Optional[np.ndarray] = None
        
        # Mapping parameters
        self.max_influence_radius: float = 0.5  # meters
        self.weight_decay_rate: float = 0.95  # per second
        self.min_confidence_threshold: float = 0.3
        self.max_points_per_vertex: int = 10
        self.temporal_smoothing_factor: float = 0.8
        
        # Physics parameters for gel-like behavior
        self.gel_viscosity: float = 0.7
        self.water_elasticity: float = 0.6
        self.surface_tension: float = 0.1
        
        # Initialize mesh data
        self._initialize_mesh_data()
    
    def _initialize_mesh_data(self):
        """Initialize mesh vertex data for mapping"""
        if self.mesh_system:
            # Extract vertices from mesh system
            self.mesh_vertices = self._extract_mesh_vertices()
            if self.mesh_vertices is not None:
                self.spatial_index = KDTree(self.mesh_vertices)
    
    def _extract_mesh_vertices(self) -> Optional[np.ndarray]:
        """Extract vertex positions from mesh system"""
        if not self.mesh_system:
            return None
        
        try:
            # This would interface with the actual mesh system
            # For now, create a sample human mesh
            vertices = []
            
            # Head vertices (simplified sphere)
            for theta in np.linspace(0, 2*np.pi, 20):
                for phi in np.linspace(0, np.pi, 10):
                    x = 0.1 * np.sin(phi) * np.cos(theta)
                    y = 1.7 + 0.1 * np.sin(phi) * np.sin(theta)
                    z = 0.1 * np.cos(phi)
                    vertices.append([x, y, z])
            
            # Torso vertices (simplified cylinder)
            for y in np.linspace(1.2, 1.6, 15):
                for theta in np.linspace(0, 2*np.pi, 16):
                    x = 0.15 * np.cos(theta)
                    z = 0.15 * np.sin(theta)
                    vertices.append([x, y, z])
            
            # Arm vertices
            for arm_x in [-0.3, 0.3]:  # Left and right arms
                for y in np.linspace(1.0, 1.3, 10):
                    for theta in np.linspace(0, 2*np.pi, 8):
                        x = arm_x + 0.05 * np.cos(theta)
                        z = 0.05 * np.sin(theta)
                        vertices.append([x, y, z])
            
            # Leg vertices
            for leg_x in [-0.1, 0.1]:  # Left and right legs
                for y in np.linspace(0.0, 1.0, 15):
                    for theta in np.linspace(0, 2*np.pi, 8):
                        x = leg_x + 0.08 * np.cos(theta)
                        z = 0.08 * np.sin(theta)
                        vertices.append([x, y, z])
            
            return np.array(vertices)
            
        except Exception as e:
            print(f"Error extracting mesh vertices: {e}")
            return None
    
    def add_lidar_points(self, points: List[np.ndarray], intensities: List[float],
                        confidences: List[float], point_types: List[LiDARPointType]) -> bool:
        """Add new LiDAR points to the system"""
        if len(points) != len(intensities) or len(points) != len(confidences):
            return False
        
        new_lidar_points = []
        
        for i, (pos, intensity, confidence, point_type) in enumerate(
            zip(points, intensities, confidences, point_types)):
            
            if confidence < self.min_confidence_threshold:
                continue
            
            # Create LiDAR point
            lidar_point = LiDARPoint(
                position=pos,
                intensity=intensity,
                confidence=confidence,
                point_type=point_type
            )
            
            # Calculate velocity and acceleration if we have previous points
            if self.lidar_points:
                # Find nearest previous point
                nearest_prev = self._find_nearest_previous_point(pos)
                if nearest_prev:
                    time_diff = lidar_point.timestamp - nearest_prev.timestamp
                    if time_diff > 0:
                        lidar_point.velocity = (pos - nearest_prev.position) / time_diff
                        if len(nearest_prev.velocity) > 0:
                            lidar_point.acceleration = (lidar_point.velocity - nearest_prev.velocity) / time_diff
            
            # Map to mesh vertices
            self._map_point_to_mesh(lidar_point)
            
            new_lidar_points.append(lidar_point)
        
        # Add to system
        self.lidar_points.extend(new_lidar_points)
        
        # Update weight maps
        self._update_weight_maps()
        
        # Clean old points
        self._cleanup_old_points()
        
        return True
    
    def _find_nearest_previous_point(self, position: np.ndarray) -> Optional[LiDARPoint]:
        """Find nearest previous LiDAR point"""
        if not self.lidar_points:
            return None
        
        min_distance = float('inf')
        nearest_point = None
        
        for point in self.lidar_points:
            distance = np.linalg.norm(position - point.position)
            if distance < min_distance:
                min_distance = distance
                nearest_point = point
        
        return nearest_point if min_distance < 0.5 else None  # Max 0.5m search radius
    
    def _map_point_to_mesh(self, lidar_point: LiDARPoint):
        """Map LiDAR point to nearby mesh vertices"""
        if self.spatial_index is None:
            return
        
        # Find nearby vertices
        distances, indices = self.spatial_index.query(
            lidar_point.position, 
            k=min(self.max_points_per_vertex, len(self.mesh_vertices)),
            distance_upper_bound=self.max_influence_radius
        )
        
        mesh_weights = []
        
        for i, (dist, idx) in enumerate(zip(distances, indices)):
            if dist == np.inf or dist > self.max_influence_radius:
                break
            
            if idx >= len(self.mesh_vertices):
                continue
            
            # Calculate weight based on distance and intensity
            distance_weight = np.exp(-dist / (self.max_influence_radius * 0.3))
            intensity_weight = lidar_point.intensity
            confidence_weight = lidar_point.confidence
            
            # Apply gel-like physics for weight distribution
            gel_factor = self._calculate_gel_factor(dist, lidar_point.velocity)
            water_factor = self._calculate_water_factor(lidar_point.intensity)
            
            # Combined weight
            total_weight = (distance_weight * intensity_weight * confidence_weight * 
                          gel_factor * water_factor)
            
            # Temporal smoothing
            temporal_weight = self._apply_temporal_smoothing(idx, total_weight)
            
            # Create mesh weight
            mesh_weight = MeshWeight(
                vertex_index=idx,
                weight_value=temporal_weight,
                influence_radius=dist,
                decay_factor=np.exp(-dist / self.max_influence_radius),
                temporal_factor=self.temporal_smoothing_factor
            )
            
            mesh_weights.append(mesh_weight)
        
        lidar_point.mesh_weights = mesh_weights
    
    def _calculate_gel_factor(self, distance: float, velocity: np.ndarray) -> float:
        """Calculate gel-like factor based on distance and velocity"""
        # Gel behavior: viscous resistance to motion
        velocity_magnitude = np.linalg.norm(velocity)
        
        # Higher viscosity for closer points, affected by motion
        viscosity_factor = 1.0 - (self.gel_viscosity * velocity_magnitude * 0.1)
        viscosity_factor = max(0.1, viscosity_factor)
        
        # Distance-based gel damping
        distance_damping = np.exp(-distance / (self.max_influence_radius * 0.5))
        
        return viscosity_factor * distance_damping
    
    def _calculate_water_factor(self, intensity: float) -> float:
        """Calculate water-like factor based on intensity"""
        # Water behavior: fluid, surface tension effects
        surface_tension_factor = 1.0 + (self.surface_tension * np.sin(intensity * np.pi))
        
        # Elastic response
        elasticity_factor = 1.0 + (self.water_elasticity * (intensity - 0.5))
        
        return surface_tension_factor * elasticity_factor
    
    def _apply_temporal_smoothing(self, vertex_idx: int, new_weight: float) -> float:
        """Apply temporal smoothing to weight values"""
        # Find existing weight for this vertex
        existing_weight = 0.0
        existing_count = 0
        
        for point in self.lidar_points:
            for weight in point.mesh_weights:
                if weight.vertex_index == vertex_idx:
                    time_diff = time.time() - weight.last_updated
                    if time_diff < 1.0:  # Only consider recent weights
                        decayed_weight = weight.weight_value * (self.weight_decay_rate ** time_diff)
                        existing_weight += decayed_weight
                        existing_count += 1
        
        if existing_count > 0:
            existing_weight /= existing_count
            # Blend new weight with existing
            smoothed_weight = (existing_weight * self.temporal_smoothing_factor + 
                             new_weight * (1.0 - self.temporal_smoothing_factor))
        else:
            smoothed_weight = new_weight
        
        return smoothed_weight
    
    def _update_weight_maps(self):
        """Update weight maps for mesh deformation"""
        if self.mesh_vertices is None:
            return
        
        # Collect all vertex weights
        vertex_weights = {}
        
        for point in self.lidar_points:
            for weight in point.mesh_weights:
                if weight.vertex_index not in vertex_weights:
                    vertex_weights[weight.vertex_index] = 0.0
                
                # Apply temporal decay
                time_diff = time.time() - weight.last_updated
                decayed_weight = weight.weight_value * (self.weight_decay_rate ** time_diff)
                
                vertex_weights[weight.vertex_index] += decayed_weight
        
        # Create continuous weight field
        if vertex_weights:
            weighted_vertices = []
            weight_values = []
            
            for vertex_idx, weight_value in vertex_weights.items():
                if vertex_idx < len(self.mesh_vertices):
                    weighted_vertices.append(self.mesh_vertices[vertex_idx])
                    weight_values.append(weight_value)
            
            if weighted_vertices:
                weighted_vertices = np.array(weighted_vertices)
                weight_values = np.array(weight_values)
                
                # Create RBF interpolator for smooth weight field
                try:
                    interpolator = RBFInterpolator(
                        weighted_vertices, 
                        weight_values,
                        kernel='thin_plate_spline',
                        smoothing=0.1
                    )
                    
                    # Create weight field grid
                    bounds_min = np.min(self.mesh_vertices, axis=0) - 0.5
                    bounds_max = np.max(self.mesh_vertices, axis=0) + 0.5
                    
                    resolution = np.array([20, 20, 20])  # 20x20x20 grid
                    
                    # Generate grid points
                    x = np.linspace(bounds_min[0], bounds_max[0], resolution[0])
                    y = np.linspace(bounds_min[1], bounds_max[1], resolution[1])
                    z = np.linspace(bounds_min[2], bounds_max[2], resolution[2])
                    
                    grid_points = np.array(np.meshgrid(x, y, z)).T.reshape(-1, 3)
                    
                    # Interpolate weights on grid
                    weight_field = interpolator(grid_points)
                    weight_field = weight_field.reshape(resolution[0], resolution[1], resolution[2])
                    
                    # Store weight map
                    weight_map = WeightMap(
                        mesh_name="human_body",
                        vertex_weights=vertex_weights,
                        weight_field=weight_field,
                        field_bounds=(bounds_min, bounds_max),
                        resolution=resolution
                    )
                    
                    self.weight_maps["human_body"] = weight_map
                    
                except Exception as e:
                    print(f"Error creating weight field: {e}")
    
    def _cleanup_old_points(self):
        """Remove old LiDAR points"""
        current_time = time.time()
        max_age = 5.0  # Keep points for 5 seconds
        
        self.lidar_points = [
            point for point in self.lidar_points 
            if current_time - point.timestamp < max_age
        ]
    
    def get_mesh_deformation(self, mesh_name: str = "human_body") -> Optional[np.ndarray]:
        """Get mesh deformation based on weight maps"""
        if mesh_name not in self.weight_maps:
            return None
        
        weight_map = self.weight_maps[mesh_name]
        if self.mesh_vertices is None:
            return None
        
        # Calculate deformation for each vertex
        deformations = np.zeros_like(self.mesh_vertices)
        
        for vertex_idx, vertex_pos in enumerate(self.mesh_vertices):
            if vertex_idx in weight_map.vertex_weights:
                weight_value = weight_map.vertex_weights[vertex_idx]
                
                # Apply deformation based on weight and physics
                # Gel-like: viscous deformation
                gel_deformation = weight_value * self.gel_viscosity * 0.1
                
                # Water-like: fluid flow
                water_deformation = weight_value * self.water_elasticity * 0.05
                
                # Combined deformation (radial expansion/contraction)
                total_deformation = (gel_deformation + water_deformation) * vertex_pos
                
                # Add some randomness for organic feel
                noise = np.random.normal(0, 0.001, 3) * weight_value
                total_deformation += noise
                
                deformations[vertex_idx] = total_deformation
        
        return deformations
    
    def get_weight_at_position(self, position: np.ndarray) -> float:
        """Get interpolated weight value at any position"""
        if "human_body" not in self.weight_maps:
            return 0.0
        
        weight_map = self.weight_maps["human_body"]
        
        # Check if position is within bounds
        bounds_min, bounds_max = weight_map.field_bounds
        if np.any(position < bounds_min) or np.any(position > bounds_max):
            return 0.0
        
        # Simple trilinear interpolation
        try:
            from scipy.interpolate import RegularGridInterpolator
            
            x = np.linspace(bounds_min[0], bounds_max[0], weight_map.resolution[0])
            y = np.linspace(bounds_min[1], bounds_max[1], weight_map.resolution[1])
            z = np.linspace(bounds_min[2], bounds_max[2], weight_map.resolution[2])
            
            interpolator = RegularGridInterpolator((x, y, z), weight_map.weight_field)
            return float(interpolator(position))
            
        except Exception:
            return 0.0
    
    def get_system_status(self) -> Dict:
        """Get current LiDAR mapping system status"""
        return {
            "total_lidar_points": len(self.lidar_points),
            "weight_maps": len(self.weight_maps),
            "active_vertices": len(self.weight_maps.get("human_body", {}).get("vertex_weights", {})),
            "max_influence_radius": self.max_influence_radius,
            "decay_rate": self.weight_decay_rate,
            "gel_viscosity": self.gel_viscosity,
            "water_elasticity": self.water_elasticity,
            "mesh_vertices": len(self.mesh_vertices) if self.mesh_vertices is not None else 0
        }


def create_lidar_mesh_mapper(mesh_system=None) -> LiDARMeshMapper:
    """Create LiDAR mesh mapping system"""
    return LiDARMeshMapper(mesh_system)
