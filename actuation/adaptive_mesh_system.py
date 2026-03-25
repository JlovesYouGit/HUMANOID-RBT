#!/usr/bin/env python3
"""
Adaptive Polygonal Mesh System with Automatic Skin Tightening

This system automatically adjusts polygonal mesh dimensions at joint endpoints
and optimizes body dimensions for better coordination and movement performance.
"""

import numpy as np
import asyncio
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from enum import Enum
import time
from scipy.spatial import Delaunay
from scipy.optimize import minimize, differential_evolution
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


class JointType(Enum):
    """Joint types for adaptive mesh adjustment"""
    SHOULDER = "shoulder"
    ELBOW = "elbow"
    WRIST = "wrist"
    HIP = "hip"
    KNEE = "knee"
    ANKLE = "ankle"
    NECK = "neck"
    SPINE = "spine"


class BodyRegion(Enum):
    """Body regions for dimension optimization"""
    HEAD = "head"
    NECK = "neck"
    TORSO = "torso"
    UPPER_ARM = "upper_arm"
    LOWER_ARM = "lower_arm"
    HAND = "hand"
    UPPER_LEG = "upper_leg"
    LOWER_LEG = "lower_leg"
    FOOT = "foot"


@dataclass
class AdaptiveMeshParameters:
    """Parameters for adaptive mesh adjustment"""
    base_skin_thickness: float = 0.005      # 5mm base thickness
    tightening_factor: float = 0.7           # 70% of original at endpoints
    transition_length: float = 0.05         # 5cm transition zone
    min_thickness: float = 0.001           # 1mm minimum thickness
    max_thickness: float = 0.015           # 15mm maximum thickness
    
    # Optimization parameters
    movement_weight: float = 0.4           # Movement optimization weight
    coordination_weight: float = 0.3        # Coordination optimization weight
    aesthetic_weight: float = 0.2           # Aesthetic consistency weight
    performance_weight: float = 0.1        # Performance optimization weight
    
    # CPU computation parameters
    optimization_iterations: int = 100
    convergence_threshold: float = 1e-6
    parallel_processing: bool = True


@dataclass
class JointEndpointData:
    """Data for joint endpoint mesh adjustment"""
    joint_id: str
    joint_type: JointType
    position: np.ndarray
    original_diameter: float
    optimal_diameter: float
    tightening_zone_start: float
    tightening_zone_end: float
    mesh_vertices: List[np.ndarray] = field(default_factory=list)
    skin_thickness_profile: np.ndarray = field(default_factory=lambda: np.zeros(20))
    
    def __post_init__(self):
        """Initialize skin thickness profile"""
        self.skin_thickness_profile = np.linspace(1.0, self.tightening_factor, 20)


@dataclass
class BodyDimensionData:
    """Data for body dimension optimization"""
    region: BodyRegion
    current_dimensions: Dict[str, float]
    optimal_dimensions: Dict[str, float]
    constraints: Dict[str, Tuple[float, float]]
    performance_metrics: Dict[str, float]
    movement_efficiency: float = 0.0
    coordination_score: float = 0.0
    
    def __post_init__(self):
        """Initialize constraints based on anthropometric data"""
        self.constraints = self._get_anthropometric_constraints()
    
    def _get_anthropometric_constraints(self) -> Dict[str, Tuple[float, float]]:
        """Get anthropometric constraints for body region"""
        constraints = {
            BodyRegion.HEAD: {"diameter": (0.15, 0.25), "height": (0.20, 0.30)},
            BodyRegion.NECK: {"diameter": (0.08, 0.15), "length": (0.08, 0.15)},
            BodyRegion.TORSO: {"width": (0.30, 0.50), "depth": (0.20, 0.35), "height": (0.40, 0.70)},
            BodyRegion.UPPER_ARM: {"diameter": (0.06, 0.12), "length": (0.25, 0.40)},
            BodyRegion.LOWER_ARM: {"diameter": (0.05, 0.10), "length": (0.20, 0.35)},
            BodyRegion.HAND: {"width": (0.08, 0.12), "thickness": (0.02, 0.05)},
            BodyRegion.UPPER_LEG: {"diameter": (0.10, 0.18), "length": (0.35, 0.50)},
            BodyRegion.LOWER_LEG: {"diameter": (0.08, 0.15), "length": (0.30, 0.45)},
            BodyRegion.FOOT: {"width": (0.08, 0.15), "length": (0.20, 0.30)}
        }
        return constraints.get(self.region, {})


class CPUMeshOptimizer:
    """CPU-based mesh optimization engine"""
    
    def __init__(self, parameters: AdaptiveMeshParameters):
        self.parameters = parameters
        self.optimization_cache = {}
        self.performance_history = []
        
    def optimize_joint_endpoint(self, joint_data: JointEndpointData, 
                              movement_data: Dict[str, float]) -> JointEndpointData:
        """Optimize mesh dimensions at joint endpoint using CPU"""
        start_time = time.time()
        
        # Define optimization objective
        def objective_function(diameter):
            # Calculate movement efficiency
            movement_efficiency = self._calculate_movement_efficiency(diameter, movement_data)
            
            # Calculate coordination score
            coordination_score = self._calculate_coordination_score(diameter, joint_data)
            
            # Calculate aesthetic penalty
            aesthetic_penalty = self._calculate_aesthetic_penalty(diameter, joint_data.original_diameter)
            
            # Calculate performance impact
            performance_impact = self._calculate_performance_impact(diameter)
            
            # Combined objective (minimize negative impact)
            objective = (
                -self.parameters.movement_weight * movement_efficiency
                -self.parameters.coordination_weight * coordination_score
                + self.parameters.aesthetic_weight * aesthetic_penalty
                + self.parameters.performance_weight * performance_impact
            )
            
            return objective
        
        # Optimization bounds
        bounds = [(joint_data.original_diameter * 0.5, joint_data.original_diameter * 1.2)]
        
        # Run optimization
        if self.parameters.parallel_processing:
            # Use differential evolution for global optimization
            result = differential_evolution(
                objective_function,
                bounds,
                maxiter=self.parameters.optimization_iterations,
                popsize=15,
                tol=self.parameters.convergence_threshold,
                updating='deferred',
                workers=-1  # Use all available CPUs
            )
        else:
            # Use local optimization
            result = minimize(
                objective_function,
                joint_data.original_diameter,
                bounds=bounds,
                method='L-BFGS-B',
                options={'maxiter': self.parameters.optimization_iterations}
            )
        
        # Update joint data with optimal diameter
        joint_data.optimal_diameter = result.x[0]
        
        # Generate skin thickness profile
        joint_data.skin_thickness_profile = self._generate_thickness_profile(joint_data)
        
        # Update mesh vertices
        joint_data.mesh_vertices = self._update_mesh_vertices(joint_data)
        
        optimization_time = time.time() - start_time
        
        # Cache result
        self.optimization_cache[joint_data.joint_id] = {
            'optimal_diameter': joint_data.optimal_diameter,
            'optimization_time': optimization_time,
            'objective_value': result.fun
        }
        
        return joint_data
    
    def optimize_body_dimensions(self, body_data: BodyDimensionData,
                               movement_patterns: Dict[str, List[float]]) -> BodyDimensionData:
        """Optimize body dimensions for better coordination"""
        start_time = time.time()
        
        # Extract current dimensions as vector
        current_dims = list(body_data.current_dimensions.values())
        
        # Define bounds based on constraints
        bounds = []
        for dim_name in body_data.current_dimensions.keys():
            if dim_name in body_data.constraints:
                bounds.append(body_data.constraints[dim_name])
            else:
                # Default bounds (±20% of current)
                current_val = body_data.current_dimensions[dim_name]
                bounds.append((current_val * 0.8, current_val * 1.2))
        
        # Define optimization objective
        def objective_function(dimensions):
            # Update dimensions temporarily
            temp_dims = dict(zip(body_data.current_dimensions.keys(), dimensions))
            
            # Calculate movement efficiency
            movement_eff = self._calculate_body_movement_efficiency(temp_dims, movement_patterns)
            
            # Calculate coordination score
            coord_score = self._calculate_body_coordination(temp_dims)
            
            # Calculate aesthetic consistency
            aesthetic_score = self._calculate_aesthetic_consistency(temp_dims, body_data.region)
            
            # Calculate performance metrics
            perf_metrics = self._calculate_body_performance(temp_dims)
            
            # Combined objective
            objective = (
                -self.parameters.movement_weight * movement_eff
                -self.parameters.coordination_weight * coord_score
                -self.parameters.aesthetic_weight * aesthetic_score
                + self.parameters.performance_weight * perf_metrics
            )
            
            return objective
        
        # Run optimization
        if self.parameters.parallel_processing:
            result = differential_evolution(
                objective_function,
                bounds,
                maxiter=self.parameters.optimization_iterations,
                popsize=20,
                tol=self.parameters.convergence_threshold,
                updating='deferred',
                workers=-1
            )
        else:
            result = minimize(
                objective_function,
                current_dims,
                bounds=bounds,
                method='L-BFGS-B',
                options={'maxiter': self.parameters.optimization_iterations}
            )
        
        # Update optimal dimensions
        body_data.optimal_dimensions = dict(zip(body_data.current_dimensions.keys(), result.x))
        
        # Update performance metrics
        body_data.movement_efficiency = self._calculate_body_movement_efficiency(
            body_data.optimal_dimensions, movement_patterns)
        body_data.coordination_score = self._calculate_body_coordination(body_data.optimal_dimensions)
        
        optimization_time = time.time() - start_time
        
        # Store in performance history
        self.performance_history.append({
            'region': body_data.region.value,
            'optimization_time': optimization_time,
            'improvement': body_data.movement_efficiency - 0.5,  # Baseline
            'optimal_dims': body_data.optimal_dimensions.copy()
        })
        
        return body_data
    
    def _calculate_movement_efficiency(self, diameter: float, movement_data: Dict[str, float]) -> float:
        """Calculate movement efficiency for given diameter"""
        # Simulate movement efficiency based on diameter
        # Optimal range provides best efficiency
        optimal_range = (0.08, 0.12)  # 8-12cm optimal diameter
        
        if optimal_range[0] <= diameter <= optimal_range[1]:
            efficiency = 1.0
        elif diameter < optimal_range[0]:
            # Too small - reduced efficiency
            efficiency = diameter / optimal_range[0]
        else:
            # Too large - reduced efficiency
            efficiency = optimal_range[1] / diameter
        
        # Apply movement data influence
        if 'velocity' in movement_data:
            velocity_factor = np.clip(movement_data['velocity'] / 2.0, 0.5, 1.5)
            efficiency *= velocity_factor
        
        return np.clip(efficiency, 0.0, 1.0)
    
    def _calculate_coordination_score(self, diameter: float, joint_data: JointEndpointData) -> float:
        """Calculate coordination score for joint"""
        # Coordination improves with optimal diameter
        base_score = 1.0 - abs(diameter - joint_data.optimal_diameter) / joint_data.original_diameter
        
        # Joint-specific coordination factors
        joint_factors = {
            JointType.WRIST: 1.2,      # Wrist needs precise coordination
            JointType.ANKLE: 1.2,      # Ankle needs precise coordination
            JointType.ELBOW: 1.1,      # Elbow needs good coordination
            JointType.KNEE: 1.1,        # Knee needs good coordination
            JointType.SHOULDER: 1.0,    # Shoulder standard coordination
            JointType.HIP: 1.0,         # Hip standard coordination
        }
        
        factor = joint_factors.get(joint_data.joint_type, 1.0)
        
        return np.clip(base_score * factor, 0.0, 1.0)
    
    def _calculate_aesthetic_penalty(self, diameter: float, original_diameter: float) -> float:
        """Calculate aesthetic penalty for dimension changes"""
        # Penalty increases with deviation from original
        deviation = abs(diameter - original_diameter) / original_diameter
        
        # Aesthetic penalty follows exponential curve
        penalty = np.exp(deviation * 2) - 1
        
        return np.clip(penalty, 0.0, 1.0)
    
    def _calculate_performance_impact(self, diameter: float) -> float:
        """Calculate performance impact of diameter change"""
        # Performance impact based on computational complexity
        # Larger diameter = more mesh vertices = higher computational cost
        vertex_count = int(100 * (diameter / 0.1) ** 2)  # Quadratic scaling
        
        # Normalize to 0-1 range
        max_vertices = 1000
        impact = vertex_count / max_vertices
        
        return np.clip(impact, 0.0, 1.0)
    
    def _generate_thickness_profile(self, joint_data: JointEndpointData) -> np.ndarray:
        """Generate skin thickness profile along joint"""
        profile_length = 20
        profile = np.ones(profile_length)
        
        # Create tightening profile
        for i in range(profile_length):
            position = i / (profile_length - 1)
            
            if position < joint_data.tightening_zone_start:
                # Normal thickness
                profile[i] = 1.0
            elif position > joint_data.tightening_zone_end:
                # Tightened thickness
                profile[i] = joint_data.tightening_factor
            else:
                # Transition zone
                transition_pos = (position - joint_data.tightening_zone_start) / \
                               (joint_data.tightening_zone_end - joint_data.tightening_zone_start)
                profile[i] = 1.0 - (1.0 - joint_data.tightening_factor) * transition_pos
        
        return profile
    
    def _update_mesh_vertices(self, joint_data: JointEndpointData) -> List[np.ndarray]:
        """Update mesh vertices based on optimal diameter"""
        vertices = []
        
        # Generate cylindrical mesh around joint
        num_segments = 16
        num_rings = 10
        
        for ring in range(num_rings):
            ring_vertices = []
            ring_position = ring / (num_rings - 1)
            
            # Apply thickness profile
            thickness_factor = joint_data.skin_thickness_profile[int(ring_position * 19)]
            current_radius = joint_data.optimal_diameter / 2.0 * thickness_factor
            
            for segment in range(num_segments):
                angle = 2 * np.pi * segment / num_segments
                
                x = current_radius * np.cos(angle)
                y = current_radius * np.sin(angle)
                z = ring_position * 0.1  # 10cm length
                
                vertex = joint_data.position + np.array([x, y, z])
                ring_vertices.append(vertex)
            
            vertices.append(np.array(ring_vertices))
        
        return vertices
    
    def _calculate_body_movement_efficiency(self, dimensions: Dict[str, float], 
                                         movement_patterns: Dict[str, List[float]]) -> float:
        """Calculate overall body movement efficiency"""
        efficiency = 0.0
        total_weight = 0.0
        
        for pattern_name, pattern_data in movement_patterns.items():
            # Pattern-specific efficiency calculation
            if pattern_name == 'walking':
                efficiency += self._calculate_walking_efficiency(dimensions, pattern_data)
                total_weight += 1.0
            elif pattern_name == 'reaching':
                efficiency += self._calculate_reaching_efficiency(dimensions, pattern_data)
                total_weight += 1.0
            elif pattern_name == 'grasping':
                efficiency += self._calculate_grasping_efficiency(dimensions, pattern_data)
                total_weight += 1.0
            else:
                # Generic efficiency calculation
                efficiency += self._calculate_generic_efficiency(dimensions, pattern_data)
                total_weight += 1.0
        
        return efficiency / total_weight if total_weight > 0 else 0.5
    
    def _calculate_body_coordination(self, dimensions: Dict[str, float]) -> float:
        """Calculate body coordination score"""
        # Coordination based on proportional relationships
        coordination_score = 1.0
        
        # Check key proportional relationships
        if 'width' in dimensions and 'depth' in dimensions:
            # Torso width-depth ratio should be around 1.4
            ratio = dimensions['width'] / dimensions['depth']
            ideal_ratio = 1.4
            ratio_score = 1.0 - abs(ratio - ideal_ratio) / ideal_ratio
            coordination_score *= ratio_score
        
        if 'diameter' in dimensions and 'length' in dimensions:
            # Limb length-diameter ratio
            ratio = dimensions['length'] / dimensions['diameter']
            ideal_ratio = 6.0  # Length should be ~6x diameter
            ratio_score = 1.0 - abs(ratio - ideal_ratio) / ideal_ratio
            coordination_score *= ratio_score
        
        return np.clip(coordination_score, 0.0, 1.0)
    
    def _calculate_aesthetic_consistency(self, dimensions: Dict[str, float], region: BodyRegion) -> float:
        """Calculate aesthetic consistency score"""
        # Aesthetic consistency based on anthropometric ratios
        consistency_score = 1.0
        
        # Region-specific aesthetic checks
        if region == BodyRegion.TORSO:
            if 'width' in dimensions and 'height' in dimensions:
                # Torso height-width ratio
                ratio = dimensions['height'] / dimensions['width']
                ideal_ratio = 2.0  # Height should be ~2x width
                consistency_score *= 1.0 - abs(ratio - ideal_ratio) / ideal_ratio
        
        elif region in [BodyRegion.UPPER_ARM, BodyRegion.LOWER_ARM]:
            if 'diameter' in dimensions and 'length' in dimensions:
                # Arm proportions
                ratio = dimensions['length'] / dimensions['diameter']
                ideal_ratio = 6.5
                consistency_score *= 1.0 - abs(ratio - ideal_ratio) / ideal_ratio
        
        elif region in [BodyRegion.UPPER_LEG, BodyRegion.LOWER_LEG]:
            if 'diameter' in dimensions and 'length' in dimensions:
                # Leg proportions
                ratio = dimensions['length'] / dimensions['diameter']
                ideal_ratio = 5.5
                consistency_score *= 1.0 - abs(ratio - ideal_ratio) / ideal_ratio
        
        return np.clip(consistency_score, 0.0, 1.0)
    
    def _calculate_body_performance(self, dimensions: Dict[str, float]) -> float:
        """Calculate performance impact of body dimensions"""
        # Performance based on computational complexity
        total_surface_area = 0.0
        
        # Estimate surface area from dimensions
        for dim_name, dim_value in dimensions.items():
            if 'diameter' in dim_name:
                # Cylindrical surface area
                length = dimensions.get('length', dim_value * 6)  # Default length
                surface_area = 2 * np.pi * (dim_value / 2) * length
                total_surface_area += surface_area
            elif 'width' in dim_name and 'height' in dim_name:
                # Rectangular surface area
                depth = dimensions.get('depth', dim_value * 0.7)
                surface_area = 2 * (dim_value * depth + dim_value * dimensions['height'] + depth * dimensions['height'])
                total_surface_area += surface_area
        
        # Normalize performance impact
        max_surface_area = 2.0  # 2 square meters
        performance_impact = total_surface_area / max_surface_area
        
        return np.clip(performance_impact, 0.0, 1.0)
    
    # Movement-specific efficiency calculations
    def _calculate_walking_efficiency(self, dimensions: Dict[str, float], pattern_data: List[float]) -> float:
        """Calculate walking efficiency"""
        # Walking efficiency depends on leg proportions
        if 'diameter' in dimensions and 'length' in dimensions:
            stride_length = dimensions['length'] * 0.8  # ~80% of leg length
            step_frequency = pattern_data[0] if len(pattern_data) > 0 else 2.0  # Hz
            
            # Optimal walking speed
            walking_speed = stride_length * step_frequency
            optimal_speed = 1.4  # m/s average walking speed
            
            efficiency = 1.0 - abs(walking_speed - optimal_speed) / optimal_speed
            return np.clip(efficiency, 0.0, 1.0)
        
        return 0.5
    
    def _calculate_reaching_efficiency(self, dimensions: Dict[str, float], pattern_data: List[float]) -> float:
        """Calculate reaching efficiency"""
        # Reaching efficiency depends on arm length and proportions
        if 'length' in dimensions:
            reach_distance = dimensions['length'] * 0.9  # ~90% of arm length
            
            # Optimal reaching distance for human
            optimal_reach = 0.7  # meters
            
            efficiency = 1.0 - abs(reach_distance - optimal_reach) / optimal_reach
            return np.clip(efficiency, 0.0, 1.0)
        
        return 0.5
    
    def _calculate_grasping_efficiency(self, dimensions: Dict[str, float], pattern_data: List[float]) -> float:
        """Calculate grasping efficiency"""
        # Grasping efficiency depends on hand proportions
        if 'width' in dimensions and 'thickness' in dimensions:
            # Hand width should be proportional to thickness
            ratio = dimensions['width'] / dimensions['thickness']
            ideal_ratio = 3.0  # Hand should be ~3x as wide as thick
            
            efficiency = 1.0 - abs(ratio - ideal_ratio) / ideal_ratio
            return np.clip(efficiency, 0.0, 1.0)
        
        return 0.5
    
    def _calculate_generic_efficiency(self, dimensions: Dict[str, float], pattern_data: List[float]) -> float:
        """Calculate generic movement efficiency"""
        # Generic efficiency based on dimension consistency
        if len(dimensions) > 0:
            # Calculate coefficient of variation
            values = list(dimensions.values())
            mean_val = np.mean(values)
            std_val = np.std(values)
            
            if mean_val > 0:
                cv = std_val / mean_val
                # Lower CV is better for efficiency
                efficiency = 1.0 - np.clip(cv, 0.0, 1.0)
                return efficiency
        
        return 0.5


class AdaptivePolygonalMeshSystem:
    """Main adaptive polygonal mesh system"""
    
    def __init__(self, parameters: AdaptiveMeshParameters = None):
        self.parameters = parameters or AdaptiveMeshParameters()
        self.cpu_optimizer = CPUMeshOptimizer(self.parameters)
        
        # Joint endpoints
        self.joint_endpoints: Dict[str, JointEndpointData] = {}
        
        # Body regions
        self.body_regions: Dict[str, BodyDimensionData] = {}
        
        # Movement patterns
        self.movement_patterns: Dict[str, List[float]] = {}
        
        # System state
        self.is_initialized = False
        self.optimization_count = 0
        
        # Initialize system
        self._initialize_system()
    
    def _initialize_system(self):
        """Initialize the adaptive mesh system"""
        print("🔧 Initializing Adaptive Polygonal Mesh System...")
        
        # Initialize joint endpoints
        self._initialize_joint_endpoints()
        
        # Initialize body regions
        self._initialize_body_regions()
        
        # Initialize movement patterns
        self._initialize_movement_patterns()
        
        self.is_initialized = True
        print("✅ Adaptive Polygonal Mesh System initialized")
    
    def _initialize_joint_endpoints(self):
        """Initialize joint endpoint data"""
        joint_configs = [
            # Upper body
            ("left_shoulder", JointType.SHOULDER, np.array([-0.2, 0.3, 0.6]), 0.12),
            ("right_shoulder", JointType.SHOULDER, np.array([0.2, 0.3, 0.6]), 0.12),
            ("left_elbow", JointType.ELBOW, np.array([-0.35, 0.2, 0.4]), 0.08),
            ("right_elbow", JointType.ELBOW, np.array([0.35, 0.2, 0.4]), 0.08),
            ("left_wrist", JointType.WRIST, np.array([-0.45, 0.1, 0.2]), 0.06),
            ("right_wrist", JointType.WRIST, np.array([0.45, 0.1, 0.2]), 0.06),
            
            # Lower body
            ("left_hip", JointType.HIP, np.array([-0.15, 0.0, -0.1]), 0.15),
            ("right_hip", JointType.HIP, np.array([0.15, 0.0, -0.1]), 0.15),
            ("left_knee", JointType.KNEE, np.array([-0.12, 0.0, -0.4]), 0.10),
            ("right_knee", JointType.KNEE, np.array([0.12, 0.0, -0.4]), 0.10),
            ("left_ankle", JointType.ANKLE, np.array([-0.08, 0.0, -0.7]), 0.08),
            ("right_ankle", JointType.ANKLE, np.array([0.08, 0.0, -0.7]), 0.08),
            
            # Spine
            ("neck_top", JointType.NECK, np.array([0.0, 0.0, 0.8]), 0.10),
            ("neck_bottom", JointType.NECK, np.array([0.0, 0.0, 0.6]), 0.12),
        ]
        
        for joint_id, joint_type, position, diameter in joint_configs:
            joint_data = JointEndpointData(
                joint_id=joint_id,
                joint_type=joint_type,
                position=position,
                original_diameter=diameter,
                optimal_diameter=diameter,
                tightening_zone_start=0.7,
                tightening_zone_end=0.9
            )
            
            self.joint_endpoints[joint_id] = joint_data
    
    def _initialize_body_regions(self):
        """Initialize body region data"""
        region_configs = [
            (BodyRegion.HEAD, {"diameter": 0.20, "height": 0.25}),
            (BodyRegion.NECK, {"diameter": 0.10, "length": 0.10}),
            (BodyRegion.TORSO, {"width": 0.40, "depth": 0.25, "height": 0.50}),
            (BodyRegion.UPPER_ARM, {"diameter": 0.08, "length": 0.30}),
            (BodyRegion.LOWER_ARM, {"diameter": 0.06, "length": 0.25}),
            (BodyRegion.HAND, {"width": 0.10, "thickness": 0.03}),
            (BodyRegion.UPPER_LEG, {"diameter": 0.12, "length": 0.40}),
            (BodyRegion.LOWER_LEG, {"diameter": 0.10, "length": 0.35}),
            (BodyRegion.FOOT, {"width": 0.10, "length": 0.25}),
        ]
        
        for region, dimensions in region_configs:
            body_data = BodyDimensionData(
                region=region,
                current_dimensions=dimensions,
                optimal_dimensions=dimensions.copy()
            )
            
            self.body_regions[region.value] = body_data
    
    def _initialize_movement_patterns(self):
        """Initialize movement pattern data"""
        self.movement_patterns = {
            "walking": [2.0, 1.8, 2.2, 1.9],  # Step frequency in Hz
            "reaching": [0.5, 0.8, 0.6, 0.7],  # Reach speed in m/s
            "grasping": [2.5, 3.0, 2.8, 2.7],  # Grasp speed in Hz
            "running": [3.5, 3.2, 3.8, 3.3],  # Step frequency in Hz
            "jumping": [1.0, 1.2, 0.9, 1.1],  # Jump frequency in Hz
        }
    
    async def optimize_all_joints(self, movement_data: Dict[str, Dict[str, float]] = None) -> Dict[str, JointEndpointData]:
        """Optimize all joint endpoints"""
        print("🎯 Optimizing all joint endpoints...")
        
        if movement_data is None:
            movement_data = {joint_id: {"velocity": 1.0} for joint_id in self.joint_endpoints.keys()}
        
        optimized_joints = {}
        
        # Optimize each joint
        for joint_id, joint_data in self.joint_endpoints.items():
            joint_movement_data = movement_data.get(joint_id, {"velocity": 1.0})
            
            # Run optimization
            optimized_joint = await self._run_joint_optimization(joint_data, joint_movement_data)
            optimized_joints[joint_id] = optimized_joint
            
            self.optimization_count += 1
        
        print(f"✅ Optimized {len(optimized_joints)} joint endpoints")
        return optimized_joints
    
    async def _run_joint_optimization(self, joint_data: JointEndpointData, 
                                   movement_data: Dict[str, float]) -> JointEndpointData:
        """Run joint optimization in separate thread"""
        loop = asyncio.get_event_loop()
        
        # Run CPU-intensive optimization in thread pool
        optimized_joint = await loop.run_in_executor(
            None, 
            self.cpu_optimizer.optimize_joint_endpoint, 
            joint_data, 
            movement_data
        )
        
        return optimized_joint
    
    async def optimize_body_regions(self) -> Dict[str, BodyDimensionData]:
        """Optimize all body regions"""
        print("📐 Optimizing body dimensions...")
        
        optimized_regions = {}
        
        # Optimize each region
        for region_id, body_data in self.body_regions.items():
            # Get relevant movement patterns
            relevant_patterns = self._get_relevant_patterns(body_data.region)
            
            # Run optimization
            optimized_region = await self._run_body_optimization(body_data, relevant_patterns)
            optimized_regions[region_id] = optimized_region
        
        print(f"✅ Optimized {len(optimized_regions)} body regions")
        return optimized_regions
    
    async def _run_body_optimization(self, body_data: BodyDimensionData, 
                                   movement_patterns: Dict[str, List[float]]) -> BodyDimensionData:
        """Run body optimization in separate thread"""
        loop = asyncio.get_event_loop()
        
        # Run CPU-intensive optimization in thread pool
        optimized_body = await loop.run_in_executor(
            None,
            self.cpu_optimizer.optimize_body_dimensions,
            body_data,
            movement_patterns
        )
        
        return optimized_body
    
    def _get_relevant_patterns(self, region: BodyRegion) -> Dict[str, List[float]]:
        """Get movement patterns relevant to body region"""
        pattern_mapping = {
            BodyRegion.LOWER_LEG: ["walking", "running", "jumping"],
            BodyRegion.FOOT: ["walking", "running", "jumping"],
            BodyRegion.UPPER_LEG: ["walking", "running", "jumping"],
            BodyRegion.UPPER_ARM: ["reaching", "grasping"],
            BodyRegion.LOWER_ARM: ["reaching", "grasping"],
            BodyRegion.HAND: ["grasping"],
            BodyRegion.TORSO: ["walking", "running", "reaching"],
            BodyRegion.NECK: ["reaching"],
            BodyRegion.HEAD: ["reaching"],
        }
        
        relevant_pattern_names = pattern_mapping.get(region, ["walking", "reaching"])
        return {name: self.movement_patterns[name] for name in relevant_pattern_names 
                if name in self.movement_patterns}
    
    def get_optimization_results(self) -> Dict[str, Any]:
        """Get comprehensive optimization results"""
        return {
            "joint_endpoints": {
                joint_id: {
                    "original_diameter": joint.original_diameter,
                    "optimal_diameter": joint.optimal_diameter,
                    "improvement": (joint.original_diameter - joint.optimal_diameter) / joint.original_diameter,
                    "tightening_factor": joint.tightening_factor,
                    "mesh_vertices_count": len(joint.mesh_vertices)
                }
                for joint_id, joint in self.joint_endpoints.items()
            },
            "body_regions": {
                region_id: {
                    "current_dimensions": body.current_dimensions,
                    "optimal_dimensions": body.optimal_dimensions,
                    "movement_efficiency": body.movement_efficiency,
                    "coordination_score": body.coordination_score,
                    "improvement": body.movement_efficiency - 0.5
                }
                for region_id, body in self.body_regions.items()
            },
            "optimization_stats": {
                "total_optimizations": self.optimization_count,
                "cpu_cache_size": len(self.cpu_optimizer.optimization_cache),
                "performance_history_count": len(self.cpu_optimizer.performance_history),
                "parallel_processing": self.parameters.parallel_processing
            }
        }
    
    def export_mesh_data(self, filepath: str):
        """Export optimized mesh data to file"""
        mesh_data = {
            "export_timestamp": time.time(),
            "parameters": {
                "base_skin_thickness": self.parameters.base_skin_thickness,
                "tightening_factor": self.parameters.tightening_factor,
                "optimization_iterations": self.parameters.optimization_iterations
            },
            "joint_endpoints": {},
            "body_regions": {},
            "optimization_results": self.get_optimization_results()
        }
        
        # Export joint endpoints
        for joint_id, joint in self.joint_endpoints.items():
            mesh_data["joint_endpoints"][joint_id] = {
                "joint_type": joint.joint_type.value,
                "position": joint.position.tolist(),
                "original_diameter": joint.original_diameter,
                "optimal_diameter": joint.optimal_diameter,
                "skin_thickness_profile": joint.skin_thickness_profile.tolist(),
                "mesh_vertices": [vertices.tolist() for vertices in joint.mesh_vertices]
            }
        
        # Export body regions
        for region_id, body in self.body_regions.items():
            mesh_data["body_regions"][region_id] = {
                "region": body.region.value,
                "current_dimensions": body.current_dimensions,
                "optimal_dimensions": body.optimal_dimensions,
                "constraints": body.constraints,
                "movement_efficiency": body.movement_efficiency,
                "coordination_score": body.coordination_score
            }
        
        import json
        with open(filepath, 'w') as f:
            json.dump(mesh_data, f, indent=2)
        
        print(f"📁 Mesh data exported to {filepath}")


# Factory function
def create_adaptive_mesh_system(parameters: AdaptiveMeshParameters = None) -> AdaptivePolygonalMeshSystem:
    """Create adaptive polygonal mesh system"""
    return AdaptivePolygonalMeshSystem(parameters)


# Example usage
async def demo_adaptive_mesh_system():
    """Demonstrate adaptive mesh system"""
    print("🎯 Adaptive Polygonal Mesh System Demo")
    
    # Create system with custom parameters
    parameters = AdaptiveMeshParameters(
        tightening_factor=0.65,  # Tighten to 65% at endpoints
        movement_weight=0.5,      # Prioritize movement optimization
        coordination_weight=0.3,  # Good coordination
        parallel_processing=True   # Use all CPU cores
    )
    
    system = create_adaptive_mesh_system(parameters)
    
    # Demo 1: Optimize joint endpoints
    print("\n1. Optimizing joint endpoints...")
    
    # Simulate movement data
    movement_data = {
        "left_wrist": {"velocity": 2.5, "frequency": 3.0},
        "right_wrist": {"velocity": 2.8, "frequency": 3.2},
        "left_ankle": {"velocity": 1.8, "frequency": 2.0},
        "right_ankle": {"velocity": 1.9, "frequency": 2.1},
        "left_elbow": {"velocity": 3.2, "frequency": 1.5},
        "right_elbow": {"velocity": 3.0, "frequency": 1.4}
    }
    
    optimized_joints = await system.optimize_all_joints(movement_data)
    
    print(f"  Optimized {len(optimized_joints)} joints")
    for joint_id, joint in list(optimized_joints.items())[:3]:
        improvement = (joint.original_diameter - joint.optimal_diameter) / joint.original_diameter * 100
        print(f"    {joint_id}: {joint.original_diameter:.3f} → {joint.optimal_diameter:.3f}m ({improvement:+.1f}%)")
    
    await asyncio.sleep(2.0)
    
    # Demo 2: Optimize body regions
    print("\n2. Optimizing body regions...")
    
    optimized_regions = await system.optimize_body_regions()
    
    print(f"  Optimized {len(optimized_regions)} regions")
    for region_id, region in list(optimized_regions.items())[:3]:
        print(f"    {region_id}:")
        print(f"      Movement efficiency: {region.movement_efficiency:.3f}")
        print(f"      Coordination score: {region.coordination_score:.3f}")
        print(f"      Dimensions improved: {len([k for k, v in region.optimal_dimensions.items() if v != region.current_dimensions[k]])}")
    
    await asyncio.sleep(2.0)
    
    # Demo 3: Show optimization results
    print("\n3. Optimization results:")
    
    results = system.get_optimization_results()
    
    print(f"  Total optimizations: {results['optimization_stats']['total_optimizations']}")
    print(f"  CPU cache entries: {results['optimization_stats']['cpu_cache_size']}")
    print(f"  Performance history: {results['optimization_stats']['performance_history_count']}")
    
    # Show joint improvements
    joint_improvements = [v["improvement"] for v in results["joint_endpoints"].values()]
    avg_joint_improvement = np.mean(joint_improvements) if joint_improvements else 0
    print(f"  Average joint improvement: {avg_joint_improvement:.2%}")
    
    # Show body region improvements
    region_improvements = [v["improvement"] for v in results["body_regions"].values()]
    avg_region_improvement = np.mean(region_improvements) if region_improvements else 0
    print(f"  Average region improvement: {avg_region_improvement:.2%}")
    
    await asyncio.sleep(2.0)
    
    # Demo 4: Export mesh data
    print("\n4. Exporting mesh data...")
    
    system.export_mesh_data("adaptive_mesh_data.json")
    
    await asyncio.sleep(2.0)
    
    # Demo 5: Show specific joint details
    print("\n5. Joint endpoint details:")
    
    # Show wrist details (tightened joints)
    wrist_joints = ["left_wrist", "right_wrist"]
    for joint_id in wrist_joints:
        if joint_id in optimized_joints:
            joint = optimized_joints[joint_id]
            print(f"  {joint_id} ({joint.joint_type.value}):")
            print(f"    Position: {joint.position}")
            print(f"    Diameter: {joint.original_diameter:.3f} → {joint.optimal_diameter:.3f}m")
            print(f"    Tightening: {joint.tightening_factor:.1%}")
            print(f"    Mesh vertices: {len(joint.mesh_vertices)} rings × {len(joint.mesh_vertices[0]) if joint.mesh_vertices else 0} segments")
            print(f"    Thickness profile: {joint.skin_thickness_profile[:5]}...")
    
    await asyncio.sleep(2.0)
    
    # Demo 6: Show body region details
    print("\n6. Body region details:")
    
    # Show arm and leg details
    important_regions = ["UPPER_ARM", "LOWER_ARM", "UPPER_LEG", "LOWER_LEG"]
    for region_name in important_regions:
        if region_name in optimized_regions:
            region = optimized_regions[region_name]
            print(f"  {region_name}:")
            print(f"    Current dims: {region.current_dimensions}")
            print(f"    Optimal dims: {region.optimal_dimensions}")
            print(f"    Movement efficiency: {region.movement_efficiency:.3f}")
            print(f"    Coordination score: {region.coordination_score:.3f}")
    
    print("\n🎉 Adaptive Mesh System Demo Complete!")


if __name__ == "__main__":
    asyncio.run(demo_adaptive_mesh_system())
