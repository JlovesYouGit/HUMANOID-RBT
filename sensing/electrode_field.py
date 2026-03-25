"""
Electrode Field Sensory System

This module provides:
- 2Gamma field generation and management
- Low voltage electrode sensory input
- Mesh-electrode interaction
- Perception-driven movement adjustments
- Real-time field-body interaction
"""

import numpy as np
import asyncio
from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
import time
import math
from scipy.spatial.distance import cdist
from models.joint_system import HumanBodySystem, MovementType
from models.mesh_system import BodyMesh, MeshBodyPart


class ElectrodeType(Enum):
    SENSORY = "sensory"
    ACTUATION = "actuation"
    BIDIRECTIONAL = "bidirectional"


class FieldType(Enum):
    ELECTRIC = "electric"
    MAGNETIC = "magnetic"
    ELECTROMAGNETIC = "electromagnetic"
    GAMMA = "gamma"


@dataclass
class Electrode:
    """Individual electrode with field properties"""
    id: str
    position: np.ndarray
    normal: np.ndarray
    electrode_type: ElectrodeType
    field_type: FieldType
    voltage: float = 0.0
    frequency: float = 0.0
    amplitude: float = 1.0
    sensitivity: float = 1.0
    active: bool = True
    connected_vertices: np.ndarray = field(default_factory=lambda: np.array([]))
    field_radius: float = 0.1


@dataclass
class FieldMeasurement:
    """Field measurement at a point"""
    position: np.ndarray
    field_strength: float
    field_gradient: np.ndarray
    frequency: float
    timestamp: float
    source_electrodes: List[str]


@dataclass
class SensoryInput:
    """Processed sensory input from electrode field"""
    electrode_id: str
    field_strength: float
    gradient_direction: np.ndarray
    proximity_distance: float
    mesh_deformation: float
    movement_adjustment: Dict[str, float]
    confidence: float
    timestamp: float


class ElectrodeFieldSystem:
    """Advanced electrode field system for mesh interaction"""
    
    def __init__(self, body_mesh: BodyMesh, body_system: HumanBodySystem):
        self.body_mesh = body_mesh
        self.body_system = body_system
        
        # Electrode arrays
        self.electrodes: Dict[str, Electrode] = {}
        self.sensory_electrodes: List[str] = []
        self.actuation_electrodes: List[str] = []
        
        # Field parameters
        self.field_strength_2gamma = 2.0  # 2Gamma field strength
        self.field_frequency = 50.0  # Hz
        self.field_decay_rate = 0.95
        self.interaction_threshold = 0.1
        
        # Sensory processing
        self.field_measurements: List[FieldMeasurement] = []
        self.sensory_inputs: List[SensoryInput] = []
        self.perception_callbacks: List[Callable] = []
        
        # Mesh-electrode mapping
        self.vertex_electrode_map: Dict[int, List[str]] = {}
        self.electrode_vertex_map: Dict[str, np.ndarray] = {}
        
        # Movement adjustment parameters
        self.adjustment_sensitivity = 0.5
        self.max_adjustment_angle = 15.0  # degrees
        self.perception_update_rate = 60.0  # Hz
        
        # Initialize electrode system
        self._initialize_electrode_array()
        self._create_mesh_electrode_mapping()
    
    def _initialize_electrode_array(self):
        """Initialize electrode array around the body"""
        # Create sensory electrodes for major body regions
        electrode_configs = [
            # Head region
            {"id": "head_front", "pos": np.array([0.0, 1.7, 0.15]), "type": ElectrodeType.SENSORY},
            {"id": "head_back", "pos": np.array([0.0, 1.7, -0.15]), "type": ElectrodeType.SENSORY},
            {"id": "head_left", "pos": np.array([-0.1, 1.7, 0.0]), "type": ElectrodeType.SENSORY},
            {"id": "head_right", "pos": np.array([0.1, 1.7, 0.0]), "type": ElectrodeType.SENSORY},
            
            # Torso region
            {"id": "chest_front", "pos": np.array([0.0, 1.4, 0.2]), "type": ElectrodeType.SENSORY},
            {"id": "chest_back", "pos": np.array([0.0, 1.4, -0.2]), "type": ElectrodeType.SENSORY},
            {"id": "chest_left", "pos": np.array([-0.2, 1.4, 0.0]), "type": ElectrodeType.SENSORY},
            {"id": "chest_right", "pos": np.array([0.2, 1.4, 0.0]), "type": ElectrodeType.SENSORY},
            
            # Arm regions
            {"id": "left_shoulder", "pos": np.array([-0.15, 1.4, 0.0]), "type": ElectrodeType.BIDIRECTIONAL},
            {"id": "left_elbow", "pos": np.array([-0.3, 1.2, 0.0]), "type": ElectrodeType.BIDIRECTIONAL},
            {"id": "left_wrist", "pos": np.array([-0.35, 1.0, 0.0]), "type": ElectrodeType.BIDIRECTIONAL},
            
            {"id": "right_shoulder", "pos": np.array([0.15, 1.4, 0.0]), "type": ElectrodeType.BIDIRECTIONAL},
            {"id": "right_elbow", "pos": np.array([0.3, 1.2, 0.0]), "type": ElectrodeType.BIDIRECTIONAL},
            {"id": "right_wrist", "pos": np.array([0.35, 1.0, 0.0]), "type": ElectrodeType.BIDIRECTIONAL},
            
            # Leg regions
            {"id": "left_hip", "pos": np.array([-0.1, 1.0, 0.0]), "type": ElectrodeType.BIDIRECTIONAL},
            {"id": "left_knee", "pos": np.array([-0.1, 0.6, 0.0]), "type": ElectrodeType.BIDIRECTIONAL},
            {"id": "left_ankle", "pos": np.array([-0.1, 0.2, 0.0]), "type": ElectrodeType.BIDIRECTIONAL},
            
            {"id": "right_hip", "pos": np.array([0.1, 1.0, 0.0]), "type": ElectrodeType.BIDIRECTIONAL},
            {"id": "right_knee", "pos": np.array([0.1, 0.6, 0.0]), "type": ElectrodeType.BIDIRECTIONAL},
            {"id": "right_ankle", "pos": np.array([0.1, 0.2, 0.0]), "type": ElectrodeType.BIDIRECTIONAL},
        ]
        
        for config in electrode_configs:
            electrode = Electrode(
                id=config["id"],
                position=config["pos"],
                normal=np.array([0.0, 1.0, 0.0]),  # Default upward normal
                electrode_type=config["type"],
                field_type=FieldType.GAMMA,
                voltage=5.0,  # Low voltage operation
                frequency=self.field_frequency,
                amplitude=1.0,
                sensitivity=1.0,
                field_radius=0.2
            )
            
            self.electrodes[electrode.id] = electrode
            
            if electrode.electrode_type in [ElectrodeType.SENSORY, ElectrodeType.BIDIRECTIONAL]:
                self.sensory_electrodes.append(electrode.id)
            
            if electrode.electrode_type in [ElectrodeType.ACTUATION, ElectrodeType.BIDIRECTIONAL]:
                self.actuation_electrodes.append(electrode.id)
    
    def _create_mesh_electrode_mapping(self):
        """Create mapping between mesh vertices and electrodes"""
        for part_name, part in self.body_mesh.parts.items():
            vertices = part.vertices
            
            for i, vertex in enumerate(vertices):
                nearby_electrodes = []
                
                for electrode_id, electrode in self.electrodes.items():
                    distance = np.linalg.norm(vertex - electrode.position)
                    
                    if distance <= electrode.field_radius:
                        nearby_electrodes.append(electrode_id)
                
                if nearby_electrodes:
                    self.vertex_electrode_map[i] = nearby_electrodes
        
        # Create reverse mapping
        for electrode_id, electrode in self.electrodes.items():
            connected_vertices = []
            
            for vertex_idx, nearby_electrodes in self.vertex_electrode_map.items():
                if electrode_id in nearby_electrodes:
                    connected_vertices.append(vertex_idx)
            
            self.electrode_vertex_map[electrode_id] = np.array(connected_vertices)
            electrode.connected_vertices = np.array(connected_vertices)
    
    def calculate_field_at_point(self, point: np.ndarray, 
                               electrode_ids: Optional[List[str]] = None) -> FieldMeasurement:
        """Calculate field strength and gradient at a point"""
        if electrode_ids is None:
            electrode_ids = list(self.electrodes.keys())
        
        total_field = 0.0
        field_gradient = np.zeros(3)
        source_electrodes = []
        
        for electrode_id in electrode_ids:
            electrode = self.electrodes[electrode_id]
            
            if not electrode.active:
                continue
            
            # Calculate distance and direction
            distance_vector = point - electrode.position
            distance = np.linalg.norm(distance_vector)
            
            if distance < 0.001:  # Avoid division by zero
                distance = 0.001
            
            # 2Gamma field calculation with decay
            field_contribution = (self.field_strength_2gamma * electrode.amplitude * 
                                electrode.voltage / (distance ** 2))
            
            # Apply frequency modulation
            time_factor = math.sin(2 * math.pi * electrode.frequency * time.time())
            field_contribution *= (1 + 0.5 * time_factor)
            
            total_field += field_contribution
            field_gradient += field_contribution * distance_vector / distance
            source_electrodes.append(electrode_id)
        
        return FieldMeasurement(
            position=point,
            field_strength=total_field,
            field_gradient=field_gradient,
            frequency=self.field_frequency,
            timestamp=time.time(),
            source_electrodes=source_electrodes
        )
    
    def update_sensory_inputs(self) -> List[SensoryInput]:
        """Update sensory inputs from all sensory electrodes"""
        current_time = time.time()
        sensory_inputs = []
        
        for electrode_id in self.sensory_electrodes:
            electrode = self.electrodes[electrode_id]
            
            # Calculate field at electrode position
            field_measurement = self.calculate_field_at_point(
                electrode.position, [electrode_id]
            )
            
            # Calculate mesh interaction
            mesh_deformation = self._calculate_mesh_deformation(electrode_id)
            
            # Calculate movement adjustments based on field
            movement_adjustments = self._calculate_movement_adjustments(
                electrode_id, field_measurement
            )
            
            # Calculate proximity to mesh vertices
            proximity_distance = self._calculate_proximity_distance(electrode_id)
            
            # Create sensory input
            sensory_input = SensoryInput(
                electrode_id=electrode_id,
                field_strength=field_measurement.field_strength,
                gradient_direction=field_measurement.field_gradient,
                proximity_distance=proximity_distance,
                mesh_deformation=mesh_deformation,
                movement_adjustment=movement_adjustments,
                confidence=self._calculate_confidence(field_measurement),
                timestamp=current_time
            )
            
            sensory_inputs.append(sensory_input)
        
        self.sensory_inputs = sensory_inputs
        return sensory_inputs
    
    def _calculate_mesh_deformation(self, electrode_id: str) -> float:
        """Calculate mesh deformation caused by electrode field"""
        electrode = self.electrodes[electrode_id]
        total_deformation = 0.0
        
        for vertex_idx in electrode.connected_vertices:
            for part_name, part in self.body_mesh.parts.items():
                if vertex_idx < len(part.vertices):
                    vertex = part.vertices[vertex_idx]
                    
                    # Calculate field-induced deformation
                    distance = np.linalg.norm(vertex - electrode.position)
                    if distance < electrode.field_radius:
                        deformation = (electrode.voltage * electrode.amplitude * 
                                     (1 - distance / electrode.field_radius))
                        total_deformation += deformation
        
        return total_deformation / max(1, len(electrode.connected_vertices))
    
    def _calculate_movement_adjustments(self, electrode_id: str, 
                                     field_measurement: FieldMeasurement) -> Dict[str, float]:
        """Calculate movement adjustments based on field input"""
        electrode = self.electrodes[electrode_id]
        adjustments = {}
        
        # Map electrode to body regions and joints
        joint_mappings = {
            "head_front": {"neck": "flexion"},
            "head_back": {"neck": "extension"},
            "head_left": {"neck": "abduction"},
            "head_right": {"neck": "adduction"},
            
            "chest_front": {"lumbar": "flexion"},
            "chest_back": {"lumbar": "extension"},
            "chest_left": {"lumbar": "abduction"},
            "chest_right": {"lumbar": "adduction"},
            
            "left_shoulder": {"glenohumeral": "abduction"},
            "left_elbow": {"humeroulnar": "flexion"},
            "left_wrist": {"radiocarpal": "flexion"},
            
            "right_shoulder": {"glenohumeral": "abduction"},
            "right_elbow": {"humeroulnar": "flexion"},
            "right_wrist": {"radiocarpal": "flexion"},
            
            "left_hip": {"hip": "flexion"},
            "left_knee": {"knee": "flexion"},
            "left_ankle": {"ankle": "dorsiflexion"},
            
            "right_hip": {"hip": "flexion"},
            "right_knee": {"knee": "flexion"},
            "right_ankle": {"ankle": "dorsiflexion"},
        }
        
        if electrode_id in joint_mappings:
            for joint_name, movement_type in joint_mappings[electrode_id].items():
                # Calculate adjustment based on field strength
                field_strength = abs(field_measurement.field_strength)
                
                # Map field strength to angle adjustment
                angle_adjustment = (self.adjustment_sensitivity * field_strength * 
                                  np.sign(field_measurement.field_strength))
                
                # Limit adjustment
                angle_adjustment = np.clip(angle_adjustment, 
                                         -self.max_adjustment_angle, 
                                         self.max_adjustment_angle)
                
                adjustments[f"{joint_name}_{movement_type}"] = angle_adjustment
        
        return adjustments
    
    def _calculate_proximity_distance(self, electrode_id: str) -> float:
        """Calculate average distance from electrode to mesh vertices"""
        electrode = self.electrodes[electrode_id]
        
        if len(electrode.connected_vertices) == 0:
            return float('inf')
        
        total_distance = 0.0
        count = 0
        
        for vertex_idx in electrode.connected_vertices:
            for part_name, part in self.body_mesh.parts.items():
                if vertex_idx < len(part.vertices):
                    vertex = part.vertices[vertex_idx]
                    distance = np.linalg.norm(vertex - electrode.position)
                    total_distance += distance
                    count += 1
        
        return total_distance / count if count > 0 else float('inf')
    
    def _calculate_confidence(self, field_measurement: FieldMeasurement) -> float:
        """Calculate confidence in field measurement"""
        # Confidence based on field strength and number of sources
        field_strength = abs(field_measurement.field_strength)
        num_sources = len(field_measurement.source_electrodes)
        
        # Higher confidence for stronger fields with multiple sources
        confidence = min(1.0, (field_strength / self.field_strength_2gamma) * 
                        (num_sources / len(self.electrodes)))
        
        return confidence
    
    def apply_movement_adjustments(self, sensory_inputs: List[SensoryInput]) -> Dict[str, Dict[str, float]]:
        """Apply movement adjustments based on sensory inputs"""
        applied_adjustments = {}
        
        for sensory_input in sensory_inputs:
            if sensory_input.confidence < 0.3:  # Skip low confidence inputs
                continue
            
            for adjustment_key, angle_adjustment in sensory_input.movement_adjustments.items():
                joint_name, movement_type = adjustment_key.split('_', 1)
                
                if joint_name not in applied_adjustments:
                    applied_adjustments[joint_name] = {}
                
                # Apply adjustment with confidence weighting
                weighted_adjustment = angle_adjustment * sensory_input.confidence
                
                if movement_type in applied_adjustments[joint_name]:
                    applied_adjustments[joint_name][movement_type] += weighted_adjustment
                else:
                    applied_adjustments[joint_name][movement_type] = weighted_adjustment
        
        # Apply adjustments to body system
        for joint_name, movements in applied_adjustments.items():
            for movement_type, adjustment in movements.items():
                try:
                    # Get current joint state
                    joint = self.body_system.get_joint(joint_name)
                    if joint:
                        movement_range = joint.get_movement_range(MovementType(movement_type))
                        if movement_range:
                            current_angle = movement_range.current_angle
                            new_angle = current_angle + adjustment
                            
                            # Apply within limits
                            if movement_range.set_angle(new_angle):
                                # Update body system
                                self.body_system.set_joint_movement(
                                    joint_name, MovementType(movement_type), new_angle
                                )
                except ValueError:
                    continue  # Skip invalid movement types
        
        return applied_adjustments
    
    def set_electrode_parameters(self, electrode_id: str, voltage: float = None,
                                frequency: float = None, amplitude: float = None):
        """Set parameters for a specific electrode"""
        if electrode_id in self.electrodes:
            electrode = self.electrodes[electrode_id]
            
            if voltage is not None:
                electrode.voltage = voltage
            if frequency is not None:
                electrode.frequency = frequency
            if amplitude is not None:
                electrode.amplitude = amplitude
    
    def activate_electrode_pattern(self, pattern_name: str):
        """Activate predefined electrode patterns"""
        patterns = {
            "reach": {
                "right_shoulder": {"voltage": 8.0, "frequency": 60.0},
                "right_elbow": {"voltage": 6.0, "frequency": 50.0},
                "right_wrist": {"voltage": 4.0, "frequency": 40.0},
            },
            "walk": {
                "left_hip": {"voltage": 7.0, "frequency": 30.0},
                "left_knee": {"voltage": 5.0, "frequency": 25.0},
                "right_hip": {"voltage": 7.0, "frequency": 30.0},
                "right_knee": {"voltage": 5.0, "frequency": 25.0},
            },
            "balance": {
                "chest_front": {"voltage": 3.0, "frequency": 20.0},
                "chest_back": {"voltage": 3.0, "frequency": 20.0},
                "left_hip": {"voltage": 4.0, "frequency": 25.0},
                "right_hip": {"voltage": 4.0, "frequency": 25.0},
            }
        }
        
        if pattern_name in patterns:
            for electrode_id, params in patterns[pattern_name].items():
                self.set_electrode_parameters(electrode_id, **params)
    
    def add_perception_callback(self, callback: Callable):
        """Add callback for perception events"""
        self.perception_callbacks.append(callback)
    
    def get_system_status(self) -> Dict:
        """Get current system status"""
        return {
            "total_electrodes": len(self.electrodes),
            "sensory_electrodes": len(self.sensory_electrodes),
            "actuation_electrodes": len(self.actuation_electrodes),
            "field_strength_2gamma": self.field_strength_2gamma,
            "current_sensory_inputs": len(self.sensory_inputs),
            "active_electrodes": sum(1 for e in self.electrodes.values() if e.active),
            "mesh_vertices_mapped": len(self.vertex_electrode_map)
        }


class ElectrodeFieldLoop:
    """Async loop for continuous electrode field processing"""
    
    def __init__(self, field_system: ElectrodeFieldSystem, update_rate: float = 60.0):
        self.field_system = field_system
        self.update_rate = update_rate
        self.dt = 1.0 / update_rate
        self.running = False
        self.task = None
    
    async def start(self):
        """Start the electrode field processing loop"""
        self.running = True
        self.task = asyncio.create_task(self._processing_loop())
    
    async def stop(self):
        """Stop the electrode field processing loop"""
        self.running = False
        if self.task:
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass
    
    async def _processing_loop(self):
        """Main processing loop"""
        while self.running:
            try:
                # Update sensory inputs
                sensory_inputs = self.field_system.update_sensory_inputs()
                
                # Apply movement adjustments
                adjustments = self.field_system.apply_movement_adjustments(sensory_inputs)
                
                # Call perception callbacks
                for callback in self.field_system.perception_callbacks:
                    try:
                        await callback(sensory_inputs, adjustments)
                    except Exception as e:
                        print(f"❌ Error in perception callback: {e}")
                
                # Sleep for update rate
                await asyncio.sleep(self.dt)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"❌ Error in electrode field loop: {e}")
                await asyncio.sleep(0.1)
