import numpy as np
import trimesh
import open3d as o3d
from typing import Dict, List, Tuple, Optional
from pydantic import BaseModel
import json
import struct
from pathlib import Path


class MeshLoader:
    """Advanced mesh loader for various 3D formats with skeleton integration"""
    
    @staticmethod
    def load_blend_file(file_path: str) -> Optional[Dict]:
        """
        Load Blender file and extract mesh and skeleton data
        Note: Requires Blender Python API or external conversion
        """
        try:
            # For now, we'll create a placeholder that suggests Blender export
            # In production, you'd use bpy (Blender Python API) or convert to OBJ/FBX
            print(f"⚠️  Blender file detected: {file_path}")
            print("💡 Export to OBJ or FBX format for direct loading")
            return None
        except Exception as e:
            print(f"❌ Error loading Blender file: {e}")
            return None
    
    @staticmethod
    def load_obj_file(file_path: str) -> Optional[Dict]:
        """Load OBJ file with mesh data"""
        try:
            mesh = trimesh.load(file_path)
            return {
                'vertices': np.array(mesh.vertices),
                'faces': np.array(mesh.faces),
                'vertex_normals': np.array(mesh.vertex_normals) if hasattr(mesh, 'vertex_normals') else None
            }
        except Exception as e:
            print(f"❌ Error loading OBJ file: {e}")
            return None
    
    @staticmethod
    def load_fbx_file(file_path: str) -> Optional[Dict]:
        """Load FBX file with mesh and skeleton data"""
        try:
            # FBX loading requires additional libraries like fbx-sdk or blender
            print(f"⚠️  FBX file detected: {file_path}")
            print("💡 Convert to OBJ format for direct loading")
            return None
        except Exception as e:
            print(f"❌ Error loading FBX file: {e}")
            return None
    
    @staticmethod
    def create_rigged_character_from_blend(blend_path: str) -> Optional['RiggedCharacter']:
        """
        Create a rigged character from Blender file
        This is a placeholder - in production you'd use Blender's Python API
        """
        # For demonstration, we'll create a simplified rigged character
        # that matches the lowpolyboy structure
        
        # Create basic humanoid mesh based on typical lowpoly character proportions
        vertices, faces = MeshLoader._create_humanoid_mesh()
        
        # Define skeleton joints based on typical humanoid rigging
        skeleton = MeshLoader._create_humanoid_skeleton()
        
        # Create skinning weights (vertex-joint associations)
        skinning_weights = MeshLoader._create_skinning_weights(vertices, skeleton)
        
        return RiggedCharacter(
            name="lowpolyboy",
            vertices=vertices,
            faces=faces,
            skeleton=skeleton,
            skinning_weights=skinning_weights
        )
    
    @staticmethod
    def _create_humanoid_mesh() -> Tuple[np.ndarray, np.ndarray]:
        """Create a basic humanoid mesh structure"""
        vertices = []
        faces = []
        
        # Head (simplified cube)
        head_size = 0.15
        head_height = 1.7
        head_vertices = [
            [-head_size, head_height - head_size, -head_size],
            [head_size, head_height - head_size, -head_size],
            [head_size, head_height + head_size, -head_size],
            [-head_size, head_height + head_size, -head_size],
            [-head_size, head_height - head_size, head_size],
            [head_size, head_height - head_size, head_size],
            [head_size, head_height + head_size, head_size],
            [-head_size, head_height + head_size, head_size],
        ]
        
        head_start = len(vertices)
        vertices.extend(head_vertices)
        
        # Head faces
        head_faces = [
            [0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
            [0, 4, 5], [0, 5, 1], [2, 6, 7], [2, 7, 3],
            [0, 3, 7], [0, 7, 4], [1, 5, 6], [1, 6, 2]
        ]
        faces.extend([[f + head_start for f in face] for face in head_faces])
        
        # Torso (rectangular prism)
        torso_width = 0.3
        torso_depth = 0.2
        torso_height = 0.6
        torso_bottom = 1.1
        
        torso_vertices = [
            [-torso_width/2, torso_bottom, -torso_depth/2],
            [torso_width/2, torso_bottom, -torso_depth/2],
            [torso_width/2, torso_bottom + torso_height, -torso_depth/2],
            [-torso_width/2, torso_bottom + torso_height, -torso_depth/2],
            [-torso_width/2, torso_bottom, torso_depth/2],
            [torso_width/2, torso_bottom, torso_depth/2],
            [torso_width/2, torso_bottom + torso_height, torso_depth/2],
            [-torso_width/2, torso_bottom + torso_height, torso_depth/2],
        ]
        
        torso_start = len(vertices)
        vertices.extend(torso_vertices)
        
        # Torso faces
        torso_faces = [
            [0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
            [0, 4, 5], [0, 5, 1], [2, 6, 7], [2, 7, 3],
            [0, 3, 7], [0, 7, 4], [1, 5, 6], [1, 6, 2]
        ]
        faces.extend([[f + torso_start for f in face] for face in torso_faces])
        
        # Arms (simplified cylinders)
        arm_length = 0.3
        arm_radius = 0.05
        shoulder_height = 1.4
        
        # Left arm
        left_arm_vertices = []
        left_arm_start = len(vertices)
        
        # Create cylinder vertices for left arm
        segments = 8
        for i in range(segments):
            angle = 2 * np.pi * i / segments
            x = -torso_width/2 - arm_radius * np.cos(angle)
            z = arm_radius * np.sin(angle)
            left_arm_vertices.append([x, shoulder_height, z])
            left_arm_vertices.append([x, shoulder_height - arm_length, z])
        
        vertices.extend(left_arm_vertices)
        
        # Left arm faces
        for i in range(segments):
            next_i = (i + 1) % segments
            base = left_arm_start + i * 2
            next_base = left_arm_start + next_i * 2
            faces.extend([
                [base, next_base, base + 1],
                [next_base, next_base + 1, base + 1]
            ])
        
        # Right arm
        right_arm_vertices = []
        right_arm_start = len(vertices)
        
        for i in range(segments):
            angle = 2 * np.pi * i / segments
            x = torso_width/2 + arm_radius * np.cos(angle)
            z = arm_radius * np.sin(angle)
            right_arm_vertices.append([x, shoulder_height, z])
            right_arm_vertices.append([x, shoulder_height - arm_length, z])
        
        vertices.extend(right_arm_vertices)
        
        # Right arm faces
        for i in range(segments):
            next_i = (i + 1) % segments
            base = right_arm_start + i * 2
            next_base = right_arm_start + next_i * 2
            faces.extend([
                [base, next_base, base + 1],
                [next_base, next_base + 1, base + 1]
            ])
        
        # Legs (simplified cylinders)
        leg_length = 0.4
        leg_radius = 0.08
        hip_height = 1.1
        
        # Left leg
        left_leg_vertices = []
        left_leg_start = len(vertices)
        
        for i in range(segments):
            angle = 2 * np.pi * i / segments
            x = -0.1 + leg_radius * np.cos(angle)
            z = leg_radius * np.sin(angle)
            left_leg_vertices.append([x, hip_height, z])
            left_leg_vertices.append([x, hip_height - leg_length, z])
        
        vertices.extend(left_leg_vertices)
        
        # Left leg faces
        for i in range(segments):
            next_i = (i + 1) % segments
            base = left_leg_start + i * 2
            next_base = left_leg_start + next_i * 2
            faces.extend([
                [base, next_base, base + 1],
                [next_base, next_base + 1, base + 1]
            ])
        
        # Right leg
        right_leg_vertices = []
        right_leg_start = len(vertices)
        
        for i in range(segments):
            angle = 2 * np.pi * i / segments
            x = 0.1 + leg_radius * np.cos(angle)
            z = leg_radius * np.sin(angle)
            right_leg_vertices.append([x, hip_height, z])
            right_leg_vertices.append([x, hip_height - leg_length, z])
        
        vertices.extend(right_leg_vertices)
        
        # Right leg faces
        for i in range(segments):
            next_i = (i + 1) % segments
            base = right_leg_start + i * 2
            next_base = right_leg_start + next_i * 2
            faces.extend([
                [base, next_base, base + 1],
                [next_base, next_base + 1, base + 1]
            ])
        
        return np.array(vertices), np.array(faces)
    
    @staticmethod
    def _create_humanoid_skeleton() -> Dict[str, Dict]:
        """Create humanoid skeleton joint structure"""
        return {
            'root': {
                'position': np.array([0.0, 0.0, 0.0]),
                'parent': None,
                'children': ['pelvis']
            },
            'pelvis': {
                'position': np.array([0.0, 1.0, 0.0]),
                'parent': 'root',
                'children': ['spine', 'left_hip', 'right_hip']
            },
            'spine': {
                'position': np.array([0.0, 1.2, 0.0]),
                'parent': 'pelvis',
                'children': ['chest', 'neck']
            },
            'chest': {
                'position': np.array([0.0, 1.4, 0.0]),
                'parent': 'spine',
                'children': ['left_shoulder', 'right_shoulder']
            },
            'neck': {
                'position': np.array([0.0, 1.6, 0.0]),
                'parent': 'spine',
                'children': ['head']
            },
            'head': {
                'position': np.array([0.0, 1.7, 0.0]),
                'parent': 'neck',
                'children': []
            },
            'left_shoulder': {
                'position': np.array([-0.15, 1.4, 0.0]),
                'parent': 'chest',
                'children': ['left_elbow']
            },
            'left_elbow': {
                'position': np.array([-0.3, 1.2, 0.0]),
                'parent': 'left_shoulder',
                'children': ['left_wrist']
            },
            'left_wrist': {
                'position': np.array([-0.35, 1.0, 0.0]),
                'parent': 'left_elbow',
                'children': []
            },
            'right_shoulder': {
                'position': np.array([0.15, 1.4, 0.0]),
                'parent': 'chest',
                'children': ['right_elbow']
            },
            'right_elbow': {
                'position': np.array([0.3, 1.2, 0.0]),
                'parent': 'right_shoulder',
                'children': ['right_wrist']
            },
            'right_wrist': {
                'position': np.array([0.35, 1.0, 0.0]),
                'parent': 'right_elbow',
                'children': []
            },
            'left_hip': {
                'position': np.array([-0.1, 1.0, 0.0]),
                'parent': 'pelvis',
                'children': ['left_knee']
            },
            'left_knee': {
                'position': np.array([-0.1, 0.6, 0.0]),
                'parent': 'left_hip',
                'children': ['left_ankle']
            },
            'left_ankle': {
                'position': np.array([-0.1, 0.2, 0.0]),
                'parent': 'left_knee',
                'children': []
            },
            'right_hip': {
                'position': np.array([0.1, 1.0, 0.0]),
                'parent': 'pelvis',
                'children': ['right_knee']
            },
            'right_knee': {
                'position': np.array([0.1, 0.6, 0.0]),
                'parent': 'right_hip',
                'children': ['right_ankle']
            },
            'right_ankle': {
                'position': np.array([0.1, 0.2, 0.0]),
                'parent': 'right_knee',
                'children': []
            }
        }
    
    @staticmethod
    def _create_skinning_weights(vertices: np.ndarray, skeleton: Dict) -> Dict[str, np.ndarray]:
        """Create skinning weights for vertex-joint associations"""
        num_vertices = len(vertices)
        weights = {}
        
        for joint_name, joint_data in skeleton.items():
            joint_pos = joint_data['position']
            weights[joint_name] = np.zeros(num_vertices)
            
            # Calculate distance-based weights
            for i, vertex in enumerate(vertices):
                distance = np.linalg.norm(vertex - joint_pos)
                # Exponential falloff
                weight = np.exp(-distance * 5.0)
                weights[joint_name][i] = weight
        
        # Normalize weights so each vertex sums to 1.0
        for i in range(num_vertices):
            total_weight = sum(weights[joint][i] for joint in weights)
            if total_weight > 0:
                for joint_name in weights:
                    weights[joint_name][i] /= total_weight
        
        return weights


class RiggedCharacter(BaseModel):
    """Rigged character model with skeleton and skinning"""
    model_config = {"arbitrary_types_allowed": True}
    
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    skeleton: Dict[str, Dict]
    skinning_weights: Dict[str, np.ndarray]
    joint_transforms: Dict[str, np.ndarray] = {}
    
    def __init__(self, **data):
        super().__init__(**data)
        self._initialize_joint_transforms()
    
    def _initialize_joint_transforms(self):
        """Initialize joint transformation matrices"""
        for joint_name in self.skeleton:
            self.joint_transforms[joint_name] = np.eye(4)
    
    def apply_joint_rotation(self, joint_name: str, axis: str, angle: float) -> None:
        """Apply rotation to a specific joint"""
        if joint_name not in self.skeleton:
            return
        
        angle_rad = np.radians(angle)
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)
        
        # Create rotation matrix
        if axis == 'x':
            rotation = np.array([
                [1, 0, 0, 0],
                [0, cos_a, -sin_a, 0],
                [0, sin_a, cos_a, 0],
                [0, 0, 0, 1]
            ])
        elif axis == 'y':
            rotation = np.array([
                [cos_a, 0, sin_a, 0],
                [0, 1, 0, 0],
                [-sin_a, 0, cos_a, 0],
                [0, 0, 0, 1]
            ])
        elif axis == 'z':
            rotation = np.array([
                [cos_a, -sin_a, 0, 0],
                [sin_a, cos_a, 0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1]
            ])
        else:
            return
        
        # Apply rotation to joint transform
        joint_pos = self.skeleton[joint_name]['position']
        translation_to_origin = np.eye(4)
        translation_to_origin[:3, 3] = -joint_pos
        
        translation_back = np.eye(4)
        translation_back[:3, 3] = joint_pos
        
        self.joint_transforms[joint_name] = translation_back @ rotation @ translation_to_origin
        
        # Apply to children (hierarchical transformation)
        self._apply_to_children(joint_name, rotation, joint_pos)
    
    def _apply_to_children(self, parent_joint: str, rotation: np.ndarray, pivot: np.ndarray):
        """Apply transformation to child joints"""
        for joint_name, joint_data in self.skeleton.items():
            if joint_data['parent'] == parent_joint:
                joint_pos = joint_data['position']
                
                # Transform child position
                relative_pos = joint_pos - pivot
                rotated_pos = rotation[:3, :3] @ relative_pos
                new_pos = rotated_pos + pivot
                
                self.skeleton[joint_name]['position'] = new_pos
                
                # Recursively apply to grandchildren
                self._apply_to_children(joint_name, rotation, pivot)
    
    def update_mesh_vertices(self) -> np.ndarray:
        """Update mesh vertices based on current joint transforms"""
        new_vertices = np.zeros_like(self.vertices)
        
        for i, vertex in enumerate(self.vertices):
            blended_vertex = np.zeros(3)
            
            for joint_name, weights in self.skinning_weights.items():
                if i < len(weights) and weights[i] > 0:
                    # Apply joint transformation to vertex
                    transformed_vertex = self.joint_transforms[joint_name] @ np.append(vertex, 1)
                    blended_vertex += transformed_vertex[:3] * weights[i]
            
            new_vertices[i] = blended_vertex
        
        return new_vertices
    
    def to_open3d_mesh(self) -> o3d.geometry.TriangleMesh:
        """Convert to Open3D mesh for visualization"""
        mesh = o3d.geometry.TriangleMesh()
        updated_vertices = self.update_mesh_vertices()
        
        mesh.vertices = o3d.utility.Vector3dVector(updated_vertices)
        mesh.triangles = o3d.utility.Vector3iVector(self.faces)
        mesh.compute_vertex_normals()
        
        return mesh
