import numpy as np
import trimesh
from typing import Dict, List, Tuple, Optional
from pydantic import BaseModel
import open3d as o3d


class MeshBodyPart(BaseModel):
    model_config = {"arbitrary_types_allowed": True}
    
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    joint_connections: Dict[str, np.ndarray] = {}
    color: Tuple[float, float, float] = (0.5, 0.5, 0.5)
    
    def to_trimesh(self) -> trimesh.Trimesh:
        return trimesh.Trimesh(vertices=self.vertices, faces=self.faces)
    
    def to_open3d(self) -> o3d.geometry.TriangleMesh:
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(self.vertices)
        mesh.triangles = o3d.utility.Vector3iVector(self.faces)
        mesh.compute_vertex_normals()
        return mesh


class BodyMesh(BaseModel):
    parts: Dict[str, MeshBodyPart] = {}
    skeleton_connections: Dict[str, List[str]] = {}
    
    def add_part(self, part: MeshBodyPart) -> None:
        self.parts[part.name] = part
    
    def get_part(self, name: str) -> Optional[MeshBodyPart]:
        return self.parts.get(name)
    
    def get_full_mesh(self) -> o3d.geometry.TriangleMesh:
        combined_mesh = o3d.geometry.TriangleMesh()
        for part in self.parts.values():
            mesh = part.to_open3d()
            mesh.paint_uniform_color(part.color)
            combined_mesh += mesh
        return combined_mesh
    
    def apply_joint_transformation(self, joint_name: str, transformation_matrix: np.ndarray) -> None:
        for part_name, part in self.parts.items():
            if joint_name in part.joint_connections:
                joint_vertices = part.joint_connections[joint_name]
                for vertex_idx in joint_vertices:
                    vertex = part.vertices[vertex_idx]
                    transformed_vertex = transformation_matrix @ np.append(vertex, 1)
                    part.vertices[vertex_idx] = transformed_vertex[:3]


def create_basic_human_mesh() -> BodyMesh:
    body = BodyMesh()
    
    # Create simple geometric representations for body parts
    
    # Head (sphere)
    u = np.linspace(0, 2 * np.pi, 20)
    v = np.linspace(0, np.pi, 10)
    x = 0.1 * np.outer(np.cos(u), np.sin(v))
    y = 0.1 * np.outer(np.sin(u), np.sin(v)) + 1.7
    z = 0.1 * np.outer(np.ones(np.size(u)), np.cos(v))
    
    head_vertices = np.column_stack([x.flatten(), y.flatten(), z.flatten()])
    
    # Simple triangulation for sphere
    head_faces = []
    for i in range(len(u)-1):
        for j in range(len(v)-1):
            idx = i * len(v) + j
            head_faces.append([idx, idx + 1, idx + len(v)])
            head_faces.append([idx + 1, idx + len(v) + 1, idx + len(v)])
    
    head = MeshBodyPart(
        name="head",
        vertices=head_vertices,
        faces=np.array(head_faces),
        color=(0.8, 0.7, 0.6)
    )
    
    # Torso (box)
    torso_vertices = np.array([
        [-0.2, 1.2, -0.1], [0.2, 1.2, -0.1], [0.2, 1.6, -0.1], [-0.2, 1.6, -0.1],
        [-0.2, 1.2, 0.1], [0.2, 1.2, 0.1], [0.2, 1.6, 0.1], [-0.2, 1.6, 0.1]
    ])
    
    torso_faces = np.array([
        [0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
        [0, 4, 5], [0, 5, 1], [2, 6, 7], [2, 7, 3],
        [0, 3, 7], [0, 7, 4], [1, 5, 6], [1, 6, 2]
    ])
    
    torso = MeshBodyPart(
        name="torso",
        vertices=torso_vertices,
        faces=torso_faces,
        joint_connections={
            "glenohumeral": np.array([1, 2, 5, 6]),  # Right shoulder vertices
            "lumbar": np.array([4, 5, 6, 7])  # Lower back vertices
        },
        color=(0.2, 0.3, 0.8)
    )
    
    # Upper arm (cylinder)
    theta = np.linspace(0, 2 * np.pi, 10)
    upper_arm_length = 0.3
    radius = 0.05
    
    upper_arm_vertices = []
    for t in theta:
        upper_arm_vertices.append([radius * np.cos(t) + 0.3, 1.5, radius * np.sin(t)])
        upper_arm_vertices.append([radius * np.cos(t) + 0.3, 1.2, radius * np.sin(t)])
    
    upper_arm_vertices = np.array(upper_arm_vertices)
    
    upper_arm_faces = []
    for i in range(len(theta)-1):
        upper_arm_faces.append([i*2, i*2+1, (i+1)*2])
        upper_arm_faces.append([i*2+1, (i+1)*2+1, (i+1)*2])
    
    upper_arm = MeshBodyPart(
        name="upper_arm",
        vertices=upper_arm_vertices,
        faces=np.array(upper_arm_faces),
        joint_connections={
            "glenohumeral": np.array(range(0, len(theta))),  # Top vertices
            "humeroulnar": np.array(range(len(theta), len(theta)*2))  # Bottom vertices
        },
        color=(0.8, 0.7, 0.6)
    )
    
    # Lower arm (cylinder)
    lower_arm_vertices = []
    for t in theta:
        lower_arm_vertices.append([radius * np.cos(t) + 0.6, 1.2, radius * np.sin(t)])
        lower_arm_vertices.append([radius * np.cos(t) + 0.6, 0.9, radius * np.sin(t)])
    
    lower_arm_vertices = np.array(lower_arm_vertices)
    
    lower_arm_faces = []
    for i in range(len(theta)-1):
        lower_arm_faces.append([i*2, i*2+1, (i+1)*2])
        lower_arm_faces.append([i*2+1, (i+1)*2+1, (i+1)*2])
    
    lower_arm = MeshBodyPart(
        name="lower_arm",
        vertices=lower_arm_vertices,
        faces=np.array(lower_arm_faces),
        joint_connections={
            "humeroulnar": np.array(range(0, len(theta))),  # Top vertices
            "radiocarpal": np.array(range(len(theta), len(theta)*2))  # Bottom vertices
        },
        color=(0.8, 0.7, 0.6)
    )
    
    # Thigh (cylinder)
    thigh_vertices = []
    for t in theta:
        thigh_vertices.append([radius * np.cos(t) * 1.5, 0.9, radius * np.sin(t)])
        thigh_vertices.append([radius * np.cos(t) * 1.5, 0.5, radius * np.sin(t)])
    
    thigh_vertices = np.array(thigh_vertices)
    
    thigh_faces = []
    for i in range(len(theta)-1):
        thigh_faces.append([i*2, i*2+1, (i+1)*2])
        thigh_faces.append([i*2+1, (i+1)*2+1, (i+1)*2])
    
    thigh = MeshBodyPart(
        name="thigh",
        vertices=thigh_vertices,
        faces=np.array(thigh_faces),
        joint_connections={
            "hip": np.array(range(0, len(theta))),  # Top vertices
            "knee": np.array(range(len(theta), len(theta)*2))  # Bottom vertices
        },
        color=(0.3, 0.2, 0.7)
    )
    
    # Shin (cylinder)
    shin_vertices = []
    for t in theta:
        shin_vertices.append([radius * np.cos(t) * 1.2, 0.5, radius * np.sin(t)])
        shin_vertices.append([radius * np.cos(t) * 1.2, 0.1, radius * np.sin(t)])
    
    shin_vertices = np.array(shin_vertices)
    
    shin_faces = []
    for i in range(len(theta)-1):
        shin_faces.append([i*2, i*2+1, (i+1)*2])
        shin_faces.append([i*2+1, (i+1)*2+1, (i+1)*2])
    
    shin = MeshBodyPart(
        name="shin",
        vertices=shin_vertices,
        faces=np.array(shin_faces),
        joint_connections={
            "knee": np.array(range(0, len(theta))),  # Top vertices
            "ankle": np.array(range(len(theta), len(theta)*2))  # Bottom vertices
        },
        color=(0.3, 0.2, 0.7)
    )
    
    # Add all parts to body
    for part in [head, torso, upper_arm, lower_arm, thigh, shin]:
        body.add_part(part)
    
    # Define skeleton connections
    body.skeleton_connections = {
        "glenohumeral": ["humeroulnar"],
        "humeroulnar": ["radiocarpal"],
        "hip": ["knee"],
        "knee": ["ankle"],
        "lumbar": ["glenohumeral", "hip"]
    }
    
    return body


class MeshDeformer:
    @staticmethod
    def apply_rotation_to_vertices(vertices: np.ndarray, axis: str, angle: float, center: np.ndarray) -> np.ndarray:
        angle_rad = np.radians(angle)
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)
        
        if axis == 'x':
            rotation_matrix = np.array([
                [1, 0, 0],
                [0, cos_a, -sin_a],
                [0, sin_a, cos_a]
            ])
        elif axis == 'y':
            rotation_matrix = np.array([
                [cos_a, 0, sin_a],
                [0, 1, 0],
                [-sin_a, 0, cos_a]
            ])
        elif axis == 'z':
            rotation_matrix = np.array([
                [cos_a, -sin_a, 0],
                [sin_a, cos_a, 0],
                [0, 0, 1]
            ])
        else:
            raise ValueError(f"Invalid axis: {axis}")
        
        # Translate to origin, rotate, translate back
        translated_vertices = vertices - center
        rotated_vertices = translated_vertices @ rotation_matrix.T
        return rotated_vertices + center
    
    @staticmethod
    def apply_flexion_extension(mesh_part: MeshBodyPart, angle: float, joint_center: np.ndarray) -> None:
        # Apply rotation around z-axis for flexion/extension
        mesh_part.vertices = MeshDeformer.apply_rotation_to_vertices(
            mesh_part.vertices, 'z', angle, joint_center
        )
    
    @staticmethod
    def apply_abduction_adduction(mesh_part: MeshBodyPart, angle: float, joint_center: np.ndarray) -> None:
        # Apply rotation around x-axis for abduction/adduction
        mesh_part.vertices = MeshDeformer.apply_rotation_to_vertices(
            mesh_part.vertices, 'x', angle, joint_center
        )
