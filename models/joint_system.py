from enum import Enum
from typing import Dict, List, Tuple, Optional
from pydantic import BaseModel, Field
import numpy as np


class JointType(Enum):
    BALL_SOCKET = "ball_socket"
    HINGE = "hinge"
    PIVOT = "pivot"
    CONDYLOID = "condyloid"
    SADDLE = "saddle"
    ELLIPSOID = "ellipsoid"
    GLIDING = "gliding"


class MovementType(Enum):
    FLEXION = "flexion"
    EXTENSION = "extension"
    ABDUCTION = "abduction"
    ADDUCTION = "adduction"
    INTERNAL_ROTATION = "internal_rotation"
    EXTERNAL_ROTATION = "external_rotation"
    CIRCUMDUCTION = "circumduction"
    PRONATION = "pronation"
    SUPINATION = "supination"
    DORSIFLEXION = "dorsiflexion"
    PLANTARFLEXION = "plantarflexion"
    INVERSION = "inversion"
    EVERSION = "eversion"
    ELEVATION = "elevation"
    DEPRESSION = "depression"
    PROTRACTION = "protraction"
    RETRACTION = "retraction"


class MovementRange(BaseModel):
    movement_type: MovementType
    min_angle: float = Field(ge=-180, le=180)
    max_angle: float = Field(ge=-180, le=180)
    current_angle: float = Field(default=0.0, ge=-180, le=180)
    
    def set_angle(self, angle: float) -> bool:
        if self.min_angle <= angle <= self.max_angle:
            self.current_angle = angle
            return True
        return False


class Joint(BaseModel):
    model_config = {"arbitrary_types_allowed": True}
    
    name: str
    joint_type: JointType
    position: np.ndarray = Field(default_factory=lambda: np.array([0.0, 0.0, 0.0]))
    movement_ranges: List[MovementRange] = Field(default_factory=list)
    parent_joint: Optional[str] = None
    child_joints: List[str] = Field(default_factory=list)
    degrees_of_freedom: int = 0
    
    def __init__(self, **data):
        super().__init__(**data)
        self.degrees_of_freedom = len(self.movement_ranges)
    
    def get_movement_range(self, movement_type: MovementType) -> Optional[MovementRange]:
        for mr in self.movement_ranges:
            if mr.movement_type == movement_type:
                return mr
        return None
    
    def set_movement(self, movement_type: MovementType, angle: float) -> bool:
        movement_range = self.get_movement_range(movement_type)
        if movement_range:
            return movement_range.set_angle(angle)
        return False
    
    def get_current_state(self) -> Dict[str, float]:
        return {mr.movement_type.value: mr.current_angle for mr in self.movement_ranges}


class HumanBodySystem(BaseModel):
    joints: Dict[str, Joint] = Field(default_factory=dict)
    
    def add_joint(self, joint: Joint) -> None:
        self.joints[joint.name] = joint
    
    def get_joint(self, name: str) -> Optional[Joint]:
        return self.joints.get(name)
    
    def set_joint_movement(self, joint_name: str, movement_type: MovementType, angle: float) -> bool:
        joint = self.get_joint(joint_name)
        if joint:
            return joint.set_movement(movement_type, angle)
        return False
    
    def get_full_body_state(self) -> Dict[str, Dict[str, float]]:
        return {name: joint.get_current_state() for name, joint in self.joints.items()}


def create_anatomical_joints() -> HumanBodySystem:
    system = HumanBodySystem()
    
    # Shoulder Complex
    glenohumeral = Joint(
        name="glenohumeral",
        joint_type=JointType.BALL_SOCKET,
        position=np.array([0.0, 1.5, 0.0]),
        movement_ranges=[
            MovementRange(movement_type=MovementType.FLEXION, min_angle=0, max_angle=180),
            MovementRange(movement_type=MovementType.EXTENSION, min_angle=0, max_angle=45),
            MovementRange(movement_type=MovementType.ABDUCTION, min_angle=0, max_angle=180),
            MovementRange(movement_type=MovementType.ADDUCTION, min_angle=0, max_angle=45),
            MovementRange(movement_type=MovementType.INTERNAL_ROTATION, min_angle=0, max_angle=90),
            MovementRange(movement_type=MovementType.EXTERNAL_ROTATION, min_angle=0, max_angle=90),
        ]
    )
    
    # Elbow Complex
    humeroulnar = Joint(
        name="humeroulnar",
        joint_type=JointType.HINGE,
        position=np.array([0.3, 1.2, 0.0]),
        parent_joint="glenohumeral",
        movement_ranges=[
            MovementRange(movement_type=MovementType.FLEXION, min_angle=0, max_angle=150),
            MovementRange(movement_type=MovementType.EXTENSION, min_angle=0, max_angle=0),
        ]
    )
    
    # Wrist
    radiocarpal = Joint(
        name="radiocarpal",
        joint_type=JointType.ELLIPSOID,
        position=np.array([0.6, 0.9, 0.0]),
        parent_joint="humeroulnar",
        movement_ranges=[
            MovementRange(movement_type=MovementType.FLEXION, min_angle=0, max_angle=80),
            MovementRange(movement_type=MovementType.EXTENSION, min_angle=0, max_angle=70),
            MovementRange(movement_type=MovementType.ABDUCTION, min_angle=0, max_angle=30),
            MovementRange(movement_type=MovementType.ADDUCTION, min_angle=0, max_angle=45),
        ]
    )
    
    # Hip Joint
    hip = Joint(
        name="hip",
        joint_type=JointType.BALL_SOCKET,
        position=np.array([0.0, 0.9, 0.0]),
        movement_ranges=[
            MovementRange(movement_type=MovementType.FLEXION, min_angle=0, max_angle=120),
            MovementRange(movement_type=MovementType.EXTENSION, min_angle=0, max_angle=30),
            MovementRange(movement_type=MovementType.ABDUCTION, min_angle=0, max_angle=45),
            MovementRange(movement_type=MovementType.ADDUCTION, min_angle=0, max_angle=30),
            MovementRange(movement_type=MovementType.INTERNAL_ROTATION, min_angle=0, max_angle=45),
            MovementRange(movement_type=MovementType.EXTERNAL_ROTATION, min_angle=0, max_angle=45),
        ]
    )
    
    # Knee Joint
    knee = Joint(
        name="knee",
        joint_type=JointType.HINGE,
        position=np.array([0.0, 0.5, 0.0]),
        parent_joint="hip",
        movement_ranges=[
            MovementRange(movement_type=MovementType.FLEXION, min_angle=0, max_angle=140),
            MovementRange(movement_type=MovementType.EXTENSION, min_angle=0, max_angle=0),
        ]
    )
    
    # Ankle Joint
    ankle = Joint(
        name="ankle",
        joint_type=JointType.HINGE,
        position=np.array([0.0, 0.1, 0.0]),
        parent_joint="knee",
        movement_ranges=[
            MovementRange(movement_type=MovementType.DORSIFLEXION, min_angle=0, max_angle=20),
            MovementRange(movement_type=MovementType.PLANTARFLEXION, min_angle=0, max_angle=50),
        ]
    )
    
    # Spine Joints
    lumbar = Joint(
        name="lumbar",
        joint_type=JointType.GLIDING,
        position=np.array([0.0, 1.0, 0.0]),
        movement_ranges=[
            MovementRange(movement_type=MovementType.FLEXION, min_angle=0, max_angle=60),
            MovementRange(movement_type=MovementType.EXTENSION, min_angle=0, max_angle=25),
            MovementRange(movement_type=MovementType.ABDUCTION, min_angle=0, max_angle=25),
        ]
    )
    
    # Add joints to system
    for joint in [glenohumeral, humeroulnar, radiocarpal, hip, knee, ankle, lumbar]:
        system.add_joint(joint)
    
    # Set up parent-child relationships
    glenohumeral.child_joints = ["humeroulnar"]
    humeroulnar.child_joints = ["radiocarpal"]
    hip.child_joints = ["knee"]
    knee.child_joints = ["ankle"]
    
    return system
