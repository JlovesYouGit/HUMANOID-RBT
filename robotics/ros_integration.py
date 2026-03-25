"""
ROS Integration for Human Motion System

This module provides integration with ROS (Robot Operating System)
for advanced robotics applications including:
- URDF robot description
- TF (Transform) broadcasting
- Joint state publishing
- Motion planning interfaces
- Sensor integration
"""

import numpy as np
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import json
import time
from pathlib import Path

try:
    import rospy
    import tf
    import tf2_ros
    from geometry_msgs.msg import TransformStamped, Pose, Point, Quaternion
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Header
    try:
        from moveit_msgs.msg import RobotState, PlanningScene
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
        MOVEIT_AVAILABLE = True
    except ImportError:
        MOVEIT_AVAILABLE = False
        JointTrajectory = None
        JointTrajectoryPoint = None
    ROS_AVAILABLE = True
except ImportError:
    ROS_AVAILABLE = False
    MOVEIT_AVAILABLE = False
    JointTrajectory = None
    JointTrajectoryPoint = None
    print("⚠️  ROS not available. Install ROS for full robotics functionality.")


@dataclass
class URDFJoint:
    """URDF joint definition"""
    name: str
    type: str  # revolute, prismatic, fixed, continuous, planar, floating
    parent: str
    child: str
    origin: Optional[np.ndarray] = None  # 4x4 transformation matrix
    axis: Optional[np.ndarray] = None   # 3D axis vector
    limits: Optional[Dict] = None       # min, max, velocity, effort


@dataclass
class URDFLink:
    """URDF link definition"""
    name: str
    inertial: Optional[Dict] = None
    visual: Optional[Dict] = None
    collision: Optional[Dict] = None


class URDFGenerator:
    """Generate URDF robot description from motion system"""
    
    def __init__(self, robot_name: str = "human_motion_robot"):
        self.robot_name = robot_name
        self.links: Dict[str, URDFLink] = {}
        self.joints: Dict[str, URDFJoint] = {}
    
    def add_link(self, link: URDFLink) -> None:
        """Add a link to the URDF"""
        self.links[link.name] = link
    
    def add_joint(self, joint: URDFJoint) -> None:
        """Add a joint to the URDF"""
        self.joints[joint.name] = joint
    
    def from_motion_system(self, body_system, body_mesh) -> None:
        """Convert motion system to URDF"""
        # Add base link
        self.add_link(URDFLink(name="base_link"))
        
        # Add links for each major body part
        body_parts = ["head", "torso", "left_arm", "right_arm", "left_leg", "right_leg"]
        for part in body_parts:
            self.add_link(URDFLink(name=f"{part}_link"))
        
        # Add joints based on anatomical joints
        joint_mappings = {
            "root": {"parent": "base_link", "child": "torso_link", "type": "fixed"},
            "pelvis": {"parent": "torso_link", "child": "left_leg_link", "type": "continuous"},
            "left_hip": {"parent": "torso_link", "child": "left_leg_link", "type": "revolute"},
            "left_knee": {"parent": "left_leg_link", "child": "left_shin_link", "type": "revolute"},
            "left_ankle": {"parent": "left_shin_link", "child": "left_foot_link", "type": "revolute"},
            "right_hip": {"parent": "torso_link", "child": "right_leg_link", "type": "revolute"},
            "right_knee": {"parent": "right_leg_link", "child": "right_shin_link", "type": "revolute"},
            "right_ankle": {"parent": "right_shin_link", "child": "right_foot_link", "type": "revolute"},
            "left_shoulder": {"parent": "torso_link", "child": "left_arm_link", "type": "revolute"},
            "left_elbow": {"parent": "left_arm_link", "child": "left_forearm_link", "type": "revolute"},
            "left_wrist": {"parent": "left_forearm_link", "child": "left_hand_link", "type": "revolute"},
            "right_shoulder": {"parent": "torso_link", "child": "right_arm_link", "type": "revolute"},
            "right_elbow": {"parent": "right_arm_link", "child": "right_forearm_link", "type": "revolute"},
            "right_wrist": {"parent": "right_forearm_link", "child": "right_hand_link", "type": "revolute"},
            "neck": {"parent": "torso_link", "child": "head_link", "type": "revolute"},
        }
        
        for joint_name, config in joint_mappings.items():
            # Get joint data from motion system
            joint = body_system.get_joint(joint_name)
            if joint:
                limits = {}
                for movement_range in joint.movement_ranges:
                    limits[movement_range.movement_type.value] = {
                        "min": movement_range.min_angle,
                        "max": movement_range.max_angle
                    }
                
                urdf_joint = URDFJoint(
                    name=joint_name,
                    type=config["type"],
                    parent=config["parent"],
                    child=config["child"],
                    origin=joint.position,
                    axis=np.array([0, 0, 1]),  # Default Z-axis
                    limits=limits
                )
                self.add_joint(urdf_joint)
    
    def generate_urdf(self) -> str:
        """Generate URDF XML string"""
        root = ET.Element("robot", name=self.robot_name)
        
        # Add links
        for link_name, link in self.links.items():
            link_elem = ET.SubElement(root, "link", name=link_name)
            
            if link.inertial:
                inertial_elem = ET.SubElement(link_elem, "inertial")
                # Add inertial properties
                pass
            
            if link.visual:
                visual_elem = ET.SubElement(link_elem, "visual")
                # Add visual properties
                pass
            
            if link.collision:
                collision_elem = ET.SubElement(link_elem, "collision")
                # Add collision properties
                pass
        
        # Add joints
        for joint_name, joint in self.joints.items():
            joint_elem = ET.SubElement(root, "joint", {
                "name": joint_name,
                "type": joint.type
            })
            
            # Parent link
            ET.SubElement(joint_elem, "parent", link=joint.parent)
            
            # Child link
            ET.SubElement(joint_elem, "child", link=joint.child)
            
            # Origin/transform
            if joint.origin is not None:
                origin_elem = ET.SubElement(joint_elem, "origin")
                xyz = f"{joint.origin[0, 3]} {joint.origin[1, 3]} {joint.origin[2, 3]}"
                rpy = "0 0 0"  # Simplified - would extract from rotation matrix
                origin_elem.set("xyz", xyz)
                origin_elem.set("rpy", rpy)
            
            # Axis
            if joint.axis is not None:
                axis_elem = ET.SubElement(joint_elem, "axis")
                axis_elem.set("xyz", f"{joint.axis[0]} {joint.axis[1]} {joint.axis[2]}")
            
            # Limits
            if joint.limits:
                limits_elem = ET.SubElement(joint_elem, "limit")
                # Add limit properties
                pass
        
        return ET.tostring(root, encoding='unicode')


class ROSMotionInterface:
    """ROS interface for motion system"""
    
    def __init__(self, robot_name: str = "human_motion_robot"):
        self.robot_name = robot_name
        self.urdf_generator = URDFGenerator(robot_name)
        
        if ROS_AVAILABLE:
            self._initialize_ros_nodes()
        else:
            print("⚠️  Running in simulation mode without ROS")
    
    def _initialize_ros_nodes(self):
        """Initialize ROS nodes and publishers"""
        try:
            rospy.init_node(f'{self.robot_name}_motion_controller', anonymous=True)
            
            # Publishers
            self.joint_state_pub = rospy.Publisher('/joint_states', JointState, queue_size=10)
            self.tf_broadcaster = tf2_ros.TransformBroadcaster()
            
            # Subscribers (for sensor input)
            # rospy.Subscriber('/sensor_data', SensorData, self.sensor_callback)
            
            print(f"✅ ROS node initialized: {self.robot_name}_motion_controller")
            
        except Exception as e:
            print(f"❌ Failed to initialize ROS node: {e}")
    
    def publish_joint_states(self, joint_states: Dict[str, Dict[str, float]]):
        """Publish joint states to ROS"""
        if not ROS_AVAILABLE:
            return
        
        msg = JointState()
        msg.header = Header()
        msg.header.stamp = rospy.Time.now()
        
        joint_names = []
        positions = []
        velocities = []
        efforts = []
        
        for joint_name, movements in joint_states.items():
            for movement_type, angle in movements.items():
                # Create ROS-compatible joint name
                ros_joint_name = f"{joint_name}_{movement_type}"
                joint_names.append(ros_joint_name)
                positions.append(np.radians(angle))  # Convert to radians
                velocities.append(0.0)
                efforts.append(0.0)
        
        msg.name = joint_names
        msg.position = positions
        msg.velocity = velocities
        msg.effort = efforts
        
        self.joint_state_pub.publish(msg)
    
    def publish_transforms(self, joint_positions: Dict[str, np.ndarray]):
        """Publish TF transforms for each joint"""
        if not ROS_AVAILABLE:
            return
        
        current_time = rospy.Time.now()
        
        for joint_name, position in joint_positions.items():
            transform = TransformStamped()
            transform.header.stamp = current_time
            transform.header.frame_id = "base_link"
            transform.child_frame_id = joint_name
            
            transform.transform.translation.x = position[0]
            transform.transform.translation.y = position[1]
            transform.transform.translation.z = position[2]
            
            # Convert orientation to quaternion (simplified)
            transform.transform.rotation.w = 1.0
            transform.transform.rotation.x = 0.0
            transform.transform.rotation.y = 0.0
            transform.transform.rotation.z = 0.0
            
            self.tf_broadcaster.sendTransform(transform)
    
    def generate_urdf_file(self, body_system, body_mesh, output_path: str):
        """Generate URDF file from motion system"""
        self.urdf_generator.from_motion_system(body_system, body_mesh)
        urdf_content = self.urdf_generator.generate_urdf()
        
        with open(output_path, 'w') as f:
            f.write(urdf_content)
        
        print(f"✅ URDF file generated: {output_path}")
    
    def plan_motion(self, target_joints: Dict[str, Dict[str, float]], 
                   planning_time: float = 5.0):
        """Plan motion using MoveIt! (if available)"""
        if not ROS_AVAILABLE or not MOVEIT_AVAILABLE:
            return None
        
        try:
            # This would integrate with MoveIt! motion planning
            # For now, return a simple trajectory
            trajectory = JointTrajectory()
            trajectory.joint_names = list(target_joints.keys())
            
            point = JointTrajectoryPoint()
            point.positions = [np.radians(angle) for movements in target_joints.values() 
                              for angle in movements.values()]
            point.time_from_start = rospy.Duration(planning_time)
            
            trajectory.points.append(point)
            return trajectory
            
        except Exception as e:
            print(f"❌ Motion planning failed: {e}")
            return None


class SimulatedROSInterface:
    """Simulated ROS interface for testing without ROS installation"""
    
    def __init__(self, robot_name: str = "human_motion_robot"):
        self.robot_name = robot_name
        self.joint_states_log = []
        self.transform_log = []
    
    def publish_joint_states(self, joint_states: Dict[str, Dict[str, float]]):
        """Simulate joint state publishing"""
        timestamp = time.time()
        log_entry = {
            "timestamp": timestamp,
            "joint_states": joint_states
        }
        self.joint_states_log.append(log_entry)
        
        print(f"📡 Simulated joint states published: {len(joint_states)} joints")
    
    def publish_transforms(self, joint_positions: Dict[str, np.ndarray]):
        """Simulate TF publishing"""
        timestamp = time.time()
        log_entry = {
            "timestamp": timestamp,
            "transforms": {name: pos.tolist() for name, pos in joint_positions.items()}
        }
        self.transform_log.append(log_entry)
        
        print(f"📡 Simulated transforms published: {len(joint_positions)} joints")
    
    def get_logs(self) -> Dict:
        """Get simulation logs"""
        return {
            "joint_states": self.joint_states_log,
            "transforms": self.transform_log
        }


class KinematicsSolver:
    """Forward and inverse kinematics solver"""
    
    def __init__(self, robot_description: str):
        self.robot_description = robot_description
        self.joint_chains = {}
        self._parse_robot_description()
    
    def _parse_robot_description(self):
        """Parse URDF robot description"""
        # Simplified parsing - in production would use proper URDF parser
        pass
    
    def forward_kinematics(self, joint_angles: Dict[str, float], 
                          end_effector: str) -> np.ndarray:
        """Calculate end-effector position from joint angles"""
        # Simplified forward kinematics
        # In production, would use proper FK solver
        return np.array([0.0, 0.0, 0.0])
    
    def inverse_kinematics(self, target_position: np.ndarray, 
                          end_effector: str, 
                          initial_angles: Optional[Dict[str, float]] = None) -> Optional[Dict[str, float]]:
        """Calculate joint angles for target end-effector position"""
        # Simplified inverse kinematics
        # In production, would use proper IK solver (KDL, Trac-IK, etc.)
        return {}


def create_robotics_integration(robot_name: str = "human_motion_robot", 
                               use_ros: bool = True) -> Tuple:
    """Create complete robotics integration"""
    
    if use_ros and ROS_AVAILABLE:
        ros_interface = ROSMotionInterface(robot_name)
    else:
        ros_interface = SimulatedROSInterface(robot_name)
    
    urdf_generator = URDFGenerator(robot_name)
    kinematics_solver = KinematicsSolver("")  # Would pass URDF content
    
    return ros_interface, urdf_generator, kinematics_solver


# Example usage and testing
if __name__ == "__main__":
    # Create simulated robotics interface
    ros_interface, urdf_generator, kinematics_solver = create_robotics_integration(
        robot_name="lowpolyboy_robot",
        use_ros=False  # Use simulation mode
    )
    
    # Test joint state publishing
    test_joint_states = {
        "left_shoulder": {"abduction": 45.0, "flexion": 30.0},
        "left_elbow": {"flexion": 60.0},
        "right_shoulder": {"abduction": 30.0, "flexion": 20.0},
        "right_elbow": {"flexion": 45.0}
    }
    
    ros_interface.publish_joint_states(test_joint_states)
    
    # Test transform publishing
    test_positions = {
        "left_shoulder": np.array([-0.15, 1.4, 0.0]),
        "left_elbow": np.array([-0.3, 1.2, 0.0]),
        "right_shoulder": np.array([0.15, 1.4, 0.0]),
        "right_elbow": np.array([0.3, 1.2, 0.0])
    }
    
    ros_interface.publish_transforms(test_positions)
    
    # Get simulation logs
    logs = ros_interface.get_logs()
    print(f"📊 Simulation logs: {len(logs['joint_states'])} joint state entries, {len(logs['transforms'])} transform entries")
