#!/usr/bin/env python3
"""
Humanoid AI Action Testing System

This module tests the humanoid AI by having it perform precise actions
and then simulates the physical movements and responses.
"""

import asyncio
import numpy as np
import time
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from enum import Enum
import json
import math


class ActionType(Enum):
    """Types of actions the humanoid can perform"""
    MOVE_FORWARD = "move_forward"
    MOVE_BACKWARD = "move_backward"
    TURN_LEFT = "turn_left"
    TURN_RIGHT = "turn_right"
    WAVE_HAND = "wave_hand"
    NOD_HEAD = "nod_head"
    REACH_UP = "reach_up"
    SQUAT = "squat"
    STAND_UP = "stand_up"
    GRASP_OBJECT = "grasp_object"
    STEP_OVER = "step_over"
    BALANCE = "balance"


@dataclass
class AIAction:
    """AI action definition"""
    action_type: ActionType
    parameters: Dict[str, Any]
    precision: float = 1.0  # 0.0 to 1.0
    duration: float = 2.0  # seconds
    priority: int = 1  # 1-10, higher is more important


@dataclass
class PhysicalResponse:
    """Physical response to AI action"""
    action_id: str
    success: bool
    completion_time: float
    actual_precision: float
    joint_movements: Dict[str, float]
    center_of_mass_shift: np.ndarray
    stability_score: float
    energy_consumption: float


class HumanoidAITester:
    """Humanoid AI action testing system"""
    
    def __init__(self):
        self.current_position = np.array([0.0, 0.0, 0.0])  # x, y, z
        self.current_orientation = np.array([0.0, 0.0, 0.0])  # yaw, pitch, roll
        self.center_of_mass = np.array([0.0, 0.0, 1.0])  # COM height 1m
        self.joint_angles = self._initialize_joint_angles()
        self.balance_score = 1.0
        self.energy_used = 0.0
        self.action_history = []
        self.test_results = []
        
    def _initialize_joint_angles(self) -> Dict[str, float]:
        """Initialize neutral joint angles"""
        return {
            # Head
            'head_pitch': 0.0,
            'head_yaw': 0.0,
            'head_roll': 0.0,
            
            # Left arm
            'left_shoulder_pitch': 0.0,
            'left_shoulder_roll': 0.0,
            'left_shoulder_yaw': 0.0,
            'left_elbow_pitch': 0.0,
            'left_wrist_pitch': 0.0,
            'left_wrist_yaw': 0.0,
            
            # Right arm
            'right_shoulder_pitch': 0.0,
            'right_shoulder_roll': 0.0,
            'right_shoulder_yaw': 0.0,
            'right_elbow_pitch': 0.0,
            'right_wrist_pitch': 0.0,
            'right_wrist_yaw': 0.0,
            
            # Torso
            'torso_pitch': 0.0,
            'torso_roll': 0.0,
            'torso_yaw': 0.0,
            
            # Left leg
            'left_hip_pitch': 0.0,
            'left_hip_roll': 0.0,
            'left_hip_yaw': 0.0,
            'left_knee_pitch': 0.0,
            'left_ankle_pitch': 0.0,
            'left_ankle_roll': 0.0,
            
            # Right leg
            'right_hip_pitch': 0.0,
            'right_hip_roll': 0.0,
            'right_hip_yaw': 0.0,
            'right_knee_pitch': 0.0,
            'right_ankle_pitch': 0.0,
            'right_ankle_roll': 0.0,
        }
    
    async def test_ai_actions(self) -> Dict[str, Any]:
        """Run comprehensive AI action tests"""
        print("🤖 Starting Humanoid AI Action Testing...")
        print("=" * 60)
        
        # Test 1: Basic movement actions
        await self._test_basic_movements()
        
        # Test 2: Complex movements
        await self._test_complex_movements()
        
        # Test 3: Precision actions
        await self._test_precision_actions()
        
        # Test 4: Balance and stability
        await self._test_balance_actions()
        
        # Test 5: Sequential actions
        await self._test_sequential_actions()
        
        # Generate comprehensive report
        report = self._generate_test_report()
        
        print("\n🎯 AI Action Testing Complete!")
        return report
    
    async def _test_basic_movements(self):
        """Test basic movement actions"""
        print("\n🚶 Testing Basic Movements...")
        
        # Test forward movement
        action = AIAction(
            action_type=ActionType.MOVE_FORWARD,
            parameters={"distance": 0.5, "speed": 0.2},
            precision=0.9,
            duration=2.5
        )
        
        print("  1. Moving forward 0.5m...")
        response = await self._execute_ai_action(action)
        self.test_results.append(("move_forward", response))
        
        # Test backward movement
        action = AIAction(
            action_type=ActionType.MOVE_BACKWARD,
            parameters={"distance": 0.3, "speed": 0.15},
            precision=0.85,
            duration=2.0
        )
        
        print("  2. Moving backward 0.3m...")
        response = await self._execute_ai_action(action)
        self.test_results.append(("move_backward", response))
        
        # Test turning
        action = AIAction(
            action_type=ActionType.TURN_LEFT,
            parameters={"angle": 45.0, "speed": 30.0},
            precision=0.95,
            duration=1.5
        )
        
        print("  3. Turning left 45°...")
        response = await self._execute_ai_action(action)
        self.test_results.append(("turn_left", response))
        
        # Test right turn
        action = AIAction(
            action_type=ActionType.TURN_RIGHT,
            parameters={"angle": 30.0, "speed": 25.0},
            precision=0.9,
            duration=1.2
        )
        
        print("  4. Turning right 30°...")
        response = await self._execute_ai_action(action)
        self.test_results.append(("turn_right", response))
    
    async def _test_complex_movements(self):
        """Test complex movement actions"""
        print("\n🎭 Testing Complex Movements...")
        
        # Test hand wave
        action = AIAction(
            action_type=ActionType.WAVE_HAND,
            parameters={"hand": "right", "amplitude": 45.0, "frequency": 2.0},
            precision=0.8,
            duration=2.0
        )
        
        print("  1. Waving right hand...")
        response = await self._execute_ai_action(action)
        self.test_results.append(("wave_hand", response))
        
        # Test head nod
        action = AIAction(
            action_type=ActionType.NOD_HEAD,
            parameters={"amplitude": 15.0, "frequency": 1.5},
            precision=0.85,
            duration=1.5
        )
        
        print("  2. Nodding head...")
        response = await self._execute_ai_action(action)
        self.test_results.append(("nod_head", response))
        
        # Test reach up
        action = AIAction(
            action_type=ActionType.REACH_UP,
            parameters={"height": 2.0, "hand": "both"},
            precision=0.9,
            duration=2.5
        )
        
        print("  3. Reaching up 2m...")
        response = await self._execute_ai_action(action)
        self.test_results.append(("reach_up", response))
        
        # Test squat
        action = AIAction(
            action_type=ActionType.SQUAT,
            parameters={"depth": 0.3, "speed": 0.5},
            precision=0.85,
            duration=2.0
        )
        
        print("  4. Squatting 0.3m...")
        response = await self._execute_ai_action(action)
        self.test_results.append(("squat", response))
    
    async def _test_precision_actions(self):
        """Test precision actions"""
        print("\n🎯 Testing Precision Actions...")
        
        # Test grasp object
        action = AIAction(
            action_type=ActionType.GRASP_OBJECT,
            parameters={"object_position": [0.3, 0.2, 0.8], "hand": "right"},
            precision=0.95,
            duration=1.8
        )
        
        print("  1. Grasping object at (0.3, 0.2, 0.8)...")
        response = await self._execute_ai_action(action)
        self.test_results.append(("grasp_object", response))
        
        # Test step over
        action = AIAction(
            action_type=ActionType.STEP_OVER,
            parameters={"obstacle_height": 0.15, "obstacle_width": 0.3},
            precision=0.9,
            duration=2.5
        )
        
        print("  2. Stepping over 15cm obstacle...")
        response = await self._execute_ai_action(action)
        self.test_results.append(("step_over", response))
    
    async def _test_balance_actions(self):
        """Test balance and stability actions"""
        print("\n⚖️ Testing Balance Actions...")
        
        # Test balance
        action = AIAction(
            action_type=ActionType.BALANCE,
            parameters={"duration": 3.0, "disturbance": 0.1},
            precision=0.9,
            duration=3.0
        )
        
        print("  1. Maintaining balance for 3s...")
        response = await self._execute_ai_action(action)
        self.test_results.append(("balance", response))
        
        # Test stand up
        action = AIAction(
            action_type=ActionType.STAND_UP,
            parameters={"speed": 0.3},
            precision=0.85,
            duration=2.5
        )
        
        print("  2. Standing up from sitting position...")
        response = await self._execute_ai_action(action)
        self.test_results.append(("stand_up", response))
    
    async def _test_sequential_actions(self):
        """Test sequential action execution"""
        print("\n🔄 Testing Sequential Actions...")
        
        # Sequence: Walk forward, turn, wave hand
        sequence = [
            AIAction(ActionType.MOVE_FORWARD, {"distance": 0.2, "speed": 0.15}, 0.9, 1.3),
            AIAction(ActionType.TURN_LEFT, {"angle": 15.0, "speed": 20.0}, 0.95, 0.75),
            AIAction(ActionType.WAVE_HAND, {"hand": "left", "amplitude": 30.0, "frequency": 2.0}, 0.8, 1.0)
        ]
        
        print("  1. Executing sequence: Forward → Turn → Wave...")
        
        for i, action in enumerate(sequence):
            print(f"    Step {i+1}: {action.action_type.value}")
            response = await self._execute_ai_action(action)
            self.test_results.append((f"sequence_{i+1}_{action.action_type.value}", response))
            
            # Small delay between actions
            await asyncio.sleep(0.5)
    
    async def _execute_ai_action(self, action: AIAction) -> PhysicalResponse:
        """Execute AI action and simulate physical response"""
        start_time = time.time()
        action_id = f"{action.action_type.value}_{int(start_time)}"
        
        # Simulate AI processing time
        await asyncio.sleep(0.1)
        
        # Generate joint movements based on action
        joint_movements = self._generate_joint_movements(action)
        
        # Update joint angles
        self._update_joint_angles(joint_movements)
        
        # Calculate center of mass shift
        com_shift = self._calculate_com_shift(joint_movements)
        self.center_of_mass += com_shift
        
        # Update position and orientation
        self._update_position_orientation(action)
        
        # Calculate stability
        self.balance_score = self._calculate_stability()
        
        # Calculate energy consumption
        energy = self._calculate_energy_consumption(joint_movements)
        self.energy_used += energy
        
        # Calculate actual precision
        actual_precision = self._calculate_actual_precision(action, joint_movements)
        
        completion_time = time.time() - start_time
        
        # Determine success
        success = (actual_precision >= action.precision * 0.8 and 
                  self.balance_score >= 0.7 and
                  completion_time <= action.duration * 1.2)
        
        # Create response
        response = PhysicalResponse(
            action_id=action_id,
            success=success,
            completion_time=completion_time,
            actual_precision=actual_precision,
            joint_movements=joint_movements,
            center_of_mass_shift=com_shift,
            stability_score=self.balance_score,
            energy_consumption=energy
        )
        
        # Store in history
        self.action_history.append({
            'action': action,
            'response': response,
            'timestamp': start_time
        })
        
        # Print immediate feedback
        status = "✅" if success else "❌"
        print(f"    {status} {action.action_type.value}: "
              f"Precision: {actual_precision:.2f}, "
              f"Time: {completion_time:.2f}s, "
              f"Stability: {self.balance_score:.2f}")
        
        return response
    
    def _generate_joint_movements(self, action: AIAction) -> Dict[str, float]:
        """Generate joint movements for specific action"""
        movements = {}
        
        if action.action_type == ActionType.MOVE_FORWARD:
            # Walking pattern
            movements.update({
                'left_hip_pitch': 25.0,
                'left_knee_pitch': 45.0,
                'left_ankle_pitch': -20.0,
                'right_hip_pitch': -10.0,
                'right_knee_pitch': 15.0,
                'right_ankle_pitch': 10.0,
                'left_shoulder_roll': -5.0,
                'right_shoulder_roll': 5.0,
            })
            
        elif action.action_type == ActionType.MOVE_BACKWARD:
            # Reverse walking
            movements.update({
                'left_hip_pitch': -25.0,
                'left_knee_pitch': -45.0,
                'left_ankle_pitch': 20.0,
                'right_hip_pitch': 10.0,
                'right_knee_pitch': -15.0,
                'right_ankle_pitch': -10.0,
            })
            
        elif action.action_type == ActionType.TURN_LEFT:
            # Turning left
            movements.update({
                'torso_yaw': 15.0,
                'left_hip_yaw': -10.0,
                'right_hip_yaw': 10.0,
                'left_ankle_roll': -5.0,
                'right_ankle_roll': 5.0,
            })
            
        elif action.action_type == ActionType.TURN_RIGHT:
            # Turning right
            movements.update({
                'torso_yaw': -15.0,
                'left_hip_yaw': 10.0,
                'right_hip_yaw': -10.0,
                'left_ankle_roll': 5.0,
                'right_ankle_roll': -5.0,
            })
            
        elif action.action_type == ActionType.WAVE_HAND:
            # Hand waving
            hand = action.parameters.get('hand', 'right')
            amplitude = action.parameters.get('amplitude', 30.0)
            if hand == 'right':
                movements.update({
                    'right_shoulder_pitch': 45.0,
                    'right_elbow_pitch': 90.0,
                    'right_wrist_pitch': amplitude,
                })
            else:
                movements.update({
                    'left_shoulder_pitch': 45.0,
                    'left_elbow_pitch': 90.0,
                    'left_wrist_pitch': amplitude,
                })
                
        elif action.action_type == ActionType.NOD_HEAD:
            # Head nodding
            amplitude = action.parameters.get('amplitude', 15.0)
            movements.update({
                'head_pitch': amplitude,
            })
            
        elif action.action_type == ActionType.REACH_UP:
            # Reaching upward
            height = action.parameters.get('height', 2.0)
            hand = action.parameters.get('hand', 'both')
            
            if hand == 'both' or hand == 'right':
                movements.update({
                    'right_shoulder_pitch': 180.0,
                    'right_elbow_pitch': 0.0,
                    'right_wrist_pitch': 0.0,
                })
            
            if hand == 'both' or hand == 'left':
                movements.update({
                    'left_shoulder_pitch': 180.0,
                    'left_elbow_pitch': 0.0,
                    'left_wrist_pitch': 0.0,
                })
                
        elif action.action_type == ActionType.SQUAT:
            # Squatting
            depth = action.parameters.get('depth', 0.3)
            squat_angle = depth * 100  # Rough conversion
            
            movements.update({
                'left_hip_pitch': squat_angle,
                'left_knee_pitch': squat_angle * 1.5,
                'left_ankle_pitch': squat_angle * 0.5,
                'right_hip_pitch': squat_angle,
                'right_knee_pitch': squat_angle * 1.5,
                'right_ankle_pitch': squat_angle * 0.5,
                'torso_pitch': squat_angle * 0.3,
            })
            
        elif action.action_type == ActionType.GRASP_OBJECT:
            # Object grasping
            obj_pos = action.parameters.get('object_position', [0.3, 0.2, 0.8])
            hand = action.parameters.get('hand', 'right')
            
            # Calculate arm angles to reach object
            distance = np.sqrt(obj_pos[0]**2 + obj_pos[1]**2)
            height = obj_pos[2]
            
            if hand == 'right':
                movements.update({
                    'right_shoulder_pitch': 45.0,
                    'right_shoulder_roll': 30.0,
                    'right_elbow_pitch': 60.0,
                    'right_wrist_pitch': -30.0,
                })
            else:
                movements.update({
                    'left_shoulder_pitch': 45.0,
                    'left_shoulder_roll': -30.0,
                    'left_elbow_pitch': 60.0,
                    'left_wrist_pitch': -30.0,
                })
                
        elif action.action_type == ActionType.STEP_OVER:
            # Stepping over obstacle
            height = action.parameters.get('obstacle_height', 0.15)
            step_height = height * 2
            
            movements.update({
                'left_hip_pitch': 60.0,
                'left_knee_pitch': 90.0,
                'left_ankle_pitch': -30.0,
                'right_hip_pitch': 30.0,
                'right_knee_pitch': 45.0,
                'torso_pitch': -10.0,
            })
            
        elif action.action_type == ActionType.BALANCE:
            # Balance maintenance
            movements.update({
                'left_ankle_roll': 2.0,
                'right_ankle_roll': -2.0,
                'torso_roll': -1.0,
                'head_pitch': 5.0,
            })
            
        elif action.action_type == ActionType.STAND_UP:
            # Standing up
            movements.update({
                'left_hip_pitch': -90.0,
                'left_knee_pitch': -90.0,
                'right_hip_pitch': -90.0,
                'right_knee_pitch': -90.0,
                'torso_pitch': -30.0,
            })
        
        # Apply precision factor
        precision_factor = action.precision
        for joint, angle in movements.items():
            movements[joint] = angle * precision_factor
        
        return movements
    
    def _update_joint_angles(self, movements: Dict[str, float]):
        """Update joint angles with movements"""
        for joint, movement in movements.items():
            if joint in self.joint_angles:
                self.joint_angles[joint] += movement
                # Apply joint limits
                self.joint_angles[joint] = np.clip(self.joint_angles[joint], -180, 180)
    
    def _calculate_com_shift(self, movements: Dict[str, float]) -> np.ndarray:
        """Calculate center of mass shift from joint movements"""
        com_shift = np.array([0.0, 0.0, 0.0])
        
        # Simplified COM calculation
        for joint, movement in movements.items():
            if 'hip' in joint:
                com_shift[0] += movement * 0.001  # Small lateral shift
            elif 'shoulder' in joint:
                com_shift[1] += movement * 0.0005
            elif 'torso' in joint:
                com_shift[2] += movement * 0.002
        
        return com_shift
    
    def _update_position_orientation(self, action: AIAction):
        """Update position and orientation based on action"""
        if action.action_type == ActionType.MOVE_FORWARD:
            distance = action.parameters.get('distance', 0.5)
            self.current_position[0] += distance * np.cos(np.radians(self.current_orientation[0]))
            self.current_position[1] += distance * np.sin(np.radians(self.current_orientation[0]))
            
        elif action.action_type == ActionType.MOVE_BACKWARD:
            distance = action.parameters.get('distance', 0.3)
            self.current_position[0] -= distance * np.cos(np.radians(self.current_orientation[0]))
            self.current_position[1] -= distance * np.sin(np.radians(self.current_orientation[0]))
            
        elif action.action_type == ActionType.TURN_LEFT:
            angle = action.parameters.get('angle', 45.0)
            self.current_orientation[0] += angle
            
        elif action.action_type == ActionType.TURN_RIGHT:
            angle = action.parameters.get('angle', 30.0)
            self.current_orientation[0] -= angle
    
    def _calculate_stability(self) -> float:
        """Calculate stability score"""
        # Base stability from center of mass
        com_offset = np.linalg.norm(self.center_of_mass[:2])  # Horizontal offset
        stability = 1.0 - np.clip(com_offset / 0.5, 0, 1)  # 0.5m is max stable offset
        
        # Adjust for joint angles
        for joint, angle in self.joint_angles.items():
            if abs(angle) > 90:
                stability *= 0.9
        
        # Adjust for orientation
        orientation_offset = abs(self.current_orientation[1]) + abs(self.current_orientation[2])
        stability *= 1.0 - np.clip(orientation_offset / 90, 0, 0.5)
        
        return np.clip(stability, 0, 1)
    
    def _calculate_energy_consumption(self, movements: Dict[str, float]) -> float:
        """Calculate energy consumption for joint movements"""
        energy = 0.0
        
        for joint, movement in movements.items():
            # Energy proportional to movement squared and joint weight
            joint_weight = 1.0
            if 'hip' in joint or 'shoulder' in joint:
                joint_weight = 2.0
            elif 'torso' in joint:
                joint_weight = 3.0
            
            energy += (movement ** 2) * joint_weight * 0.001
        
        return energy
    
    def _calculate_actual_precision(self, action: AIAction, movements: Dict[str, float]) -> float:
        """Calculate actual precision achieved"""
        # Base precision from movement accuracy
        expected_movements = self._generate_joint_movements(action)
        
        if not expected_movements:
            return 0.5
        
        # Compare expected vs actual movements
        precision_sum = 0.0
        joint_count = 0
        
        for joint, expected_angle in expected_movements.items():
            if joint in movements:
                actual_angle = movements[joint]
                precision = 1.0 - abs(actual_angle - expected_angle) / (abs(expected_angle) + 1)
                precision_sum += np.clip(precision, 0, 1)
                joint_count += 1
        
        if joint_count > 0:
            base_precision = precision_sum / joint_count
        else:
            base_precision = 0.5
        
        # Adjust for stability and timing
        stability_factor = self.balance_score
        timing_factor = 1.0  # Simplified timing
        
        return base_precision * stability_factor * timing_factor
    
    def _generate_test_report(self) -> Dict[str, Any]:
        """Generate comprehensive test report"""
        total_actions = len(self.test_results)
        successful_actions = sum(1 for _, response in self.test_results if response.success)
        success_rate = successful_actions / total_actions if total_actions > 0 else 0
        
        # Calculate average metrics
        avg_precision = np.mean([response.actual_precision for _, response in self.test_results])
        avg_time = np.mean([response.completion_time for _, response in self.test_results])
        avg_stability = np.mean([response.stability_score for _, response in self.test_results])
        total_energy = sum([response.energy_consumption for _, response in self.test_results])
        
        # Action-specific stats
        action_stats = {}
        for action_name, response in self.test_results:
            if action_name not in action_stats:
                action_stats[action_name] = {
                    'count': 0,
                    'successes': 0,
                    'avg_precision': 0,
                    'avg_time': 0,
                    'avg_stability': 0
                }
            
            stats = action_stats[action_name]
            stats['count'] += 1
            if response.success:
                stats['successes'] += 1
            stats['avg_precision'] = (stats['avg_precision'] * (stats['count'] - 1) + response.actual_precision) / stats['count']
            stats['avg_time'] = (stats['avg_time'] * (stats['count'] - 1) + response.completion_time) / stats['count']
            stats['avg_stability'] = (stats['avg_stability'] * (stats['count'] - 1) + response.stability_score) / stats['count']
        
        # Current system state
        current_state = {
            'position': self.current_position.tolist(),
            'orientation': self.current_orientation.tolist(),
            'center_of_mass': self.center_of_mass.tolist(),
            'balance_score': self.balance_score,
            'total_energy_used': self.energy_used,
            'joint_angles': self.joint_angles
        }
        
        return {
            'test_summary': {
                'total_actions': total_actions,
                'successful_actions': successful_actions,
                'success_rate': success_rate,
                'avg_precision': avg_precision,
                'avg_completion_time': avg_time,
                'avg_stability': avg_stability,
                'total_energy_consumed': total_energy
            },
            'action_statistics': action_stats,
            'current_system_state': current_state,
            'detailed_results': [
                {
                    'action_name': action_name,
                    'success': response.success,
                    'precision': response.actual_precision,
                    'time': response.completion_time,
                    'stability': response.stability_score,
                    'energy': response.energy_consumption,
                    'joint_count': len(response.joint_movements)
                }
                for action_name, response in self.test_results
            ]
        }


# Factory function
def create_humanoid_ai_tester() -> HumanoidAITester:
    """Create humanoid AI tester"""
    return HumanoidAITester()


# Main demonstration
async def demo_humanoid_ai_testing():
    """Demonstrate humanoid AI action testing"""
    print("🤖 Humanoid AI Action Testing Demonstration")
    print("=" * 50)
    
    # Create tester
    tester = create_humanoid_ai_tester()
    
    # Run comprehensive tests
    report = await tester.test_ai_actions()
    
    # Display results
    print("\n📊 Test Results Summary:")
    print(f"  Total Actions: {report['test_summary']['total_actions']}")
    print(f"  Successful Actions: {report['test_summary']['successful_actions']}")
    print(f"  Success Rate: {report['test_summary']['success_rate']:.1%}")
    print(f"  Average Precision: {report['test_summary']['avg_precision']:.2f}")
    print(f"  Average Completion Time: {report['test_summary']['avg_completion_time']:.2f}s")
    print(f"  Average Stability: {report['test_summary']['avg_stability']:.2f}")
    print(f"  Total Energy Consumed: {report['test_summary']['total_energy_consumed']:.3f}")
    
    print("\n🎯 Action-Specific Performance:")
    for action_name, stats in report['action_statistics'].items():
        success_rate = stats['successes'] / stats['count'] if stats['count'] > 0 else 0
        print(f"  {action_name}:")
        print(f"    Success Rate: {success_rate:.1%} ({stats['successes']}/{stats['count']})")
        print(f"    Avg Precision: {stats['avg_precision']:.2f}")
        print(f"    Avg Time: {stats['avg_time']:.2f}s")
        print(f"    Avg Stability: {stats['avg_stability']:.2f}")
    
    print("\n📍 Final System State:")
    state = report['current_system_state']
    print(f"  Position: ({state['position'][0]:.2f}, {state['position'][1]:.2f}, {state['position'][2]:.2f})")
    print(f"  Orientation: ({state['orientation'][0]:.1f}°, {state['orientation'][1]:.1f}°, {state['orientation'][2]:.1f}°)")
    print(f"  Center of Mass: ({state['center_of_mass'][0]:.3f}, {state['center_of_mass'][1]:.3f}, {state['center_of_mass'][2]:.3f})")
    print(f"  Balance Score: {state['balance_score']:.2f}")
    print(f"  Total Energy Used: {state['total_energy_used']:.3f}")
    
    print("\n🔧 Joint Angles (selected):")
    important_joints = ['head_pitch', 'left_shoulder_pitch', 'right_shoulder_pitch', 
                       'left_hip_pitch', 'right_hip_pitch', 'left_knee_pitch', 'right_knee_pitch']
    for joint in important_joints:
        if joint in state['joint_angles']:
            print(f"  {joint}: {state['joint_angles'][joint]:.1f}°")
    
    # Performance analysis
    print("\n📈 Performance Analysis:")
    
    # Best performing actions
    best_actions = sorted(report['action_statistics'].items(), 
                        key=lambda x: x[1]['avg_precision'], reverse=True)[:3]
    print("  Best Precision Actions:")
    for action_name, stats in best_actions:
        print(f"    {action_name}: {stats['avg_precision']:.2f}")
    
    # Fastest actions
    fastest_actions = sorted(report['action_statistics'].items(),
                           key=lambda x: x[1]['avg_time'])[:3]
    print("  Fastest Actions:")
    for action_name, stats in fastest_actions:
        print(f"    {action_name}: {stats['avg_time']:.2f}s")
    
    # Most stable actions
    stable_actions = sorted(report['action_statistics'].items(),
                          key=lambda x: x[1]['avg_stability'], reverse=True)[:3]
    print("  Most Stable Actions:")
    for action_name, stats in stable_actions:
        print(f"    {action_name}: {stats['avg_stability']:.2f}")
    
    # Recommendations
    print("\n💡 Recommendations:")
    
    if report['test_summary']['success_rate'] < 0.8:
        print("  ⚠️  Overall success rate is low. Consider:")
        print("    - Improving balance control algorithms")
        print("    - Adjusting movement precision requirements")
        print("    - Optimizing joint coordination")
    
    if report['test_summary']['avg_stability'] < 0.8:
        print("  ⚠️  Average stability is low. Consider:")
        print("    - Enhancing center of mass control")
        print("    - Improving posture maintenance")
        print("    - Adding stability feedback mechanisms")
    
    if report['test_summary']['avg_precision'] < 0.8:
        print("  ⚠️  Average precision is low. Consider:")
        print("    - Fine-tuning joint control algorithms")
        print("    - Improving sensor accuracy")
        print("    - Adding closed-loop feedback control")
    
    if report['test_summary']['total_energy_consumed'] > 10.0:
        print("  ⚠️  High energy consumption. Consider:")
        print("    - Optimizing movement efficiency")
        print("    - Reducing unnecessary joint movements")
        print("    - Implementing energy-saving modes")
    
    print("\n🎉 Humanoid AI Testing Demonstration Complete!")
    
    return report


if __name__ == "__main__":
    asyncio.run(demo_humanoid_ai_testing())
