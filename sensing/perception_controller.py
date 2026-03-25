"""
Perception Controller for Electrode Field System

This module provides:
- Advanced perception processing
- Field-based body awareness
- Adaptive movement generation
- Learning and adaptation
- Multi-modal sensory integration
"""

import numpy as np
import asyncio
from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
import time
import math
from collections import deque
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras

from sensing.electrode_field import ElectrodeFieldSystem, SensoryInput, FieldMeasurement
from models.joint_system import HumanBodySystem, MovementType
from animation.continuous_motion import ContinuousMotionController, MotionTarget


class PerceptionMode(Enum):
    REACTIVE = "reactive"
    PREDICTIVE = "predictive"
    ADAPTIVE = "adaptive"
    LEARNING = "learning"


class IntentType(Enum):
    REACHING = "reaching"
    WALKING = "walking"
    BALANCING = "balancing"
    MANIPULATION = "manipulation"
    GESTURE = "gesture"


@dataclass
class PerceptionState:
    """Current perception state of the system"""
    body_position: np.ndarray
    field_pattern: np.ndarray
    movement_intent: IntentType
    confidence: float
    attention_focus: str
    prediction_horizon: float
    timestamp: float


@dataclass
class MovementIntent:
    """Detected movement intention"""
    intent_type: IntentType
    target_position: np.ndarray
    confidence: float
    urgency: float
    predicted_trajectory: List[np.ndarray]
    required_adjustments: Dict[str, float]
    timestamp: float


@dataclass
class SensoryPattern:
    """Learned sensory pattern"""
    pattern_id: str
    intent_type: IntentType
    field_signature: np.ndarray
    movement_response: Dict[str, float]
    confidence: float
    usage_count: int = 0
    last_used: float = 0.0


class PerceptionController:
    """Advanced perception controller for electrode field system"""
    
    def __init__(self, field_system: ElectrodeFieldSystem, 
                 body_system: HumanBodySystem,
                 motion_controller: ContinuousMotionController):
        self.field_system = field_system
        self.body_system = body_system
        self.motion_controller = motion_controller
        
        # Perception parameters
        self.perception_mode = PerceptionMode.ADAPTIVE
        self.attention_threshold = 0.5
        self.prediction_window = 2.0  # seconds
        self.learning_rate = 0.01
        
        # State tracking
        self.current_state: Optional[PerceptionState] = None
        self.intention_history: deque = deque(maxlen=100)
        self.sensory_history: deque = deque(maxlen=500)
        
        # Learned patterns
        self.learned_patterns: Dict[str, SensoryPattern] = {}
        self.pattern_classifier = None
        self.intent_predictor = None
        
        # Neural networks for perception
        self.field_encoder = self._create_field_encoder()
        self.intent_decoder = self._create_intent_decoder()
        self.movement_predictor = self._create_movement_predictor()
        
        # Adaptive parameters
        self.adaptation_factor = 0.1
        self.confidence_decay = 0.95
        self.pattern_threshold = 0.7
        
        # Callbacks
        self.intent_callbacks: List[Callable] = []
        self.perception_callbacks: List[Callable] = []
        
        # Initialize perception system
        self._initialize_perception()
    
    def _create_field_encoder(self) -> keras.Model:
        """Create neural network for field encoding"""
        model = keras.Sequential([
            keras.layers.Dense(64, activation='relu', input_shape=(32,)),
            keras.layers.Dense(32, activation='relu'),
            keras.layers.Dense(16, activation='relu'),
            keras.layers.Dense(8, activation='tanh')
        ])
        
        model.compile(optimizer='adam', loss='mse')
        return model
    
    def _create_intent_decoder(self) -> keras.Model:
        """Create neural network for intent decoding"""
        model = keras.Sequential([
            keras.layers.Dense(16, activation='relu', input_shape=(8,)),
            keras.layers.Dense(32, activation='relu'),
            keras.layers.Dense(16, activation='relu'),
            keras.layers.Dense(len(IntentType), activation='softmax')
        ])
        
        model.compile(optimizer='adam', loss='categorical_crossentropy')
        return model
    
    def _create_movement_predictor(self) -> keras.Model:
        """Create neural network for movement prediction"""
        model = keras.Sequential([
            keras.layers.Dense(64, activation='relu', input_shape=(24,)),
            keras.layers.Dense(128, activation='relu'),
            keras.layers.Dense(64, activation='relu'),
            keras.layers.Dense(32, activation='relu'),
            keras.layers.Dense(20, activation='tanh')  # 20 joint movements
        ])
        
        model.compile(optimizer='adam', loss='mse')
        return model
    
    def _initialize_perception(self):
        """Initialize perception system"""
        # Create initial training data from basic movements
        self._generate_initial_patterns()
        
        # Train initial neural networks
        self._train_initial_networks()
    
    def _generate_initial_patterns(self):
        """Generate initial sensory patterns from basic movements"""
        basic_patterns = [
            {
                "id": "reach_forward",
                "intent": IntentType.REACHING,
                "electrodes": ["right_shoulder", "right_elbow", "right_wrist"],
                "field_pattern": np.array([0.8, 0.6, 0.4, 0.2, 0.1, 0.05, 0.02, 0.01]),
                "movement": {"right_shoulder_abduction": 45, "right_elbow_flexion": 30}
            },
            {
                "id": "walk_cycle",
                "intent": IntentType.WALKING,
                "electrodes": ["left_hip", "left_knee", "right_hip", "right_knee"],
                "field_pattern": np.array([0.6, 0.4, 0.6, 0.4, 0.2, 0.1, 0.2, 0.1]),
                "movement": {"left_hip_flexion": 30, "left_knee_flexion": 45, 
                           "right_hip_flexion": 30, "right_knee_flexion": 45}
            },
            {
                "id": "balance_stance",
                "intent": IntentType.BALANCING,
                "electrodes": ["chest_front", "chest_back", "left_hip", "right_hip"],
                "field_pattern": np.array([0.3, 0.3, 0.4, 0.4, 0.2, 0.2, 0.1, 0.1]),
                "movement": {"lumbar_flexion": 5, "left_hip_abduction": 10, "right_hip_abduction": 10}
            }
        ]
        
        for pattern_data in basic_patterns:
            pattern = SensoryPattern(
                pattern_id=pattern_data["id"],
                intent_type=pattern_data["intent"],
                field_signature=pattern_data["field_pattern"],
                movement_response=pattern_data["movement"],
                confidence=0.8
            )
            
            self.learned_patterns[pattern.pattern_id] = pattern
    
    def _train_initial_networks(self):
        """Train initial neural networks with basic patterns"""
        # Prepare training data
        X_train = []
        y_intent = []
        y_movement = []
        
        for pattern in self.learned_patterns.values():
            # Field pattern as input
            X_train.append(pattern.field_signature)
            
            # Intent as one-hot encoded
            intent_vector = np.zeros(len(IntentType))
            intent_vector[list(IntentType).index(pattern.intent_type)] = 1.0
            y_intent.append(intent_vector)
            
            # Movement response as flattened vector
            movement_vector = self._flatten_movement_dict(pattern.movement_response)
            y_movement.append(movement_vector)
        
        X_train = np.array(X_train)
        y_intent = np.array(y_intent)
        y_movement = np.array(y_movement)
        
        # Train networks
        if len(X_train) > 0:
            self.field_encoder.fit(X_train, X_train, epochs=50, verbose=0)
            self.intent_decoder.fit(X_train, y_intent, epochs=50, verbose=0)
            self.movement_predictor.fit(X_train, y_movement, epochs=50, verbose=0)
    
    def _flatten_movement_dict(self, movement_dict: Dict[str, float]) -> np.ndarray:
        """Flatten movement dictionary to vector"""
        # Define standard joint order
        joint_order = [
            "neck_flexion", "neck_extension", "neck_abduction", "neck_adduction",
            "lumbar_flexion", "lumbar_extension", "lumbar_abduction", "lumbar_adduction",
            "glenohumeral_flexion", "glenohumeral_extension", "glenohumeral_abduction", "glenohumeral_adduction",
            "humeroulnar_flexion", "humeroulnar_extension",
            "radiocarpal_flexion", "radiocarpal_extension",
            "hip_flexion", "hip_extension", "hip_abduction", "hip_adduction",
            "knee_flexion", "knee_extension"
        ]
        
        vector = np.zeros(len(joint_order))
        
        for i, joint_movement in enumerate(joint_order):
            if joint_movement in movement_dict:
                vector[i] = movement_dict[joint_movement]
        
        return vector
    
    async def process_sensory_inputs(self, sensory_inputs: List[SensoryInput]) -> MovementIntent:
        """Process sensory inputs and detect movement intent"""
        # Extract field pattern
        field_pattern = self._extract_field_pattern(sensory_inputs)
        
        # Encode field pattern
        encoded_pattern = self.field_encoder.predict(
            field_pattern.reshape(1, -1), verbose=0
        )[0]
        
        # Predict intent
        intent_probabilities = self.intent_decoder.predict(
            encoded_pattern.reshape(1, -1), verbose=0
        )[0]
        
        # Get top intent
        intent_idx = np.argmax(intent_probabilities)
        detected_intent = list(IntentType)[intent_idx]
        confidence = intent_probabilities[intent_idx]
        
        # Predict movement
        predicted_movement = self.movement_predictor.predict(
            encoded_pattern.reshape(1, -1), verbose=0
        )[0]
        
        # Convert to movement dictionary
        movement_adjustments = self._vector_to_movement_dict(predicted_movement)
        
        # Calculate target position
        target_position = self._calculate_target_position(movement_adjustments)
        
        # Create movement intent
        movement_intent = MovementIntent(
            intent_type=detected_intent,
            target_position=target_position,
            confidence=confidence,
            urgency=self._calculate_urgency(sensory_inputs),
            predicted_trajectory=self._predict_trajectory(movement_adjustments),
            required_adjustments=movement_adjustments,
            timestamp=time.time()
        )
        
        # Update state
        self._update_perception_state(movement_intent, field_pattern)
        
        # Call intent callbacks
        for callback in self.intent_callbacks:
            try:
                await callback(movement_intent)
            except Exception as e:
                print(f"❌ Error in intent callback: {e}")
        
        return movement_intent
    
    def _extract_field_pattern(self, sensory_inputs: List[SensoryInput]) -> np.ndarray:
        """Extract field pattern from sensory inputs"""
        # Create feature vector from sensory inputs
        features = []
        
        # Sort by electrode ID for consistency
        sorted_inputs = sorted(sensory_inputs, key=lambda x: x.electrode_id)
        
        for sensory_input in sorted_inputs[:32]:  # Limit to 32 features
            features.extend([
                sensory_input.field_strength,
                sensory_input.proximity_distance,
                sensory_input.mesh_deformation,
                sensory_input.confidence
            ])
        
        # Pad or truncate to 32 features
        if len(features) < 32:
            features.extend([0.0] * (32 - len(features)))
        else:
            features = features[:32]
        
        return np.array(features)
    
    def _vector_to_movement_dict(self, movement_vector: np.ndarray) -> Dict[str, float]:
        """Convert movement vector back to dictionary"""
        joint_order = [
            ("neck", "flexion"), ("neck", "extension"), ("neck", "abduction"), ("neck", "adduction"),
            ("lumbar", "flexion"), ("lumbar", "extension"), ("lumbar", "abduction"), ("lumbar", "adduction"),
            ("glenohumeral", "flexion"), ("glenohumeral", "extension"), ("glenohumeral", "abduction"), ("glenohumeral", "adduction"),
            ("humeroulnar", "flexion"), ("humeroulnar", "extension"),
            ("radiocarpal", "flexion"), ("radiocarpal", "extension"),
            ("hip", "flexion"), ("hip", "extension"), ("hip", "abduction"), ("hip", "adduction"),
            ("knee", "flexion"), ("knee", "extension")
        ]
        
        movement_dict = {}
        
        for i, (joint, movement_type) in enumerate(joint_order):
            if i < len(movement_vector):
                movement_dict[f"{joint}_{movement_type}"] = float(movement_vector[i])
        
        return movement_dict
    
    def _calculate_target_position(self, movement_adjustments: Dict[str, float]) -> np.ndarray:
        """Calculate target position from movement adjustments"""
        # Simplified calculation - would use forward kinematics
        base_position = np.array([0.0, 1.0, 0.0])
        
        # Apply major joint adjustments to estimate target
        if "glenohumeral_abduction" in movement_adjustments:
            base_position[0] += movement_adjustments["glenohumeral_abduction"] * 0.01
        
        if "glenohumeral_flexion" in movement_adjustments:
            base_position[1] += movement_adjustments["glenohumeral_flexion"] * 0.01
        
        if "hip_flexion" in movement_adjustments:
            base_position[2] += movement_adjustments["hip_flexion"] * 0.005
        
        return base_position
    
    def _calculate_urgency(self, sensory_inputs: List[SensoryInput]) -> float:
        """Calculate urgency based on sensory input patterns"""
        # High field strength changes indicate urgency
        max_field_strength = max([abs(s.field_strength) for s in sensory_inputs], default=0)
        
        # Rapid changes in field gradient indicate urgency
        if len(self.sensory_history) > 0:
            recent_inputs = self.sensory_history[-1]
            gradient_changes = []
            
            for current, recent in zip(sensory_inputs, recent_inputs):
                if current.electrode_id == recent.electrode_id:
                    gradient_change = np.linalg.norm(
                        current.gradient_direction - recent.gradient_direction
                    )
                    gradient_changes.append(gradient_change)
            
            avg_gradient_change = np.mean(gradient_changes) if gradient_changes else 0
        else:
            avg_gradient_change = 0
        
        # Combine factors
        urgency = min(1.0, (max_field_strength / 10.0 + avg_gradient_change) / 2.0)
        return urgency
    
    def _predict_trajectory(self, movement_adjustments: Dict[str, float]) -> List[np.ndarray]:
        """Predict movement trajectory"""
        trajectory = []
        num_steps = 10
        
        for i in range(num_steps):
            t = i / num_steps
            # Simple linear interpolation for now
            position = self._calculate_target_position(movement_adjustments) * t
            trajectory.append(position)
        
        return trajectory
    
    def _update_perception_state(self, movement_intent: MovementIntent, 
                                field_pattern: np.ndarray):
        """Update current perception state"""
        self.current_state = PerceptionState(
            body_position=movement_intent.target_position,
            field_pattern=field_pattern,
            movement_intent=movement_intent.intent_type,
            confidence=movement_intent.confidence,
            attention_focus=self._determine_attention_focus(movement_intent),
            prediction_horizon=self.prediction_window,
            timestamp=time.time()
        )
        
        # Add to history
        self.intention_history.append(movement_intent)
    
    def _determine_attention_focus(self, movement_intent: MovementIntent) -> str:
        """Determine attention focus based on movement intent"""
        focus_mapping = {
            IntentType.REACHING: "arms",
            IntentType.WALKING: "legs",
            IntentType.BALANCING: "core",
            IntentType.MANIPULATION: "hands",
            IntentType.GESTURE: "arms"
        }
        
        return focus_mapping.get(movement_intent.intent_type, "full_body")
    
    async def execute_movement_intent(self, movement_intent: MovementIntent):
        """Execute detected movement intent"""
        if movement_intent.confidence < self.attention_threshold:
            return
        
        # Convert adjustments to motion targets
        motion_targets = []
        
        for adjustment_key, angle_adjustment in movement_intent.required_adjustments.items():
            if abs(angle_adjustment) > 1.0:  # Only significant adjustments
                joint_name, movement_type = adjustment_key.split('_', 1)
                
                try:
                    target = MotionTarget(
                        joint_name=joint_name,
                        movement_type=MovementType(movement_type),
                        target_angle=angle_adjustment,
                        velocity=30.0 * movement_intent.urgency,
                        duration=2.0 / movement_intent.urgency
                    )
                    motion_targets.append(target)
                except ValueError:
                    continue
        
        # Start continuous motion
        if motion_targets:
            self.motion_controller.start_continuous_motion(motion_targets, blend=True)
    
    def learn_from_feedback(self, movement_intent: MovementIntent, 
                          success: bool, actual_adjustments: Dict[str, float]):
        """Learn from movement execution feedback"""
        if not success:
            # Reduce confidence in similar patterns
            for pattern in self.learned_patterns.values():
                if pattern.intent_type == movement_intent.intent_type:
                    pattern.confidence *= self.confidence_decay
        else:
            # Create new pattern or update existing
            pattern_id = f"{movement_intent.intent_type.value}_{int(time.time())}"
            
            # Extract field pattern from recent sensory inputs
            if len(self.sensory_history) > 0:
                recent_inputs = self.sensory_history[-1]
                field_pattern = self._extract_field_pattern(recent_inputs)
                
                new_pattern = SensoryPattern(
                    pattern_id=pattern_id,
                    intent_type=movement_intent.intent_type,
                    field_signature=field_pattern,
                    movement_response=actual_adjustments,
                    confidence=0.8,
                    usage_count=1,
                    last_used=time.time()
                )
                
                self.learned_patterns[pattern_id] = new_pattern
                
                # Retrain networks periodically
                if len(self.learned_patterns) % 5 == 0:
                    self._train_initial_networks()
    
    def add_intent_callback(self, callback: Callable):
        """Add callback for intent detection"""
        self.intent_callbacks.append(callback)
    
    def add_perception_callback(self, callback: Callable):
        """Add callback for perception updates"""
        self.perception_callbacks.append(callback)
    
    def get_perception_status(self) -> Dict:
        """Get current perception status"""
        return {
            "perception_mode": self.perception_mode.value,
            "current_intent": self.current_state.movement_intent.value if self.current_state else None,
            "confidence": self.current_state.confidence if self.current_state else 0.0,
            "attention_focus": self.current_state.attention_focus if self.current_state else None,
            "learned_patterns": len(self.learned_patterns),
            "intention_history": len(self.intention_history),
            "sensory_history": len(self.sensory_history)
        }
