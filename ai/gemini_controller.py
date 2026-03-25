import google.generativeai as genai
from typing import Dict, List, Optional, Any
from pydantic import BaseModel
import json
import asyncio
from models.joint_system import HumanBodySystem, MovementType
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MovementCommand(BaseModel):
    joint_name: str
    movement_type: MovementType
    angle: float
    duration: float = 1.0
    sequence_order: int = 0


class MovementSequence(BaseModel):
    name: str
    description: str
    commands: List[MovementCommand]
    total_duration: float


class GeminiMovementController:
    def __init__(self, api_key: str):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-pro')
        self.body_system = HumanBodySystem()
        
        self.system_prompt = """
        You are an expert in human anatomy and biomechanics, specializing in joint movements and kinesiology.
        
        Your task is to interpret natural language movement commands and convert them into precise joint movements.
        
        Available joints and their movement capabilities:
        - glenohumeral (shoulder): flexion, extension, abduction, adduction, internal_rotation, external_rotation
        - humeroulnar (elbow): flexion, extension
        - radiocarpal (wrist): flexion, extension, abduction, adduction
        - hip: flexion, extension, abduction, adduction, internal_rotation, external_rotation
        - knee: flexion, extension
        - ankle: dorsiflexion, plantarflexion
        - lumbar: flexion, extension, abduction
        
        Movement angle ranges (in degrees):
        - Shoulder flexion: 0-180°, extension: 0-45°, abduction: 0-180°, adduction: 0-45°
        - Elbow flexion: 0-150°, extension: 0°
        - Wrist flexion: 0-80°, extension: 0-70°, abduction: 0-30°, adduction: 0-45°
        - Hip flexion: 0-120°, extension: 0-30°, abduction: 0-45°, adduction: 0-30°
        - Knee flexion: 0-140°, extension: 0°
        - Ankle dorsiflexion: 0-20°, plantarflexion: 0-50°
        - Lumbar flexion: 0-60°, extension: 0-25°, abduction: 0-25°
        
        Please respond with a JSON object containing movement commands. Each command should include:
        - joint_name: the specific joint
        - movement_type: the type of movement
        - angle: the target angle in degrees (within anatomical limits)
        - duration: time in seconds for the movement (default 1.0)
        - sequence_order: order in which movements should be executed (0, 1, 2...)
        
        Example response format:
        {
            "sequence_name": "wave_hand",
            "description": "Simple waving motion",
            "commands": [
                {
                    "joint_name": "glenohumeral",
                    "movement_type": "abduction",
                    "angle": 90,
                    "duration": 1.0,
                    "sequence_order": 0
                }
            ]
        }
        """
    
    async def interpret_movement_command(self, command: str) -> Optional[MovementSequence]:
        try:
            prompt = f"{self.system_prompt}\n\nUser command: '{command}'\n\nPlease provide the movement sequence as JSON:"
            
            response = await self.model.generate_content_async(prompt)
            response_text = response.text
            
            # Extract JSON from response
            json_start = response_text.find('{')
            json_end = response_text.rfind('}') + 1
            
            if json_start != -1 and json_end != -1:
                json_str = response_text[json_start:json_end]
                movement_data = json.loads(json_str)
                
                # Convert to MovementSequence
                commands = []
                for cmd_data in movement_data.get('commands', []):
                    command = MovementCommand(
                        joint_name=cmd_data['joint_name'],
                        movement_type=MovementType(cmd_data['movement_type']),
                        angle=float(cmd_data['angle']),
                        duration=float(cmd_data.get('duration', 1.0)),
                        sequence_order=int(cmd_data.get('sequence_order', 0))
                    )
                    commands.append(command)
                
                sequence = MovementSequence(
                    name=movement_data.get('sequence_name', 'unnamed'),
                    description=movement_data.get('description', ''),
                    commands=commands,
                    total_duration=sum(cmd.duration for cmd in commands)
                )
                
                return sequence
            
            return None
            
        except Exception as e:
            logger.error(f"Error interpreting movement command: {e}")
            return None
    
    def validate_movement_sequence(self, sequence: MovementSequence) -> List[str]:
        errors = []
        
        for command in sequence.commands:
            joint = self.body_system.get_joint(command.joint_name)
            if not joint:
                errors.append(f"Joint '{command.joint_name}' not found")
                continue
            
            movement_range = joint.get_movement_range(command.movement_type)
            if not movement_range:
                errors.append(f"Movement type '{command.movement_type.value}' not available for joint '{command.joint_name}'")
                continue
            
            if not movement_range.min_angle <= command.angle <= movement_range.max_angle:
                errors.append(f"Angle {command.angle}° for {command.joint_name} {command.movement_type.value} is outside valid range [{movement_range.min_angle}°, {movement_range.max_angle}°]")
        
        return errors
    
    async def execute_movement_sequence(self, sequence: MovementSequence) -> bool:
        # Validate sequence first
        errors = self.validate_movement_sequence(sequence)
        if errors:
            logger.error(f"Movement sequence validation failed: {errors}")
            return False
        
        # Sort commands by sequence order
        sorted_commands = sorted(sequence.commands, key=lambda x: x.sequence_order)
        
        # Execute commands in order
        for command in sorted_commands:
            success = self.body_system.set_joint_movement(
                command.joint_name,
                command.movement_type,
                command.angle
            )
            
            if not success:
                logger.error(f"Failed to execute movement command: {command}")
                return False
            
            # Wait for movement duration
            await asyncio.sleep(command.duration)
        
        logger.info(f"Successfully executed movement sequence: {sequence.name}")
        return True
    
    def get_current_body_state(self) -> Dict[str, Dict[str, float]]:
        return self.body_system.get_full_body_state()
    
    async def process_natural_language_command(self, command: str) -> Dict[str, Any]:
        sequence = await self.interpret_movement_command(command)
        
        if not sequence:
            return {
                "success": False,
                "error": "Failed to interpret movement command",
                "current_state": self.get_current_body_state()
            }
        
        errors = self.validate_movement_sequence(sequence)
        if errors:
            return {
                "success": False,
                "error": f"Validation errors: {', '.join(errors)}",
                "interpreted_sequence": sequence.dict(),
                "current_state": self.get_current_body_state()
            }
        
        # Execute the sequence
        execution_success = await self.execute_movement_sequence(sequence)
        
        return {
            "success": execution_success,
            "sequence": sequence.dict(),
            "current_state": self.get_current_body_state(),
            "message": f"Successfully executed: {sequence.description}"
        }


class MovementLibrary:
    def __init__(self):
        self.predefined_sequences = {
            "wave": MovementSequence(
                name="wave",
                description="Simple hand waving motion",
                commands=[
                    MovementCommand(
                        joint_name="glenohumeral",
                        movement_type=MovementType.ABDUCTION,
                        angle=90,
                        duration=1.0,
                        sequence_order=0
                    ),
                    MovementCommand(
                        joint_name="radiocarpal",
                        movement_type=MovementType.FLEXION,
                        angle=45,
                        duration=0.5,
                        sequence_order=1
                    ),
                    MovementCommand(
                        joint_name="radiocarpal",
                        movement_type=MovementType.EXTENSION,
                        angle=30,
                        duration=0.5,
                        sequence_order=2
                    ),
                    MovementCommand(
                        joint_name="radiocarpal",
                        movement_type=MovementType.FLEXION,
                        angle=45,
                        duration=0.5,
                        sequence_order=3
                    ),
                    MovementCommand(
                        joint_name="radiocarpal",
                        movement_type=MovementType.EXTENSION,
                        angle=0,
                        duration=0.5,
                        sequence_order=4
                    ),
                    MovementCommand(
                        joint_name="glenohumeral",
                        movement_type=MovementType.ADDUCTION,
                        angle=0,
                        duration=1.0,
                        sequence_order=5
                    )
                ],
                total_duration=4.0
            ),
            "walk_cycle": MovementSequence(
                name="walk_cycle",
                description="Basic walking motion",
                commands=[
                    MovementCommand(
                        joint_name="hip",
                        movement_type=MovementType.FLEXION,
                        angle=30,
                        duration=1.0,
                        sequence_order=0
                    ),
                    MovementCommand(
                        joint_name="knee",
                        movement_type=MovementType.FLEXION,
                        angle=60,
                        duration=1.0,
                        sequence_order=1
                    ),
                    MovementCommand(
                        joint_name="ankle",
                        movement_type=MovementType.DORSIFLEXION,
                        angle=15,
                        duration=1.0,
                        sequence_order=2
                    ),
                    MovementCommand(
                        joint_name="hip",
                        movement_type=MovementType.EXTENSION,
                        angle=0,
                        duration=1.0,
                        sequence_order=3
                    ),
                    MovementCommand(
                        joint_name="knee",
                        movement_type=MovementType.EXTENSION,
                        angle=0,
                        duration=1.0,
                        sequence_order=4
                    ),
                    MovementCommand(
                        joint_name="ankle",
                        movement_type=MovementType.PLANTARFLEXION,
                        angle=0,
                        duration=1.0,
                        sequence_order=5
                    )
                ],
                total_duration=6.0
            )
        }
    
    def get_sequence(self, name: str) -> Optional[MovementSequence]:
        return self.predefined_sequences.get(name)
    
    def list_sequences(self) -> List[str]:
        return list(self.predefined_sequences.keys())
