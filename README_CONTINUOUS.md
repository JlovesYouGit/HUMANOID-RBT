# Continuous Human Motion System

An advanced robotics-focused motion system with continuous, smooth movements and full mesh integration.

## 🎯 Enhanced Features

### Continuous Motion Capabilities
- **Real-time Motion Control**: 60-120 Hz update rates for smooth movements
- **Motion Blending**: Seamless transitions between different movements
- **Trajectory Generation**: Sinusoidal, walking, reaching, and custom patterns
- **Smooth Interpolation**: Advanced interpolation algorithms for natural motion

### Advanced Integration
- **Mesh Loading**: Support for Blender (.blend), OBJ, FBX files
- **Rigged Characters**: Full skeleton-mesh integration with skinning weights
- **ROS Integration**: Complete ROS compatibility for robotics applications
- **Kinematics Solver**: Forward and inverse kinematics for humanoid robots

### AI-Powered Control
- **Natural Language Processing**: Gemini AI for movement interpretation
- **Continuous Commands**: AI generates continuous motion streams
- **Intelligent Planning**: Motion planning with constraint awareness

## 🚀 Quick Start

### Installation
```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # macOS/Linux

# Install dependencies
pip install -r requirements.txt
pip install scipy numpy
```

### Basic Usage

#### 1. Continuous Motion Demonstration
```bash
python main_continuous.py --demo --mesh "65-lowpolyboy/final low poly character  rigged.blend"
```

#### 2. Continuous Mode with High Update Rate
```bash
python main_continuous.py --continuous --update-rate 120
```

#### 3. Natural Language Commands
```bash
python main_continuous.py --command "wave your hand continuously" --gemini-api-key YOUR_KEY
```

#### 4. Web Interface with Continuous Motion
```bash
python main_continuous.py --web --mesh "your_character.blend"
```

#### 5. ROS Integration
```bash
python main_continuous.py --continuous --ros --update-rate 60
```

## 🦴 Anatomical System

### Joint Structure
The system includes comprehensive anatomical joints with continuous motion support:

- **Upper Body**: Shoulders, elbows, wrists with full 6-DOF movement
- **Lower Body**: Hips, knees, ankles with realistic constraints
- **Spine**: Lumbar, thoracic, cervical segments
- **Total**: 20+ joints with continuous monitoring

### Movement Types
- **Flexion/Extension**: Sagittal plane movements
- **Abduction/Adduction**: Frontal plane movements  
- **Internal/External Rotation**: Transverse plane movements
- **Circumduction**: Complex circular movements
- **Specialized**: Pronation/Supination, Dorsiflexion/Plantarflexion

## 🎬 Continuous Motion System

### MotionController
```python
# Create continuous motion targets
targets = [
    MotionTarget(
        joint_name="glenohumeral",
        movement_type=MovementType.ABDUCTION,
        target_angle=90.0,
        velocity=30.0,  # degrees per second
        acceleration=60.0  # degrees per second^2
    )
]

# Start continuous motion
system.start_continuous_motion(targets, blend=True)
```

### Motion Patterns
```python
# Sinusoidal motion
system.start_sinusoidal_motion(
    joint_name="glenohumeral",
    movement_type=MovementType.ABDUCTION,
    amplitude=45.0,
    frequency=0.5,  # Hz
    duration=5.0
)

# Walking motion
system.start_walking_motion(
    step_length=0.5,
    step_height=0.1,
    duration=10.0
)

# Reaching motion
system.start_reaching_motion(
    arm="right",
    target_position=[0.3, 1.2, 0.1],
    duration=2.0
)
```

## 🤖 Robotics Integration

### URDF Export
```python
# Generate robot description
system.export_robot_description("human_robot.urdf")
```

### ROS Topics
- `/joint_states`: Continuous joint state publishing
- `/tf`: Transform broadcasting for all joints
- `/motion_commands`: Command subscription for external control

### Kinematics
```python
# Inverse kinematics for reaching
target_pos = np.array([0.3, 1.2, 0.1])
motion_plan = system.create_motion_plan(target_pos, "right")

# Walking trajectory generation
trajectory = system.generate_walking_trajectory(steps=20)
```

## 🎨 Mesh Integration

### Supported Formats
- **Blender (.blend)**: Full rigged character support
- **OBJ**: Static mesh with automatic joint mapping
- **FBX**: Animated mesh import (planned)

### Rigged Characters
```python
# Load rigged character
rigged_char = MeshLoader.create_rigged_character_from_blend("character.blend")

# Automatic skinning weight calculation
# Joint-mesh vertex associations
# Real-time mesh deformation
```

### Mesh Deformation
- **Linear Blend Skinning**: Smooth vertex deformation
- **Joint Influence**: Multi-joint vertex weighting
- **Real-time Updates**: 60+ FPS mesh updates

## ⚡ Performance Features

### Update Rates
- **Standard**: 60 Hz (default)
- **High Performance**: 120 Hz for smooth motion
- **Real-time**: <16ms latency for motion updates

### Motion Blending
- **Smooth Transitions**: No jerky movements
- **Multiple Motions**: Simultaneous motion blending
- **Priority System**: Motion conflict resolution

### Constraint System
- **Angular Limits**: Anatomical joint constraints
- **Velocity Limits**: Realistic movement speeds
- **Coordination**: Joint movement relationships
- **Balance**: Center of mass stability

## 🌐 Web Interface

### Enhanced Features
- **Real-time Visualization**: 3D mesh with joint positions
- **Continuous Control**: Start/stop continuous motions
- **Motion Patterns**: Pre-configured movement sequences
- **Status Monitoring**: Live system and constraint status

### Interface Sections
1. **Continuous Motion Controls**: Pattern selection and parameters
2. **Real-time Status**: Motion controller state and rates
3. **3D Visualization**: Live mesh and joint display
4. **AI Commands**: Natural language input for continuous motion

## 🧪 Advanced Examples

### Custom Motion Pattern
```python
# Create custom sinusoidal pattern
def custom_motion_pattern(t):
    return {
        'shoulder_flexion': 30 * np.sin(2 * np.pi * 0.5 * t),
        'elbow_flexion': 45 * np.sin(2 * np.pi * 0.3 * t),
        'wrist_flexion': 15 * np.sin(2 * np.pi * 0.7 * t)
    }

# Generate continuous targets
targets = []
for i in range(300):  # 5 seconds at 60 Hz
    t = i / 60.0
    angles = custom_motion_pattern(t)
    
    for joint, angle in angles.items():
        targets.append(MotionTarget(
            joint_name=joint.split('_')[0],
            movement_type=MovementType(joint.split('_')[1]),
            target_angle=angle,
            duration=1/60.0
        ))

system.start_continuous_motion(targets)
```

### AI-Generated Continuous Motion
```python
# Process natural language for continuous motion
result = await system.process_command("walk forward continuously while waving")

# System automatically generates:
# - Walking trajectory for lower body
# - Waving pattern for upper body
# - Blended continuous motion
```

## 📊 System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Continuous Motion System                │
├─────────────────────────────────────────────────────────────┤
│  MotionController (60-120 Hz)                            │
│  ├── MotionTarget Management                              │
│  ├── Trajectory Generation                               │
│  ├── Motion Blending                                     │
│  └── Real-time Updates                                   │
├─────────────────────────────────────────────────────────────┤
│  Integration Layers                                       │
│  ├── AI Controller (Gemini)                              │
│  ├── Mesh System (Blender/OBJ)                          │
│  ├── ROS Interface                                        │
│  └── Kinematics Solver                                   │
├─────────────────────────────────────────────────────────────┤
│  Core Systems                                            │
│  ├── Joint System (Anatomical)                           │
│  ├── Constraint System                                    │
│  ├── Animation Engine                                     │
│  └── Web Interface                                       │
└─────────────────────────────────────────────────────────────┘
```

## 🔧 Configuration

### System Parameters
```python
# Update rate configuration
system = ContinuousMotionSystem(
    update_rate=120.0  # Hz
)

# Motion blending parameters
motion_controller.blending_factor = 0.3
motion_controller.max_blend_time = 0.5

# Constraint parameters
constraint_system.enable_constraint("angular_limits", True)
constraint_system.enable_constraint("velocity_limits", True)
```

### Performance Tuning
- **Update Rate**: Balance between smoothness and CPU usage
- **Blending Factor**: Smoothness vs responsiveness trade-off
- **Constraint Checking**: Real-time vs batch processing

## 🚀 Future Enhancements

### Planned Features
- [ ] **Motion Capture Integration**: Real-time mocap data input
- [ ] **Machine Learning**: Learned motion patterns and styles
- [ ] **Multi-Agent Coordination**: Multiple character synchronization
- [ ] **Physics Simulation**: Full dynamics and collision detection
- [ ] **VR/AR Interface**: Immersive motion control
- [ ] **Cloud Processing**: Distributed motion planning

### Performance Optimizations
- [ ] **GPU Acceleration**: CUDA-based mesh deformation
- [ ] **Multithreading**: Parallel motion computation
- [ ] **Memory Optimization**: Efficient data structures
- [ ] **Network Optimization**: Low-latency communication

## 📞 Support and Development

### Getting Help
- **Documentation**: Check inline code documentation
- **Examples**: Review demo files and test cases
- **Issues**: Report bugs on GitHub repository
- **Community**: Join discussions for feature requests

### Contributing
1. Fork the repository
2. Create feature branch
3. Add tests for new functionality
4. Ensure continuous motion compatibility
5. Submit pull request

## 📄 License

This project is licensed under the MIT License - see LICENSE file for details.

---

**Note**: This continuous motion system represents a significant advancement in robotics and animation, providing smooth, natural movements with full integration capabilities. The system is designed for both research and production applications in humanoid robotics, animation, and motion capture.
