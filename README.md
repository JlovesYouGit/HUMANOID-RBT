# Human Motion System

A comprehensive anatomical motion system that integrates joint movements, mesh deformation, AI-powered movement interpretation, and constraint validation.

## 🎯 Features

- **Anatomically Accurate Joint System**: Complete human body joint model with realistic movement ranges
- **3D Mesh Integration**: Real-time mesh deformation based on joint movements
- **AI-Powered Movement Interpretation**: Gemini AI integration for natural language movement commands
- **Advanced Animation Engine**: Smooth interpolation and keyframe-based animations
- **Movement Constraints**: Physiological constraint validation and correction
- **Web Visualization**: Interactive 3D web interface for real-time control and monitoring

## 🏗️ System Architecture

```
├── models/                    # Core data models
│   ├── joint_system.py      # Anatomical joint system
│   └── mesh_system.py       # 3D mesh body representation
├── ai/                       # AI integration
│   └── gemini_controller.py # Gemini AI movement controller
├── animation/                # Animation system
│   └── animation_engine.py  # Animation and interpolation engine
├── constraints/              # Movement constraints
│   └── movement_constraints.py # Physiological constraint system
├── visualization/            # User interface
│   └── web_interface.py     # Web-based visualization
└── main.py                  # Main entry point
```

## 🚀 Quick Start

### Installation

1. Clone the repository and navigate to the project directory
2. Create and activate virtual environment:
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

### Basic Usage

1. **Run System Demo**:
```bash
python main.py --demo
```

2. **Start Web Interface**:
```bash
python main.py --web
```
Then open http://127.0.0.1:8050 in your browser

3. **Process Natural Language Command**:
```bash
python main.py --command "raise your right arm to shoulder height" --gemini-api-key YOUR_API_KEY
```

4. **Create Animation from Command**:
```bash
python main.py --create-animation "wave your hand" "wave_animation" --gemini-api-key YOUR_API_KEY
```

## 🦴 Anatomical Joint System

The system includes comprehensive joint models with accurate movement ranges:

### Upper Limb Joints
- **Glenohumeral (Shoulder)**: Ball & socket - 3 DOF
- **Humeroulnar (Elbow)**: Hinge - Flexion/Extension
- **Radiocarpal (Wrist)**: Ellipsoid - Multiple movements

### Lower Limb Joints
- **Hip**: Ball & socket - 3 DOF
- **Knee**: Modified hinge - Flexion/Extension
- **Ankle**: Hinge - Dorsiflexion/Plantarflexion

### Axial Skeleton
- **Lumbar Spine**: Gliding joints - Flexion/Extension/Abduction

## 🤖 AI Integration

The system uses Google's Gemini AI to interpret natural language movement commands:

### Supported Commands
- "Wave your hand"
- "Raise your arm to shoulder height"
- "Walk forward"
- "Bend your knee"
- "Touch your toes"

### AI Features
- Natural language processing
- Anatomical movement interpretation
- Sequence generation
- Constraint-aware planning

## 🎬 Animation System

### Keyframe-Based Animation
- Smooth interpolation between poses
- Multiple interpolation types (linear, smooth, ease-in/out)
- Loop and playback control
- Real-time mesh deformation

### Predefined Movements
- Wave animation
- Walk cycle
- Standing poses
- Custom sequences

## ⚖️ Movement Constraints

### Constraint Types
1. **Angular Constraints**: Joint angle limits based on anatomy
2. **Velocity Constraints**: Maximum angular velocities
3. **Coordination Constraints**: Joint movement relationships
4. **Balance Constraints**: Center of mass stability

### Constraint Enforcement
- Real-time violation detection
- Automatic correction algorithms
- Soft and hard limit enforcement
- Visual feedback for violations

## 🌐 Web Interface

### Features
- **3D Visualization**: Real-time mesh and joint display
- **Manual Control**: Direct joint manipulation
- **Natural Language Input**: AI-powered command processing
- **Animation Controls**: Play, pause, stop, speed control
- **Constraint Monitoring**: Real-time violation display
- **Status Display**: Current joint states and animation info

### Interface Sections
1. **Movement Controls**: Command input and predefined movements
2. **Manual Joint Control**: Dropdown and slider controls
3. **Animation Controls**: Playback and speed controls
4. **3D Visualization**: Interactive body model
5. **Status Displays**: Joint states, animation status, constraints

## 🔧 Configuration

### Environment Variables
```bash
GEMINI_API_KEY=your_gemini_api_key_here
```

### Command Line Options
```bash
--gemini-api-key KEY    # Gemini API key
--web                   # Start web interface
--host HOST            # Web interface host (default: 127.0.0.1)
--port PORT            # Web interface port (default: 8050)
--demo                 # Run demonstration
--command "TEXT"       # Process single command
--create-animation "CMD" "NAME"  # Create animation from command
```

## 📊 System Components

### JointSystem
- Complete anatomical joint models
- Movement range validation
- State management
- Parent-child relationships

### MeshSystem
- 3D body mesh representation
- Joint-connected deformation
- Multiple body parts
- Real-time updates

### AnimationEngine
- Keyframe interpolation
- Multiple animation clips
- Playback control
- Mesh deformation integration

### ConstraintSystem
- Physiological constraints
- Violation detection
- Automatic correction
- Real-time monitoring

## 🧪 Testing

### Unit Tests
```bash
python -m pytest tests/
```

### Integration Tests
```bash
python main.py --demo
```

### Performance Tests
```bash
python tests/performance_tests.py
```

## 🔬 API Reference

### MotionSystem Class
```python
system = MotionSystem(gemini_api_key="your_key")

# Process natural language command
result = await system.process_command("raise your arm")

# Create animation
system.create_animation_from_command("wave hand", "wave")

# Play animation
system.play_animation("wave", loop=True)

# Get system status
status = system.get_system_status()
```

### JointSystem
```python
from models.joint_system import create_anatomical_joints, MovementType

system = create_anatomical_joints()
system.set_joint_movement("glenohumeral", MovementType.ABDUCTION, 90)
states = system.get_full_body_state()
```

### AnimationEngine
```python
from animation.animation_engine import AnimationEngine

engine = AnimationEngine(body_system, body_mesh)
engine.play_clip("animation_name")
engine.set_playback_speed(1.5)
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Google Gemini AI for natural language processing
- Open3D and Trimesh for 3D mesh processing
- Plotly and Dash for web visualization
- Anatomical references for joint movement ranges

## 📞 Support

For issues and questions:
- Create an issue on GitHub
- Check the documentation
- Review the demo examples

## 🗺️ Roadmap

- [ ] Additional joint models (fingers, toes, spine segments)
- [ ] Muscle system integration
- [ ] Advanced AI movement planning
- [ ] VR/AR interface support
- [ ] Real-time motion capture integration
- [ ] Biomechanical analysis tools
- [ ] Export animations to common formats
- [ ] Multi-person interaction scenarios
