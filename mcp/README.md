# Gemini-MCP Robotic Control System

## Overview

This system creates a sophisticated bidirectional communication channel between the Gemini AI model and a robotic actuation system using the Model Context Protocol (MCP). The Gemini model acts as the "brain" while the codebase serves as the "body", enabling real-time autonomous control and decision-making.

## Architecture

```
┌─────────────────┐    MCP     ┌─────────────────┐    API     ┌─────────────────┐
│   Gemini Model │ ◄──────► │  MCP Server     │ ◄──────► │  Robotic Body   │
│    (Brain)      │          │  (Bridge)       │          │  (Hardware)     │
└─────────────────┘          └─────────────────┘          └─────────────────┘
        │                              │                              │
        │                              │                              │
    Natural Language              Tools & Resources           Voltage Routing
    Processing                    & Sensory Data              & Actuation
```

## Key Components

### 1. MCP Server (`mcp/gemini_mcp_bridge.py`)
- **Bidirectional communication** between Gemini and robotic systems
- **Resource management** for body state, sensory data, and system status
- **Tool execution** for movement, sensory processing, and learning
- **Safety enforcement** and emergency handling
- **Real-time monitoring** and performance tracking

### 2. Gemini API Controller (`mcp/gemini_api_integration.py`)
- **Decision-making engine** using Gemini's natural language understanding
- **Control modes**: Autonomous, Assisted, Monitoring, Learning
- **Sensory context processing** and adaptive behavior
- **Learning and adaptation** based on performance feedback
- **Natural language command** processing

### 3. Advanced Actuation Integration
- **Voltage routing** through sensory logic to bone rig locations
- **NM force maintenance** with hold/release logic
- **Pseudo-model physics** with gel/water muscle simulation
- **LiDAR mapping** with weight-based mesh deformation
- **Neck/head and limb actuation** with fine motor control

## Features

### 🧠 **Intelligent Decision Making**
- Natural language command understanding
- Context-aware decision making
- Multi-sensory integration (visual, tactile, proprioceptive, LiDAR, electrode)
- Adaptive learning and parameter optimization

### 🎮 **Multiple Control Modes**
- **Autonomous**: Model makes decisions independently
- **Assisted**: Model assists human operator
- **Monitoring**: Model monitors and provides suggestions
- **Learning**: Model focuses on learning and adaptation

### ⚡ **Real-Time Actuation**
- 100Hz update rate for smooth motion
- Voltage-based control with NM force maintenance
- Gel/water muscle physics for realistic movement
- Emergency stop and safety enforcement

### 🎯 **Sensory Integration**
- Visual object detection and tracking
- Tactile pressure and texture sensing
- Proprioceptive joint and muscle feedback
- LiDAR-based environmental mapping
- Electrode field sensing for voltage routing

### 🧪 **Learning & Adaptation**
- Performance-based parameter adaptation
- Movement optimization from experience
- Behavioral learning from interactions
- Safety constraint learning

## Installation

### Prerequisites
```bash
pip install google-generativeai
pip install mcp-client  # Hypothetical MCP client library
pip install numpy scipy asyncio
```

### Configuration
1. Copy `mcp/config.json` and update with your Gemini API key:
```json
{
  "gemini_api": {
    "api_key": "your-actual-gemini-api-key"
  }
}
```

2. Ensure the robotic hardware system is properly configured

## Usage

### Basic Usage
```python
from mcp.gemini_api_integration import create_gemini_mcp_integration
from main_hardware import HardwareIntegratedMotionSystem

# Create systems
hardware = HardwareIntegratedMotionSystem()
integration = create_gemini_mcp_integration("your-api-key", hardware)

# Start integration
await integration.start()

# Process commands
result = await integration.process_command("wave your right hand")
print(result)
```

### Command Line Demo
```bash
# Full demo (requires API key)
python mcp/demo_gemini_control.py --gemini-key YOUR_KEY

# Specific demos
python mcp/demo_gemini_control.py --demo assisted --gemini-key YOUR_KEY
python mcp/demo_gemini_control.py --demo autonomous --gemini-key YOUR_KEY
python mcp/demo_gemini_control.py --demo interactive --gemini-key YOUR_KEY

# Simulation mode (no hardware)
python mcp/demo_gemini_control.py --demo all --no-hardware --gemini-key YOUR_KEY
```

### MCP Server Only
```bash
# Start MCP server for external Gemini integration
python mcp/gemini_mcp_bridge.py
```

## Control Examples

### Natural Language Commands
```python
# Movement commands
await integration.process_command("wave your right hand")
await integration.process_command("look to the left")
await integration.process_command("take a step forward")
await integration.process_command("grasp the red cup")

# Complex sequences
await integration.process_command("wave hello, then nod, and reach for the object")
await integration.process_command("carefully pick up the fragile glass")
```

### Visual Input Processing
```python
# Process visual data
visual_data = {
    "objects_detected": [
        {"type": "cup", "position": [0.5, 1.0, 0.3], "confidence": 0.9}
    ]
}
decision = await integration.gemini_controller.process_visual_input(visual_data)
```

### Sensory Integration
```python
# Multi-sensory context
sensory_context = {
    "tactile": {"pressure_points": [{"location": "hand", "pressure": 2.5}]},
    "proprioceptive": {"joint_angles": {"elbow": 45.0}},
    "visual": {"objects": [{"type": "target", "distance": 0.8}]}
}
```

## MCP Tools and Resources

### Available Tools
1. **execute_movement** - Control robotic movements
2. **update_sensory_input** - Process sensor data
3. **emergency_stop** - Immediate safety stop
4. **calibrate_system** - System calibration
5. **update_learning_model** - Machine learning updates
6. **query_body_capabilities** - Query system capabilities

### Available Resources
1. **body_state** - Current position, orientation, joint angles
2. **sensory_data** - Real-time sensor readings
3. **system_status** - Performance and health status
4. **learning_data** - Machine learning parameters
5. **safety_limits** - Current safety constraints

## Safety Features

### 🛡️ **Multi-Layer Safety**
- **Hard limits** on joint angles, forces, and velocities
- **Emergency stop** with automatic reset
- **Temperature monitoring** and thermal protection
- **Energy management** and consumption tracking
- **Collision detection** and avoidance

### ⚠️ **Fail-Safe Mechanisms**
- **Graceful degradation** on sensor failures
- **Automatic return** to neutral position
- **Redundant safety checks** before movement execution
- **Real-time monitoring** of system health

## Performance Monitoring

### 📊 **Metrics Tracked**
- Decision success rate and confidence
- Movement execution time and accuracy
- Energy consumption and efficiency
- Temperature and thermal load
- Learning convergence and adaptation

### 📈 **Adaptive Parameters**
- Movement smoothing factor
- Safety margin adjustments
- Energy conservation optimization
- Response speed tuning
- Sensory processing thresholds

## Advanced Features

### 🧠 **Learning Capabilities**
- **Movement optimization** from repeated attempts
- **Object property learning** (weight, fragility, grip force)
- **Behavioral adaptation** to new environments
- **Safety constraint learning** from experience

### 🔄 **Adaptive Control**
- **Parameter tuning** based on performance
- **Mode switching** based on context
- **Confidence adjustment** from feedback
- **Priority management** for concurrent actions

## Troubleshooting

### Common Issues

1. **API Key Errors**
   - Ensure valid Gemini API key is set
   - Check API key permissions and quotas

2. **MCP Connection Issues**
   - Verify MCP server is running
   - Check network connectivity
   - Ensure proper MCP client configuration

3. **Hardware Communication**
   - Verify hardware system initialization
   - Check motor controller connections
   - Ensure sensor calibration

4. **Performance Issues**
   - Monitor system temperature
   - Check energy consumption
   - Verify control loop update rates

### Debug Mode
```python
# Enable detailed logging
import logging
logging.basicConfig(level=logging.DEBUG)

# Get detailed status
status = integration.get_status()
print(json.dumps(status, indent=2))
```

## Future Enhancements

### 🚀 **Planned Features**
- **Multi-robot coordination** through MCP
- **Advanced computer vision** integration
- **Voice command processing** with speech-to-text
- **Cloud-based learning** and model sharing
- **AR/VR interface** for teleoperation

### 🔬 **Research Applications**
- **Prosthetic control** and rehabilitation
- **Human-robot collaboration** studies
- **Autonomous navigation** research
- **Biomechanics analysis** and optimization
- **Educational robotics** platforms

## Contributing

### Development Setup
```bash
# Clone repository
git clone <repository-url>
cd robotic-system

# Install dependencies
pip install -r requirements.txt

# Run tests
python -m pytest tests/

# Run demo
python mcp/demo_gemini_control.py --demo all --no-hardware
```

### Code Style
- Follow PEP 8 guidelines
- Use type hints for all functions
- Add comprehensive docstrings
- Include unit tests for new features

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Google Gemini API for natural language processing
- Model Context Protocol (MCP) for AI system integration
- Contributors to the advanced actuation system
- The open-source robotics community

---

**Note**: This system requires a valid Gemini API key and proper hardware setup for full functionality. Simulation mode is available for testing without hardware.
