"""
Microcontroller Interface for Motor Control

This module provides:
- Microcontroller-to-MOSFET bridge control
- NPN BJT relay/solenoid control
- GPIO-based switching for high current
- Voltage and current regulation
- Precision timing control
- Multi-channel PWM generation
"""

import numpy as np
import asyncio
from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
import time
import math
import RPi.GPIO as GPIO
import spidev
from hardware.motor_control import MotorController, MotorCommand, HBridgeConfig, MOSFETSpec


class MicrocontrollerType(Enum):
    RASPBERRY_PI = "raspberry_pi"
    ARDUINO = "arduino"
    ESP32 = "esp32"
    STM32 = "stm32"


class PinType(Enum):
    GPIO = "gpio"
    PWM = "pwm"
    ADC = "adc"
    SPI = "spi"
    I2C = "i2c"
    UART = "uart"


@dataclass
class PinConfig:
    """Pin configuration"""
    pin_number: int
    pin_type: PinType
    mode: str  # "input", "output", "pwm", etc.
    pull_up: bool = False
    initial_value: int = 0


@dataclass
class BJTSpec:
    """BJT specifications for relay/solenoid control"""
    part_number: str
    transistor_type: str  # "NPN", "PNP"
    vce_max: float  # Maximum collector-emitter voltage (V)
    ic_max: float    # Maximum collector current (A)
    hfe_min: float   # Minimum current gain
    vbe_sat: float   # Base-emitter saturation voltage (V)
    power_rating: float  # Power rating (W)
    package: str


@dataclass
class RelayConfig:
    """Relay configuration"""
    relay_id: str
    control_transistor: BJTSpec
    coil_voltage: float  # Volts
    coil_resistance: float  # Ohms
    contact_rating: float  # Amps
    contact_voltage: float  # Volts
    control_pin: int


@dataclass
class SolenoidConfig:
    """Solenoid configuration"""
    solenoid_id: str
    control_transistor: BJTSpec
    coil_voltage: float  # Volts
    coil_resistance: float  # Ohms
    force_rating: float  # Newtons
    stroke_length: float  # mm
    control_pin: int


@dataclass
class RegulationCommand:
    """Voltage/current regulation command"""
    channel_id: str
    target_voltage: float  # Volts
    target_current: float  # Amps
    regulation_mode: str  # "voltage", "current", "power"
    enable: bool = True


class MicrocontrollerInterface:
    """Advanced microcontroller interface for motor control"""
    
    def __init__(self, mcu_type: MicrocontrollerType = MicrocontrollerType.RASPBERRY_PI):
        self.mcu_type = mcu_type
        self.pin_configs: Dict[str, PinConfig] = {}
        self.relay_configs: Dict[str, RelayConfig] = {}
        self.solenoid_configs: Dict[str, SolenoidConfig] = {}
        
        # PWM channels
        self.pwm_channels: Dict[str, GPIO.PWM] = {}
        self.pwm_frequencies: Dict[str, float] = {}
        
        # ADC channels
        self.adc_channels: Dict[int, float] = {}
        self.spi_device = None
        
        # Regulation parameters
        self.regulation_channels: Dict[str, Dict] = {}
        self.regulation_loop_running = False
        
        # Timing and precision
        self.clock_frequency: float = 1000000.0  # 1 MHz base
        self.pwm_resolution: int = 4096  # 12-bit PWM
        
        # Initialize hardware
        self._initialize_gpio()
        self._initialize_pwm()
        self._initialize_adc()
        self._create_default_bjt_specs()
        
        print(f"✅ Microcontroller interface initialized: {mcu_type.value}")
    
    def _initialize_gpio(self):
        """Initialize GPIO based on microcontroller type"""
        if self.mcu_type == MicrocontrollerType.RASPBERRY_PI:
            GPIO.setmode(GPIO.BCM)
            GPIO.setwarnings(False)
            print("✅ Raspberry Pi GPIO initialized")
        # Add initialization for other MCU types as needed
    
    def _initialize_pwm(self):
        """Initialize PWM channels"""
        # Available PWM pins on Raspberry Pi
        pwm_pins = {
            "PWM0": 18,  # GPIO 18
            "PWM1": 19,  # GPIO 19
            "PWM2": 12,  # GPIO 12
            "PWM3": 13,  # GPIO 13
        }
        
        for pwm_name, pin in pwm_pins.items():
            self.pwm_channels[pwm_name] = None  # Will be created when needed
            print(f"✅ PWM channel {pwm_name} available on pin {pin}")
    
    def _initialize_adc(self):
        """Initialize ADC channels"""
        if self.mcu_type == MicrocontrollerType.RASPBERRY_PI:
            # Use SPI for external ADC (MCP3008)
            self.spi_device = spidev.SpiDev()
            self.spi_device.open(0, 0)
            self.spi_device.max_speed_hz = 1000000  # 1 MHz
            print("✅ SPI ADC initialized (MCP3008)")
        
        # Initialize ADC channel calibration
        for channel in range(8):
            self.adc_channels[channel] = 0.0
    
    def _create_default_bjt_specs(self):
        """Create default BJT specifications"""
        self.bjt_specs = {
            "2N2222A": BJTSpec(
                part_number="2N2222A",
                transistor_type="NPN",
                vce_max=40.0,
                ic_max=0.8,
                hfe_min=100,
                vbe_sat=0.7,
                power_rating=0.5,
                package="TO-92"
            ),
            "2N3904": BJTSpec(
                part_number="2N3904",
                transistor_type="NPN",
                vce_max=40.0,
                ic_max=0.2,
                hfe_min=100,
                vbe_sat=0.65,
                power_rating=0.625,
                package="TO-92"
            ),
            "TIP120": BJTSpec(
                part_number="TIP120",
                transistor_type="NPN",
                vce_max=60.0,
                ic_max=5.0,
                hfe_min=1000,
                vbe_sat=1.5,
                power_rating=65.0,
                package="TO-220"
            ),
            "2N2907": BJTSpec(
                part_number="2N2907",
                transistor_type="PNP",
                vce_max=-60.0,
                ic_max=-0.6,
                hfe_min=100,
                vbe_sat=-0.7,
                power_rating=0.4,
                package="TO-92"
            )
        }
    
    def configure_pin(self, pin_name: str, pin_config: PinConfig):
        """Configure a specific pin"""
        self.pin_configs[pin_name] = pin_config
        
        if self.mcu_type == MicrocontrollerType.RASPBERRY_PI:
            if pin_config.pin_type == PinType.GPIO:
                if pin_config.mode == "input":
                    GPIO.setup(pin_config.pin_number, GPIO.IN, 
                              pull_up_down=GPIO.PUD_UP if pin_config.pull_up else GPIO.PUD_DOWN)
                else:
                    GPIO.setup(pin_config.pin_number, GPIO.OUT)
                    GPIO.output(pin_config.pin_number, pin_config.initial_value)
            
            elif pin_config.pin_type == PinType.PWM:
                # PWM will be created when needed
                pass
        
        print(f"✅ Pin {pin_name} configured: {pin_config}")
    
    def add_relay(self, relay_config: RelayConfig):
        """Add relay configuration with BJT control"""
        self.relay_configs[relay_config.relay_id] = relay_config
        
        # Configure control pin
        pin_config = PinConfig(
            pin_number=relay_config.control_pin,
            pin_type=PinType.GPIO,
            mode="output",
            initial_value=GPIO.LOW
        )
        self.configure_pin(f"relay_{relay_config.relay_id}", pin_config)
        
        # Calculate base resistor
        base_resistor = self._calculate_base_resistor(
            relay_config.control_transistor,
            relay_config.coil_voltage,
            relay_config.coil_resistance
        )
        
        print(f"✅ Relay {relay_config.relay_id} added with base resistor: {base_resistor:.1f}Ω")
    
    def add_solenoid(self, solenoid_config: SolenoidConfig):
        """Add solenoid configuration with BJT control"""
        self.solenoid_configs[solenoid_config.solenoid_id] = solenoid_config
        
        # Configure control pin
        pin_config = PinConfig(
            pin_number=solenoid_config.control_pin,
            pin_type=PinType.GPIO,
            mode="output",
            initial_value=GPIO.LOW
        )
        self.configure_pin(f"solenoid_{solenoid_config.solenoid_id}", pin_config)
        
        # Calculate base resistor
        base_resistor = self._calculate_base_resistor(
            solenoid_config.control_transistor,
            solenoid_config.coil_voltage,
            solenoid_config.coil_resistance
        )
        
        print(f"✅ Solenoid {solenoid_config.solenoid_id} added with base resistor: {base_resistor:.1f}Ω")
    
    def _calculate_base_resistor(self, bjt: BJTSpec, coil_voltage: float, 
                               coil_resistance: float) -> float:
        """Calculate base resistor for BJT switching"""
        # Calculate collector current needed
        collector_current = coil_voltage / coil_resistance
        
        # Ensure collector current is within BJT rating
        collector_current = min(collector_current, abs(bjt.ic_max) * 0.8)
        
        # Calculate base current (use 1/10 of collector current for saturation)
        base_current = collector_current / bjt.hfe_min
        
        # Calculate base resistor
        # Vbase = Vsupply - Vbe(sat)
        v_supply = 3.3 if self.mcu_type == MicrocontrollerType.RASPBERRY_PI else 5.0
        v_be = abs(bjt.vbe_sat)
        base_resistor = (v_supply - v_be) / base_current
        
        return max(100, min(10000, base_resistor))  # Limit to reasonable range
    
    def set_relay_state(self, relay_id: str, state: bool) -> bool:
        """Set relay state"""
        if relay_id not in self.relay_configs:
            print(f"❌ Relay {relay_id} not found")
            return False
        
        relay_config = self.relay_configs[relay_id]
        pin_name = f"relay_{relay_id}"
        
        if pin_name in self.pin_configs:
            pin_config = self.pin_configs[pin_name]
            GPIO.output(pin_config.pin_number, GPIO.HIGH if state else GPIO.LOW)
            
            if state:
                print(f"🔌 Relay {relay_id} activated (coil: {relay_config.coil_voltage}V)")
            else:
                print(f"🔓 Relay {relay_id} deactivated")
            
            return True
        
        return False
    
    def set_solenoid_state(self, solenoid_id: str, state: bool) -> bool:
        """Set solenoid state"""
        if solenoid_id not in self.solenoid_configs:
            print(f"❌ Solenoid {solenoid_id} not found")
            return False
        
        solenoid_config = self.solenoid_configs[solenoid_id]
        pin_name = f"solenoid_{solenoid_id}"
        
        if pin_name in self.pin_configs:
            pin_config = self.pin_configs[pin_name]
            GPIO.output(pin_config.pin_number, GPIO.HIGH if state else GPIO.LOW)
            
            if state:
                current_draw = solenoid_config.coil_voltage / solenoid_config.coil_resistance
                print(f"⚡ Solenoid {solenoid_id} activated ({current_draw:.2f}A)")
            else:
                print(f"⭕ Solenoid {solenoid_id} deactivated")
            
            return True
        
        return False
    
    def setup_pwm_channel(self, channel_name: str, pin: int, frequency: float = 1000.0):
        """Setup PWM channel"""
        if self.mcu_type == MicrocontrollerType.RASPBERRY_PI:
            try:
                pwm = GPIO.PWM(pin, frequency)
                self.pwm_channels[channel_name] = pwm
                self.pwm_frequencies[channel_name] = frequency
                print(f"✅ PWM channel {channel_name} setup: {frequency}Hz on pin {pin}")
                return True
            except Exception as e:
                print(f"❌ Failed to setup PWM {channel_name}: {e}")
                return False
        
        return False
    
    def set_pwm_duty_cycle(self, channel_name: str, duty_cycle: float) -> bool:
        """Set PWM duty cycle (0.0 to 100.0)"""
        if channel_name in self.pwm_channels:
            pwm = self.pwm_channels[channel_name]
            if pwm:
                duty_cycle = max(0.0, min(100.0, duty_cycle))
                pwm.ChangeDutyCycle(duty_cycle)
                return True
        
        return False
    
    def read_adc_channel(self, channel: int) -> float:
        """Read ADC channel value"""
        if self.mcu_type == MicrocontrollerType.RASPBERRY_PI and self.spi_device:
            try:
                # MCP3008 SPI protocol
                command = 0x6000 | (channel << 9) | (0x1800)
                resp = self.spi_device.xfer2([command >> 8, command & 0xFF])
                value = ((resp[0] & 0x0F) << 8) | resp[1]
                
                # Convert to voltage (assuming 3.3V reference)
                voltage = (value / 1023.0) * 3.3
                return voltage
            except Exception as e:
                print(f"❌ Error reading ADC channel {channel}: {e}")
        
        return 0.0
    
    def setup_voltage_regulation(self, channel_id: str, control_pin: int, 
                              feedback_pin: int, target_voltage: float):
        """Setup voltage regulation channel"""
        self.regulation_channels[channel_id] = {
            "control_pin": control_pin,
            "feedback_pin": feedback_pin,
            "target_voltage": target_voltage,
            "current_voltage": 0.0,
            "integral": 0.0,
            "kp": 0.5,  # Proportional gain
            "ki": 0.1,  # Integral gain
            "kd": 0.05, # Derivative gain
            "last_error": 0.0
        }
        
        # Configure pins
        self.configure_pin(f"{channel_id}_control", PinConfig(
            pin_number=control_pin,
            pin_type=PinType.PWM,
            mode="pwm"
        ))
        
        self.configure_pin(f"{channel_id}_feedback", PinConfig(
            pin_number=feedback_pin,
            pin_type=PinType.ADC,
            mode="input"
        ))
        
        # Setup PWM
        self.setup_pwm_channel(f"{channel_id}_control", control_pin, 10000.0)
        
        print(f"✅ Voltage regulation channel {channel_id} setup: {target_voltage}V target")
    
    def setup_current_regulation(self, channel_id: str, control_pin: int, 
                              sense_pin: int, target_current: float):
        """Setup current regulation channel"""
        self.regulation_channels[channel_id] = {
            "control_pin": control_pin,
            "sense_pin": sense_pin,
            "target_current": target_current,
            "current_current": 0.0,
            "integral": 0.0,
            "kp": 0.8,  # Proportional gain
            "ki": 0.2,  # Integral gain
            "kd": 0.1,  # Derivative gain
            "last_error": 0.0,
            "regulation_mode": "current"
        }
        
        # Configure pins
        self.configure_pin(f"{channel_id}_control", PinConfig(
            pin_number=control_pin,
            pin_type=PinType.PWM,
            mode="pwm"
        ))
        
        self.configure_pin(f"{channel_id}_sense", PinConfig(
            pin_number=sense_pin,
            pin_type=PinType.ADC,
            mode="input"
        ))
        
        # Setup PWM
        self.setup_pwm_channel(f"{channel_id}_control", control_pin, 20000.0)
        
        print(f"✅ Current regulation channel {channel_id} setup: {target_current}A target")
    
    async def regulation_loop(self, update_rate: float = 1000.0):
        """Run regulation control loop"""
        self.regulation_loop_running = True
        dt = 1.0 / update_rate
        
        while self.regulation_loop_running:
            try:
                for channel_id, channel_config in self.regulation_channels.items():
                    if channel_config.get("enable", True):
                        await self._update_regulation_channel(channel_id, channel_config, dt)
                
                await asyncio.sleep(dt)
                
            except Exception as e:
                print(f"❌ Error in regulation loop: {e}")
                await asyncio.sleep(0.01)
    
    async def _update_regulation_channel(self, channel_id: str, channel_config: Dict, dt: float):
        """Update individual regulation channel"""
        regulation_mode = channel_config.get("regulation_mode", "voltage")
        
        if regulation_mode == "voltage":
            await self._voltage_regulation_step(channel_id, channel_config, dt)
        elif regulation_mode == "current":
            await self._current_regulation_step(channel_id, channel_config, dt)
    
    async def _voltage_regulation_step(self, channel_id: str, channel_config: Dict, dt: float):
        """Single step of voltage regulation"""
        # Read current voltage
        feedback_pin = channel_config["feedback_pin"]
        current_voltage = self.read_adc_channel(feedback_pin)
        
        # Calculate error
        target_voltage = channel_config["target_voltage"]
        error = target_voltage - current_voltage
        
        # PID control
        kp, ki, kd = channel_config["kp"], channel_config["ki"], channel_config["kd"]
        
        # Proportional term
        p_term = kp * error
        
        # Integral term
        channel_config["integral"] += error * dt
        i_term = ki * channel_config["integral"]
        
        # Derivative term
        d_term = kd * (error - channel_config["last_error"]) / dt
        channel_config["last_error"] = error
        
        # Calculate output
        output = p_term + i_term + d_term
        
        # Convert to PWM duty cycle
        duty_cycle = max(0.0, min(100.0, output))
        
        # Apply to PWM
        self.set_pwm_duty_cycle(f"{channel_id}_control", duty_cycle)
        
        # Update state
        channel_config["current_voltage"] = current_voltage
    
    async def _current_regulation_step(self, channel_id: str, channel_config: Dict, dt: float):
        """Single step of current regulation"""
        # Read current (would need current sense circuit)
        sense_pin = channel_config["sense_pin"]
        voltage = self.read_adc_channel(sense_pin)
        
        # Convert voltage to current (assuming current sense resistor)
        sense_resistor = 0.1  # 0.1 ohm sense resistor
        current = voltage / sense_resistor
        
        # Calculate error
        target_current = channel_config["target_current"]
        error = target_current - current
        
        # PID control
        kp, ki, kd = channel_config["kp"], channel_config["ki"], channel_config["kd"]
        
        # Proportional term
        p_term = kp * error
        
        # Integral term
        channel_config["integral"] += error * dt
        i_term = ki * channel_config["integral"]
        
        # Derivative term
        d_term = kd * (error - channel_config["last_error"]) / dt
        channel_config["last_error"] = error
        
        # Calculate output
        output = p_term + i_term + d_term
        
        # Convert to PWM duty cycle
        duty_cycle = max(0.0, min(100.0, output))
        
        # Apply to PWM
        self.set_pwm_duty_cycle(f"{channel_id}_control", duty_cycle)
        
        # Update state
        channel_config["current_current"] = current
    
    def set_regulation_command(self, command: RegulationCommand) -> bool:
        """Set regulation command"""
        if command.channel_id in self.regulation_channels:
            channel_config = self.regulation_channels[command.channel_id]
            
            channel_config["target_voltage"] = command.target_voltage
            channel_config["target_current"] = command.target_current
            channel_config["enable"] = command.enable
            channel_config["regulation_mode"] = command.regulation_mode
            
            print(f"⚙️ Regulation command set for {command.channel_id}: "
                  f"{command.target_voltage}V, {command.target_current}A, mode={command.regulation_mode}")
            
            return True
        
        return False
    
    def get_system_status(self) -> Dict:
        """Get microcontroller system status"""
        return {
            "mcu_type": self.mcu_type.value,
            "configured_pins": len(self.pin_configs),
            "configured_relays": len(self.relay_configs),
            "configured_solenoids": len(self.solenoid_configs),
            "pwm_channels": len(self.pwm_channels),
            "regulation_channels": len(self.regulation_channels),
            "regulation_loop_running": self.regulation_loop_running
        }
    
    def cleanup(self):
        """Cleanup all resources"""
        print("🧹 Cleaning up microcontroller resources...")
        
        # Stop regulation loop
        self.regulation_loop_running = False
        
        # Cleanup PWM channels
        for pwm in self.pwm_channels.values():
            if pwm:
                pwm.stop()
        
        # Cleanup GPIO
        GPIO.cleanup()
        
        # Cleanup SPI
        if self.spi_device:
            self.spi_device.close()
        
        print("✅ Microcontroller cleanup complete")


class PrecisionMotorController:
    """High-precision motor controller combining microcontroller and MOSFET control"""
    
    def __init__(self):
        self.mcu_interface = MicrocontrollerInterface()
        self.motor_controller = MotorController()
        
        # Precision timing
        self.timing_resolution: float = 1e-6  # 1 microsecond
        self.interpolation_enabled: bool = True
        
        # High-precision regulation
        self.voltage_precision: float = 0.01  # 10mV
        self.current_precision: float = 0.001  # 1mA
        
        print("✅ Precision motor controller initialized")
    
    def setup_precision_motor_control(self, motor_id: str, voltage_channel: str, 
                                   current_channel: str):
        """Setup precision motor control with voltage and current regulation"""
        # Create high-precision H-bridge config
        from hardware.motor_control import MOSFETType, BridgeConfiguration
        
        # Use high-specification MOSFETs for precision control
        high_side_n = self.mcu_interface.bjt_specs.get("IRF3205")  # N-channel for high side with bootstrap
        low_side_n = self.mcu_interface.bjt_specs.get("IRLZ44N")  # N-channel for low side
        
        bridge_config = HBridgeConfig(
            bridge_type=BridgeConfiguration.H_BRIDGE,
            high_side_mosfets=[high_side_n],
            low_side_mosfets=[low_side_n],
            gate_driver_voltage=12.0,
            dead_time_ns=50.0,  # Reduced dead time for precision
            current_sense_resistor=0.01,  # Low value for precision
            voltage_rating=24.0
        )
        
        # Add motor to controller
        self.motor_controller.add_motor(motor_id, bridge_config)
        
        # Setup regulation channels
        self.mcu_interface.setup_voltage_regulation(
            f"{motor_id}_voltage", 
            control_pin=17,  # Example pins
            feedback_pin=0,
            target_voltage=12.0
        )
        
        self.mcu_interface.setup_current_regulation(
            f"{motor_id}_current",
            control_pin=27,
            sense_pin=1,
            target_current=5.0
        )
        
        print(f"✅ Precision motor control setup for {motor_id}")
    
    def set_precision_motor_command(self, motor_id: str, voltage: float, 
                                 current: float, direction: int):
        """Set motor command with voltage and current precision"""
        # Voltage regulation command
        from hardware.microcontroller_interface import RegulationCommand
        
        voltage_cmd = RegulationCommand(
            channel_id=f"{motor_id}_voltage",
            target_voltage=voltage,
            target_current=current,
            regulation_mode="voltage",
            enable=True
        )
        
        # Current regulation command
        current_cmd = RegulationCommand(
            channel_id=f"{motor_id}_current",
            target_voltage=voltage,
            target_current=current,
            regulation_mode="current",
            enable=True
        )
        
        # Apply commands
        self.mcu_interface.set_regulation_command(voltage_cmd)
        self.mcu_interface.set_regulation_command(current_cmd)
        
        # Create motor command
        from hardware.motor_control import MotorCommand
        motor_cmd = MotorCommand(
            motor_id=motor_id,
            duty_cycle=min(1.0, voltage / 24.0),  # Normalize to 24V system
            direction=direction,
            current_limit=current,
            brake=False
        )
        
        # Send to motor controller
        self.motor_controller.set_motor_command(motor_id, motor_cmd)
        
        print(f"⚡ Precision motor command: {motor_id} - {voltage:.2f}V, {current:.3f}A, dir={direction}")
    
    async def start_regulation_loops(self):
        """Start all regulation loops"""
        print("🔄 Starting precision regulation loops...")
        
        # Start microcontroller regulation
        regulation_task = asyncio.create_task(
            self.mcu_interface.regulation_loop(update_rate=2000.0)  # 2kHz for precision
        )
        
        # Start motor monitoring
        motor_task = asyncio.create_task(
            self.motor_controller.monitor_motors(update_rate=500.0)  # 500Hz
        )
        
        return regulation_task, motor_task
    
    def cleanup(self):
        """Cleanup all precision control resources"""
        self.mcu_interface.cleanup()
        self.motor_controller.cleanup_all()
        print("✅ Precision motor controller cleanup complete")
