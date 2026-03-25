"""
Motor Control System with MOSFET H-Bridges

This module provides:
- MOSFET H-bridge motor control
- N-channel and P-channel configurations
- PWM motor speed control
- Current sensing and regulation
- Thermal management and protection
- Microcontroller interface
"""

import numpy as np
import asyncio
from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
import time
import math
import RPi.GPIO as GPIO  # Raspberry Pi GPIO
import spidev  # SPI for high-speed communication


class MOSFETType(Enum):
    N_CHANNEL = "n_channel"
    P_CHANNEL = "p_channel"


class BridgeConfiguration(Enum):
    HALF_BRIDGE = "half_bridge"
    FULL_BRIDGE = "full_bridge"
    H_BRIDGE = "h_bridge"


class MotorType(Enum):
    DC_MOTOR = "dc_motor"
    BRUSHLESS_DC = "brushless_dc"
    STEPPER = "stepper"
    SERVO = "servo"


@dataclass
class MOSFETSpec:
    """MOSFET specifications"""
    part_number: str
    mosfet_type: MOSFETType
    vds_max: float  # Maximum drain-source voltage (V)
    id_max: float    # Maximum drain current (A)
    rds_on: float   # On-resistance (mΩ)
    vgs_th: float   # Gate threshold voltage (V)
    qg: float       # Total gate charge (nC)
    co_ss: float    # Output capacitance (pF)
    power_rating: float  # Power rating (W)
    thermal_resistance: float  # Thermal resistance (°C/W)


@dataclass
class HBridgeConfig:
    """H-bridge configuration"""
    bridge_type: BridgeConfiguration
    high_side_mosfets: List[MOSFETSpec]
    low_side_mosfets: List[MOSFETSpec]
    gate_driver_voltage: float = 12.0
    dead_time_ns: float = 100.0  # Dead time in nanoseconds
    current_sense_resistor: float = 0.1  # Ohms
    voltage_rating: float = 24.0


@dataclass
class MotorCommand:
    """Motor control command"""
    motor_id: str
    duty_cycle: float  # 0.0 to 1.0
    direction: int  # -1, 0, or 1
    brake: bool = False
    current_limit: float = 10.0  # Amperes


@dataclass
class MotorState:
    """Current motor state"""
    motor_id: str
    actual_duty: float
    actual_current: float
    actual_speed: float
    temperature: float
    fault_flags: List[str]
    timestamp: float


class MOSFETHBridge:
    """MOSFET H-bridge motor controller"""
    
    def __init__(self, config: HBridgeConfig, motor_id: str):
        self.config = config
        self.motor_id = motor_id
        
        # GPIO pins for gate control
        self.gate_pins: Dict[str, int] = {}
        self.pwm_pins: Dict[str, int] = {}
        
        # Current sensing
        self.current_adc_channel: int = 0
        self.current_offset: float = 0.0
        self.current_scale: float = 1.0
        
        # State variables
        self.current_duty: float = 0.0
        self.current_direction: int = 0
        self.current_brake: bool = False
        self.dead_time_active: bool = False
        
        # Protection
        self.overcurrent_threshold: float = config.current_sense_resistor * 20.0  # 20A limit
        self.overtemperature_threshold: float = 85.0  # °C
        self.undervoltage_threshold: float = config.gate_driver_voltage * 0.8
        
        # Initialize hardware
        self._initialize_gpio()
        self._initialize_pwm()
        self._initialize_current_sensing()
        self._calibrate_current_sensing()
    
    def _initialize_gpio(self):
        """Initialize GPIO pins for MOSFET gates"""
        GPIO.setmode(GPIO.BCM)
        GPIO.setwarnings(False)
        
        # Define pin assignments based on bridge configuration
        if self.config.bridge_type == BridgeConfiguration.H_BRIDGE:
            # H-bridge: 4 MOSFETs (H1, H2, L1, L2)
            pin_assignments = {
                "H1": 17,  # High side 1
                "H2": 27,  # High side 2  
                "L1": 22,  # Low side 1
                "L2": 23   # Low side 2
            }
        elif self.config.bridge_type == BridgeConfiguration.FULL_BRIDGE:
            # Full bridge: 4 MOSFETs (A+, A-, B+, B-)
            pin_assignments = {
                "A+": 17,  # Phase A positive
                "A-": 27,  # Phase A negative
                "B+": 22,  # Phase B positive
                "B-": 23   # Phase B negative
            }
        else:  # Half bridge
            # Half bridge: 2 MOSFETs (H, L)
            pin_assignments = {
                "H": 17,   # High side
                "L": 27    # Low side
            }
        
        # Setup GPIO pins
        for pin_name, pin_number in pin_assignments.items():
            GPIO.setup(pin_number, GPIO.OUT)
            GPIO.output(pin_number, GPIO.LOW)
            self.gate_pins[pin_name] = pin_number
    
    def _initialize_pwm(self):
        """Initialize PWM for motor speed control"""
        # Use hardware PWM pins for better performance
        pwm_assignments = {
            "PWM1": 18,  # PWM channel 1
            "PWM2": 19,  # PWM channel 2
        }
        
        for pwm_name, pin_number in pwm_assignments.items():
            self.pwm_pins[pwm_name] = pin_number
    
    def _initialize_current_sensing(self):
        """Initialize current sensing ADC"""
        # Initialize SPI for ADC communication
        self.spi = spidev.SpiDev()
        self.spi.open(0, 0)  # Bus 0, device 0
        self.spi.max_speed_hz = 1000000  # 1 MHz
        
        # ADC channel mapping
        self.current_adc_channel = hash(self.motor_id) % 8  # Use motor ID for channel
    
    def _calibrate_current_sensing(self):
        """Calibrate current sensing offset"""
        # Take multiple readings to establish zero-current offset
        offset_samples = 100
        offset_sum = 0.0
        
        for _ in range(offset_samples):
            raw_value = self._read_adc(self.current_adc_channel)
            offset_sum += raw_value
            time.sleep(0.001)
        
        self.current_offset = offset_sum / offset_samples
        
        # Calculate scale factor based on sense resistor
        self.current_scale = (3.3 / 4096.0) / self.config.current_sense_resistor
        
        print(f"🔧 Current sensing calibrated: offset={self.current_offset:.3f}, scale={self.current_scale:.3f}")
    
    def _read_adc(self, channel: int) -> float:
        """Read ADC value via SPI"""
        if channel > 7 or channel < 0:
            return 0.0
        
        # Construct SPI command
        command = 0x6000 | (channel << 9) | (0x1800)  # Single-ended, channel select
        
        # Send command and receive data
        resp = self.spi.xfer2([command >> 8, command & 0xFF])
        
        # Convert 12-bit result
        value = ((resp[0] & 0x0F) << 8) | resp[1]
        return value
    
    def calculate_gate_charge_time(self, mosfet: MOSFETSpec) -> float:
        """Calculate MOSFET gate charge time"""
        # Gate charge time = Qg / Ig
        # Assuming 10mA gate driver current
        gate_driver_current = 0.01  # 10mA
        
        charge_time = (mosfet.qg * 1e-9) / gate_driver_current
        return charge_time * 1000  # Convert to milliseconds
    
    def set_motor_command(self, command: MotorCommand) -> bool:
        """Set motor command with safety checks"""
        # Safety checks
        if not self._safety_checks(command):
            return False
        
        # Apply dead time to prevent shoot-through
        if self.dead_time_active:
            return False
        
        # Update state
        self.current_duty = command.duty_cycle
        self.current_direction = command.direction
        self.current_brake = command.brake
        
        # Execute command based on bridge configuration
        if self.config.bridge_type == BridgeConfiguration.H_BRIDGE:
            return self._drive_h_bridge(command)
        elif self.config.bridge_type == BridgeConfiguration.FULL_BRIDGE:
            return self._drive_full_bridge(command)
        else:  # Half bridge
            return self._drive_half_bridge(command)
    
    def _safety_checks(self, command: MotorCommand) -> bool:
        """Perform safety checks before executing command"""
        # Current limit check
        current = self._read_motor_current()
        if current > command.current_limit:
            print(f"⚠️  Overcurrent detected: {current:.2f}A > {command.current_limit:.2f}A")
            return False
        
        # Temperature check (simulated for now)
        temperature = self._read_temperature()
        if temperature > self.overtemperature_threshold:
            print(f"⚠️  Overtemperature detected: {temperature:.1f}°C")
            return False
        
        # Voltage check
        voltage = self._read_supply_voltage()
        if voltage < self.undervoltage_threshold:
            print(f"⚠️  Undervoltage detected: {voltage:.1f}V")
            return False
        
        # Duty cycle limits
        if not (0.0 <= command.duty_cycle <= 1.0):
            print(f"⚠️  Invalid duty cycle: {command.duty_cycle}")
            return False
        
        return True
    
    def _drive_h_bridge(self, command: MotorCommand) -> bool:
        """Drive H-bridge configuration"""
        try:
            # H-bridge truth table
            # Direction: 1=Forward, -1=Reverse, 0=Brake
            
            if command.brake:
                # Brake: L1=L2=HIGH, H1=H2=LOW
                GPIO.output(self.gate_pins["H1"], GPIO.LOW)
                GPIO.output(self.gate_pins["H2"], GPIO.LOW)
                GPIO.output(self.gate_pins["L1"], GPIO.HIGH)
                GPIO.output(self.gate_pins["L2"], GPIO.HIGH)
            elif command.direction == 1:  # Forward
                # Forward: H1=HIGH, L2=HIGH, H2=L1=LOW
                GPIO.output(self.gate_pins["H1"], GPIO.HIGH)
                GPIO.output(self.gate_pins["H2"], GPIO.LOW)
                GPIO.output(self.gate_pins["L1"], GPIO.LOW)
                GPIO.output(self.gate_pins["L2"], GPIO.HIGH)
            elif command.direction == -1:  # Reverse
                # Reverse: H2=HIGH, L1=HIGH, H1=L2=LOW
                GPIO.output(self.gate_pins["H1"], GPIO.LOW)
                GPIO.output(self.gate_pins["H2"], GPIO.HIGH)
                GPIO.output(self.gate_pins["L1"], GPIO.HIGH)
                GPIO.output(self.gate_pins["L2"], GPIO.LOW)
            else:  # Coast
                # Coast: All MOSFETs LOW
                GPIO.output(self.gate_pins["H1"], GPIO.LOW)
                GPIO.output(self.gate_pins["H2"], GPIO.LOW)
                GPIO.output(self.gate_pins["L1"], GPIO.LOW)
                GPIO.output(self.gate_pins["L2"], GPIO.LOW)
            
            # Apply PWM to appropriate pins
            if command.duty_cycle > 0:
                pwm_duty = int(command.duty_cycle * 100)  # Convert to percentage
                
                # Set PWM frequency (20 kHz for motor control)
                pwm = GPIO.PWM(self.pwm_pins["PWM1"], 20000)
                pwm.start(pwm_duty)
            
            return True
            
        except Exception as e:
            print(f"❌ Error driving H-bridge: {e}")
            return False
    
    def _drive_full_bridge(self, command: MotorCommand) -> bool:
        """Drive full bridge configuration"""
        try:
            # Full bridge for brushless DC motors
            # Three-phase control (simplified)
            
            if command.brake:
                # Brake all phases
                GPIO.output(self.gate_pins["A+"], GPIO.LOW)
                GPIO.output(self.gate_pins["A-"], GPIO.LOW)
                GPIO.output(self.gate_pins["B+"], GPIO.LOW)
                GPIO.output(self.gate_pins["B-"], GPIO.LOW)
            else:
                # Simplified commutation
                if command.direction == 1:  # Forward
                    GPIO.output(self.gate_pins["A+"], GPIO.HIGH)
                    GPIO.output(self.gate_pins["A-"], GPIO.LOW)
                    GPIO.output(self.gate_pins["B+"], GPIO.LOW)
                    GPIO.output(self.gate_pins["B-"], GPIO.HIGH)
                elif command.direction == -1:  # Reverse
                    GPIO.output(self.gate_pins["A+"], GPIO.LOW)
                    GPIO.output(self.gate_pins["A-"], GPIO.HIGH)
                    GPIO.output(self.gate_pins["B+"], GPIO.HIGH)
                    GPIO.output(self.gate_pins["B-"], GPIO.LOW)
            
            # Apply PWM
            if command.duty_cycle > 0:
                pwm_duty = int(command.duty_cycle * 100)
                pwm = GPIO.PWM(self.pwm_pins["PWM1"], 20000)
                pwm.start(pwm_duty)
            
            return True
            
        except Exception as e:
            print(f"❌ Error driving full bridge: {e}")
            return False
    
    def _drive_half_bridge(self, command: MotorCommand) -> bool:
        """Drive half bridge configuration"""
        try:
            if command.brake:
                # Brake: Both MOSFETs LOW (freewheel diode conducts)
                GPIO.output(self.gate_pins["H"], GPIO.LOW)
                GPIO.output(self.gate_pins["L"], GPIO.LOW)
            elif command.direction == 1:  # Forward
                GPIO.output(self.gate_pins["H"], GPIO.HIGH)
                GPIO.output(self.gate_pins["L"], GPIO.LOW)
            elif command.direction == -1:  # Reverse (braking)
                GPIO.output(self.gate_pins["H"], GPIO.LOW)
                GPIO.output(self.gate_pins["L"], GPIO.HIGH)
            else:  # Coast
                GPIO.output(self.gate_pins["H"], GPIO.LOW)
                GPIO.output(self.gate_pins["L"], GPIO.LOW)
            
            # Apply PWM
            if command.duty_cycle > 0:
                pwm_duty = int(command.duty_cycle * 100)
                pwm = GPIO.PWM(self.pwm_pins["PWM1"], 20000)
                pwm.start(pwm_duty)
            
            return True
            
        except Exception as e:
            print(f"❌ Error driving half bridge: {e}")
            return False
    
    def _read_motor_current(self) -> float:
        """Read motor current via sense resistor"""
        raw_value = self._read_adc(self.current_adc_channel)
        voltage = (raw_value - self.current_offset) * (3.3 / 4096.0)
        current = voltage / self.config.current_sense_resistor
        return max(0.0, current)  # Current should be positive
    
    def _read_temperature(self) -> float:
        """Read MOSFET temperature (simulated)"""
        # In real implementation, would read from temperature sensor
        # Simulate based on current and duty cycle
        power_dissipation = (self.current_duty ** 2) * self.config.current_sense_resistor
        ambient_temp = 25.0  # Assumed ambient
        temp_rise = power_dissipation * 10.0  # Thermal resistance
        return ambient_temp + temp_rise
    
    def _read_supply_voltage(self) -> float:
        """Read supply voltage"""
        # Read from voltage divider on ADC
        voltage_adc = self._read_adc(7)  # Use channel 7 for voltage
        return voltage_adc * (12.0 / 4096.0) * 2  # Voltage divider ratio
    
    def get_motor_state(self) -> MotorState:
        """Get current motor state"""
        return MotorState(
            motor_id=self.motor_id,
            actual_duty=self.current_duty,
            actual_current=self._read_motor_current(),
            actual_speed=self._estimate_speed(),
            temperature=self._read_temperature(),
            fault_flags=self._check_faults(),
            timestamp=time.time()
        )
    
    def _estimate_speed(self) -> float:
        """Estimate motor speed from back-EMF (simplified)"""
        # In real implementation, would measure back-EMF
        # For now, estimate based on duty cycle and current
        if self.current_brake:
            return 0.0
        
        # Simplified speed estimation
        speed = self.current_duty * 100.0 * (1.0 - self._read_motor_current() / 10.0)
        return max(0.0, speed)
    
    def _check_faults(self) -> List[str]:
        """Check for fault conditions"""
        faults = []
        
        current = self._read_motor_current()
        temperature = self._read_temperature()
        voltage = self._read_supply_voltage()
        
        if current > self.overcurrent_threshold:
            faults.append("overcurrent")
        
        if temperature > self.overtemperature_threshold:
            faults.append("overtemperature")
        
        if voltage < self.undervoltage_threshold:
            faults.append("undervoltage")
        
        return faults
    
    def emergency_stop(self):
        """Emergency stop - turn off all MOSFETs"""
        print(f"🛑 Emergency stop for motor {self.motor_id}")
        
        # Turn off all MOSFETs
        for pin in self.gate_pins.values():
            GPIO.output(pin, GPIO.LOW)
        
        # Stop PWM
        for pwm_pin in self.pwm_pins.values():
            try:
                pwm = GPIO.PWM(pwm_pin, 20000)
                pwm.stop()
            except:
                pass
        
        self.current_duty = 0.0
        self.current_direction = 0
        self.current_brake = True
    
    def cleanup(self):
        """Cleanup GPIO and SPI resources"""
        self.emergency_stop()
        
        if hasattr(self, 'spi'):
            self.spi.close()
        
        GPIO.cleanup()


class MotorController:
    """Multi-motor controller with MOSFET H-bridges"""
    
    def __init__(self):
        self.motors: Dict[str, MOSFETHBridge] = {}
        self.motor_configs: Dict[str, HBridgeConfig] = {}
        self.update_callbacks: List[Callable] = []
        
        # Create default MOSFET specifications
        self._create_default_mosfet_specs()
    
    def _create_default_mosfet_specs(self):
        """Create default MOSFET specifications"""
        # N-channel MOSFETs for low side
        self.n_channel_specs = {
            "IRLZ44N": MOSFETSpec(
                part_number="IRLZ44N",
                mosfet_type=MOSFETType.N_CHANNEL,
                vds_max=55.0,
                id_max=47.0,
                rds_on=22.0,
                vgs_th=2.0,
                qg=63.0,
                co_ss=310.0,
                power_rating=150.0,
                thermal_resistance=0.8
            ),
            "IRF3205": MOSFETSpec(
                part_number="IRF3205",
                mosfet_type=MOSFETType.N_CHANNEL,
                vds_max=55.0,
                id_max=110.0,
                rds_on=8.0,
                vgs_th=3.0,
                qg=150.0,
                co_ss=1800.0,
                power_rating=200.0,
                thermal_resistance=0.6
            )
        }
        
        # P-channel MOSFETs for high side
        self.p_channel_specs = {
            "IRF9540N": MOSFETSpec(
                part_number="IRF9540N",
                mosfet_type=MOSFETType.P_CHANNEL,
                vds_max=-100.0,
                id_max=-19.0,
                rds_on=200.0,
                vgs_th=-4.0,
                qg=70.0,
                co_ss=700.0,
                power_rating=150.0,
                thermal_resistance=0.8
            )
        }
    
    def add_motor(self, motor_id: str, bridge_config: HBridgeConfig):
        """Add motor with H-bridge configuration"""
        motor = MOSFETHBridge(bridge_config, motor_id)
        self.motors[motor_id] = motor
        self.motor_configs[motor_id] = bridge_config
        
        print(f"✅ Added motor {motor_id} with {bridge_config.bridge_type.value}")
    
    def set_motor_command(self, motor_id: str, command: MotorCommand) -> bool:
        """Set command for specific motor"""
        if motor_id in self.motors:
            return self.motors[motor_id].set_motor_command(command)
        else:
            print(f"❌ Motor {motor_id} not found")
            return False
    
    def get_all_motor_states(self) -> Dict[str, MotorState]:
        """Get states of all motors"""
        states = {}
        for motor_id, motor in self.motors.items():
            states[motor_id] = motor.get_motor_state()
        return states
    
    def emergency_stop_all(self):
        """Emergency stop for all motors"""
        print("🛑 Emergency stop for all motors")
        for motor in self.motors.values():
            motor.emergency_stop()
    
    def cleanup_all(self):
        """Cleanup all motor resources"""
        for motor in self.motors.values():
            motor.cleanup()
    
    def add_update_callback(self, callback: Callable):
        """Add callback for motor state updates"""
        self.update_callbacks.append(callback)
    
    async def monitor_motors(self, update_rate: float = 100.0):
        """Monitor all motors continuously"""
        dt = 1.0 / update_rate
        
        while True:
            try:
                # Get all motor states
                motor_states = self.get_all_motor_states()
                
                # Call update callbacks
                for callback in self.update_callbacks:
                    try:
                        await callback(motor_states)
                    except Exception as e:
                        print(f"❌ Error in motor update callback: {e}")
                
                await asyncio.sleep(dt)
                
            except Exception as e:
                print(f"❌ Error in motor monitoring: {e}")
                await asyncio.sleep(0.1)
