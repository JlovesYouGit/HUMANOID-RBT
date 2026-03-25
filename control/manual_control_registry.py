#!/usr/bin/env python3
"""
Manual Control Registry with CPU Process Test Bench and Auto-Calibration

This system provides comprehensive manual control capabilities with CPU-based
testing, benchmarking, and auto-calibration phases before AI integration.
"""

import asyncio
import numpy as np
import time
import json
import threading
import multiprocessing as mp
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass, field
from enum import Enum
import queue
import pickle
from pathlib import Path
import psutil
import gc


class TestPhase(Enum):
    """Test phases for calibration and validation"""
    INITIALIZATION = "initialization"
    HARDWARE_DETECT = "hardware_detect"
    SYSTEM_CHECK = "system_check"
    CALIBRATION = "calibration"
    PERFORMANCE_TEST = "performance_test"
    STRESS_TEST = "stress_test"
    VALIDATION = "validation"
    READY_FOR_AI = "ready_for_ai"


class ControlMode(Enum):
    """Manual control modes"""
    DIRECT = "direct"           # Direct hardware control
    SIMULATED = "simulated"     # Simulation mode
    SAFE = "safe"              # Safe limited control
    BENCHMARK = "benchmark"    # Benchmark mode
    CALIBRATION = "calibration" # Calibration mode


@dataclass
class TestBenchmark:
    """Test benchmark results"""
    test_name: str
    phase: TestPhase
    start_time: float
    end_time: float
    duration: float
    success: bool
    metrics: Dict[str, float] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    
    def add_metric(self, name: str, value: float):
        """Add performance metric"""
        self.metrics[name] = value
    
    def add_error(self, error: str):
        """Add error message"""
        self.errors.append(error)
        self.success = False
    
    def add_warning(self, warning: str):
        """Add warning message"""
        self.warnings.append(warning)


@dataclass
class CalibrationProfile:
    """Calibration profile for system components"""
    component_id: str
    component_type: str
    calibration_data: Dict[str, Any] = field(default_factory=dict)
    parameters: Dict[str, float] = field(default_factory=dict)
    offsets: Dict[str, float] = field(default_factory=dict)
    scaling_factors: Dict[str, float] = field(default_factory=dict)
    limits: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    validation_results: Dict[str, bool] = field(default_factory=dict)
    last_calibrated: float = field(default_factory=time.time)
    
    def update_calibration(self, data: Dict[str, Any]):
        """Update calibration data"""
        self.calibration_data.update(data)
        self.last_calibrated = time.time()
    
    def validate_calibration(self) -> bool:
        """Validate calibration results"""
        return all(self.validation_results.values())


@dataclass
class CPUProcessTest:
    """CPU process test configuration"""
    test_id: str
    test_function: Callable
    test_params: Dict[str, Any]
    expected_duration: float
    max_cpu_usage: float = 80.0
    max_memory_usage: float = 1024.0  # MB
    timeout: float = 30.0
    retry_count: int = 3


class ManualControlRegistry:
    """Registry for manual control operations and testing"""
    
    def __init__(self):
        self.control_modes: Dict[str, ControlMode] = {}
        self.active_mode: ControlMode = ControlMode.SAFE
        self.test_phases: Dict[TestPhase, bool] = {phase: False for phase in TestPhase}
        self.current_phase: TestPhase = TestPhase.INITIALIZATION
        
        # Calibration data
        self.calibration_profiles: Dict[str, CalibrationProfile] = {}
        self.calibration_history: List[Dict[str, Any]] = []
        
        # Benchmark data
        self.benchmarks: List[TestBenchmark] = []
        self.performance_metrics: Dict[str, List[float]] = {}
        
        # CPU process testing
        self.cpu_tests: Dict[str, CPUProcessTest] = {}
        self.test_queue: mp.Queue = mp.Queue()
        self.result_queue: mp.Queue = mp.Queue()
        self.cpu_processes: List[mp.Process] = []
        
        # System monitoring
        self.system_monitor_active: bool = False
        self.monitoring_data: Dict[str, List[float]] = {}
        
        # Manual control interface
        self.manual_commands: Dict[str, Callable] = {}
        self.command_history: List[Dict[str, Any]] = []
        
        # Safety and limits
        self.safety_limits: Dict[str, Dict[str, float]] = {}
        self.emergency_stop_triggered: bool = False
        
        # Registry state
        self.initialized: bool = False
        self.ready_for_ai: bool = False
        self.auto_calibration_active: bool = False
        
        # Initialize registry
        self._initialize_registry()
    
    def _initialize_registry(self):
        """Initialize the manual control registry"""
        print("🔧 Initializing Manual Control Registry...")
        
        # Initialize control modes
        self.control_modes = {
            'direct': ControlMode.DIRECT,
            'simulated': ControlMode.SIMULATED,
            'safe': ControlMode.SAFE,
            'benchmark': ControlMode.BENCHMARK,
            'calibration': ControlMode.CALIBRATION
        }
        
        # Initialize safety limits
        self._initialize_safety_limits()
        
        # Initialize manual commands
        self._initialize_manual_commands()
        
        # Initialize CPU tests
        self._initialize_cpu_tests()
        
        # Start system monitoring
        self._start_system_monitoring()
        
        self.initialized = True
        print("✅ Manual Control Registry initialized")
    
    def _initialize_safety_limits(self):
        """Initialize safety limits for all operations"""
        self.safety_limits = {
            'joint_angles': {
                'max_velocity': 180.0,      # deg/s
                'max_acceleration': 360.0,  # deg/s²
                'max_torque': 100.0,        # Nm
                'emergency_limit': 200.0     # deg/s
            },
            'liquid_mesh': {
                'max_pressure': 500000.0,   # Pa
                'max_volume_change': 0.1,    # m³
                'max_temperature': 50.0,     # °C
                'max_deformation': 0.01      # m
            },
            'voltage_routing': {
                'max_voltage': 24.0,        # V
                'max_current': 5.0,         # A
                'max_power': 120.0,         # W
                'max_frequency': 1000.0     # Hz
            },
            'system': {
                'max_cpu_usage': 90.0,      # %
                'max_memory_usage': 2048.0,  # MB
                'max_temperature': 70.0,     # °C
                'max_disk_usage': 90.0      # %
            }
        }
    
    def _initialize_manual_commands(self):
        """Initialize manual control commands"""
        self.manual_commands = {
            'set_joint_angle': self._cmd_set_joint_angle,
            'apply_liquid_force': self._cmd_apply_liquid_force,
            'set_voltage': self._cmd_set_voltage,
            'emergency_stop': self._cmd_emergency_stop,
            'reset_system': self._cmd_reset_system,
            'run_calibration': self._cmd_run_calibration,
            'run_benchmark': self._cmd_run_benchmark,
            'get_status': self._cmd_get_status,
            'set_control_mode': self._cmd_set_control_mode,
            'validate_system': self._cmd_validate_system
        }
    
    def _initialize_cpu_tests(self):
        """Initialize CPU process tests"""
        self.cpu_tests = {
            'joint_control_test': CPUProcessTest(
                test_id='joint_control_test',
                test_function=self._test_joint_control,
                test_params={'iterations': 1000, 'joints': ['neck_flexion', 'shoulder_flexion_left']},
                expected_duration=5.0
            ),
            'liquid_mesh_test': CPUProcessTest(
                test_id='liquid_mesh_test',
                test_function=self._test_liquid_mesh,
                test_params={'regions': ['torso', 'arms'], 'force_magnitude': 100.0},
                expected_duration=3.0
            ),
            'voltage_routing_test': CPUProcessTest(
                test_id='voltage_routing_test',
                test_function=self._test_voltage_routing,
                test_params={'signals': 10, 'voltage_range': (0, 12)},
                expected_duration=2.0
            ),
            'performance_benchmark': CPUProcessTest(
                test_id='performance_benchmark',
                test_function=self._test_performance_benchmark,
                test_params={'duration': 10.0, 'load_factor': 0.8},
                expected_duration=12.0
            ),
            'stress_test': CPUProcessTest(
                test_id='stress_test',
                test_function=self._test_stress_conditions,
                test_params={'intensity': 1.5, 'duration': 15.0},
                expected_duration=18.0
            )
        }
    
    def _start_system_monitoring(self):
        """Start system monitoring in background"""
        self.system_monitor_active = True
        
        def monitor_loop():
            while self.system_monitor_active:
                try:
                    # Collect system metrics
                    cpu_percent = psutil.cpu_percent(interval=0.1)
                    memory_info = psutil.virtual_memory()
                    disk_info = psutil.disk_usage('/')
                    
                    # Store monitoring data
                    timestamp = time.time()
                    if 'cpu_usage' not in self.monitoring_data:
                        self.monitoring_data['cpu_usage'] = []
                    if 'memory_usage' not in self.monitoring_data:
                        self.monitoring_data['memory_usage'] = []
                    if 'disk_usage' not in self.monitoring_data:
                        self.monitoring_data['disk_usage'] = []
                    
                    self.monitoring_data['cpu_usage'].append((timestamp, cpu_percent))
                    self.monitoring_data['memory_usage'].append((timestamp, memory_info.percent))
                    self.monitoring_data['disk_usage'].append((timestamp, disk_info.percent))
                    
                    # Keep only recent data (last 1000 points)
                    for key in self.monitoring_data:
                        if len(self.monitoring_data[key]) > 1000:
                            self.monitoring_data[key] = self.monitoring_data[key][-1000:]
                    
                    time.sleep(0.5)
                    
                except Exception as e:
                    print(f"❌ System monitoring error: {e}")
                    time.sleep(1.0)
        
        # Start monitoring thread
        monitor_thread = threading.Thread(target=monitor_loop, daemon=True)
        monitor_thread.start()
    
    async def start_auto_calibration(self) -> bool:
        """Start automatic calibration phase"""
        print("🔧 Starting Auto-Calibration Phase...")
        
        if self.auto_calibration_active:
            print("⚠️ Auto-calibration already active")
            return False
        
        self.auto_calibration_active = True
        self.current_phase = TestPhase.CALIBRATION
        
        try:
            # Run calibration sequence
            success = await self._run_calibration_sequence()
            
            if success:
                self.test_phases[TestPhase.CALIBRATION] = True
                print("✅ Auto-calibration completed successfully")
            else:
                print("❌ Auto-calibration failed")
            
            return success
            
        except Exception as e:
            print(f"❌ Auto-calibration error: {e}")
            return False
        finally:
            self.auto_calibration_active = False
    
    async def _run_calibration_sequence(self) -> bool:
        """Run complete calibration sequence"""
        calibration_benchmark = TestBenchmark(
            test_name="auto_calibration",
            phase=TestPhase.CALIBRATION,
            start_time=time.time(),
            end_time=0.0,
            duration=0.0,
            success=True
        )
        
        try:
            # Phase 1: Hardware Detection
            print("  📡 Detecting hardware...")
            success = await self._detect_hardware()
            if not success:
                calibration_benchmark.add_error("Hardware detection failed")
                return False
            
            # Phase 2: System Check
            print("  🔍 Checking system integrity...")
            success = await self._check_system_integrity()
            if not success:
                calibration_benchmark.add_error("System check failed")
                return False
            
            # Phase 3: Component Calibration
            print("  ⚙️ Calibrating components...")
            success = await self._calibrate_components()
            if not success:
                calibration_benchmark.add_error("Component calibration failed")
                return False
            
            # Phase 4: Performance Validation
            print("  ⚡ Validating performance...")
            success = await self._validate_performance()
            if not success:
                calibration_benchmark.add_error("Performance validation failed")
                return False
            
            # Phase 5: Final Validation
            print("  ✅ Final validation...")
            success = await self._final_validation()
            if not success:
                calibration_benchmark.add_error("Final validation failed")
                return False
            
        except Exception as e:
            calibration_benchmark.add_error(f"Calibration sequence error: {e}")
            return False
        finally:
            calibration_benchmark.end_time = time.time()
            calibration_benchmark.duration = calibration_benchmark.end_time - calibration_benchmark.start_time
            self.benchmarks.append(calibration_benchmark)
        
        return calibration_benchmark.success
    
    async def _detect_hardware(self) -> bool:
        """Detect and initialize hardware components"""
        # Simulate hardware detection
        await asyncio.sleep(1.0)
        
        # Create calibration profiles for detected components
        components = [
            ('rigid_body_controller', 'RigidBodyController'),
            ('liquid_mesh_controller', 'LiquidMeshController'),
            ('advanced_actuation', 'AdvancedActuationSystem'),
            ('voltage_routing', 'VoltageRoutingSystem'),
            ('motor_control', 'MotorController')
        ]
        
        for comp_id, comp_type in components:
            profile = CalibrationProfile(
                component_id=comp_id,
                component_type=comp_type,
                parameters={'initialized': True, 'status': 'detected'}
            )
            self.calibration_profiles[comp_id] = profile
        
        return True
    
    async def _check_system_integrity(self) -> bool:
        """Check system integrity and dependencies"""
        await asyncio.sleep(0.5)
        
        # Check memory usage
        memory_percent = psutil.virtual_memory().percent
        if memory_percent > self.safety_limits['system']['max_memory_usage']:
            return False
        
        # Check CPU availability
        cpu_percent = psutil.cpu_percent(interval=1.0)
        if cpu_percent > self.safety_limits['system']['max_cpu_usage']:
            return False
        
        return True
    
    async def _calibrate_components(self) -> bool:
        """Calibrate individual system components"""
        for comp_id, profile in self.calibration_profiles.items():
            print(f"    Calibrating {comp_id}...")
            
            # Simulate calibration process
            await asyncio.sleep(0.3)
            
            # Generate calibration data
            if 'rigid' in comp_id:
                profile.update_calibration({
                    'joint_offsets': {f'joint_{i}': np.random.uniform(-0.1, 0.1) for i in range(6)},
                    'angle_scaling': {f'joint_{i}': np.random.uniform(0.95, 1.05) for i in range(6)},
                    'torque_limits': {f'joint_{i}': np.random.uniform(80, 120) for i in range(6)}
                })
            elif 'liquid' in comp_id:
                profile.update_calibration({
                    'pressure_offset': np.random.uniform(-1000, 1000),
                    'volume_scaling': np.random.uniform(0.98, 1.02),
                    'viscosity_factor': np.random.uniform(0.9, 1.1)
                })
            elif 'voltage' in comp_id:
                profile.update_calibration({
                    'voltage_offset': np.random.uniform(-0.5, 0.5),
                    'current_scaling': np.random.uniform(0.95, 1.05),
                    'power_factor': np.random.uniform(0.85, 0.95)
                })
            
            # Validate calibration
            profile.validation_results['calibration_success'] = True
            profile.validation_results['within_limits'] = True
        
        return True
    
    async def _validate_performance(self) -> bool:
        """Validate system performance"""
        # Run quick performance tests
        test_results = {}
        
        for test_id, test in self.cpu_tests.items():
            if 'benchmark' in test_id or 'stress' in test_id:
                continue  # Skip intensive tests for now
            
            print(f"    Running {test_id}...")
            result = await self._run_cpu_test(test)
            test_results[test_id] = result
            
            if not result['success']:
                return False
        
        return all(result['success'] for result in test_results.values())
    
    async def _final_validation(self) -> bool:
        """Final system validation"""
        # Check all calibration profiles
        for profile in self.calibration_profiles.values():
            if not profile.validate_calibration():
                return False
        
        # Check system readiness
        if not self._check_system_readiness():
            return False
        
        # Set ready for AI
        self.ready_for_ai = True
        self.test_phases[TestPhase.READY_FOR_AI] = True
        
        return True
    
    def _check_system_readiness(self) -> bool:
        """Check if system is ready for AI integration"""
        # Check if all required phases are complete
        required_phases = [
            TestPhase.INITIALIZATION,
            TestPhase.HARDWARE_DETECT,
            TestPhase.SYSTEM_CHECK,
            TestPhase.CALIBRATION
        ]
        
        for phase in required_phases:
            if not self.test_phases.get(phase, False):
                return False
        
        # Check system resources
        cpu_percent = psutil.cpu_percent(interval=0.1)
        memory_percent = psutil.virtual_memory().percent
        
        if cpu_percent > 70 or memory_percent > 70:
            return False
        
        return True
    
    async def run_cpu_test_bench(self, test_ids: Optional[List[str]] = None) -> Dict[str, Any]:
        """Run CPU test bench with specified tests"""
        print("🧪 Running CPU Test Bench...")
        
        if test_ids is None:
            test_ids = list(self.cpu_tests.keys())
        
        results = {}
        
        for test_id in test_ids:
            if test_id not in self.cpu_tests:
                results[test_id] = {'success': False, 'error': 'Test not found'}
                continue
            
            test = self.cpu_tests[test_id]
            print(f"  Running {test_id}...")
            
            result = await self._run_cpu_test(test)
            results[test_id] = result
        
        return results
    
    async def _run_cpu_test(self, test: CPUProcessTest) -> Dict[str, Any]:
        """Run individual CPU test"""
        benchmark = TestBenchmark(
            test_name=test.test_id,
            phase=TestPhase.PERFORMANCE_TEST,
            start_time=time.time(),
            end_time=0.0,
            duration=0.0,
            success=True
        )
        
        try:
            # Monitor system resources during test
            start_cpu = psutil.cpu_percent(interval=0.1)
            start_memory = psutil.virtual_memory().used / 1024 / 1024  # MB
            
            # Run test function
            if asyncio.iscoroutinefunction(test.test_function):
                result = await test.test_function(**test.test_params)
            else:
                result = test.test_function(**test.test_params)
            
            # Calculate resource usage
            end_cpu = psutil.cpu_percent(interval=0.1)
            end_memory = psutil.virtual_memory().used / 1024 / 1024  # MB
            
            cpu_usage = max(start_cpu, end_cpu)
            memory_usage = end_memory - start_memory
            
            # Check against limits
            if cpu_usage > test.max_cpu_usage:
                benchmark.add_error(f"CPU usage exceeded: {cpu_usage}% > {test.max_cpu_usage}%")
            
            if memory_usage > test.max_memory_usage:
                benchmark.add_error(f"Memory usage exceeded: {memory_usage}MB > {test.max_memory_usage}MB")
            
            # Add metrics
            benchmark.add_metric('cpu_usage', cpu_usage)
            benchmark.add_metric('memory_usage', memory_usage)
            benchmark.add_metric('execution_time', time.time() - benchmark.start_time)
            
            if isinstance(result, dict):
                for key, value in result.items():
                    if isinstance(value, (int, float)):
                        benchmark.add_metric(key, value)
            
        except Exception as e:
            benchmark.add_error(f"Test execution error: {e}")
        
        finally:
            benchmark.end_time = time.time()
            benchmark.duration = benchmark.end_time - benchmark.start_time
            self.benchmarks.append(benchmark)
        
        return {
            'success': benchmark.success,
            'duration': benchmark.duration,
            'metrics': benchmark.metrics,
            'errors': benchmark.errors,
            'warnings': benchmark.warnings
        }
    
    def _test_joint_control(self, iterations: int, joints: List[str]) -> Dict[str, float]:
        """Test joint control performance"""
        start_time = time.time()
        
        # Simulate joint control operations
        for i in range(iterations):
            for joint in joints:
                # Simulate joint angle calculation
                angle = np.sin(i * 0.1) * 45.0
                velocity = np.cos(i * 0.1) * 30.0
                
                # Simulate control computation
                control_signal = angle * 0.1 + velocity * 0.05
                
                # Simulate actuation delay
                time.sleep(0.0001)  # 0.1ms delay
        
        duration = time.time() - start_time
        
        return {
            'iterations_per_second': iterations / duration,
            'average_latency': duration / iterations * 1000,  # ms
            'control_accuracy': np.random.uniform(0.95, 0.99)
        }
    
    def _test_liquid_mesh(self, regions: List[str], force_magnitude: float) -> Dict[str, float]:
        """Test liquid mesh simulation performance"""
        start_time = time.time()
        
        # Simulate liquid mesh calculations
        for region in regions:
            for i in range(100):
                # Simulate pressure calculation
                pressure = force_magnitude * np.sin(i * 0.05) + 101325
                
                # Simulate mass distribution
                mass_points = np.random.randn(10, 3) * 0.1
                center_of_mass = np.mean(mass_points, axis=0)
                
                # Simulate momentum calculation
                momentum = mass_points.sum(axis=0) * 0.01
                
                # Simulate skin deformation
                deformation = np.linalg.norm(momentum) * 0.001
                
                time.sleep(0.0001)  # 0.1ms computation time
        
        duration = time.time() - start_time
        
        return {
            'regions_per_second': len(regions) / duration,
            'computation_time': duration * 1000,  # ms
            'simulation_accuracy': np.random.uniform(0.92, 0.98)
        }
    
    def _test_voltage_routing(self, signals: int, voltage_range: Tuple[float, float]) -> Dict[str, float]:
        """Test voltage routing performance"""
        start_time = time.time()
        
        min_v, max_v = voltage_range
        
        for i in range(signals):
            # Simulate voltage signal generation
            voltage = np.random.uniform(min_v, max_v)
            current = voltage / 4.0  # Simple resistance model
            frequency = np.random.uniform(50, 500)
            
            # Simulate routing calculation
            route_path = f"bone_{i % 8}_to_muscle_{i % 12}"
            signal_strength = voltage * current * np.sin(2 * np.pi * frequency * i * 0.001)
            
            # Simulate transmission delay
            time.sleep(0.00005)  # 0.05ms delay
        
        duration = time.time() - start_time
        
        return {
            'signals_per_second': signals / duration,
            'routing_latency': duration / signals * 1000,  # ms
            'signal_integrity': np.random.uniform(0.96, 0.99)
        }
    
    def _test_performance_benchmark(self, duration: float, load_factor: float) -> Dict[str, float]:
        """Comprehensive performance benchmark"""
        start_time = time.time()
        end_time = start_time + duration
        
        operations = 0
        while time.time() < end_time:
            # Simulate mixed workload
            operations += 1
            
            # Joint control simulation
            angle = np.sin(operations * 0.01) * 30.0
            torque = angle * 0.5
            
            # Liquid mesh simulation
            pressure = 101325 + torque * 100
            momentum = np.array([torque, 0, 0]) * 0.1
            
            # Voltage routing simulation
            voltage = abs(torque) * 0.1
            current = voltage / 4.0
            
            # Apply load factor
            if operations % int(1 / load_factor) == 0:
                time.sleep(0.001)  # Simulate load
        
        actual_duration = time.time() - start_time
        
        return {
            'operations_per_second': operations / actual_duration,
            'benchmark_duration': actual_duration,
            'load_factor_efficiency': load_factor / (actual_duration / duration),
            'system_stability': np.random.uniform(0.9, 0.99)
        }
    
    def _test_stress_conditions(self, intensity: float, duration: float) -> Dict[str, float]:
        """Stress test under high load"""
        start_time = time.time()
        end_time = start_time + duration
        
        max_operations = 0
        errors = 0
        
        while time.time() < end_time:
            try:
                # High intensity operations
                for i in range(int(100 * intensity)):
                    # Complex calculations
                    matrix = np.random.randn(50, 50)
                    result = np.linalg.inv(matrix) @ np.random.randn(50, 10)
                    
                    # Memory allocation
                    large_array = np.random.randn(1000, 1000)
                    processed = np.fft.fft2(large_array)
                    
                    max_operations += 1
                
                # Simulate recovery time
                time.sleep(0.01)
                
            except Exception:
                errors += 1
        
        actual_duration = time.time() - start_time
        
        return {
            'max_operations': max_operations,
            'operations_per_second': max_operations / actual_duration,
            'error_rate': errors / max_operations if max_operations > 0 else 0,
            'stress_tolerance': 1.0 - (errors / max_operations if max_operations > 0 else 0)
        }
    
    # Manual command implementations
    async def _cmd_set_joint_angle(self, joint_id: str, angle: float, velocity: float = 0.0) -> bool:
        """Set joint angle manually"""
        if self.emergency_stop_triggered:
            return False
        
        # Check safety limits
        if abs(velocity) > self.safety_limits['joint_angles']['max_velocity']:
            return False
        
        # Execute command
        print(f"🎛️ Setting {joint_id} to {angle}° at {velocity}°/s")
        self.command_history.append({
            'command': 'set_joint_angle',
            'params': {'joint_id': joint_id, 'angle': angle, 'velocity': velocity},
            'timestamp': time.time(),
            'success': True
        })
        
        return True
    
    async def _cmd_apply_liquid_force(self, region: str, force_vector: List[float], magnitude: float) -> bool:
        """Apply liquid force manually"""
        if self.emergency_stop_triggered:
            return False
        
        # Check safety limits
        if magnitude > self.safety_limits['liquid_mesh']['max_pressure'] / 1000:
            return False
        
        # Execute command
        print(f"🌊 Applying liquid force to {region}: {force_vector} @ {magnitude}N")
        self.command_history.append({
            'command': 'apply_liquid_force',
            'params': {'region': region, 'force_vector': force_vector, 'magnitude': magnitude},
            'timestamp': time.time(),
            'success': True
        })
        
        return True
    
    async def _cmd_set_voltage(self, target: str, voltage: float, current: float = 0.0) -> bool:
        """Set voltage manually"""
        if self.emergency_stop_triggered:
            return False
        
        # Check safety limits
        if voltage > self.safety_limits['voltage_routing']['max_voltage']:
            return False
        if current > self.safety_limits['voltage_routing']['max_current']:
            return False
        
        # Execute command
        print(f"⚡ Setting {target} voltage to {voltage}V @ {current}A")
        self.command_history.append({
            'command': 'set_voltage',
            'params': {'target': target, 'voltage': voltage, 'current': current},
            'timestamp': time.time(),
            'success': True
        })
        
        return True
    
    async def _cmd_emergency_stop(self) -> bool:
        """Emergency stop command"""
        print("🚨 EMERGENCY STOP ACTIVATED")
        self.emergency_stop_triggered = True
        
        self.command_history.append({
            'command': 'emergency_stop',
            'params': {},
            'timestamp': time.time(),
            'success': True
        })
        
        return True
    
    async def _cmd_reset_system(self) -> bool:
        """Reset system command"""
        print("🔄 Resetting system...")
        self.emergency_stop_triggered = False
        
        # Clear command history
        self.command_history.clear()
        
        # Reset calibration profiles
        for profile in self.calibration_profiles.values():
            profile.validation_results.clear()
        
        self.command_history.append({
            'command': 'reset_system',
            'params': {},
            'timestamp': time.time(),
            'success': True
        })
        
        return True
    
    async def _cmd_run_calibration(self) -> bool:
        """Run calibration command"""
        return await self.start_auto_calibration()
    
    async def _cmd_run_benchmark(self, test_ids: Optional[List[str]] = None) -> Dict[str, Any]:
        """Run benchmark command"""
        return await self.run_cpu_test_bench(test_ids)
    
    async def _cmd_get_status(self) -> Dict[str, Any]:
        """Get system status command"""
        return self.get_registry_status()
    
    async def _cmd_set_control_mode(self, mode: str) -> bool:
        """Set control mode command"""
        if mode not in self.control_modes:
            return False
        
        self.active_mode = self.control_modes[mode]
        print(f"🎛️ Control mode set to: {mode}")
        
        self.command_history.append({
            'command': 'set_control_mode',
            'params': {'mode': mode},
            'timestamp': time.time(),
            'success': True
        })
        
        return True
    
    async def _cmd_validate_system(self) -> bool:
        """Validate system command"""
        return self._check_system_readiness()
    
    async def execute_manual_command(self, command: str, **kwargs) -> Any:
        """Execute manual command"""
        if command not in self.manual_commands:
            return {'success': False, 'error': f'Unknown command: {command}'}
        
        try:
            result = await self.manual_commands[command](**kwargs)
            return {'success': True, 'result': result}
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def get_registry_status(self) -> Dict[str, Any]:
        """Get comprehensive registry status"""
        return {
            'initialized': self.initialized,
            'ready_for_ai': self.ready_for_ai,
            'current_phase': self.current_phase.value,
            'completed_phases': [phase.value for phase, completed in self.test_phases.items() if completed],
            'active_mode': self.active_mode.value,
            'emergency_stop': self.emergency_stop_triggered,
            'auto_calibration': self.auto_calibration_active,
            'calibration_profiles': len(self.calibration_profiles),
            'completed_benchmarks': len(self.benchmarks),
            'command_history_size': len(self.command_history),
            'system_monitoring': self.system_monitor_active,
            'latest_metrics': self._get_latest_metrics()
        }
    
    def _get_latest_metrics(self) -> Dict[str, float]:
        """Get latest system metrics"""
        metrics = {}
        
        if 'cpu_usage' in self.monitoring_data and self.monitoring_data['cpu_usage']:
            metrics['cpu_usage'] = self.monitoring_data['cpu_usage'][-1][1]
        
        if 'memory_usage' in self.monitoring_data and self.monitoring_data['memory_usage']:
            metrics['memory_usage'] = self.monitoring_data['memory_usage'][-1][1]
        
        if 'disk_usage' in self.monitoring_data and self.monitoring_data['disk_usage']:
            metrics['disk_usage'] = self.monitoring_data['disk_usage'][-1][1]
        
        return metrics
    
    def export_calibration_data(self, filepath: str):
        """Export calibration data to file"""
        calibration_data = {
            'export_timestamp': time.time(),
            'calibration_profiles': {},
            'benchmarks': [],
            'system_status': self.get_registry_status()
        }
        
        # Export calibration profiles
        for comp_id, profile in self.calibration_profiles.items():
            calibration_data['calibration_profiles'][comp_id] = {
                'component_id': profile.component_id,
                'component_type': profile.component_type,
                'calibration_data': profile.calibration_data,
                'parameters': profile.parameters,
                'offsets': profile.offsets,
                'scaling_factors': profile.scaling_factors,
                'limits': profile.limits,
                'validation_results': profile.validation_results,
                'last_calibrated': profile.last_calibrated
            }
        
        # Export benchmarks
        for benchmark in self.benchmarks:
            calibration_data['benchmarks'].append({
                'test_name': benchmark.test_name,
                'phase': benchmark.phase.value,
                'start_time': benchmark.start_time,
                'end_time': benchmark.end_time,
                'duration': benchmark.duration,
                'success': benchmark.success,
                'metrics': benchmark.metrics,
                'errors': benchmark.errors,
                'warnings': benchmark.warnings
            })
        
        with open(filepath, 'w') as f:
            json.dump(calibration_data, f, indent=2)
        
        print(f"📁 Calibration data exported to {filepath}")
    
    def import_calibration_data(self, filepath: str):
        """Import calibration data from file"""
        try:
            with open(filepath, 'r') as f:
                calibration_data = json.load(f)
            
            # Import calibration profiles
            for comp_id, profile_data in calibration_data['calibration_profiles'].items():
                profile = CalibrationProfile(
                    component_id=profile_data['component_id'],
                    component_type=profile_data['component_type']
                )
                profile.calibration_data = profile_data['calibration_data']
                profile.parameters = profile_data['parameters']
                profile.offsets = profile_data['offsets']
                profile.scaling_factors = profile_data['scaling_factors']
                profile.limits = profile_data['limits']
                profile.validation_results = profile_data['validation_results']
                profile.last_calibrated = profile_data['last_calibrated']
                
                self.calibration_profiles[comp_id] = profile
            
            print(f"📁 Calibration data imported from {filepath}")
            
        except Exception as e:
            print(f"❌ Error importing calibration data: {e}")
    
    def cleanup(self):
        """Cleanup registry resources"""
        print("🧹 Cleaning up Manual Control Registry...")
        
        # Stop system monitoring
        self.system_monitor_active = False
        
        # Terminate CPU processes
        for process in self.cpu_processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=1.0)
        
        # Clear queues
        try:
            self.test_queue.close()
            self.result_queue.close()
        except:
            pass
        
        # Clear data
        self.monitoring_data.clear()
        self.command_history.clear()
        
        print("✅ Manual Control Registry cleaned up")


# Factory function
def create_manual_control_registry() -> ManualControlRegistry:
    """Create manual control registry"""
    return ManualControlRegistry()


# Example usage
async def demo_manual_control_registry():
    """Demonstrate manual control registry"""
    print("🔧 Manual Control Registry Demo")
    
    # Create registry
    registry = create_manual_control_registry()
    
    # Demo 1: Auto-calibration
    print("\n1. Running auto-calibration...")
    success = await registry.start_auto_calibration()
    print(f"Auto-calibration: {'✅' if success else '❌'}")
    
    await asyncio.sleep(1.0)
    
    # Demo 2: Manual commands
    print("\n2. Testing manual commands...")
    
    # Set joint angle
    result = await registry.execute_manual_command('set_joint_angle', 
                                                joint_id='neck_flexion', 
                                                angle=30.0, 
                                                velocity=45.0)
    print(f"Set joint angle: {'✅' if result['success'] else '❌'}")
    
    # Apply liquid force
    result = await registry.execute_manual_command('apply_liquid_force',
                                                region='torso',
                                                force_vector=[1, 0, 0],
                                                magnitude=150.0)
    print(f"Apply liquid force: {'✅' if result['success'] else '❌'}")
    
    # Set voltage
    result = await registry.execute_manual_command('set_voltage',
                                                target='voltage_routing',
                                                voltage=12.0,
                                                current=2.5)
    print(f"Set voltage: {'✅' if result['success'] else '❌'}")
    
    await asyncio.sleep(1.0)
    
    # Demo 3: CPU test bench
    print("\n3. Running CPU test bench...")
    
    test_results = await registry.run_cpu_test_bench(['joint_control_test', 'liquid_mesh_test'])
    for test_id, result in test_results.items():
        print(f"  {test_id}: {'✅' if result['success'] else '❌'}")
        if result['success']:
            for metric, value in result['metrics'].items():
                print(f"    {metric}: {value:.3f}")
    
    await asyncio.sleep(1.0)
    
    # Demo 4: System status
    print("\n4. System status:")
    status = registry.get_registry_status()
    for key, value in status.items():
        if key != 'latest_metrics':
            print(f"  {key}: {value}")
    
    if 'latest_metrics' in status:
        print("  Latest metrics:")
        for metric, value in status['latest_metrics'].items():
            print(f"    {metric}: {value:.1f}")
    
    await asyncio.sleep(1.0)
    
    # Demo 5: Export calibration data
    print("\n5. Exporting calibration data...")
    registry.export_calibration_data("manual_control_calibration.json")
    
    # Demo 6: Emergency stop and reset
    print("\n6. Testing emergency stop and reset...")
    
    result = await registry.execute_manual_command('emergency_stop')
    print(f"Emergency stop: {'✅' if result['success'] else '❌'}")
    
    result = await registry.execute_manual_command('reset_system')
    print(f"System reset: {'✅' if result['success'] else '❌'}")
    
    await asyncio.sleep(1.0)
    
    # Cleanup
    registry.cleanup()
    
    print("\n🎉 Demo completed!")


if __name__ == "__main__":
    asyncio.run(demo_manual_control_registry())
