#!/usr/bin/env python3
"""
Liquid Mesh Integration with Rigid Body and Actuation Systems

This module integrates the liquid mesh control system with rigid body control
and advanced actuation, providing coordinated movement with realistic mass
distribution and momentum effects.
"""

import asyncio
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
import time

from .liquid_mesh_control import (
    LiquidMeshController, BodyRegion, LiquidState, 
    LiquidProperties, SkinLayerProperties
)
from .rigid_body_control import RigidBodyController
from .advanced_actuation_integration import AdvancedActuationSystem


@dataclass
class LiquidRigidBodyMapping:
    """Mapping between liquid mesh regions and rigid body joints"""
    region_id: str
    joint_ids: List[str]
    coupling_factor: float = 1.0      # How much liquid affects joint
    momentum_transfer_factor: float = 0.8
    mass_influence_factor: float = 1.2
    
    def calculate_joint_influence(self, liquid_momentum: np.ndarray) -> Dict[str, np.ndarray]:
        """Calculate influence of liquid momentum on joints"""
        influences = {}
        
        for joint_id in self.joint_ids:
            # Distribute momentum based on joint position
            influence = liquid_momentum * self.coupling_factor * self.momentum_transfer_factor
            influences[joint_id] = influence
        
        return influences


@dataclass
class LiquidActuationMapping:
    """Mapping between liquid mesh and actuation systems"""
    region_id: str
    actuation_targets: List[str]
    force_conversion_factor: float = 0.5
    pressure_to_voltage_factor: float = 0.01
    strain_to_activation_factor: float = 2.0
    
    def convert_liquid_to_actuation(self, region_data: Dict[str, Any]) -> Dict[str, float]:
        """Convert liquid state to actuation parameters"""
        actuation_params = {}
        
        for target in self.actuation_targets:
            # Convert liquid pressure to voltage
            pressure = region_data.get('average_pressure', 101325.0)
            voltage = (pressure - 101325.0) * self.pressure_to_voltage_factor
            
            # Convert strain to muscle activation
            strain = region_data.get('average_strain', 0.0)
            activation = min(1.0, strain * self.strain_to_activation_factor)
            
            actuation_params[target] = {
                'voltage': voltage,
                'activation': activation,
                'force': pressure * self.force_conversion_factor
            }
        
        return actuation_params


class LiquidRigidBodyIntegrator:
    """Integrator for liquid mesh, rigid body, and actuation systems"""
    
    def __init__(self, liquid_controller: LiquidMeshController, 
                 rigid_controller: RigidBodyController,
                 advanced_actuation: AdvancedActuationSystem):
        self.liquid_controller = liquid_controller
        self.rigid_controller = rigid_controller
        self.advanced_actuation = advanced_actuation
        
        # Mappings
        self.liquid_rigid_mappings: Dict[str, LiquidRigidBodyMapping] = {}
        self.liquid_actuation_mappings: Dict[str, LiquidActuationMapping] = {}
        
        # Integration parameters
        self.update_rate: float = 100.0  # Hz
        self.dt: float = 1.0 / self.update_rate
        self.running: bool = False
        
        # Coupling parameters
        self.mass_coupling_strength: float = 0.7
        self.momentum_coupling_strength: float = 0.8
        self.pressure_coupling_strength: float = 0.6
        
        # Initialize mappings
        self._initialize_mappings()
    
    def _initialize_mappings(self):
        """Initialize mappings between systems"""
        # Liquid to rigid body mappings
        self.liquid_rigid_mappings = {
            'torso': LiquidRigidBodyMapping(
                region_id='torso',
                joint_ids=['neck_flexion', 'shoulder_flexion_left', 'shoulder_flexion_right'],
                coupling_factor=1.0,
                momentum_transfer_factor=0.9,
                mass_influence_factor=1.5
            ),
            'neck': LiquidRigidBodyMapping(
                region_id='neck',
                joint_ids=['neck_flexion', 'neck_rotation'],
                coupling_factor=0.8,
                momentum_transfer_factor=0.7,
                mass_influence_factor=1.2
            ),
            'left_arm': LiquidRigidBodyMapping(
                region_id='left_arm',
                joint_ids=['shoulder_flexion_left'],
                coupling_factor=0.6,
                momentum_transfer_factor=0.6,
                mass_influence_factor=1.0
            ),
            'right_arm': LiquidRigidBodyMapping(
                region_id='right_arm',
                joint_ids=['shoulder_flexion_right'],
                coupling_factor=0.6,
                momentum_transfer_factor=0.6,
                mass_influence_factor=1.0
            ),
            'left_leg': LiquidRigidBodyMapping(
                region_id='left_leg',
                joint_ids=['hip_flexion_left'],
                coupling_factor=0.8,
                momentum_transfer_factor=0.8,
                mass_influence_factor=1.3
            ),
            'right_leg': LiquidRigidBodyMapping(
                region_id='right_leg',
                joint_ids=['hip_flexion_right'],
                coupling_factor=0.8,
                momentum_transfer_factor=0.8,
                mass_influence_factor=1.3
            )
        }
        
        # Liquid to actuation mappings
        self.liquid_actuation_mappings = {
            'torso': LiquidActuationMapping(
                region_id='torso',
                actuation_targets=['voltage_routing', 'pseudo_muscle'],
                force_conversion_factor=0.6,
                pressure_to_voltage_factor=0.015,
                strain_to_activation_factor=2.5
            ),
            'neck': LiquidActuationMapping(
                region_id='neck',
                actuation_targets=['neck_head_actuation'],
                force_conversion_factor=0.4,
                pressure_to_voltage_factor=0.01,
                strain_to_activation_factor=2.0
            ),
            'left_arm': LiquidActuationMapping(
                region_id='left_arm',
                actuation_targets=['limb_actuation'],
                force_conversion_factor=0.5,
                pressure_to_voltage_factor=0.012,
                strain_to_activation_factor=2.2
            ),
            'right_arm': LiquidActuationMapping(
                region_id='right_arm',
                actuation_targets=['limb_actuation'],
                force_conversion_factor=0.5,
                pressure_to_voltage_factor=0.012,
                strain_to_activation_factor=2.2
            ),
            'left_leg': LiquidActuationMapping(
                region_id='left_leg',
                actuation_targets=['limb_actuation'],
                force_conversion_factor=0.7,
                pressure_to_voltage_factor=0.018,
                strain_to_activation_factor=2.8
            ),
            'right_leg': LiquidActuationMapping(
                region_id='right_leg',
                actuation_targets=['limb_actuation'],
                force_conversion_factor=0.7,
                pressure_to_voltage_factor=0.018,
                strain_to_activation_factor=2.8
            )
        }
    
    async def start_integration(self):
        """Start the integration system"""
        print("🌊🦴 Starting Liquid-Rigid-Actuation Integration...")
        
        self.running = True
        
        # Start individual systems
        await self.liquid_controller.start_simulation()
        
        # Start integration loop
        asyncio.create_task(self._integration_loop())
        
        print("✅ Integration system started")
    
    async def stop_integration(self):
        """Stop the integration system"""
        print("🛑 Stopping Liquid-Rigid-Actuation Integration...")
        
        self.running = False
        
        # Stop individual systems
        await self.liquid_controller.stop_simulation()
        
        print("✅ Integration system stopped")
    
    async def _integration_loop(self):
        """Main integration loop"""
        while self.running:
            try:
                # Get liquid mesh states
                liquid_states = self._get_liquid_states()
                
                # Apply liquid forces to rigid body
                await self._apply_liquid_to_rigid_forces(liquid_states)
                
                # Apply liquid effects to actuation
                await self._apply_liquid_to_actuation(liquid_states)
                
                # Update coupling parameters
                self._update_coupling_parameters(liquid_states)
                
                # Sleep for next cycle
                await asyncio.sleep(self.dt)
                
            except Exception as e:
                print(f"❌ Integration loop error: {e}")
                await asyncio.sleep(0.1)
    
    def _get_liquid_states(self) -> Dict[str, Dict[str, Any]]:
        """Get current states of all liquid regions"""
        states = {}
        
        for region_id, region in self.liquid_controller.regions.items():
            status = region.get_region_status()
            states[region_id] = {
                'center_of_mass': np.array(status['center_of_mass']),
                'momentum_vector': np.array(status['momentum_vector']),
                'average_pressure': status['average_pressure'],
                'average_strain': status['average_strain'],
                'skin_deformation': status['skin_deformation'],
                'liquid_volume': status['total_liquid_volume'],
                'liquid_state_distribution': status['liquid_state_distribution']
            }
        
        return states
    
    async def _apply_liquid_to_rigid_forces(self, liquid_states: Dict[str, Dict[str, Any]]):
        """Apply liquid forces to rigid body joints"""
        for region_id, liquid_state in liquid_states.items():
            if region_id not in self.liquid_rigid_mappings:
                continue
            
            mapping = self.liquid_rigid_mappings[region_id]
            
            # Calculate joint influences
            momentum = liquid_state['momentum_vector']
            influences = mapping.calculate_joint_influence(momentum)
            
            # Apply forces to joints
            for joint_id, influence in influences.items():
                if joint_id in self.rigid_controller.joint_registry:
                    joint = self.rigid_controller.joint_registry[joint_id]
                    
                    # Convert momentum to angular force
                    angular_force = np.linalg.norm(influence) * 0.1  # Simplified conversion
                    
                    # Apply as additional torque
                    current_torque = joint.current_state['torque']
                    new_torque = current_torque + angular_force * mapping.mass_influence_factor
                    
                    # Update joint state
                    joint.current_state['torque'] = new_torque
                    
                    # Apply mass influence to angle limits
                    mass_effect = liquid_state['liquid_volume'] * mapping.mass_influence_factor
                    self._apply_mass_influence_to_joint(joint, mass_effect)
    
    def _apply_mass_influence_to_joint(self, joint, mass_effect: float):
        """Apply mass influence to joint constraints"""
        # Increase damping based on mass
        original_damping = joint.constraints.max_velocity
        mass_damping = original_damping * (1 - mass_effect * 0.1)
        joint.constraints.max_velocity = max(mass_damping, original_damping * 0.5)
        
        # Adjust angle limits slightly based on mass
        mass_factor = 1 + mass_effect * 0.05
        joint.constraints.max_angle *= mass_factor
        joint.constraints.min_angle *= mass_factor
    
    async def _apply_liquid_to_actuation(self, liquid_states: Dict[str, Dict[str, Any]]):
        """Apply liquid effects to actuation systems"""
        for region_id, liquid_state in liquid_states.items():
            if region_id not in self.liquid_actuation_mappings:
                continue
            
            mapping = self.liquid_actuation_mappings[region_id]
            
            # Convert liquid state to actuation parameters
            actuation_params = mapping.convert_liquid_to_actuation(liquid_state)
            
            # Apply to actuation targets
            for target, params in actuation_params.items():
                await self._apply_to_actuation_target(target, params, region_id)
    
    async def _apply_to_actuation_target(self, target: str, params: Dict[str, float], region_id: str):
        """Apply parameters to specific actuation target"""
        if target == 'voltage_routing':
            # Apply voltage based on liquid pressure
            voltage = params['voltage']
            self.advanced_actuation.voltage_routing.apply_voltage_boost(region_id, voltage)
        
        elif target == 'pseudo_muscle':
            # Apply muscle activation based on strain
            activation = params['activation']
            muscle_group = self._get_muscle_group_for_region(region_id)
            if muscle_group:
                self.advanced_actuation.muscle_system.activate_muscle_group(muscle_group, activation)
        
        elif target == 'neck_head_actuation':
            # Apply neck/head movement based on liquid momentum
            force = params['force']
            if region_id == 'neck':
                # Convert force to neck movement
                angle = min(45.0, force * 0.1)  # Limit to 45 degrees
                await self.advanced_actuation.neck_head_system.execute_neck_movement(
                    'flexion', angle, 0.1
                )
        
        elif target == 'limb_actuation':
            # Apply limb movement based on liquid pressure
            force = params['force']
            if 'arm' in region_id:
                limb_type = 'right_arm' if 'right' in region_id else 'left_arm'
                movement_type = 'flexion' if force > 0 else 'extension'
                angle = min(90.0, abs(force) * 0.05)
                
                await self.advanced_actuation.limb_system.execute_limb_movement(
                    limb_type, movement_type, angle, 0.1
                )
            elif 'leg' in region_id:
                limb_type = 'right_leg' if 'right' in region_id else 'left_leg'
                movement_type = 'flexion' if force > 0 else 'extension'
                angle = min(120.0, abs(force) * 0.08)
                
                await self.advanced_actuation.limb_system.execute_limb_movement(
                    limb_type, movement_type, angle, 0.1
                )
    
    def _get_muscle_group_for_region(self, region_id: str) -> Optional[str]:
        """Get muscle group name for region"""
        muscle_mapping = {
            'torso': 'core_muscles',
            'neck': 'neck_extensors',
            'left_arm': 'shoulder_flexors',
            'right_arm': 'shoulder_flexors',
            'left_leg': 'quadriceps',
            'right_leg': 'quadriceps'
        }
        return muscle_mapping.get(region_id)
    
    def _update_coupling_parameters(self, liquid_states: Dict[str, Dict[str, Any]]):
        """Update coupling parameters based on liquid states"""
        # Calculate total liquid momentum
        total_momentum = np.zeros(3)
        total_volume = 0.0
        
        for liquid_state in liquid_states.values():
            total_momentum += liquid_state['momentum_vector']
            total_volume += liquid_state['liquid_volume']
        
        # Adjust coupling strength based on momentum
        momentum_magnitude = np.linalg.norm(total_momentum)
        if momentum_magnitude > 0:
            # Increase coupling with higher momentum
            self.momentum_coupling_strength = min(1.0, 0.5 + momentum_magnitude / 1000.0)
        
        # Adjust mass coupling based on total volume
        if total_volume > 0:
            self.mass_coupling_strength = min(1.0, 0.5 + total_volume * 100.0)
    
    def apply_external_movement(self, region_id: str, movement_vector: np.ndarray, 
                              force_magnitude: float = 100.0) -> bool:
        """Apply external movement to liquid mesh region"""
        if region_id not in self.liquid_controller.regions:
            return False
        
        region = self.liquid_controller.regions[region_id]
        
        # Apply force to region center
        force = movement_vector * force_magnitude
        region.apply_external_force(force, region.center_position)
        
        return True
    
    def set_liquid_properties(self, properties: LiquidProperties):
        """Set liquid properties for all regions"""
        self.liquid_controller.set_liquid_properties(properties)
    
    def set_skin_properties(self, properties: SkinLayerProperties):
        """Set skin properties for all regions"""
        self.liquid_controller.set_skin_properties(properties)
    
    def get_integration_status(self) -> Dict[str, Any]:
        """Get comprehensive integration status"""
        liquid_status = self.liquid_controller.get_system_status()
        
        return {
            'running': self.running,
            'update_rate': self.update_rate,
            'liquid_regions': liquid_status['num_regions'],
            'total_liquid_volume': liquid_status['total_liquid_volume'],
            'coupling_parameters': {
                'mass_coupling_strength': self.mass_coupling_strength,
                'momentum_coupling_strength': self.momentum_coupling_strength,
                'pressure_coupling_strength': self.pressure_coupling_strength
            },
            'liquid_rigid_mappings': len(self.liquid_rigid_mappings),
            'liquid_actuation_mappings': len(self.liquid_actuation_mappings),
            'global_center_of_mass': liquid_status['global_center_of_mass'],
            'global_momentum': liquid_status['global_momentum']
        }
    
    def get_region_detailed_status(self, region_id: str) -> Optional[Dict[str, Any]]:
        """Get detailed status for specific region"""
        if region_id not in self.liquid_controller.regions:
            return None
        
        region = self.liquid_controller.regions[region_id]
        liquid_status = region.get_region_status()
        
        # Add integration information
        integration_info = {}
        
        if region_id in self.liquid_rigid_mappings:
            mapping = self.liquid_rigid_mappings[region_id]
            integration_info['rigid_joints'] = mapping.joint_ids
            integration_info['coupling_factor'] = mapping.coupling_factor
        
        if region_id in self.liquid_actuation_mappings:
            mapping = self.liquid_actuation_mappings[region_id]
            integration_info['actuation_targets'] = mapping.actuation_targets
            integration_info['force_conversion_factor'] = mapping.force_conversion_factor
        
        liquid_status['integration'] = integration_info
        
        return liquid_status
    
    def export_integration_config(self, filepath: str):
        """Export integration configuration"""
        config = {
            'coupling_parameters': {
                'mass_coupling_strength': self.mass_coupling_strength,
                'momentum_coupling_strength': self.momentum_coupling_strength,
                'pressure_coupling_strength': self.pressure_coupling_strength
            },
            'liquid_rigid_mappings': {},
            'liquid_actuation_mappings': {}
        }
        
        # Export mappings
        for region_id, mapping in self.liquid_rigid_mappings.items():
            config['liquid_rigid_mappings'][region_id] = {
                'joint_ids': mapping.joint_ids,
                'coupling_factor': mapping.coupling_factor,
                'momentum_transfer_factor': mapping.momentum_transfer_factor,
                'mass_influence_factor': mapping.mass_influence_factor
            }
        
        for region_id, mapping in self.liquid_actuation_mappings.items():
            config['liquid_actuation_mappings'][region_id] = {
                'actuation_targets': mapping.actuation_targets,
                'force_conversion_factor': mapping.force_conversion_factor,
                'pressure_to_voltage_factor': mapping.pressure_to_voltage_factor,
                'strain_to_activation_factor': mapping.strain_to_activation_factor
            }
        
        import json
        with open(filepath, 'w') as f:
            json.dump(config, f, indent=2)
        
        print(f"Integration configuration exported to {filepath}")


# Factory function
def create_liquid_rigid_integrator(liquid_controller: LiquidMeshController,
                                  rigid_controller: RigidBodyController,
                                  advanced_actuation: AdvancedActuationSystem) -> LiquidRigidBodyIntegrator:
    """Create liquid-rigid integrator"""
    return LiquidRigidBodyIntegrator(liquid_controller, rigid_controller, advanced_actuation)


# Example usage
async def demo_liquid_rigid_integration():
    """Demonstrate liquid-rigid integration"""
    print("🌊🦴 Liquid-Rigid-Actuation Integration Demo")
    
    # Create individual systems
    from .rigid_body_control import create_rigid_body_controller
    from .advanced_actuation_integration import create_advanced_actuation_system
    from .liquid_mesh_control import create_liquid_mesh_controller
    
    liquid_controller = create_liquid_mesh_controller()
    rigid_controller = create_rigid_body_controller()
    advanced_actuation = create_advanced_actuation_system()
    
    # Create integrator
    integrator = create_liquid_rigid_integrator(liquid_controller, rigid_controller, advanced_actuation)
    
    # Start integration
    await integrator.start_integration()
    await advanced_actuation.start()
    
    print(f"✅ Integration started")
    
    # Demo 1: Apply external movement
    print("\n1. Testing external movement...")
    
    # Apply movement to torso
    success = integrator.apply_external_movement('torso', np.array([1, 0, 0]), 200.0)
    print(f"Applied torso movement: {'✅' if success else '❌'}")
    
    # Apply movement to arms
    integrator.apply_external_movement('left_arm', np.array([-1, 1, 0]), 150.0)
    integrator.apply_external_movement('right_arm', np.array([1, -1, 0]), 150.0)
    print("Applied arm movements")
    
    await asyncio.sleep(2.0)
    
    # Demo 2: Check integration effects
    print("\n2. Testing integration effects...")
    
    # Check rigid body joint states
    for joint_id, joint in rigid_controller.joint_registry.items():
        print(f"  {joint_id}: angle={joint.current_state['angle']:.2f}°, torque={joint.current_state['torque']:.2f}Nm")
    
    await asyncio.sleep(1.0)
    
    # Demo 3: Region detailed status
    print("\n3. Region detailed status:")
    
    for region_id in ['torso', 'neck', 'left_arm']:
        status = integrator.get_region_detailed_status(region_id)
        if status:
            print(f"  {region_id}:")
            print(f"    COM: {status['center_of_mass']}")
            print(f"    Momentum: {status['momentum_vector']}")
            print(f"    Avg Pressure: {status['average_pressure']:.1f}Pa")
            print(f"    Avg Strain: {status['average_strain']:.4f}")
            print(f"    Skin Deformation: {status['skin_deformation']:.6f}m")
            
            if 'integration' in status:
                integration = status['integration']
                if 'rigid_joints' in integration:
                    print(f"    Rigid Joints: {integration['rigid_joints']}")
                if 'actuation_targets' in integration:
                    print(f"    Actuation Targets: {integration['actuation_targets']}")
    
    await asyncio.sleep(1.0)
    
    # Demo 4: System status
    print("\n4. Integration system status:")
    status = integrator.get_integration_status()
    print(f"  Running: {status['running']}")
    print(f"  Liquid Regions: {status['liquid_regions']}")
    print(f"  Total Volume: {status['total_liquid_volume']:.6f} m³")
    print(f"  Global COM: {status['global_center_of_mass']}")
    print(f"  Global Momentum: {status['global_momentum']}")
    print(f"  Mass Coupling: {status['coupling_parameters']['mass_coupling_strength']:.3f}")
    print(f"  Momentum Coupling: {status['coupling_parameters']['momentum_coupling_strength']:.3f}")
    
    await asyncio.sleep(1.0)
    
    # Demo 5: Custom liquid properties
    print("\n5. Testing custom liquid properties...")
    
    custom_liquid = LiquidProperties(
        density=1200.0,      # Denser liquid
        viscosity=0.002,      # More viscous
        mass_distribution_factor=1.5,  # Better mass distribution
        momentum_damping=0.9   # More damping
    )
    
    integrator.set_liquid_properties(custom_liquid)
    print("Applied custom liquid properties")
    
    # Apply movement with new properties
    integrator.apply_external_movement('torso', np.array([0, 1, 0]), 250.0)
    print("Applied movement with new properties")
    
    await asyncio.sleep(2.0)
    
    # Check effects
    new_status = integrator.get_integration_status()
    print(f"New momentum coupling: {new_status['coupling_parameters']['momentum_coupling_strength']:.3f}")
    
    # Export configuration
    integrator.export_integration_config("liquid_rigid_integration_config.json")
    print("\n💾 Integration configuration exported")
    
    # Stop systems
    await integrator.stop_integration()
    await advanced_actuation.stop()
    
    print("\n🎉 Demo completed!")


if __name__ == "__main__":
    asyncio.run(demo_liquid_rigid_integration())
