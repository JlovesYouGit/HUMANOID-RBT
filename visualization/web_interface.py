import dash
from dash import dcc, html, Input, Output, State, callback_context
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import asyncio
import json
from typing import Dict, List
import threading
import time

from models.joint_system import create_anatomical_joints, MovementType
from models.mesh_system import create_basic_human_mesh
from ai.gemini_controller import GeminiMovementController
from animation.animation_engine import AnimationEngine, AnimationLoop
from constraints.movement_constraints import create_anatomical_constraints


class MotionSystemWebInterface:
    def __init__(self, gemini_api_key: str = None):
        # Initialize core systems
        self.body_system = create_anatomical_joints()
        self.body_mesh = create_basic_human_mesh()
        self.constraint_system = create_anatomical_constraints()
        
        # Initialize AI controller
        self.gemini_controller = None
        if gemini_api_key:
            self.gemini_controller = GeminiMovementController(gemini_api_key)
        
        # Initialize animation engine
        self.animation_engine = AnimationEngine(self.body_system, self.body_mesh)
        self.animation_loop = AnimationLoop(self.animation_engine)
        
        # Start animation loop in background thread
        self.animation_thread = None
        self.start_animation_loop()
        
        # Initialize Dash app
        self.app = dash.Dash(__name__)
        self.setup_layout()
        self.setup_callbacks()
        
        # State management
        self.current_animation_state = {}
        self.constraint_violations = []
    
    def start_animation_loop(self):
        def run_loop():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            loop.run_until_complete(self.animation_loop.start())
        
        self.animation_thread = threading.Thread(target=run_loop, daemon=True)
        self.animation_thread.start()
    
    def setup_layout(self):
        self.app.layout = html.Div([
            html.H1("Human Motion System", style={'textAlign': 'center', 'color': '#2c3e50'}),
            
            # Main container
            html.Div([
                # Left panel - Controls
                html.Div([
                    html.H3("Movement Controls"),
                    
                    # Natural language input
                    html.Div([
                        html.Label("Enter Movement Command:"),
                        dcc.Input(
                            id='command-input',
                            type='text',
                            placeholder='e.g., "raise your arm to wave"',
                            style={'width': '100%', 'marginBottom': '10px'}
                        ),
                        html.Button('Execute', id='execute-button', n_clicks=0,
                                  style={'backgroundColor': '#3498db', 'color': 'white', 'border': 'none', 'padding': '10px'})
                    ], style={'marginBottom': '20px'}),
                    
                    # Predefined movements
                    html.Div([
                        html.Label("Predefined Movements:"),
                        html.Div([
                            html.Button('Wave', id='wave-button', n_clicks=0,
                                      style={'margin': '5px', 'padding': '8px'}),
                            html.Button('Walk', id='walk-button', n_clicks=0,
                                      style={'margin': '5px', 'padding': '8px'}),
                            html.Button('Stand', id='stand-button', n_clicks=0,
                                      style={'margin': '5px', 'padding': '8px'}),
                        ])
                    ], style={'marginBottom': '20px'}),
                    
                    # Manual joint controls
                    html.Div([
                        html.Label("Manual Joint Control:"),
                        html.Div([
                            html.Label("Select Joint:"),
                            dcc.Dropdown(
                                id='joint-dropdown',
                                options=[
                                    {'label': 'Shoulder (Glenohumeral)', 'value': 'glenohumeral'},
                                    {'label': 'Elbow (Humeroulnar)', 'value': 'humeroulnar'},
                                    {'label': 'Wrist (Radiocarpal)', 'value': 'radiocarpal'},
                                    {'label': 'Hip', 'value': 'hip'},
                                    {'label': 'Knee', 'value': 'knee'},
                                    {'label': 'Ankle', 'value': 'ankle'},
                                    {'label': 'Lumbar', 'value': 'lumbar'}
                                ],
                                value='glenohumeral'
                            ),
                        ]),
                        html.Div([
                            html.Label("Movement Type:"),
                            dcc.Dropdown(
                                id='movement-dropdown',
                                options=[
                                    {'label': 'Flexion', 'value': 'flexion'},
                                    {'label': 'Extension', 'value': 'extension'},
                                    {'label': 'Abduction', 'value': 'abduction'},
                                    {'label': 'Adduction', 'value': 'adduction'},
                                    {'label': 'Internal Rotation', 'value': 'internal_rotation'},
                                    {'label': 'External Rotation', 'value': 'external_rotation'}
                                ],
                                value='flexion'
                            ),
                        ]),
                        html.Div([
                            html.Label("Angle (degrees):"),
                            dcc.Slider(
                                id='angle-slider',
                                min=0,
                                max=180,
                                step=1,
                                value=0,
                                marks={i: str(i) for i in range(0, 181, 30)}
                            ),
                        ]),
                        html.Button('Apply Movement', id='apply-movement-button', n_clicks=0,
                                  style={'backgroundColor': '#27ae60', 'color': 'white', 'border': 'none', 'padding': '10px', 'marginTop': '10px'})
                    ], style={'marginBottom': '20px'}),
                    
                    # Animation controls
                    html.Div([
                        html.Label("Animation Controls:"),
                        html.Div([
                            html.Button('Play', id='play-button', n_clicks=0,
                                      style={'margin': '5px', 'padding': '8px'}),
                            html.Button('Pause', id='pause-button', n_clicks=0,
                                      style={'margin': '5px', 'padding': '8px'}),
                            html.Button('Stop', id='stop-button', n_clicks=0,
                                      style={'margin': '5px', 'padding': '8px'}),
                        ]),
                        html.Div([
                            html.Label("Playback Speed:"),
                            dcc.Slider(
                                id='speed-slider',
                                min=0.1,
                                max=2.0,
                                step=0.1,
                                value=1.0,
                                marks={i: f'{i}x' for i in [0.5, 1.0, 1.5, 2.0]}
                            ),
                        ])
                    ], style={'marginBottom': '20px'}),
                    
                    # Constraint status
                    html.Div([
                        html.H4("Constraint Status"),
                        html.Div(id='constraint-status', style={'fontFamily': 'monospace', 'fontSize': '12px'})
                    ])
                ], style={'width': '30%', 'padding': '20px', 'backgroundColor': '#ecf0f1', 'borderRadius': '5px'}),
                
                # Right panel - Visualization
                html.Div([
                    html.H3("Body Visualization"),
                    
                    # 3D body visualization
                    dcc.Graph(
                        id='body-3d-plot',
                        style={'height': '500px'}
                    ),
                    
                    # Joint state display
                    html.Div([
                        html.H4("Current Joint States"),
                        html.Div(id='joint-states-display', style={'fontFamily': 'monospace', 'fontSize': '12px'})
                    ], style={'marginTop': '20px'}),
                    
                    # Animation status
                    html.Div([
                        html.H4("Animation Status"),
                        html.Div(id='animation-status', style={'fontFamily': 'monospace', 'fontSize': '12px'})
                    ], style={'marginTop': '20px'})
                ], style={'width': '65%', 'padding': '20px', 'float': 'right'})
            ], style={'display': 'flex', 'justifyContent': 'space-between'}),
            
            # Status messages
            html.Div(id='status-messages', style={'marginTop': '20px', 'padding': '10px', 'backgroundColor': '#f8f9fa', 'borderRadius': '5px'}),
            
            # Auto-refresh interval
            dcc.Interval(
                id='interval-component',
                interval=100,  # Update every 100ms
                n_intervals=0
            )
        ])
    
    def setup_callbacks(self):
        @self.app.callback(
            [Output('body-3d-plot', 'figure'),
             Output('joint-states-display', 'children'),
             Output('animation-status', 'children'),
             Output('constraint-status', 'children')],
            [Input('interval-component', 'n_intervals')]
        )
        def update_visualization(n):
            # Get current body state
            joint_states = self.body_system.get_full_body_state()
            
            # Create 3D visualization
            fig = self.create_3d_body_plot()
            
            # Create joint states display
            joint_display = self.create_joint_states_display(joint_states)
            
            # Create animation status display
            anim_status = self.create_animation_status_display()
            
            # Check constraints
            joint_positions = {name: joint.position for name, joint in self.body_system.joints.items()}
            violations = self.constraint_system.check_all_constraints(joint_states, joint_positions, time.time())
            constraint_display = self.create_constraint_display(violations)
            
            return fig, joint_display, anim_status, constraint_display
        
        @self.app.callback(
            Output('status-messages', 'children'),
            [Input('execute-button', 'n_clicks'),
             Input('apply-movement-button', 'n_clicks'),
             Input('wave-button', 'n_clicks'),
             Input('walk-button', 'n_clicks'),
             Input('stand-button', 'n_clicks'),
             Input('play-button', 'n_clicks'),
             Input('pause-button', 'n_clicks'),
             Input('stop-button', 'n_clicks')],
            [State('command-input', 'value'),
             State('joint-dropdown', 'value'),
             State('movement-dropdown', 'value'),
             State('angle-slider', 'value')]
        )
        def handle_controls(execute_clicks, apply_clicks, wave_clicks, walk_clicks, stand_clicks,
                           play_clicks, pause_clicks, stop_clicks, command, joint, movement, angle):
            ctx = callback_context
            if not ctx.triggered:
                return ""
            
            button_id = ctx.triggered[0]['prop_id'].split('.')[0]
            
            try:
                if button_id == 'execute-button' and command and self.gemini_controller:
                    # Process natural language command
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    result = loop.run_until_complete(
                        self.gemini_controller.process_natural_language_command(command)
                    )
                    return f"Command executed: {result.get('message', 'No message')}"
                
                elif button_id == 'apply-movement-button':
                    # Apply manual movement
                    success = self.body_system.set_joint_movement(joint, MovementType(movement), angle)
                    return f"Movement {'applied' if success else 'failed'}: {joint} {movement} {angle}°"
                
                elif button_id == 'wave-button':
                    # Create wave animation
                    from ai.gemini_controller import MovementLibrary
                    library = MovementLibrary()
                    sequence = library.get_sequence("wave")
                    if sequence:
                        clip = self.animation_engine.create_clip_from_sequence(sequence, "wave")
                        self.animation_engine.add_clip(clip)
                        self.animation_engine.play_clip("wave")
                        return "Wave animation started"
                
                elif button_id == 'walk-button':
                    # Create walk animation
                    from ai.gemini_controller import MovementLibrary
                    library = MovementLibrary()
                    sequence = library.get_sequence("walk_cycle")
                    if sequence:
                        clip = self.animation_engine.create_clip_from_sequence(sequence, "walk")
                        self.animation_engine.add_clip(clip)
                        self.animation_engine.play_clip("walk", loop=True)
                        return "Walk animation started"
                
                elif button_id == 'play-button':
                    self.animation_engine.resume()
                    return "Animation resumed"
                
                elif button_id == 'pause-button':
                    self.animation_engine.pause()
                    return "Animation paused"
                
                elif button_id == 'stop-button':
                    self.animation_engine.stop()
                    return "Animation stopped"
                
            except Exception as e:
                return f"Error: {str(e)}"
            
            return ""
        
        @self.app.callback(
            Output('speed-slider', 'value'),
            [Input('speed-slider', 'value')]
        )
        def update_playback_speed(speed):
            self.animation_engine.set_playback_speed(speed)
            return speed
    
    def create_3d_body_plot(self) -> go.Figure:
        fig = go.Figure()
        
        # Add mesh vertices
        for part_name, part in self.body_mesh.parts.items():
            vertices = part.vertices
            faces = part.faces
            
            # Create mesh trace
            fig.add_trace(go.Mesh3d(
                x=vertices[:, 0],
                y=vertices[:, 1],
                z=vertices[:, 2],
                i=faces[:, 0],
                j=faces[:, 1],
                k=faces[:, 2],
                name=part_name,
                color=part.color,
                opacity=0.8
            ))
        
        # Add joint positions as scatter points
        joint_positions = []
        joint_names = []
        
        for joint_name, joint in self.body_system.joints.items():
            joint_positions.append(joint.position)
            joint_names.append(joint_name)
        
        if joint_positions:
            positions = np.array(joint_positions)
            fig.add_trace(go.Scatter3d(
                x=positions[:, 0],
                y=positions[:, 1],
                z=positions[:, 2],
                mode='markers+text',
                marker=dict(size=8, color='red'),
                text=joint_names,
                textposition='top center',
                name='Joints'
            ))
        
        # Add skeleton connections
        for joint_name, joint in self.body_system.joints.items():
            if joint.parent_joint:
                parent = self.body_system.get_joint(joint.parent_joint)
                if parent:
                    fig.add_trace(go.Scatter3d(
                        x=[joint.position[0], parent.position[0]],
                        y=[joint.position[1], parent.position[1]],
                        z=[joint.position[2], parent.position[2]],
                        mode='lines',
                        line=dict(color='blue', width=2),
                        showlegend=False
                    ))
        
        fig.update_layout(
            title="3D Human Body Model",
            scene=dict(
                xaxis=dict(title='X'),
                yaxis=dict(title='Y'),
                zaxis=dict(title='Z'),
                aspectmode='data'
            ),
            margin=dict(l=0, r=0, b=0, t=30)
        )
        
        return fig
    
    def create_joint_states_display(self, joint_states: Dict[str, Dict[str, float]]) -> html.Div:
        content = []
        for joint_name, movements in joint_states.items():
            joint_html = html.Div([
                html.Strong(f"{joint_name}:"),
                html.Ul([
                    html.Li(f"{movement}: {angle:.1f}°")
                    for movement, angle in movements.items()
                ])
            ], style={'marginBottom': '10px'})
            content.append(joint_html)
        
        return html.Div(content)
    
    def create_animation_status_display(self) -> html.Div:
        status = self.animation_engine.get_current_state()
        
        return html.Div([
            html.P(f"Playing: {status['is_playing']}"),
            html.P(f"Current Clip: {status['current_clip'] or 'None'}"),
            html.P(f"Time: {status['current_time']:.2f}s / {status['duration']:.2f}s"),
            html.P(f"Speed: {status['playback_speed']:.1f}x")
        ])
    
    def create_constraint_display(self, violations: List) -> html.Div:
        if not violations:
            return html.Div([html.P("✅ No constraint violations", style={'color': 'green'})])
        
        violation_items = []
        for violation in violations[:5]:  # Show first 5 violations
            color = 'red' if violation.severity > 0.7 else 'orange'
            violation_items.append(html.Div([
                html.P(f"❌ {violation.joint_name} - {violation.violation_type}", 
                      style={'color': color, 'margin': '2px'})
            ]))
        
        return html.Div([
            html.P(f"⚠️ {len(violations)} constraint violations", style={'color': 'red'}),
            *violation_items
        ])
    
    def run(self, host='127.0.0.1', port=8050, debug=True):
        self.app.run_server(host=host, port=port, debug=debug)


if __name__ == "__main__":
    # Example usage
    interface = MotionSystemWebInterface()
    interface.run()
