using System;
using System.Threading.Tasks;
using RoboticSystem.Unified;

namespace RoboticSystem
{
    /// <summary>
    /// C# Main Program - Unified Robotic System Entry Point
    /// </summary>
    class Program
    {
        static async Task Main(string[] args)
        {
            Console.WriteLine("🚀 C# KRNL-based Unified Robotic System");
            Console.WriteLine("=" * 50);

            try
            {
                // Create unified system
                var system = new UnifiedRoboticSystem();

                // Initialize system
                Console.WriteLine("\n🔧 Initializing system...");
                if (!await system.InitializeAsync())
                {
                    Console.WriteLine("❌ System initialization failed");
                    return;
                }

                // Start system
                Console.WriteLine("\n🎬 Starting system...");
                if (!await system.StartAsync())
                {
                    Console.WriteLine("❌ System start failed");
                    return;
                }

                // Run demonstration
                await RunSystemDemo(system);

                // Keep system running
                Console.WriteLine("\n⏰ System running. Press any key to stop...");
                Console.ReadKey();

                // Stop system
                Console.WriteLine("\n🛑 Stopping system...");
                await system.StopAsync();

                Console.WriteLine("\n👋 Goodbye!");
            }
            catch (Exception ex)
            {
                Console.WriteLine($"\n❌ Fatal error: {ex.Message}");
                if (args.Length > 0 && args[0] == "--verbose")
                {
                    Console.WriteLine(ex.StackTrace);
                }
            }
        }

        static async Task RunSystemDemo(UnifiedRoboticSystem system)
        {
            Console.WriteLine("\n🎭 Running C# Unified System Demo...");

            // Demo 1: System status
            Console.WriteLine("\n1. System Status:");
            var status = system.GetSystemStatus();
            Console.WriteLine($"   KRNL Components: {status.KRNLStatus.RegisteredComponents}");
            Console.WriteLine($"   KRNL Algorithms: {status.KRNLStatus.RegisteredAlgorithms}");
            Console.WriteLine($"   Active Rhythms: {status.RhythmStatus.ActiveRhythmCount}");
            Console.WriteLine($"   System Uptime: {status.Uptime.TotalSeconds:F2}s");

            await Task.Delay(2000);

            // Demo 2: Execute unified commands
            Console.WriteLine("\n2. Testing Unified Commands:");

            // Sense command
            var senseResult = await system.ExecuteCommandAsync("sense");
            Console.WriteLine($"   Sense: {(senseResult.Success ? "✅" : "❌")} ({senseResult.ExecutionTime.TotalMilliseconds:F1}ms)");

            // Actuate command
            var actuateParams = new System.Collections.Generic.Dictionary<string, object>
            {
                ["voltage"] = 12.0,
                ["current"] = 2.5,
                ["target"] = "muscle_1"
            };
            var actuateResult = await system.ExecuteCommandAsync("actuate", actuateParams);
            Console.WriteLine($"   Actuate: {(actuateResult.Success ? "✅" : "❌")} ({actuateResult.ExecutionTime.TotalMilliseconds:F1}ms)");

            // Move command
            var moveParams = new System.Collections.Generic.Dictionary<string, object>
            {
                ["joint_angles"] = new System.Collections.Generic.Dictionary<string, double>
                {
                    ["joint1"] = 45.0,
                    ["joint2"] = 30.0
                }
            };
            var moveResult = await system.ExecuteCommandAsync("move", moveParams);
            Console.WriteLine($"   Move: {(moveResult.Success ? "✅" : "❌")} ({moveResult.ExecutionTime.TotalMilliseconds:F1}ms)");

            // Think command
            var thinkParams = new System.Collections.Generic.Dictionary<string, object>
            {
                ["prompt"] = "Analyze current system state and suggest optimal actions"
            };
            var thinkResult = await system.ExecuteCommandAsync("think", thinkParams);
            Console.WriteLine($"   Think: {(thinkResult.Success ? "✅" : "❌")} ({thinkResult.ExecutionTime.TotalMilliseconds:F1}ms)");

            // Visualize command
            var visualizeResult = await system.ExecuteCommandAsync("visualize");
            Console.WriteLine($"   Visualize: {(visualizeResult.Success ? "✅" : "❌")} ({visualizeResult.ExecutionTime.TotalMilliseconds:F1}ms)");

            await Task.Delay(2000);

            // Demo 3: Algorithm execution
            Console.WriteLine("\n3. Testing Algorithm Execution:");

            // Forward kinematics
            var jointAngles = new JointAngles
            {
                Angles = new System.Collections.Generic.Dictionary<string, double>
                {
                    ["joint1"] = 30.0,
                    ["joint2"] = 45.0
                }
            };
            var kinematicsResult = await system.KRNLCore.ExecuteAlgorithmAsync("forward_kinematics", jointAngles);
            Console.WriteLine($"   Forward Kinematics: {(kinematicsResult.Success ? "✅" : "❌")} ({kinematicsResult.ExecutionTime.TotalMilliseconds:F1}ms)");

            // Inverse kinematics
            var targetPos = new TargetPosition { X = 0.5, Y = 0.3, Z = 0.0 };
            var invKinResult = await system.KRNLCore.ExecuteAlgorithmAsync("inverse_kinematics", targetPos);
            Console.WriteLine($"   Inverse Kinematics: {(invKinResult.Success ? "✅" : "❌")} ({invKinResult.ExecutionTime.TotalMilliseconds:F1}ms)");

            // AI processing
            var aiRequest = new AIRequest
            {
                Text = "Calculate optimal path for robotic arm movement",
                Context = new System.Collections.Generic.Dictionary<string, object>
                {
                    ["obstacles"] = new object[0],
                    ["constraints"] = new object[0]
                }
            };
            var aiResult = await system.KRNLCore.ExecuteAlgorithmAsync("process_ai_request", aiRequest);
            Console.WriteLine($"   AI Processing: {(aiResult.Success ? "✅" : "❌")} ({aiResult.ExecutionTime.TotalMilliseconds:F1}ms)");

            await Task.Delay(2000);

            // Demo 4: Rhythm performance
            Console.WriteLine("\n4. Rhythm Performance:");
            var rhythmStatus = system.RhythmController.GetRhythmStatus();
            Console.WriteLine($"   Total Rhythm Executions: {rhythmStatus.TotalExecutions}");
            Console.WriteLine($"   System Uptime: {rhythmStatus.Uptime.TotalSeconds:F2}s");
            Console.WriteLine($"   Global Phase: {rhythmStatus.GlobalPhase:F2}");

            foreach (var rhythmId in new[] { "sensing", "actuation", "control", "ai_processing", "monitoring" })
            {
                var metrics = system.RhythmController.GetRhythmMetrics(rhythmId);
                if (metrics != null)
                {
                    Console.WriteLine($"   {rhythmId}: {metrics.ExecutionCount} executions, {metrics.AverageExecutionTime.TotalMilliseconds:F2}ms avg");
                }
            }

            await Task.Delay(2000);

            // Demo 5: Component status
            Console.WriteLine("\n5. Component Status:");
            foreach (var componentStatus in status.ComponentStatuses.Values)
            {
                Console.WriteLine($"   {componentStatus.ComponentId}: {(componentStatus.IsRunning ? "🟢" : "🔴")} Running");
            }

            await Task.Delay(2000);

            // Demo 6: Performance metrics
            Console.WriteLine("\n6. Performance Metrics:");
            var krnlStatus = system.KRNLCore.GetSystemStatus();
            Console.WriteLine($"   Total Algorithm Executions: {krnlStatus.TotalExecutions}");
            Console.WriteLine($"   Memory Usage: {krnlStatus.MemoryUsage / 1024 / 1024:F1} MB");
            Console.WriteLine($"   Thread Count: {krnlStatus.ThreadCount}");

            var performanceMetrics = system.KRNLCore.GetPerformanceMetrics();
            foreach (var kvp in performanceMetrics)
            {
                var componentId = kvp.Key;
                var metrics = kvp.Value;
                Console.WriteLine($"   {componentId}: {metrics.ExecutionCount} executions, {metrics.AverageExecutionTime.TotalMilliseconds:F2}ms avg");
            }

            await Task.Delay(2000);

            // Demo 7: Final system status
            Console.WriteLine("\n7. Final System Status:");
            var finalStatus = system.GetSystemStatus();
            Console.WriteLine($"   System Running: {(finalStatus.IsRunning ? "✅" : "❌")}");
            Console.WriteLine($"   Total Uptime: {finalStatus.Uptime.TotalMinutes:F2} minutes");
            Console.WriteLine($"   Components Active: {finalStatus.ComponentStatuses.Values.Count(c => c.IsRunning)}/{finalStatus.ComponentCount}");
            Console.WriteLine($"   KRNL Algorithms: {finalStatus.KRNLStatus.RegisteredAlgorithms}");
            Console.WriteLine($"   Active Rhythms: {finalStatus.RhythmStatus.ActiveRhythmCount}");

            Console.WriteLine("\n🎉 C# Unified System Demo Complete!");
        }
    }
}
