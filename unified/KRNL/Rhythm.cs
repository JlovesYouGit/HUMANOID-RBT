using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using System.Diagnostics;
using System.Linq;

namespace RoboticSystem.KRNL
{
    /// <summary>
    /// C# Registry Algorithm Rhythm - Coordinated execution system
    /// </summary>
    public class RegistryAlgorithmRhythm
    {
        #region Private Fields
        private readonly KRNLCore _krnlCore;
        private readonly Dictionary<string, RhythmPattern> _rhythmPatterns;
        private readonly Dictionary<string, ActiveRhythm> _activeRhythms;
        private readonly ReaderWriterLockSlim _rhythmLock;
        private readonly CancellationTokenSource _cancellationTokenSource;
        private readonly Task _rhythmSchedulerTask;
        private readonly Stopwatch _rhythmStopwatch;
        private readonly Dictionary<string, RhythmMetrics> _rhythmMetrics;
        
        private bool _isRunning;
        private double _globalPhase;
        #endregion

        #region Properties
        public bool IsRunning => _isRunning;
        public double GlobalPhase => _globalPhase;
        public int ActiveRhythmCount => _activeRhythms.Count;
        public IReadOnlyDictionary<string, RhythmPattern> RhythmPatterns => _rhythmPatterns;
        public IReadOnlyDictionary<string, ActiveRhythm> ActiveRhythms => _activeRhythms;
        #endregion

        #region Constructor
        public RegistryAlgorithmRhythm(KRNLCore krnlCore)
        {
            _krnlCore = krnlCore ?? throw new ArgumentNullException(nameof(krnlCore));
            _rhythmPatterns = new Dictionary<string, RhythmPattern>();
            _activeRhythms = new Dictionary<string, ActiveRhythm>();
            _rhythmLock = new ReaderWriterLockSlim();
            _cancellationTokenSource = new CancellationTokenSource();
            _rhythmStopwatch = Stopwatch.StartNew();
            _rhythmMetrics = new Dictionary<string, RhythmMetrics>();
            _isRunning = false;
            _globalPhase = 0.0;

            InitializeDefaultRhythms();
            _rhythmSchedulerTask = Task.Run(RhythmSchedulerLoop, _cancellationTokenSource.Token);
        }
        #endregion

        #region Public Methods
        /// <summary>
        /// Start the rhythm system
        /// </summary>
        public async Task<bool> StartAsync()
        {
            if (_isRunning)
                return true;

            try
            {
                _isRunning = true;
                _rhythmStopwatch.Restart();
                
                LogEvent("Registry Algorithm Rhythm started");
                return true;
            }
            catch (Exception ex)
            {
                LogEvent($"Rhythm start failed: {ex.Message}");
                return false;
            }
        }

        /// <summary>
        /// Stop the rhythm system
        /// </summary>
        public async Task<bool> StopAsync()
        {
            if (!_isRunning)
                return true;

            try
            {
                _isRunning = false;
                _cancellationTokenSource.Cancel();
                
                // Wait for scheduler task to complete
                await _rhythmSchedulerTask;
                
                // Clear active rhythms
                _rhythmLock.EnterWriteLock();
                try
                {
                    _activeRhythms.Clear();
                }
                finally
                {
                    _rhythmLock.ExitWriteLock();
                }
                
                LogEvent("Registry Algorithm Rhythm stopped");
                return true;
            }
            catch (Exception ex)
            {
                LogEvent($"Rhythm stop failed: {ex.Message}");
                return false;
            }
        }

        /// <summary>
        /// Register a rhythm pattern
        /// </summary>
        public bool RegisterRhythmPattern(string rhythmId, RhythmPattern pattern)
        {
            if (string.IsNullOrEmpty(rhythmId) || pattern == null)
                return false;

            _rhythmLock.EnterWriteLock();
            try
            {
                if (_rhythmPatterns.ContainsKey(rhythmId))
                {
                    LogEvent($"Rhythm pattern {rhythmId} already registered");
                    return false;
                }

                _rhythmPatterns[rhythmId] = pattern;
                
                // Initialize metrics
                _rhythmMetrics[rhythmId] = new RhythmMetrics
                {
                    RhythmId = rhythmId,
                    StartTime = DateTime.UtcNow
                };

                LogEvent($"Rhythm pattern {rhythmId} registered");
                return true;
            }
            catch (Exception ex)
            {
                LogEvent($"Rhythm pattern registration failed: {ex.Message}");
                return false;
            }
            finally
            {
                _rhythmLock.ExitWriteLock();
            }
        }

        /// <summary>
        /// Start a rhythm for specific components
        /// </summary>
        public bool StartRhythm(string rhythmId, List<string> componentIds)
        {
            if (string.IsNullOrEmpty(rhythmId) || componentIds == null || componentIds.Count == 0)
                return false;

            _rhythmLock.EnterWriteLock();
            try
            {
                if (!_rhythmPatterns.TryGetValue(rhythmId, out var pattern))
                {
                    LogEvent($"Rhythm pattern {rhythmId} not found");
                    return false;
                }

                if (_activeRhythms.ContainsKey(rhythmId))
                {
                    LogEvent($"Rhythm {rhythmId} already active");
                    return false;
                }

                var activeRhythm = new ActiveRhythm
                {
                    RhythmId = rhythmId,
                    Pattern = pattern,
                    ComponentIds = componentIds,
                    LastExecution = _rhythmStopwatch.Elapsed.TotalSeconds,
                    ExecutionCount = 0,
                    PhaseOffset = pattern.PhaseOffset,
                    IsActive = true
                };

                _activeRhythms[rhythmId] = activeRhythm;
                
                LogEvent($"Rhythm {rhythmId} started for {componentIds.Count} components");
                return true;
            }
            catch (Exception ex)
            {
                LogEvent($"Rhythm start failed: {ex.Message}");
                return false;
            }
            finally
            {
                _rhythmLock.ExitWriteLock();
            }
        }

        /// <summary>
        /// Stop a rhythm
        /// </summary>
        public bool StopRhythm(string rhythmId)
        {
            if (string.IsNullOrEmpty(rhythmId))
                return false;

            _rhythmLock.EnterWriteLock();
            try
            {
                if (_activeRhythms.Remove(rhythmId))
                {
                    LogEvent($"Rhythm {rhythmId} stopped");
                    return true;
                }

                LogEvent($"Rhythm {rhythmId} not active");
                return false;
            }
            catch (Exception ex)
            {
                LogEvent($"Rhythm stop failed: {ex.Message}");
                return false;
            }
            finally
            {
                _rhythmLock.ExitWriteLock();
            }
        }

        /// <summary>
        /// Get rhythm status
        /// </summary>
        public RhythmSystemStatus GetRhythmStatus()
        {
            _rhythmLock.EnterReadLock();
            try
            {
                return new RhythmSystemStatus
                {
                    IsRunning = _isRunning,
                    GlobalPhase = _globalPhase,
                    ActiveRhythmCount = _activeRhythms.Count,
                    RegisteredRhythmCount = _rhythmPatterns.Count,
                    TotalExecutions = _activeRhythms.Values.Sum(r => r.ExecutionCount),
                    Uptime = _rhythmStopwatch.Elapsed,
                    RhythmMetrics = new Dictionary<string, RhythmMetrics>(_rhythmMetrics)
                };
            }
            finally
            {
                _rhythmLock.ExitReadLock();
            }
        }

        /// <summary>
        /// Get rhythm metrics
        /// </summary>
        public RhythmMetrics GetRhythmMetrics(string rhythmId)
        {
            _rhythmLock.EnterReadLock();
            try
            {
                return _rhythmMetrics.TryGetValue(rhythmId, out var metrics) ? metrics : null;
            }
            finally
            {
                _rhythmLock.ExitReadLock();
            }
        }

        /// <summary>
        /// Execute algorithm in rhythm context
        /// </summary>
        public async Task<AlgorithmResult<T>> ExecuteAlgorithmInRhythmAsync<T>(string rhythmId, string algorithmId, T input)
        {
            var result = new AlgorithmResult<T>
            {
                AlgorithmId = algorithmId,
                RhythmId = rhythmId,
                StartTime = DateTime.UtcNow,
                Success = false
            };

            if (!_isRunning)
            {
                result.ErrorMessage = "Rhythm system not running";
                result.EndTime = DateTime.UtcNow;
                return result;
            }

            _rhythmLock.EnterReadLock();
            try
            {
                if (!_activeRhythms.TryGetValue(rhythmId, out var activeRhythm))
                {
                    result.ErrorMessage = $"Rhythm {rhythmId} not active";
                    result.EndTime = DateTime.UtcNow;
                    return result;
                }

                // Execute algorithm with rhythm context
                var algorithmResult = await _krnlCore.ExecuteAlgorithmAsync(algorithmId, input);
                
                result.Success = algorithmResult.Success;
                result.Result = algorithmResult.Result;
                result.ExecutionTime = algorithmResult.ExecutionTime;
                
                if (result.Success)
                {
                    activeRhythm.ExecutionCount++;
                    UpdateRhythmMetrics(rhythmId, result.ExecutionTime);
                }
            }
            catch (Exception ex)
            {
                result.Success = false;
                result.ErrorMessage = ex.Message;
                LogEvent($"Rhythm algorithm execution failed: {ex.Message}");
            }
            finally
            {
                _rhythmLock.ExitReadLock();
                result.EndTime = DateTime.UtcNow;
            }

            return result;
        }
        #endregion

        #region Private Methods
        private void InitializeDefaultRhythms()
        {
            // Sensing rhythm - 100Hz
            RegisterRhythmPattern("sensing", new RhythmPattern
            {
                Frequency = 100.0,
                PhaseOffset = 0.0,
                Duration = TimeSpan.FromMilliseconds(10),
                Priority = 1,
                Description = "High-frequency sensor data processing"
            });

            // Actuation rhythm - 50Hz
            RegisterRhythmPattern("actuation", new RhythmPattern
            {
                Frequency = 50.0,
                PhaseOffset = 0.005,
                Duration = TimeSpan.FromMilliseconds(20),
                Priority = 2,
                Description = "Actuation control loops"
            });

            // Control rhythm - 25Hz
            RegisterRhythmPattern("control", new RhythmPattern
            {
                Frequency = 25.0,
                PhaseOffset = 0.01,
                Duration = TimeSpan.FromMilliseconds(40),
                Priority = 3,
                Description = "Control system updates"
            });

            // AI processing rhythm - 10Hz
            RegisterRhythmPattern("ai_processing", new RhythmPattern
            {
                Frequency = 10.0,
                PhaseOffset = 0.02,
                Duration = TimeSpan.FromMilliseconds(100),
                Priority = 4,
                Description = "AI decision making"
            });

            // Monitoring rhythm - 1Hz
            RegisterRhythmPattern("monitoring", new RhythmPattern
            {
                Frequency = 1.0,
                PhaseOffset = 0.0,
                Duration = TimeSpan.FromSeconds(1),
                Priority = 5,
                Description = "System monitoring"
            });
        }

        private async Task RhythmSchedulerLoop()
        {
            var lastGlobalPhaseUpdate = DateTime.UtcNow;
            const double phaseUpdateInterval = 0.001; // 1ms

            while (!_cancellationTokenSource.Token.IsCancellationRequested)
            {
                try
                {
                    var currentTime = _rhythmStopwatch.Elapsed.TotalSeconds;
                    
                    // Update global phase
                    if ((currentTime - lastGlobalPhaseUpdate.TotalSeconds) >= phaseUpdateInterval)
                    {
                        _globalPhase = (currentTime * 2 * Math.PI) % (2 * Math.PI);
                        lastGlobalPhaseUpdate = DateTime.UtcNow;
                    }

                    // Execute active rhythms
                    await ExecuteActiveRhythms(currentTime);

                    // Small delay for precision
                    await Task.Delay(1, _cancellationTokenSource.Token);
                }
                catch (OperationCanceledException)
                {
                    break;
                }
                catch (Exception ex)
                {
                    LogEvent($"Rhythm scheduler error: {ex.Message}");
                    await Task.Delay(10, _cancellationTokenSource.Token);
                }
            }
        }

        private async Task ExecuteActiveRhythms(double currentTime)
        {
            _rhythmLock.EnterReadLock();
            try
            {
                var rhythmsToExecute = new List<(string rhythmId, ActiveRhythm rhythm)>();

                foreach (var kvp in _activeRhythms)
                {
                    var rhythmId = kvp.Key;
                    var activeRhythm = kvp.Value;

                    if (!activeRhythm.IsActive)
                        continue;

                    // Calculate next execution time
                    var period = 1.0 / activeRhythm.Pattern.Frequency;
                    var phaseAdjustedTime = currentTime + activeRhythm.PhaseOffset;
                    var nextExecution = activeRhythm.LastExecution + period;

                    if (phaseAdjustedTime >= nextExecution)
                    {
                        rhythmsToExecute.Add((rhythmId, activeRhythm));
                    }
                }

                // Execute rhythms in parallel
                var executionTasks = rhythmsToExecute.Select(async item =>
                {
                    var (rhythmId, activeRhythm) = item;
                    await ExecuteRhythm(rhythmId, activeRhythm);
                });

                await Task.WhenAll(executionTasks);
            }
            finally
            {
                _rhythmLock.ExitReadLock();
            }
        }

        private async Task ExecuteRhythm(string rhythmId, ActiveRhythm activeRhythm)
        {
            try
            {
                using var rhythmStopwatch = Stopwatch.StartNew();
                
                // Execute rhythm for each component
                var componentTasks = activeRhythm.ComponentIds.Select(async componentId =>
                {
                    await ExecuteComponentRhythm(componentId, activeRhythm.Pattern);
                });

                await Task.WhenAll(componentTasks);
                
                rhythmStopwatch.Stop();
                
                // Update rhythm state
                activeRhythm.LastExecution = _rhythmStopwatch.Elapsed.TotalSeconds;
                activeRhythm.ExecutionCount++;
                activeRhythm.LastExecutionTime = rhythmStopwatch.Elapsed;
                
                UpdateRhythmMetrics(rhythmId, rhythmStopwatch.Elapsed);
            }
            catch (Exception ex)
            {
                LogEvent($"Rhythm {rhythmId} execution error: {ex.Message}");
            }
        }

        private async Task ExecuteComponentRhythm(string componentId, RhythmPattern pattern)
        {
            try
            {
                // Get component from KRNL core
                var component = _krnlCore.GetComponent<object>(componentId);
                if (component == null)
                {
                    LogEvent($"Component {componentId} not found for rhythm execution");
                    return;
                }

                // Execute rhythm action based on component type
                if (component is IRhythmExecutor rhythmExecutor)
                {
                    await rhythmExecutor.ExecuteRhythmAsync(pattern);
                }
                else if (component.GetType().GetMethod("ExecuteRhythm") != null)
                {
                    // Use reflection for components without interface
                    var method = component.GetType().GetMethod("ExecuteRhythm");
                    method?.Invoke(component, new object[] { pattern });
                }
                else if (component.GetType().GetMethod("Update") != null)
                {
                    // Fallback to Update method
                    var method = component.GetType().GetMethod("Update");
                    method?.Invoke(component, null);
                }
            }
            catch (Exception ex)
            {
                LogEvent($"Component {componentId} rhythm execution error: {ex.Message}");
            }
        }

        private void UpdateRhythmMetrics(string rhythmId, TimeSpan executionTime)
        {
            if (_rhythmMetrics.TryGetValue(rhythmId, out var metrics))
            {
                metrics.ExecutionCount++;
                metrics.TotalExecutionTime = metrics.TotalExecutionTime.Add(executionTime);
                metrics.AverageExecutionTime = TimeSpan.FromTicks(
                    metrics.TotalExecutionTime.Ticks / metrics.ExecutionCount);
                
                if (executionTime < metrics.MinExecutionTime || metrics.MinExecutionTime == TimeSpan.Zero)
                    metrics.MinExecutionTime = executionTime;
                
                if (executionTime > metrics.MaxExecutionTime)
                    metrics.MaxExecutionTime = executionTime;
                
                metrics.LastUpdateTime = DateTime.UtcNow;
            }
        }

        private void LogEvent(string message)
        {
            Console.WriteLine($"[RHYTHM] {DateTime.UtcNow:yyyy-MM-dd HH:mm:ss.fff} - {message}");
        }
        #endregion

        #region IDisposable
        public void Dispose()
        {
            Dispose(true);
            GC.SuppressFinalize(this);
        }

        protected virtual void Dispose(bool disposing)
        {
            if (disposing)
            {
                _cancellationTokenSource?.Cancel();
                _cancellationTokenSource?.Dispose();
                _rhythmLock?.Dispose();
            }
        }
        #endregion
    }

    #region Data Structures
    public class RhythmPattern
    {
        public double Frequency { get; set; }                // Hz
        public double PhaseOffset { get; set; }              // Seconds
        public TimeSpan Duration { get; set; }               // Execution duration
        public int Priority { get; set; }                   // Execution priority
        public string Description { get; set; }
        public Dictionary<string, object> Parameters { get; set; } = new Dictionary<string, object>();
    }

    public class ActiveRhythm
    {
        public string RhythmId { get; set; }
        public RhythmPattern Pattern { get; set; }
        public List<string> ComponentIds { get; set; }
        public double LastExecution { get; set; }
        public TimeSpan LastExecutionTime { get; set; }
        public long ExecutionCount { get; set; }
        public double PhaseOffset { get; set; }
        public bool IsActive { get; set; }
    }

    public class RhythmMetrics
    {
        public string RhythmId { get; set; }
        public DateTime StartTime { get; set; }
        public DateTime LastUpdateTime { get; set; }
        public long ExecutionCount { get; set; }
        public TimeSpan TotalExecutionTime { get; set; }
        public TimeSpan AverageExecutionTime { get; set; }
        public TimeSpan MinExecutionTime { get; set; }
        public TimeSpan MaxExecutionTime { get; set; }
        public double ActualFrequency { get; set; }
        public double PhaseAccuracy { get; set; }
    }

    public class RhythmSystemStatus
    {
        public bool IsRunning { get; set; }
        public double GlobalPhase { get; set; }
        public int ActiveRhythmCount { get; set; }
        public int RegisteredRhythmCount { get; set; }
        public long TotalExecutions { get; set; }
        public TimeSpan Uptime { get; set; }
        public Dictionary<string, RhythmMetrics> RhythmMetrics { get; set; }
    }

    public class AlgorithmResult<T>
    {
        public string AlgorithmId { get; set; }
        public string RhythmId { get; set; }
        public DateTime StartTime { get; set; }
        public DateTime EndTime { get; set; }
        public TimeSpan ExecutionTime { get; set; }
        public bool Success { get; set; }
        public object Result { get; set; }
        public string ErrorMessage { get; set; }
    }

    public interface IRhythmExecutor
    {
        Task ExecuteRhythmAsync(RhythmPattern pattern);
    }
    #endregion
}
