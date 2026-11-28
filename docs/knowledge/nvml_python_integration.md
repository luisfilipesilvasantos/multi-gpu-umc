# NVML and Python Integration - Knowledge Extraction

**Source:** NVIDIA Management Library (NVML) documentation, Python bindings

## Overview

NVML (NVIDIA Management Library) provides programmatic access to GPU management capabilities. This knowledge base supports UMC v4 GPU detection, monitoring, and diagnostics.

## NVML Core Concepts

### Initialization

```python
import pynvml

# Initialize NVML
pynvml.nvmlInit()

# Check version
version = pynvml.nvmlSystemGetDriverVersion()

# Cleanup on exit
pynvml.nvmlShutdown()
```

### Device Handles

```python
# Get device count
device_count = pynvml.nvmlDeviceGetCount()

# Get device handle by index
for i in range(device_count):
    handle = pynvml.nvmlDeviceGetHandleByIndex(i)
    
    # Query device name
    name = pynvml.nvmlDeviceGetName(handle)
    
    # Query UUID
    uuid = pynvml.nvmlDeviceGetUUID(handle)
```

### Memory Information

```python
# Get detailed memory info
mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)

# Attributes:
# mem_info.total  - Total device memory (bytes)
# mem_info.free   - Free device memory (bytes)
# mem_info.used   - Used device memory (bytes)

def get_vram_stats(device_idx):
    handle = pynvml.nvmlDeviceGetHandleByIndex(device_idx)
    mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
    
    return {
        'total_gb': mem.total / (1024**3),
        'free_gb': mem.free / (1024**3),
        'used_gb': mem.used / (1024**3),
        'utilization_pct': (mem.used / mem.total) * 100
    }
```

### Device Properties

```python
# Get device properties
props = pynvml.nvmlDeviceGetDeviceProperties(handle)

# Key attributes:
# props.name           - GPU name
# props.gpu_clock_rate - Core clock (kHz)
# props.memory Clock   - Memory clock (kHz)
# props.multi_processor_count
# props.memory.total   - Total memory (bytes)
# props.memory.bus_width
# props.memory.device_bus_width
```

## Temperature and Power Monitoring

### Temperature

```python
# Get temperature (in Celsius)
temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)

# Temperature thresholds
max_temp = pynvml.nvmlDeviceGetTemperatureThreshold(handle, pynvml.NVML_TEMPERATURE_THRESHOLD_MAX)
shutdown_temp = pynvml.nvmlDeviceGetTemperatureThreshold(handle, pynvml.NVML_TEMPERATURE_THRESHOLD_SHUTDOWN)
```

### Power

```python
# Get power usage (in milliwatts)
power = pynvml.nvmlDeviceGetPowerUsage(handle)

# Get power management limits
pwr_limit = pynvml.nvmlDeviceGetPowerManagementLimit(handle)

# Get power state
pwr_state = pynvml.nvmlDeviceGetPowerState(handle)
```

## Utilization and Metrics

### GPU Utilization

```python
# Get utilization percentages
util = pynvml.nvmlDeviceGetUtilizationRates(handle)

# util.gpu    - GPU utilization (%)
# util.memory - Memory utilization (%)
# util.compute - Compute utilization (%)
# util.video   - Video decode utilization (%)
```

### Memory Utilization

```python
# Get memoryBar1Utilization for integrated+discrete setups
# (Windows-specific)

# Get dedicated memory utilization
dedicated = pynvml.nvmlDeviceGetMemoryBar1Utilization(handle)
```

### Process Information

```python
# Get processes using GPU
processes = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)

for proc in processes:
    print(f"PID: {proc.pid}, Used Memory: {proc.usedGpuMemory / (1024**3):.2f} GB")
```

### PCIe Information

```python
# Get PCIe information
link = pynvml.nvmlDeviceGetPcieInfo(handle)

# link.linkGenWidth - Generation and width (e.g., "Gen3 x16")
# link.deviceId     - Device ID
# link.vendorId     - Vendor ID
```

## NVLink Support

```python
# Get NVLink status between devices
for i in range(device_count):
    if i != device_idx:
        state = pynvml.nvmlDeviceGetNvLinkState(handle, i)
        if state == pynvml.NVML_NVLINK_STATE_ACTIVE:
            # Get NVLink capacity
            cap = pynvml.nvmlDeviceGetNvLinkCapability(handle, i)
```

## Integration with UMC v4

### Physical VRAM Source

UMC uses NVML as the source of truth for physical VRAM:

```python
# In umc_placement.py - get_physical_vrl() function
def get_physical_vrl(device_idx=None):
    """Get physical VRAM using NVML"""
    if device_idx is None:
        device_idx = torch.cuda.current_device()
    
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_idx)
        mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return mem_info.total / (1024**3)  # Return in GB
    except:
        # Fallback to torch.cuda
        props = torch.cuda.get_device_properties(device_idx)
        return props.total_memory / (1024**3)
```

### Multi-GPU Device Enumeration

```python
def get_gpu_info_list():
    """Get information for all GPUs"""
    devices = []
    
    try:
        device_count = pynvml.nvmlDeviceGetCount()
        
        for i in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            
            name = pynvml.nvmlDeviceGetName(handle)
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            
            devices.append({
                'index': i,
                'name': name,
                'total_vram_gb': mem_info.total / (1024**3),
                'free_vram_gb': mem_info.free / (1024**3),
                'used_vram_gb': mem_info.used / (1024**3),
                'utilization_pct': util.gpu,
                'memory_utilization_pct': util.memory,
                'temperature': temp
            })
    except pynvml.NVMLError as e:
        print(f"NVML error: {e}")
    
    return devices
```

### PYNVML vs torch.cuda.mem_get_info()

| Aspect | torch.cuda.mem_get_info() | pynvml.nvmlDeviceGetMemoryInfo() |
|--------|---------------------------|----------------------------------|
| Scope | Current device only | Any device (with handle) |
| Accuracy | Driver-managed | Hardware-reported |
| Concurrent access | Limited | Full |
| Temperature/Power | No | Yes |
| Process info | No | Yes |
| NVLink info | No | Yes |

**Best Practice for UMC**: Use NVML for physical VRAM queries (more accurate), torch.cuda for device-specific queries during active computation.

## Error Handling

### Common NVML Errors

```python
try:
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
except pynvml.NVMLError as e:
    if e.value == pynvml.NVML_ERROR_INVALID_DEVICE:
        print("Device not found")
    elif e.value == pynvml.NVML_ERROR_NOT_LICENSED:
        print("License required")
    elif e.value == pynvml.NVML_ERROR_DRIVER_NOT_LOADED:
        print("Driver not loaded")
    elif e.value == pynvml.NVML_ERROR_UNKNOWN:
        print("Unknown error")
```

### Graceful Degradation

```python
def safe_get_physical_vram(device_idx):
    """Safely get VRAM with fallbacks"""
    
    # Try NVML first
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_idx)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return mem.total / (1024**3)
    except:
        pass
    
    # Fallback to torch.cuda
    try:
        props = torch.cuda.get_device_properties(device_idx)
        return props.total_memory / (1024**3)
    except:
        pass
    
    # Final fallback
    return 0.0
```

## Diagnostic Tool Implementation

```python
class UMC_GPU_DIAGNOSTIC:
    """Diagnostic utilities for UMC v4 GPU placement"""
    
    def __init__(self):
        self.nvml_initialized = False
        self._init_nvml()
    
    def _init_nvml(self):
        try:
            pynvml.nvmlInit()
            self.nvml_initialized = True
        except:
            self.nvml_initialized = False
    
    def get_device_discrepancy_report(self):
        """Compare virtual VRAM vs physical VRAM per device"""
        report = {}
        
        for device_idx in range(torch.cuda.device_count()):
            # Virtual VRAM (from UMC budgets)
            virtual_budget = self._get_uma_budget(device_idx)
            
            # Physical VRAM (from NVML)
            if self.nvml_initialized:
                handle = pynvml.nvmlDeviceGetHandleByIndex(device_idx)
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                physical_used = mem_info.used / (1024**3)
                physical_total = mem_info.total / (1024**3)
            else:
                props = torch.cuda.get_device_properties(device_idx)
                physical_total = props.total_memory / (1024**3)
                physical_used = physical_total - (torch.cuda.mem_get_info(device_idx)[0] / (1024**3))
            
            report[device_idx] = {
                'virtual_budget': virtual_budget,
                'physical_total': physical_total,
                'physical_used': physical_used,
                'virtual_used_estimate': self._estimate_virtual_used(device_idx),
                'discrepancy': virtual_budget - physical_total
            }
        
        return report
    
    def _get_uma_budget(self, device_idx):
        """Get UMA-based budget for device"""
        # This would integrate with UMC's budget tracking
        pass
    
    def _estimate_virtual_used(self, device_idx):
        """Estimate virtual memory used on device"""
        # Track allocations made through UMC
        pass
```

## Key Takeaways for UMC v4

1. **NVML provides authoritative physical VRAM data** - essential for diagnostics
2. **Always handle NVML initialization errors** - not all systems have NVML
3. **Use fallback chain**: NVML → torch.cuda → hardcoded defaults
4. **Device handles are stable** - cache them after initial lookup
5. **Memory info queries are fast** - can be called frequently in diagnostics
6. **Process tracking enables** detailed memory attribution for eviction decisions
7. **Temperature monitoring** helps detect thermal throttling that affects performance

## Implementation Notes

### Installation

```bash
pip install pynvml
```

### Windows-Specific Considerations

- NVML requires NVIDIA driver 410+ 
- Some metrics may differ from Linux
- Power management may be restricted by Windows policies

### Integration Pattern

```python
# At module load time in umc_placement.py
try:
    import pynvml
    pynvml.nvmlInit()
    NVMl_AVAILABLE = True
except:
    NVMl_AVAILABLE = False

# In diagnostic code:
if NVMl_AVAILABLE:
    # Use NVML for physical VRAM
else:
    # Use torch.cuda as fallback
```