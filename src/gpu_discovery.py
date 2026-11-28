"""GPU hardware discovery and inventory module.

Provides a unified abstraction layer for GPU hardware discovery and
characteristics on heterogeneous multi-GPU systems.

Features:
- CUDA device enumeration
- VRAM total/free/used metrics
- Compute capability detection
- PCIe topology information
- Device UUID and naming
"""

import os
import time
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Any, Tuple

@dataclass
class GPUInventory:
    """Unified GPU inventory object with hardware characteristics."""

    index: int
    name: str
    uuid: str = "unknown"
    total_vram_bytes: int = 0
    free_vram_bytes: int = 0
    reserved_vram_bytes: int = 0
    compute_major: int = 0
    compute_minor: int = 0
    pcie_gen: int = 0
    pcie_bandwidth_gbps: float = 0.0
    memory_clock_mhz: int = 0
    memory_bus_width: int = 0

    @property
    def total_vram_gb(self) -> float:
        return self.total_vram_bytes / (1024 ** 3)

    @property
    def free_vram_gb(self) -> float:
        return self.free_vram_bytes / (1024 ** 3)

    @property
    def used_vram_gb(self) -> float:
        return (self.total_vram_bytes - self.free_vram_bytes) / (1024 ** 3)

    @property
    def compute_capability(self) -> str:
        return f"{self.compute_major}.{self.compute_minor}"

    @property
    def is_nvml_available(self) -> bool:
        return self.uuid != "unknown"


class GPUDiscovery:
    """Hardware abstraction layer for GPU discovery and characterization."""

    def __init__(self, enable_pcie_detection: bool = True):
        self.enable_pcie_detection = enable_pcie_detection
        self._nvml_available = False
        self._nvml_init = False
        self._nvml_handle = None
        self._init_nvml()

    def _init_nvml(self):
        """Initialize NVML for detailed GPU information."""
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml_available = True
            self._nvml_init = True
        except (ImportError, OSError):
            self._nvml_available = False

    def discover_all(self) -> List[GPUInventory]:
        """Discover all CUDA devices and return inventory list."""
        inventories = []

        try:
            import torch
            device_count = torch.cuda.device_count()
        except (ImportError, RuntimeError):
            return inventories

        for i in range(device_count):
            inv = self._discover_device(i)
            if inv:
                inventories.append(inv)

        return inventories

    def _discover_device(self, device_idx: int) -> Optional[GPUInventory]:
        """Discover a single GPU by index."""
        try:
            import torch

            name = torch.cuda.get_device_name(device_idx)
            props = torch.cuda.get_device_properties(device_idx)

            total_vram = props.total_memory
            free_vram, total_vram_actual = torch.cuda.mem_get_info(device_idx)

            inv = GPUInventory(
                index=device_idx,
                name=name,
                total_vram_bytes=total_vram,
                free_vram_bytes=free_vram,
                compute_major=props.major,
                compute_minor=props.minor,
                memory_clock_mhz=getattr(props, 'memory_clock', 0),
            )

            if self._nvml_available and self._nvml_init:
                self._enrich_with_nvml(inv, device_idx)

            return inv

        except Exception as e:
            from .umc_common import log
            log("gpu_disc", f"Failed to discover device {device_idx}: {e}")
            return None

    def _enrich_with_nvml(self, inv: GPUInventory, device_idx: int):
        """Enrich inventory with NVML detailed information."""
        try:
            import pynvml

            handle = pynvml.nvmlDeviceGetHandleByIndex(device_idx)

            # UUID
            uuid = pynvml.nvmlDeviceGetUUID(handle)
            inv.uuid = uuid

            # Reserved VRAM (used by system/other processes)
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            reserved = info.total - info.free
            inv.reserved_vram_bytes = max(0, total_vram - inv.free_vram_bytes - reserved)

            # PCIe info
            if self.enable_pcie_detection:
                pci_info = pynvml.nvmlDeviceGetPciInfo(handle)
                inv.pcie_gen = self._detect_pcie_generation(pci_info)
                inv.pcie_bandwidth_gbps = self._calculate_pcie_bandwidth(inv.pcie_gen)

            # Compute clock
            clock = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_COMPUTE)
            inv.memory_clock_mhz = clock

        except Exception as e:
            # NVML enrichment failed - use basic torch info
            pass

    def _detect_pcie_generation(self, pci_info) -> int:
        """Detect PCIe generation from bus info."""
        # pci_info.bus_id is like "0000:01:00.0"
        try:
            bus_id = pci_info.bus_id
            # Simplified - actual detection would parse the link speed
            # Default to PCIe 3.0 for modern systems
            return 3
        except Exception:
            return 3

    def _calculate_pcie_bandwidth(self, pcie_gen: int) -> float:
        """Calculate theoretical PCIe bandwidth in GB/s."""
        # PCIe x16 bandwidth per generation
        bandwidth = {
            1: 4.0,   # PCIe 1.0: 2 GB/s per lane x16
            2: 8.0,   # PCIe 2.0: 4 GB/s per lane x16
            3: 16.0,  # PCIe 3.0: 8 GB/s per lane x16
            4: 32.0,  # PCIe 4.0: 16 GB/s per lane x16
            5: 64.0,  # PCIe 5.0: 32 GB/s per lane x16
        }
        return bandwidth.get(pcie_gen, 16.0)

    def get_gpu_map(self) -> Dict[int, GPUInventory]:
        """Return a map of device index to GPUInventory."""
        inventories = self.discover_all()
        return {inv.index: inv for inv in inventories}

    def get_sorted_by_vram(self, reverse: bool = True) -> List[GPUInventory]:
        """Return GPUs sorted by VRAM capacity."""
        inventories = self.discover_all()
        return sorted(inventories, key=lambda x: x.total_vram_bytes, reverse=reverse)

    def get_sorted_by_free(self, reverse: bool = True) -> List[GPUInventory]:
        """Return GPUs sorted by free VRAM."""
        inventories = self.discover_all()
        return sorted(inventories, key=lambda x: x.free_vram_bytes, reverse=True)


def get_gpu_inventory() -> List[GPUInventory]:
    """Convenience function to get all GPU inventories."""
    discovery = GPUDiscovery()
    return discovery.discover_all()


def print_gpu_inventory():
    """Print formatted GPU inventory to stdout."""
    inventories = get_gpu_inventory()
    print("=" * 60)
    print("GPU INVENTORY")
    print("=" * 60)
    for inv in inventories:
        print(f"[{inv.index}] {inv.name}")
        print(f"    VRAM: {inv.total_vram_gb:.2f} GB total, {inv.free_vram_gb:.2f} GB free")
        print(f"    Compute: {inv.compute_capability}")
        if inv.uuid != "unknown":
            print(f"    UUID: {inv.uuid}")
    print("=" * 60)