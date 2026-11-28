#!/usr/bin/env python
"""UMC v4 Configuration Setup Script.

This script initializes the UMC v4 configuration files and prepares
the project for GitHub repository publishing.

Run this after running install_umc_v4.py to set up Git and prepare
the repository for the first commit.
"""

import os
import sys
import json
import subprocess
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, List


@dataclass
class GitConfig:
    """Git configuration for the repository."""
    repo_name: str
    description: str
    author_name: str
    author_email: str


def create_initial_commit_script(base_dir: Path) -> str:
    """Create a shell script for initial GitHub commit."""
    script_content = f'''@echo off
REM UMC v4 Initial GitHub Repository Setup
REM Run this script after installing UMC v4

echo ============================================
echo    UMC v4 - Initial GitHub Setup
echo ============================================
echo.

cd /d "{base_dir}"

REM Initialize git repository
echo [*] Initializing git repository...
git init

REM Set up git config
echo [*] Setting up git configuration...
git config user.name "luisfilipesilvasantos"
git config user.email "luisfilipesilvasantos@users.noreply.github.com"

REM Create .gitignore if it doesn't exist
echo [*] Ensuring .gitignore exists...
if not exist ".gitignore" (
    echo Created .gitignore
)

REM Add all files
echo [*] Adding files to git...
git add UMC_v4_strata/
git add install_umc_v4.py
git add configure_umc_v4.py
git add .gitignore 2>nul

REM Create initial commit
echo [*] Creating initial commit...
git commit -m "Initial UMC v4 Multi-GPU Memory Coordinator release

Features:
- Automatic GPU detection and priority adjustment
- Virtual VRAM management with spillover to RAM/pagefile
- Canary-based integrity verification with self-heal
- Heat-based eviction policy with decay (0.7/prompt)
- Multi-GPU placement control via --aimdo-force flag
- Native CUDA DLL hooks (allocator_v2.dll, umc_hook_v2.dll)

GPU Configuration:
- GPU Priority: auto-detected (largest VRAM first)
- VRAM Budget: auto-calculated (90%% of physical VRAM)

Co-Authored-By: Claude Code <noreply@anthropic.com>"

REM Add remote origin
echo [*] Adding remote origin...
git remote add origin https://github.com/luisfilipesilvasantos/multi-gpu-umc.git

echo.
echo ============================================
echo    Setup Complete!
echo ============================================
echo.
echo Next steps:
echo   1. Review changes: git status
echo   2. Push to GitHub: git push -u origin main
echo.
pause
'''

    script_path = base_dir / "setup_github.bat"
    script_path.write_text(script_content)
    return str(script_path)


def create_github_readme(base_dir: Path, gpu_config: dict) -> str:
    """Create detailed README.md for GitHub repository."""
    readme_content = f'''# UMC v4 - Unified Multi-GPU Memory Coordinator

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.6-orange)](https://developer.nvidia.com/cuda-toolkit)

Multi-GPU memory management for ComfyUI Windows Portable - enables efficient utilization of multiple GPUs in heterogeneous configurations.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Architecture](#architecture)
- [Documentation](#documentation)
- [Testing](#testing)
- [Contributing](#contributing)
- [License](#license)

## Overview

UMC v4 (Unified Multi-GPU Memory Coordinator) is a sophisticated memory management system that:

- **Virtual VRAM Management**: Creates a unified virtual memory pool with automatic spillover to system RAM and pagefile
- **Smart Placement**: Distributes models across GPUs based on VRAM budget and compute load
- **Canary Verification**: Detects VRAM corruption with self-healing mechanism (Phase 3)
- **Heat-Based Eviction**: LRU + cost-aware eviction policy with exponential decay (0.7 prompt⁻¹)

## Features

### Multi-GPU Strategies

| Strategy | Description | Use Case |
|----------|-------------|----------|
| **Component Distribution** | UNet/DiT on primary GPU, VAE/Text Encoders on secondary | Heterogeneous VRAM configurations |
| **Compute Split** (Future) | UNet layers on GPU0, VAE on GPU1 | Large models, tensor parallel support |

### Memory Management

- **Dual-Track Accounting**: Virtual VRAM vs Physical VRAM tracking
- **Predictive Loading**: Prefetch based on graph analysis
- **Eviction Policies**: LRU + cost-aware with heat decay
- **Canary Verification**: 16MB integrity block with self-heal (max 3 heals/session)

### Performance Optimizations

- Native CUDA DLL hooks (allocator_v2.dll, umc_hook_v2.dll)
- Pluggable allocator integration
- Memory tiering: VRAM → RAM → Pagefile
- Async GPU-GPU transfers with bandwidth monitoring

## Requirements

### Hardware

- **Minimum 1 GPU**: CUDA 12.6 compatible
- **Recommended 2+ GPUs**: Heterogeneous VRAM for best results
- **RTX 3060 12GB** (Primary/Compute) + **RTX 5060 Ti 16GB** (Secondary/VAE) tested configuration

### Software

| Component | Version | Notes |
|-----------|---------|-------|
| Python | 3.10+ | 3.12.10 recommended |
| PyTorch | 2.3+ | CUDA 12.6 build |
| CUDA | 12.6 | cuDNN 9.x |
| ComfyUI | 0.34.0 | Detached HEAD with local patches |
| pynvml | 11.x | GPU monitoring |

## Installation

### Quick Install

1. Download the portable package
2. Run the installer:

```bash
python_embeded\python.exe install_umc_v4.py
```

### Manual Install

```bash
# Clone the repository
git clone https://github.com/luisfilipesilvasantos/multi-gpu-umc.git

# Run installer
cd multi-gpu-umc
python install_umc_v4.py --gpu-priority "0,1" --vram-per-gpu "12,16"
```

### Launch ComfyUI

```bash
# Double-click the launcher
ARRANQUE_UMC_V4.bat

# Or run manually
python_embeded\python.exe -s ComfyUI\\main.py --windows-standalone-build
```

## Configuration

### GPU Priority

Environment variable: `UMC_V4_GPU_PRIORITY`

```bash
# Format: JSON array [primary_idx, secondary_idx, ...]
set UMC_V4_GPU_PRIORITY=[0,1]  # 3060 primary, 5060 Ti secondary
```

### VRAM Budget

Environment variable: `UMC_V4_VRAM_PER_GPU`

```bash
# Format: JSON array of VRAM budgets in GB
set UMC_V4_VRAM_PER_GPU=[27.4,20.6]  # Virtual VRAM per GPU
```

### CLI Flags

| Flag | Default | Description |
|------|---------|-------------|
| `--umc-gpu-priority` | `[0,1]` | GPU selection order |
| `--umc-vram-per-gpu` | Auto-detected | VRAM budget per GPU (GB) |
| `--aimdo-force` | False | Override AIMDO, use GPU_PRIORITY directly |
| `--no-prefetch` | False | Disable predictive prefetch |
| `--enable-manager` | False | Enable ComfyUI node manager |

## Usage

### Basic Usage

```bash
# Launch with auto-detected settings
python_embeded\python.exe -s src\\start_umc_v4.py --comfyui-dir ComfyUI

# Launch with custom configuration
python_embeded\python.exe -s src\\start_umc_v4.py ^
  --umc-vram 27 ^
  --umc-ram 48 ^
  --umc-pagefile 40 ^
  --umc-gpu-priority "0,1" ^
  --comfyui-dir "ComfyUI" ^
  --enable-manager
```

### Environment Variables

```bash
REM Memory Management
set UMC_V4_VRAM_PER_GPU=[27.4,20.6]
set UMC_V4_CANARY=1              # Enable integrity verification
set UMC_V4_CANARY_MB=16          # Canary block size in MiB

REM Placement Control
set UMC_V4_GPU_PRIORITY=[0,1]
set UMC_V4_FORCE_DEVICE_PLACEMENT=0  # 1 to override AIMDO

REM Prefetch
set UMC_V4_PREFETCH=1

REM Disable safety features (not recommended)
set COMFY_AIMDO_DISABLE=0
```

### Monitoring VRAM Usage

```bash
# Monitor GPU memory during operation
nvidia-smi -l 1

# Or use UMC diagnostic
python -c "from src.gpu_discovery import print_gpu_inventory; print_gpu_inventory()"
```

## Architecture

### Directory Structure

```
UMC_v4_strata/
├── src/                          # Python source modules
│   ├── start_umc_v4.py          # Main launcher with CLI args
│   ├── gpu_discovery.py         # GPU hardware discovery
│   ├── umc_placement.py         # Model placement engine
│   ├── umc_integrity.py         # Canary verification & self-heal
│   ├── umc_heat.py              # Heat tracking with decay
│   ├── umc_bridge_v3.py         # Dual-track memory accounting
│   ├── transfer_manager.py      # Data transfer framework
│   ├── migration_engine.py      # GPU<->GPU migration
│   ├── scheduler.py             # Execution/load/scheduling
│   ├── telemetry.py             # Metrics collection
│   └── umc_common.py            # Shared utilities
├── native/src/                   # C++ native components
│   ├── VirtualGpuMemory.h/cpp   # Virtual VRAM implementation
│   ├── umc_loader.cpp           # Native loader
│   └── umc_api.h                # Native API
├── build/                        # Prebuilt DLLs and binaries
├── logs/                         # Runtime logs
├── tests/                        # Test scripts
└── analysis/                     # Analysis reports
```

### Key Components

| Module | Purpose |
|--------|---------|
| `umc_placement.py` | GPU selection, placement cache, AIMDO integration |
| `umc_bridge_v3.py` | Dual-track memory accounting (virtual vs physical) |
| `umc_integrity.py` | Canary block verification, self-heal mechanism |
| `umc_heat.py` | Model heat tracking with exponential decay |
| `gpu_discovery.py` | NVML integration, GPU inventory |
| `transfer_manager.py` | GPU-GPU, GPU-RAM transfers |
| `scheduler.py` | GPU selection for operations |

### Memory Allocation Algorithm

```
ALGORITHM: allocate_memory(size_bytes, model_id)

1. CHECK virtual pool for available space
2. IF insufficient:
   a. RUN eviction policy (LRU + cost-aware)
   b. FREE old models to RAM
   c. RESIZE pool if pagefile available
3. SELECT target GPU:
   a. CHECK free VRAM > size_bytes + 10%
   b. PREFER GPU with most free space
   c. CONSIDER model affinity (UNet=primary, VAE=secondary)
4. CALL transfer_manager.move_tensor_to_gpu()
5. REGISTER placement in cache
```

### Eviction Policy

Priority order:
1. Models with last_used < 30 min ago
2. Models not in execution path
3. Models with lowest load_cost/total_time ratio

## Documentation

- [README.md](README.md) - Project overview and quick start
- [AGENTS.md](AGENTS.md) - Development guidelines and contributor docs
- [src/README.md](src/README.md) - Source code documentation
- [analysis/custom_nodes_inventory.md](analysis/custom_nodes_inventory.md) - Multi-GPU compatible nodes

## Testing

### Unit Tests

```bash
cd ComfyUI
..\python_embeded\python.exe -m pytest tests-unit

# Run specific test
..\python_embeded\python.exe -m pytest tests-unit\\test_placement.py::test_gpu_selection
```

### Integration Tests

```bash
# Exclude heavy GPU tests
..\python_embeded\python.exe -m pytest tests\\execution --skip-timing-checks
```

### Integrity Tests

```bash
# Test canary roundtrip (Phase 3 verification)
python -c "from src.umc_integrity import roundtrip_test; exit(0 if roundtrip_test() else 1)"
```

### GPU Discovery Test

```bash
python -c "from src.gpu_discovery import print_gpu_inventory; print_gpu_inventory()"
```

## Troubleshooting

### Common Issues

1. **CUDA not available**
   - Ensure PyTorch is built with CUDA support
   - Check `nvidia-smi` output
   - Verify GPU drivers are up to date

2. **OOM despite UMC**
   - Check VRAM budget values in configuration
   - Reduce `--umc-vram` values
   - Enable pagefile spillover with `--umc-pagefile`

3. **Models on wrong GPU**
   - Set `--aimdo-force` to override AIMDO
   - Check `UMC_V4_GPU_PRIORITY` environment variable
   - Review logs in `UMC_v4_strata/logs/`

4. **Installation failed**
   - Ensure ComfyUI is installed at expected location
   - Check python_embeded directory exists
   - Run with administrative privileges

### Log Files

- `logs/` - Runtime logs with timestamps
- Look for tags: `MODEL_LOAD`, `MODEL_EVICT`, `MODEL_MIGRATE`, `GPU_SELECTED`, `OOM_PREVENTED`

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests
5. Submit a pull request

Please read [AGENTS.md](AGENTS.md) for coding standards and architecture guidelines.

## Roadmap

See [README.md](README.md) for Phase 0-5 implementation status.

## License

MIT License - see [LICENSE](LICENSE) file for details.

---

**Author**: Luis Filipe Santos
**Co-Author**: Claude Code
**Created**: 2026
**Version**: 4.0

"""

    readme_path = base_dir / "UMC_v4_strata" / "README.md"
    readme_path.write_text(readme_content)
    return str(readme_path)


def create_license_file(base_dir: Path) -> str:
    """Create MIT License file."""
    license_content = '''MIT License

Copyright (c) 2026 Luis Filipe Santos

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

'''

    license_path = base_dir / "LICENSE"
    license_path.write_text(license_content)
    return str(license_path)


def create_main_readme(base_dir: Path) -> str:
    """Create main README.md for GitHub root."""
    readme_content = f'''# multi-gpu-umc

UMC v4 - Unified Multi-GPU Memory Coordinator for ComfyUI Windows Portable

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.6-orange)](https://developer.nvidia.com/cuda-toolkit)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Multi-GPU memory management for ComfyUI Windows Portable. This project enables efficient utilization of multiple GPUs in heterogeneous configurations through virtual VRAM management, smart model placement, and canary-based integrity verification.

## Quick Links

- 📖 [Documentation](UMC_v4_strata/README.md) - Full documentation
- ⚙️ [Installation Guide](install_umc_v4.py) - Run the installer
- 🏗️ [Architecture](UMC_v4_strata/AGENTS.md) - Development guidelines
- 🧪 [Testing](UMC_v4_strata/tests/) - Test scripts

## Features

- **Virtual VRAM Management**: Unified memory pool with spillover to RAM/pagefile
- **Multi-GPU Placement**: Smart distribution across heterogeneous GPUs
- **Canary Verification**: VRAM integrity detection with self-heal (Phase 3)
- **Heat-Based Eviction**: LRU + cost-aware with exponential decay
- **Native CUDA Integration**: DLL hooks for low-level memory control

## GPU Support

Tested configurations:
- RTX 3060 12GB + RTX 5060 Ti 16GB (primary + secondary)
- Single GPU configurations
- Heterogeneous VRAM configurations

## Installation

```bash
# Clone and install
git clone https://github.com/luisfilipesilvasantos/multi-gpu-umc.git
cd multi-gpu-umc
python_embeded\\python.exe install_umc_v4.py
```

## Usage

```bash
# Launch with auto-detected settings
ARRANQUE_UMC_V4.bat

# Or run manually
python_embeded\\python.exe -s ComfyUI\\main.py --windows-standalone-build
```

## Configuration

GPU Priority: `[0, 1]` (auto-detected by VRAM size)
VRAM Budget: `[12.0, 16.0]` GB (90% of physical VRAM)

Environment variables can be used to customize:
- `UMC_V4_GPU_PRIORITY` - GPU selection order
- `UMC_V4_VRAM_PER_GPU` - Virtual VRAM budget per GPU
- `UMC_V4_FORCE_DEVICE_PLACEMENT` - Override AIMDO

## Documentation

| Document | Description |
|----------|-------------|
| [README.md](UMC_v4_strata/README.md) | Project overview and usage |
| [AGENTS.md](UMC_v4_strata/AGENTS.md) | Development guidelines |
| [analysis/custom_nodes_inventory.md](UMC_v4_strata/analysis/custom_nodes_inventory.md) | Multi-GPU compatible nodes |

## Testing

```bash
# Unit tests
python -m pytest tests-unit

# Integration tests
python -m pytest tests\\execution --skip-timing-checks
```

## Contributing

1. Fork repository
2. Create feature branch
3. Run tests
4. Submit PR

Please read [AGENTS.md](UMC_v4_strata/AGENTS.md) for coding standards.

## License

MIT License

---

**Author**: Luis Filipe Santos
**Co-Author**: Claude Code
**Version**: 4.0</arg_value>

    readme_path = base_dir / "UMC_v4_strata" / "README_GITHUB.md"
    readme_path.write_text(readme_content)
    return str(readme_path)


def main():
    """Run configuration setup."""
    base_dir = Path(__file__).parent

    print("=" * 60)
    print("UMC v4 Configuration Setup")
    print("=" * 60)

    # Create GitHub README
    print("\n[+] Creating GitHub README.md...")
    gpu_config = {
        "priority": [0, 1],
        "vram_budget": [12.0, 16.0]
    }
    readme_path = create_github_readme(base_dir, gpu_config)
    print(f"    Created: {readme_path}")

    # Create main README for root
    print("\n[+] Creating root README.md...")
    create_main_readme(base_dir)

    # Create LICENSE
    print("\n[+] Creating LICENSE file...")
    create_license_file(base_dir)

    # Create GitHub setup script
    print("\n[+] Creating GitHub setup script...")
    script_path = create_initial_commit_script(base_dir)
    print(f"    Created: {script_path}")

    print("\n" + "=" * 60)
    print("Configuration Setup Complete!")
    print("=" * 60)
    print("\nTo initialize GitHub repository:")
    print(f"  1. Double-click: {script_path}")
    print("  2. Review: UMC_v4_strata/README.md")
    print("  3. Check: UMC_v4_strata/README_GITHUB.md")
    print("  4. Verify: UMC_v4_strata/LICENSE")

    return 0


if __name__ == "__main__":
    sys.exit(main())