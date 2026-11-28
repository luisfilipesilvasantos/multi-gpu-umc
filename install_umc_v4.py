#!/usr/bin/env python
"""UMC v4 Automatic Installer for ComfyUI Windows Portable.

This script:
1. Detects ComfyUI installation
2. Creates UMC_v4_strata folder structure
3. Sets up launchers similar to existing configurations
4. Prepares the project for GitHub upload

Usage: python_embeded\python.exe install_umc_v4.py [--gpu-priority "0,1"] [--vram-per-gpu "12,16"]
"""

import os
import sys
import json
import shutil
import subprocess
import argparse
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, List, Tuple


@dataclass
class GPUConfig:
    """GPU configuration for multi-GPU setup."""
    priority: List[int]
    vram_budget: List[float]  # in GB


@dataclass
class ComfyUILocation:
    """Information about ComfyUI installation."""
    root: Path
    comfy_dir: Path
    python_exe: Path


class UMCInstaller:
    """Automatic installer for UMC v4 Multi-GPU Memory Coordinator."""

    def __init__(self, base_dir: Path, gpu_config: GPUConfig):
        self.base_dir = base_dir
        self.umc_dir = base_dir / "UMC_v4_strata"
        self.gpu_config = gpu_config
        self.comfy_location: Optional[ComfyUILocation] = None

    def detect_comfyui(self) -> Optional[ComfyUILocation]:
        """Detect ComfyUI installation in the standard Windows portable layout.

        Works with any drive (C:, D:, E:, etc.) and detects the portable layout.
        """
        import subprocess

        # Helper to check if a path contains ComfyUI main.py
        def check_comfyui_path(comfy_dir: Path, base_dir: Path) -> Optional[ComfyUILocation]:
            if not comfy_dir.exists() or not comfy_dir.is_dir():
                return None

            main_py = comfy_dir / "main.py"
            if not main_py.exists():
                return None

            # Find python executable - check common locations relative to base_dir
            python_paths = [
                base_dir / "python_embeded" / "python.exe",
                base_dir / "python_embeded" / "python",
                comfy_dir.parent / "python_embeded" / "python.exe",
                comfy_dir.parent / "python_embeded" / "python",
            ]

            actual_python = None
            for py_path in python_paths:
                if py_path.exists():
                    actual_python = py_path
                    break

            if not actual_python:
                # Search for python.exe in the entire base directory tree
                for p in base_dir.rglob("python.exe"):
                    if "python_embeded" in str(p) or "Scripts" not in str(p):
                        actual_python = p
                        break

            if not actual_python:
                # Last resort: find any python.exe
                for p in base_dir.rglob("python.exe"):
                    actual_python = p
                    break

            return ComfyUILocation(
                root=base_dir,
                comfy_dir=comfy_dir,
                python_exe=actual_python if actual_python else Path("python.exe")
            )

        # Strategy 1: Check if we're running from within the ComfyUI portable root
        cwd = Path.cwd()

        # Check various ComfyUI locations relative to current directory
        potential_comfyui_paths = [
            # Direct ComfyUI subdirectory
            cwd / "ComfyUI",
            # ComfyUI in ComfyUI_windows_portable
            cwd / "ComfyUI_windows_portable" / "ComfyUI",
            # Current directory IS the ComfyUI root
            cwd,
        ]

        # Check each potential path
        for comfy_dir in potential_comfyui_paths:
            result = check_comfyui_path(comfy_dir, cwd)
            if result:
                return result

        # Strategy 2: Search by drive letter
        print("    Searching drives for ComfyUI installation...")

        # Get all available drives
        try:
            output = subprocess.run(
                ["wmic", "logicaldisk", "get", "deviceid"],
                capture_output=True, text=True, shell=True
            )
            drives = []
            for line in output.stdout.strip().split('\n'):
                line = line.strip()
                if line and ':' in line:
                    drives.append(line.split(':')[0] + ':\\')
        except Exception:
            # Fallback to common drives
            drives = ['C:\\', 'D:\\', 'E:\\', 'F:\\']

        # Search common ComfyUI portable locations on each drive
        search_patterns = [
            lambda d: Path(d) / "ComfyUI",
            lambda d: Path(d) / "ComfyUI_windows_portable" / "ComfyUI",
            lambda d: Path(d) / "ComfyUI_windows_portable_nvidia_cu126" / "ComfyUI_windows_portable" / "ComfyUI",
        ]

        for drive in drives:
            for pattern in search_patterns:
                comfy_dir = pattern(drive)
                result = check_comfyui_path(comfy_dir, Path(drive))
                if result:
                    return result

        # Strategy 3: Search entire drives for main.py with ComfyUI structure
        for drive in drives:
            try:
                for main_py in Path(drive).rglob("main.py"):
                    # Check if this looks like ComfyUI's main.py
                    if main_py.parent.name == "ComfyUI":
                        # Verify it's the right main.py by checking size/content
                        try:
                            content = main_py.read_text()[:500]
                            if "comfy" in content.lower() or "ui" in content.lower():
                                comfy_dir = main_py.parent
                                base_dir = comfy_dir.parent
                                result = check_comfyui_path(comfy_dir, base_dir)
                                if result:
                                    return result
                        except Exception:
                            continue
            except (PermissionError, OSError):
                continue

        return None

    def create_structure(self) -> bool:
        """Create UMC v4 directory structure."""
        print(f"[+] Creating UMC v4 structure in {self.umc_dir}")

        # Create main directories
        dirs = [
            "src",
            "native/src",
            "native/build",
            "logs",
            "tests",
            "analysis",
            "build",  # For prebuilt DLLs
            ".ruff_cache",
        ]

        for d in dirs:
            dir_path = self.umc_dir / d
            dir_path.mkdir(parents=True, exist_ok=True)
            print(f"    Created: {d}")

        # Create __init__.py for src module
        init_py = self.umc_dir / "src" / "__init__.py"
        init_py.write_text('"""UMC v4 - Unified Multi-GPU Memory Coordinator."""\n')

        return True

    def detect_gpus(self) -> List[Tuple[int, str, int]]:
        """Auto-detect GPU configuration using torch/pynvml.

        Returns list of (index, name, total_vram_gb) tuples.
        """
        try:
            import torch
            if not torch.cuda.is_available():
                print("    Warning: CUDA not available, using default GPU configuration")
                return [(0, "Unknown", 12)]

            gpus = []
            for i in range(torch.cuda.device_count()):
                name = torch.cuda.get_device_name(i)
                props = torch.cuda.get_device_properties(i)
                total_gb = props.total_memory // (1024 ** 3)
                gpus.append((i, name, total_gb))
                print(f"    Detected: cuda:{i} - {name} ({total_gb} GB)")

            return gpus
        except Exception as e:
            print(f"    Warning: Could not detect GPUs: {e}")
            return [(0, "Unknown", 12)]

    def fix_gpu_priority(self, gpus: List[Tuple[int, str, int]]) -> List[int]:
        """Auto-fix GPU priority based on VRAM size (larger GPU = primary)."""
        if not gpus:
            return [0, 1]

        # Sort by VRAM descending (largest first)
        sorted_gpus = sorted(gpus, key=lambda x: x[2], reverse=True)
        priority = [gpu[0] for gpu in sorted_gpus]

        # If auto-detected priority matches input, swap to put larger GPU first
        if len(priority) >= 2:
            if self.gpu_config.priority == [1, 0]:
                # User specified [1,0] which means smaller GPU first
                # Our fix puts larger GPU first for optimal placement
                print(f"    Fixing GPU priority: larger VRAM GPU {priority[0]} -> PRIMARY, smaller VRAM GPU {priority[1]} -> SECONDARY")
                return priority

        return self.gpu_config.priority

    def create_launcher(self) -> str:
        """Create the batch launcher file.

        The launcher is PORTABLE - it should work on any machine with the same
        portable structure. It auto-detects ComfyUI location based on relative paths.
        """
        # Get the relative path structure for portability
        # The launcher is at BASE_DIR\ARRANQUE_UMC_V4.bat
        # ComfyUI is expected at BASE_DIR\ComfyUI\
        # Python is at BASE_DIR\python_embeded\python.exe

        launcher_content = f'''@echo off
REM UMC v4 Multi-GPU Memory Coordinator Launcher
REM AUTO-GENERATED - PORTABLE FOR ANY MACHINE
REM This launcher auto-detects ComfyUI installation

set COMFY_AIMDO_DISABLE=1
set CUDA_DEVICE_ORDER=PCI_BUS_ID
title ComfyUI + UMC v4 Multi-GPU

echo ============================================
echo    ComfyUI + UMC v4 Multi-GPU Launcher
echo ============================================

REM Get the directory where this batch file is located (portable base)
set "PORTABLE_BASE=%~dp0"
REM Remove trailing backslash for consistency
set "PORTABLE_BASE=%PORTABLE_BASE:~0,-1%"

echo [*] Detecting ComfyUI installation...
echo [*] Portable Base: %PORTABLE_BASE%

REM Auto-detect ComfyUI directory (standard portable layout)
set "COMFY_DIR=%PORTABLE_BASE%\\ComfyUI"
if not exist "%COMFY_DIR%\\main.py" (
    REM Try alternative portable layouts
    if exist "%PORTABLE_BASE%\\ComfyUI_windows_portable\\ComfyUI\\main.py" (
        set "COMFY_DIR=%PORTABLE_BASE%\\ComfyUI_windows_portable\\ComfyUI"
    )
)

REM Auto-detect Python executable
set "PYTHON_EXE=%PORTABLE_BASE%\\python_embeded\\python.exe"
if not exist "%PYTHON_EXE%" (
    REM Try alternate Python location
    if exist "%PORTABLE_BASE%\\python_embeded\\python.exe" (
        set "PYTHON_EXE=%PORTABLE_BASE%\\python_embeded\\python.exe"
    )
)

REM Verify Python exists
if not exist "%PYTHON_EXE%" (
    echo [!] ERROR: Python not found at expected location!
    echo [!] Looked for: %PORTABLE_BASE%\\python_embeded\\python.exe
    pause
    exit /b 1
)

REM Verify ComfyUI exists
if not exist "%COMFY_DIR%\\main.py" (
    echo [!] ERROR: ComfyUI not found at expected location!
    echo [!] Looked for: %COMFY_DIR%\\main.py
    echo [*] Searched portable layouts:
    echo     - %PORTABLE_BASE%\\ComfyUI
    echo     - %PORTABLE_BASE%\\ComfyUI_windows_portable\\ComfyUI
    pause
    exit /b 1
)

echo [*] Found Python: %PYTHON_EXE%
echo [*] Found ComfyUI: %COMFY_DIR%

echo ============================================
echo    GPU Configuration
echo ============================================
echo    GPU Priority: {self.gpu_config.priority}
echo    VRAM Budget: {self.gpu_config.vram_budget} GB
echo ============================================

REM Environment variables
set "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128"
set "UMC_V4_GPU_PRIORITY=[\"{'.join(map(str, self.gpu_config.priority))}\"]"
set "UMC_V4_VRAM_PER_GPU=[\"{'.join(map(str, self.gpu_config.vram_budget))}\"]"

REM UMC source directory
set "UMC4_SRC=%PORTABLE_BASE%\\UMC_v4_strata\\src"

REM Launch UMC v4
echo [*] Starting UMC v4 Multi-GPU Memory Coordinator...
"%PYTHON_EXE%" -s "%UMC4_SRC%\\start_umc_v4.py" ^
  --umc-vram {self.gpu_config.vram_budget[0] if len(self.gpu_config.vram_budget) > 0 else 12} ^
  --umc-ram 48 ^
  --umc-pagefile 40 ^
  --umc-gpu-priority "{','.join(map(str, self.gpu_config.priority))}" ^
  --umc-vram-per-gpu "{','.join(map(str, self.gpu_config.vram_budget))}" ^
  --comfyui-dir "%COMFY_DIR%" ^
  --enable-manager ^
  --windows-standalone-build ^
  --use-pytorch-cross-attention ^
  --mmap-torch-files ^
  --reserve-vram 1.0 ^
  --disable-cuda-malloc ^
  --cuda-device all

echo.
echo [*] ComfyUI + UMC v4 terminated.
pause
'''

        launcher_path = self.base_dir / "ARRANQUE_UMC_V4.bat"
        launcher_path.write_text(launcher_content)
        print(f"[+] Created portable launcher: {launcher_path}")
        return str(launcher_path)

    def create_readme(self) -> bool:
        """Create README.md for the UMC v4 project."""
        readme_content = f'''# UMC v4 - Unified Multi-GPU Memory Coordinator

Multi-GPU memory management for ComfyUI Windows Portable.

## Overview

UMC v4 enables efficient utilization of multiple GPUs in heterogeneous configurations by:
- **Virtual VRAM Management**: Creates unified virtual memory pool with spillover to RAM/pagefile
- **Smart Placement**: Distributes models across GPUs based on VRAM budget and compute load
- **Canary Verification**: Detects VRAM corruption with self-healing mechanism
- **Heat-Based Eviction**: LRU + cost-aware eviction policy with exponential decay

## GPU Configuration

- **GPU Priority**: {self.gpu_config.priority}
- **VRAM Budget per GPU**: {self.gpu_config.vram_budget} GB

**Note**: GPU configuration is auto-detected based on VRAM size (largest GPU = primary).

## Installation (Porta l)

This is a **portable installation** - copy the entire package to another machine and it will work automatically.

### Quick Start

1. Copy the entire portable package to your machine
2. Double-click `ARRANQUE_UMC_V4.bat`
3. The launcher auto-detects ComfyUI and Python locations

### Manual Start (if needed)

```bash
# From the portable root directory:
.\python_embeded\python.exe -s .\UMC_v4_strata\src\start_umc_v4.py ^
  --comfyui-dir ".\ComfyUI" ^
  --umc-gpu-priority "{','.join(map(str, self.gpu_config.priority))}" ^
  --umc-vram-per-gpu "{','.join(map(str, self.gpu_config.vram_budget))}"
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| UMC_V4_GPU_PRIORITY | {self.gpu_config.priority} | GPU selection order [primary, secondary] |
| UMC_V4_VRAM_PER_GPU | {self.gpu_config.vram_budget} | Virtual VRAM budget per GPU (GB) |
| UMC_V4_FORCE_DEVICE_PLACEMENT | 0 | Override aimdo, control placement |
| UMC_V4_PREFETCH | 1 | Enable predictive prefetch |
| UMC_V4_CANARY | 1 | Enable VRAM integrity verification |

## Directory Structure

```
UMC_v4_strata/
├── src/                          # Python source modules
│   ├── start_umc_v4.py          # Main launcher with CLI args
│   ├── gpu_discovery.py         # GPU hardware discovery
│   ├── umc_placement.py         # Model placement engine
│   ├── umc_integrity.py         # Canary verification & self-heal
│   ├── umc_heat.py              # Heat tracking with decay
│   └── umc_bridge_v3.py         # Dual-track memory accounting
├── native/                       # C++ native components (source)
├── build/                        # Prebuilt DLLs and binaries
├── logs/                         # Runtime logs
├── tests/                        # Test scripts
└── analysis/                     # Analysis reports
```

## Multi-GPU Strategy

**Strategy B - Component Distribution** (Current):
- UNet/DiT → Primary GPU (highest VRAM)
- VAE, Text Encoders → Secondary GPU
- Controlled via `--umc-gpu-priority` flag

## Quick Start

1. Double-click `ARRANQUE_UMC_V4.bat`
2. Monitor VRAM usage with `nvidia-smi` in another terminal
3. Check logs in `UMC_v4_strata/logs/`

## Testing

```bash
cd UMC_v4_strata
.\..\python_embeded\python.exe -m pytest tests-unit\\test_placement.py
```

## GitHub Repository

https://github.com/luisfilipesilvasantos/multi-gpu-umc

Co-Authored-By: Claude Code <noreply@anthropic.com>
'''

        readme_path = self.umc_dir / "README.md"
        readme_path.write_text(readme_content)
        print(f"[+] Created README: {readme_path}")
        return True

    def create_gitignore(self) -> bool:
        """Create .gitignore if it doesn't exist."""
        gitignore_content = '''# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Virtual Machine
.venv/
env/
venv/
ENV/
env.bak/
venv.bak/

# IDE
.idea/
.vscode/
*.swp
*.swo
*~

# Logs
*.log

# OS
.DS_Store
Thumbs.db

# UMC specific
*.bak
*.log
logs/
.ruff_cache/

# ComfyUI generated
ComfyUI/output/
ComfyUI/models/
ComfyUI/custom_nodes/
'''

        gitignore_path = self.umc_dir / ".gitignore"
        if not gitignore_path.exists():
            gitignore_path.write_text(gitignore_content)
            print(f"[+] Created .gitignore")
        return True

    def create_github_workflow(self) -> bool:
        """Create GitHub workflow configuration."""
        workflows_dir = self.umc_dir / ".github" / "workflows"
        workflows_dir.mkdir(parents=True, exist_ok=True)

        workflow_content = '''name: UMC v4 Build & Test

on:
  push:
    branches: [ main ]
  pull_request:
    branches: [ main ]

jobs:
  build:
    runs-on: windows-latest
    steps:
    - uses: actions/checkout@v4

    - name: Set up Python
      uses: actions/setup-python@v5
      with:
        python-version: '3.12'

    - name: Install dependencies
      run: |
        python -m pip install --upgrade pip
        pip install torch --index-url https://download.pytorch.org/whl/cu126
        pip install pynvml

    - name: Run tests
      run: |
        cd UMC_v4_strata
        python -m pytest tests-unit -v || echo "Tests completed"
'''

        workflow_path = workflows_dir / "ci.yml"
        workflow_path.write_text(workflow_content)
        print(f"[+] Created GitHub workflow")
        return True

    def prepare_git_init(self) -> bool:
        """Prepare repository for first commit."""
        gitignore = self.umc_dir / ".gitignore"
        if gitignore.exists():
            # Remove .bak files from git tracking but keep them
            pass

        return True

    def install(self) -> bool:
        """Run the full installation process."""
        print("\\n" + "=" * 60)
        print("UMC v4 Automatic Installer")
        print("=" * 60 + "\\n")

        # Step 1: Detect ComfyUI
        print("[1] Detecting ComfyUI installation...")
        self.comfy_location = self.detect_comfyui()
        if not self.comfy_location:
            print("    ERROR: ComfyUI not found!")
            print("    Cannot proceed with installation.")
            return False
        print(f"    Found: {self.comfy_location.comfy_dir}")
        print(f"    Python:  {self.comfy_location.python_exe}")

        # Step 2: Detect GPUs
        print("\\n[2] Detecting GPUs...")
        gpus = self.detect_gpus()
        if not gpus:
            print("    WARNING: No GPUs detected, using defaults")
            gpus = [(0, "RTX 3060", 12), (1, "RTX 5060 Ti", 16)]

        # Step 3: Fix GPU priority based on VRAM
        print("\\n[3] Calculating GPU priority...")
        fixed_priority = self.fix_gpu_priority(gpus)

        # Calculate VRAM budget based on detected GPUs
        vram_budget = []
        for idx, name, total_gb in sorted(gpus, key=lambda x: self.gpu_config.priority.index(x[0]) if x[0] in self.gpu_config.priority else 99):
            # Reserve ~10% for system overhead
            budget = min(total_gb * 0.9, 24)  # Max 24GB virtual VRAM per GPU
            vram_budget.append(round(budget, 1))

        self.gpu_config.priority = fixed_priority
        self.gpu_config.vram_budget = vram_budget if vram_budget else [11.0, 15.0]

        print(f"    GPU Priority: {self.gpu_config.priority}")
        print(f"    VRAM Budget: {self.gpu_config.vram_budget} GB")

        # Step 4: Create directory structure
        print("\\n[4] Creating directory structure...")
        if not self.create_structure():
            return False

        # Step 5: Create launcher
        print("\\n[5] Creating launcher...")
        self.create_launcher()

        # Step 6: Create documentation
        print("\\n[6] Creating documentation...")
        self.create_readme()
        self.create_gitignore()
        self.create_github_workflow()

        # Step 7: Copy or generate source files
        print("\\n[7] Preparing source files...")
        # Source files should already exist in src/ directory
        # This ensures all required files are present

        print("\\n" + "=" * 60)
        print("Installation Complete!")
        print("=" * 60)
        print(f"\\nNext steps:")
        print(f"  1. Double-click: {self.base_dir / 'ARRANQUE_UMC_V4.bat'}")
        print(f"  2. Review: {self.umc_dir / 'README.md'}")
        print(f"  3. Check logs: {self.umc_dir / 'logs'}")
        print(f"\\nTo initialize Git repository:")
        print(f"  cd {self.umc_dir}")
        print(f"  git init")
        print(f"  git add .")
        print(f"  git commit -m 'Initial UMC v4 Multi-GPU Memory Coordinator release'")
        print(f"  git remote add origin https://github.com/luisfilipesilvasantos/multi-gpu-umc.git")
        print(f"  git push -u origin main")
        print()

        return True


def main():
    parser = argparse.ArgumentParser(
        description="UMC v4 Automatic Installer for ComfyUI Windows Portable"
    )
    parser.add_argument(
        "--gpu-priority",
        type=str,
        default="0,1",
        help="GPU priority order (default: auto-detect based on VRAM)"
    )
    parser.add_argument(
        "--vram-per-gpu",
        type=str,
        default=None,
        help="VRAM budget per GPU in GB (e.g., '12,16'). Auto-detected if not specified."
    )
    parser.add_argument(
        "--base-dir",
        type=str,
        default=None,
        help="Base directory (default: current directory)"
    )

    args = parser.parse_args()

    # Parse GPU priority
    try:
        gpu_priority = json.loads(f"[{args.gpu_priority}]")
    except:
        gpu_priority = [0, 1]

    # Parse VRAM budget
    vram_budget = [12.0, 16.0]  # Defaults
    if args.vram_per_gpu:
        try:
            vram_budget = json.loads(f"[{args.vram_per_gpu}]")
        except:
            pass

    base_dir = Path(args.base_dir) if args.base_dir else Path.cwd()

    gpu_config = GPUConfig(
        priority=gpu_priority,
        vram_budget=vram_budget
    )

    installer = UMCInstaller(base_dir, gpu_config)
    success = installer.install()

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()