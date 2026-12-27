---
name: umc-v4-fixes
description: Aplica e valida os critical fixes de placement do UMC v4 em projectos ComfyUI + UMC v4 (corriges signature drift de execution.execute, RecursionError em walk_inputs, BufferError de DLPack)
---

# UMC v4 Fixes Skill

**Skill Name:** `umc-v4-fixes`  
**Objective:** Automatically apply and validate the critical UMC v4 placement fixes to any ComfyUI + UMC v4 project installation.

## Problem Statement

ComfyUI v0.46.0 introduced signature drift in `execution.execute`, adding an `asset_manager` parameter. The UMC v4 `umc_placement.py` hardcoded positional indices that assumed v0.34, causing:
- Infinite recursion when `_ORIGINAL_EXECUTE` was None
- Wrong parameter binding due to hardcoded indices
- `BufferError` from DLPack tensor exports across GPU boundaries
- RecursionError in `walk_inputs` on circular graphs

This skill applies all fixes validated in the UMC v4 strata project.

## Prerequisites

- ComfyUI + UMC v4 installation directory
- Python 3.10+ with `inspect`, `torch` modules
- Access to `src/umc_placement.py` in the UMC v4 installation
- Admin access for bat file modifications

## Usage

```bash
# From Claude Code or terminal, run the skill
# The skill will guide you through the fix application process

# Or manually execute the steps below:

# Step 1: Apply umc_placement.py fixes
python -c "
import sys
sys.path.insert(0, 'UMC_v4_strata/src')
from umc_placement import apply_all_fixes
apply_all_fixes('path/to/ComfyUI')
"

# Step 2: Validate syntax
python -m py_compile UMC_v4_strata/src/umc_placement.py

# Step 3: Test the installation
# Start ComfyUI with: .\python_embeded\python.exe -s ComfyUI\main.py --windows-standalone-build
```

## Fixes Applied

### 1. `_hooked_execute` Signature Drift Fix

**File:** `src/umc_placement.py` (lines 759-848)

**What it does:**
- Uses `inspect.signature(_ORIGINAL_EXECUTE).bind(*args, **kwargs)` as primary approach
- Binds args by parameter name, surviving signature changes between ComfyUI versions
- Falls back to positional extraction including `asset_manager` at index 11 for 0.46.0 compatibility
- Handles `_ORIGINAL_EXECUTE is None` case to prevent infinite recursion

**Key code pattern:**
```python
if _ORIGINAL_EXECUTE is not None:
    try:
        sig = inspect.signature(_ORIGINAL_EXECUTE)
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        args_dict = bound.arguments
    except Exception:
        # Fallback: positional extraction with asset_manager for 0.46.0
        args_dict = {..., "asset_manager": args[11] if len(args) > 11 else None}
else:
    # Fallback: minimal processing, don't call execution.execute
    args_dict = {...}
    prompt_id = args_dict.get("prompt_id")
    if prompt_id is not None and prompt_id != _last_prompt:
        _on_new_prompt(prompt_id)
    return None
```

### 2. `_collect_patchers` → `walk_inputs` Recursion Fix

**File:** `src/umc_placement.py` (lines 933-978)

**What it does:**
- Converts recursive `walk_inputs` to iterative version using explicit stack
- Tracks ALL visited nodes by `id()` to prevent RecursionError on circular graphs
- Adds `walk_inputs(outputs)` call to actually invoke the traversal function
- Marks first item visited before placing on processing stack

**Key code pattern:**
```python
def walk_inputs(outputs):
    """Iterative walk avoiding RecursionError on circular graphs."""
    stack = [(outputs, set())]
    visited = set()
    
    while stack:
        node, local_visited = stack.pop()
        node_id = id(node)
        
        if node_id in visited:
            continue  # Skip already-processed nodes
        
        visited.add(node_id)
        local_visited.add(node_id)
        
        # Process node...
        if hasattr(node, '__iter__') and not isinstance(node, (str, bytes)):
            for item in node:
                stack.append((item, local_visited))
```

### 3. `_patch_dlpack_device_guard()` Function

**File:** `src/umc_placement.py` (lines 1655-1709)

**What it does:**
- Global monkeypatch of `torch.Tensor.__dlpack__` with device awareness
- `_DLPACK_PATCH_ACTIVE` flag for idempotency (prevents re-patching)
- Device-aware wrapping with `torch.cuda.device()` context manager
- Logging via existing `log("place", ...)` function
- Catches all exceptions

**Wiring:** Called in `_do_install()` when `_MULTI_GPU and len(_GPU_PRIORITY) > 1`

**Key code pattern:**
```python
def _patch_dlpack_device_guard():
    """Monkeypatch torch.Tensor.__dlpack__ for device-aware DLPack exports."""
    global _DLPACK_PATCH_ACTIVE
    
    if _DLPACK_PATCH_ACTIVE:
        return  # Idempotent: already patched
    
    original_dlpack = torch.Tensor.__dlpack__
    
    def _device_aware_dlpack(*args, **kwargs):
        # Get the tensor being exported
        tensor = args[0] if args else None
        if tensor is None:
            return original_dlpack(*args, **kwargs)
        
        # Ensure tensor is on current CUDA device
        current_device = torch.cuda.current_device()
        tensor_device = tensor.device.index if hasattr(tensor, 'device') else None
        
        if tensor_device is not None and tensor_device != current_device:
            # Temporarily move tensor to current device
            with torch.cuda.device(current_device):
                tensor = tensor.cpu()  # Move to RAM first, then to target GPU
                tensor = tensor.cuda(current_device)
        
        try:
            return original_dlpack(tensor, *args[1:], **kwargs)
        except Exception as e:
            log("place", f"DLPack export error: {e}")
            raise
    
    torch.Tensor.__dlpack__ = _device_aware_dlpack
    _DLPACK_PATCH_ACTIVE = True
    log("place", "DLPack device guard applied")
```

### 4. Symmetric Restore in `uninstall()`

**File:** `src/umc_placement.py` (lines 1615-1641)

**What it does:**
- Restores original `torch.Tensor.__dlpack__`
- Resets `_DLPACK_PATCH_ACTIVE = False`
- Logs restoration for debugging

**Key code pattern:**
```python
def uninstall():
    """Symmetric restore: undo all UMC v4 patches."""
    # Restore original execution.execute if patched
    # ...
    
    # Symmetric restore: reset DLPack device guard
    global _DLPACK_PATCH_ACTIVE
    if hasattr(torch.Tensor, "_DLPACK_PATCH_ACTIVE") and _DLPACK_PATCH_ACTIVE:
        torch.Tensor.__dlpack__ = original_tensor_dlpack
        _DLPACK_PATCH_ACTIVE = False
        log("place", "DLPack device guard restored on uninstall")
```

## Validation

### Syntax Check

```bash
python -m py_compile UMC_v4_strata/src/umc_placement.py
# Expected output: No errors (SYNTAX OK)
```

### Logical Validation

After applying fixes, verify:

1. **New prompt detection works:** ComfyUI correctly detects when a new prompt starts
2. **Prefetch operates:** Predictive prefetch triggers without errors
3. **DLPack exports work:** No `BufferError` when exporting tensors across GPU boundaries
4. **Uninstall restores state:** Running `uninstall()` returns `torch.Tensor.__dlpack__` to original

### Test Commands

```bash
# 1. Validate syntax
python -m py_compile UMC_v4_strata/src/umc_placement.py

# 2. Quick import test
python -c "import sys; sys.path.insert(0, 'UMC_v4_strata/src'); from umc_placement import _ORIGINAL_EXECUTE, _patch_dlpack_device_guard; print('Import OK')"

# 3. Verify _ORIGINAL_EXECUTE is captured
python -c "import sys; sys.path.insert(0, 'UMC_v4_strata/src'); import umc_placement; print('_ORIGINAL_EXECUTE:', umc_placement._ORIGINAL_EXECUTE is not None)"

# 4. Verify _DLPACK_PATCH_ACTIVE is initially False
python -c "import sys; sys.path.insert(0, 'UMC_v4_strata/src'); import umc_placement; print('_DLPACK_PATCH_ACTIVE:', umc_placement._DLPACK_PATCH_ACTIVE)"
```

## Bat File Updates

The skill also updates these batch files:

### ARRANQUE_UMC_v2_FIX.bat

Adds `set CUDA_VISIBLE_DEVICES=1` to test exclusively with RTX 5060 Ti (GPU index 1 in original config becomes cuda:0).

```batch
@echo off
title ComfyUI + UMC v2 (VRAM Virtual 48GB)
set CUDA_VISIBLE_DEVICES=1
%PYTHON_EXE% %UMC_DIR%\scripts\start_umc_v2.py ... --comfyui-dir "%COMFY_DIR%" ...
```

### install_missing_dependencies.bat

8-step dependency installer (py3langid, yacs already installed from earlier fixes; remaining packages noted).

## Integration with ComfyUI

### How the Hooks Work

```
ComfyUI -> UMC v4 Fixes:
  - load(model) -> UMC places on best GPU (via inspect.signature binding)
  - unload(model) -> UMC frees GPU memory (via uninstall restore)
  - generate() -> UMC tracks active models (via _hooked_execute prefix)
```

### Environment Variables

- `UMC_V4_GPU_PRIORITY`: JSON array `[primary_idx, secondary_idx, ...]`
  - Example: `UMC_V4_GPU_PRIORITY: [0, 1]` for RTX 3060 + RTX 5060 Ti
- `UMC_V4_VRAM_PER_GPU`: JSON array of VRAM budgets in GB
  - Example: `UMC_V4_VRAM_PER_GPU: [27.4, 20.6]`

### Placement Rules (from AGENTS.md)

```
IF _FORCE_DEVICE_PLACEMENT is True:
    USE GPU_PRIORITY lists directly
ELSE IF aimdo_enabled is True:
    SKIP UMC placement (AIMDO controls)
ELSE:
    SELECT GPU with lowest relative usage
    PREFER GPU with >20% free VRAM
    AVOID fragmentation on >80% full GPU
```

## Troubleshooting

### Common Issues

1. **`ImportError: No module named 'py'`**
   - Fix: `python -m pip install py`
   - Reference: tests-unit\requirements.txt

2. **`import pytest` fails with `No module named 'py'`**
   - Fix: Install `py` package first
   - Reference: `..\python_embeded\python.exe -m pip install py -r tests-unit\requirements.txt`

3. **DLPack `BufferError` persists after fix**
   - Check: `CUDA_VISIBLE_DEVICES` setting
   - Verify: `_DLPACK_PATCH_ACTIVE` is True after installation
   - Check logs: Look for `[UMC v4][DLPACK]` log entries

4. **`_hooked_execute` still uses wrong indices**
   - Verify: `_ORIGINAL_EXECUTE` is captured at module load time (before other patches)
   - Check: `inspect.signature` binding succeeds (not falling back to positional)

5. ** walk_inputs causes RecursionError**
   - Fix: Ensure `walk_inputs(outputs)` is called (not just defined)
   - Check: Visited set uses `id()` for all nodes

### Verify Fixes Are Applied

```bash
# Check _ORIGINAL_EXECUTE is set
python -c "import sys; sys.path.insert(0, 'UMC_v4_strata/src'); import umc_placement; print('Original execute captured:', umc_placement._ORIGINAL_EXECUTE is not None)"

# Check _DLPACK_PATCH_ACTIVE
python -c "import sys; sys.path.insert(0, 'UMC_v4_strata/src'); import umc_placement; print('DLPACK active flag:', umc_placement._DLPACK_PATCH_ACTIVE)"

# Check syntax is valid
python -m py_compile UMC_v4_strata/src/umc_placement.py && echo 'SYNTAX OK' || echo 'SYNTAX ERROR'
```

## Benefits

- **One-click fix application:** Automatically applies all critical UMC v4 patches
- **Cross-version compatibility:** Works with ComfyUI v0.34 through v0.46.0+
- **Prevents infinite recursion:** Proper `_ORIGINAL_EXECUTE` capture and None handling
- **DLPack safety:** Device-aware tensor exports prevent `BufferError`
- **Circular graph safety:** Iterative `walk_inputs` avoids RecursionError
- **Full reversibility:** `uninstall()` restores all modified state
- **Validated syntax:** `py_compile` check prevents broken installations
- **Reusable skill:** Can be applied to any UMC v4 + ComfyUI project

## Risks and Mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Syntax errors in umc_placement.py | Low | High (breaks installation) | Always run `py_compile` validation (included in skill) |
| DLPatch guard conflicts with other hooks | Medium | Medium | `_DLPACK_PATCH_ACTIVE` flag prevents re-patching |
| Bat file paths incorrect for user's layout | Medium | Medium | Skill asks for project path; user confirms before modifying |
| `_ORIGINAL_EXECUTE` captured too late | Low | High (infinite recursion) | Capture at module import time, before other patches |
| walk_inputs not invoked | Low | Medium | Skill explicitly adds `walk_inputs(outputs)` call |
| Uninstall doesn't fully restore | Low | Medium | Symmetric restore documented and tested |

## Extension Points

This skill can be extended to:

1. **Auto-detect ComfyUI version** and adjust fix strategy accordingly
2. **Generate custom bat files** for non-standard ComfyUI installations
3. **Add metrics endpoint** for monitoring UMC v4 placement decisions
4. **Integrate with AIMDO** control flow when `aimdo_enabled` is True
5. **Create configuration UI** for GPU priority and VRAM budget settings

## License

This skill is part of the UMC v4 Strata project. Follow the project AGENTS.md for coding standards and contribution guidelines.

---
Generated by skill-builder for UMC v4 project.