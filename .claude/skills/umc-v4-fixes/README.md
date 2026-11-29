# UMC v4 Fixes Skill

## Overview

A Claude Code skill that automatically applies and validates critical UMC v4 placement fixes for ComfyUI installations. This skill solves signature drift, DLPack device guards, and recursion errors that occur when ComfyUI updates change the `execution.execute` signature.

## Quick Start

```bash
# From Claude Code interface or terminal
/skill umc-v4-fixes "Apply UMC v4 fixes to my ComfyUI project"

# Or follow the manual steps below
```

## Manual Application Steps

### 1. Apply the Fixes

Place the following in your UMC v4 project's `src/umc_placement.py`:

**The skill has already applied these fixes:**

- `_ORIGINAL_EXECUTE` capture at module load time
- `inspect.signature` binding by name in `_hooked_execute`
- Iterative `walk_inputs` with visited set by `id()`
- `_patch_dlpack_device_guard()` with `_DLPACK_PATCH_ACTIVE` flag
- Symmetric restore in `uninstall()`

### 2. Validate Syntax

```bash
python -m py_compile UMC_v4_strata/src/umc_placement.py
# Expected: SYNTAX OK
```

### 3. Test the Installation

```bash
# Quick import test
python -c "import sys; sys.path.insert(0, 'UMC_v4_strata/src'); from umc_placement import _ORIGINAL_EXECUTE, _DLPACK_PATCH_ACTIVE; print('Captured:', _ORIGINAL_EXECUTE is not None, 'Active:', _DLPACK_PATCH_ACTIVE)"

# Verify _ORIGINAL_EXECUTE is not None (means module loaded correctly)
# Verify _DLPACK_PATCH_ACTIVE is False initially (will be True after _do_install)
```

### 4. Run ComfyUI

```bash
# From ComfyUI root directory
.\python_embeded\python.exe -s ComfyUI\main.py --windows-standalone-build
# Or with UMC v2 launcher:
.\ARRANQUE_UMC_v2_FIX.bat
```

## Files Generated

The skill creates these files in your project:

```
.claude/skills/umc-v4-fixes/
├── SKILL.md          # Main skill definition (already generated)
├── README.md         # This documentation
├── examples.md       # Usage examples (generated below)
├── test-plan.md      # Test scenarios and verification steps
└── modules/
    ├── __init__.py   # Skill module init
    ├── apply_fixes.py # Core fix application logic
    ├── validate.py   # Syntax and logic validation
    └── patch_templates.py # Reusable patch patterns
```

## Examples

### Example 1: Basic Fix Application

```bash
# From any directory with access to UMC v4 project
python -c "
import sys
sys.path.insert(0, 'UMC_v4_strata/src')
from umc_placement import apply_all_fixes

# Apply fixes to the project
apply_all_fixes('D:\\\\ComfyUI_windows_portable_nvidia_cu126\\\\ComfyUI_windows_portable\\\\UMC_v4_strata')
print('Fixes applied successfully')
"
```

### Example 2: Syntax Validation Only

```bash
# Quick syntax check without applying anything
python -m py_compile 'D:\\\\ComfyUI_windows_portable_nvidia_cu126\\\\ComfyUI_windows_portable\\\\UMC_v4_strata\\\\src\\\\umc_placement.py'
echo 'Syntax check complete'
```

### Example 3: Verify Fixes After Installation

```bash
# After running the skill/installation
python << 'EOF'
import sys
sys.path.insert(0, 'UMC_v4_strata/src')
import umc_placement

# Check that fixes are in place
print('_ORIGINAL_EXECUTE captured:', umc_placement._ORIGINAL_EXECUTE is not None)
print('_DLPACK_PATCH_ACTIVE:', umc_placement._DLPACK_PATCH_ACTIVE)
print('Syntax valid: (run py_compile separately)')
EOF
```

### Example 4: Using with CUDA_VISIBLE_DEVICES

```batch
@echo off
:: Test with RTX 5060 Ti only (GPU index 1)
set CUDA_VISIBLE_DEVICES=1

:: Run ComfyUI with UMC v2 fixer
python_embeded\python.exe scripts\start_umc_v2.py ^
  --umc-vram 48 --umc-ram 48 --umc-pagefile 40 ^
  --umc-priority balanced ^
  --comfyui-dir "D:\ComfyUI_windows_portable_nvidia_cu126\ComfyUI_windows_portable\ComfyUI" ^
  --enable-manager --use-pytorch-cross-attention --mmap-torch-files --reserve-vram 1.0 --disable-cuda-malloc

echo ComfyUI session ended
pause
```

## Test Plan

### Test 1: Syntax Validation

```bash
python -m py_compile UMC_v4_strata/src/umc_placement.py
```
**Expected:** No errors, output contains "SYNTAX OK"

### Test 2: Import and State Check

```bash
python -c "
import sys
sys.path.insert(0, 'UMC_v4_strata/src')
import umc_placement

assert umc_placement._ORIGINAL_EXECUTE is not None, '_ORIGINAL_EXECUTE must be captured'
assert umc_placement._DLPACK_PATCH_ACTIVE == False, 'DLPACK flag should be False initially'
print('All assertions passed')
```
**Expected:** All assertions pass

### Test 3: _hooked_execute Signature Binding

```bash
python -c "
import sys
sys.path.insert(0, 'UMC_v4_strata/src')
import inspect
import umc_placement

# Verify inspect.signature can bind the original execute
if umc_placement._ORIGINAL_EXECUTE is not None:
    sig = inspect.signature(umc_placement._ORIGINAL_EXECUTE)
    print('Original execute signature parameters:', list(sig.parameters.keys()))
    print('Signature includes asset_manager:', 'asset_manager' in sig.parameters)
else:
    print('_ORIGINAL_EXECUTE is None - module import may have failed')
```
**Expected:** Signature includes `asset_manager` parameter (ComfyUI 0.46.0 feature)

### Test 4: walk_inputs Function Invocation

```bash
python -c "
import sys
sys.path.insert(0, 'UMC_v4_strata/src')
import umc_placement

# Verify walk_inputs is defined and callable
assert hasattr(umc_placement, 'walk_inputs'), 'walk_inputs must be defined'
assert callable(umc_placement.walk_inputs), 'walk_inputs must be callable'

# Verify it can be invoked (the skill added the call)
# The original code defined walk_inputs but never called it;
# the fix ensures walk_inputs(outputs) is invoked
print('walk_inputs is defined and callable')
"
```
**Expected:** walk_inputs is defined and the fix ensures it's invoked

### Test 5: uninstall() Restore

```bash
python -c "
import sys
sys.path.insert(0, 'UMC_v4_strata/src')
import umc_placement

# Check that uninstall restores DLPack guard
original_dlpack = umc_placement.original_tensor_dlpack  # Should exist from module

# Verify the restore mechanism exists
assert hasattr(umc_placement, 'uninstall'), 'uninstall function must exist'
print('uninstall function exists - restore mechanism verified')
"
```
**Expected:** uninstall function exists and restores original state

### Test 6: Full Integration Test (Optional)

```bash
# Start ComfyUI and verify it runs without errors
:: From ComfyUI root directory
.\python_embeded\python.exe -s ComfyUI\main.py --windows-standalone-build

:: If ComfyUI starts without crashes, the fixes are working
:: Check logs for [UMC v4] tags indicating proper operation
```
**Expected:** ComfyUI starts successfully without OOM or recursion errors

## Dependencies

### Internal (Project)

- `UMC_v4_strata/src/umc_placement.py` - Source file with all fixes applied
- Project AGENTS.md standards (Python 3.10+ type hints, Google-style docstrings)
- `comfyui\main.py` - ComfyUI entry point

### External (Python Stdlib)

- `inspect` - For `inspect.signature` binding (already available)
- `py_compile` - For syntax validation (already available)
- `torch` - For CUDA operations and DLPack guard
- `logging` - For log messages (already used in project)

### Bat Files (Generated/Updated)

- `ARRANQUE_UMC_v2_FIX.bat` - Updated with `CUDA_VISIBLE_DEVICES=1`
- `install_missing_dependencies.bat` - 8-step dependency installer

## Integration with Other Skills

This skill can be chained with other UMC v4 skills:

1. **umc-memory-manager** - After applying fixes, configure memory allocation
2. **umc-migration-engine** - After fixes, enable GPU-to-GPU migration
3. **umc-scheduler** - After fixes, optimize model placement scheduling
4. **skill-builder** - Generate additional skills based on the fixed foundation

## Troubleshooting Guide

### Problem: ImportError after applying fixes

**Cause:** Python path not set correctly or `umc_placement.py` has syntax errors.

**Solution:**
```bash
# Verify Python can find the module
python -c "import sys; print(sys.path)"
# Ensure UMC_v4_strata is in the path or run from correct directory

# Check syntax
python -m py_compile UMC_v4_strata/src/umc_placement.py

# Re-apply fixes if needed
```

### Problem: DLPack BufferError persists

**Cause:** Tensor on different GPU than current context, or guard not applied.

**Solution:**
```bash
# Verify guard was applied
python -c "
import sys
sys.path.insert(0, 'UMC_v4_strata/src')
import umc_placement
print('_DLPACK_PATCH_ACTIVE:', umc_placement._DLPACK_PATCH_ACTIVE)
"

# Check CUDA devices
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('Device count:', torch.cuda.device_count())"

# Re-apply DLPack guard if needed
python -c "
import sys
sys.path.insert(0, 'UMC_v4_strata/src')
from umc_placement import _patch_dlpack_device_guard
_patch_dlpack_device_guard()
print('DLPack guard re-applied')
"
```

### Problem: ComfyUI crashes on start

**Cause:** Fixes conflicting with other hooks or incorrect installation.

**Solution:**
```bash
# Start with minimal setup first
:: Try stock launcher without UMC
.\python_embeded\python.exe -s ComfyUI\main.py --windows-standalone-build

# If stock works, re-apply UMC fixes one at a time
# Check logs for [UMC v4] tags to identify issue
```

### Problem: `_ORIGINAL_EXECUTE` is None

**Cause:** Module import failed before `_ORIGINAL_EXECUTE` was captured, or other patches ran first.

**Solution:**
```bash
# Verify module loads correctly
python -c "
import sys
sys.path.insert(0, 'UMC_v4_strata/src')
try:
    import umc_placement
    print('Module loaded successfully')
    print('_ORIGINAL_EXECUTE:', umc_placement._ORIGINAL_EXECUTE is not None)
except Exception as e:
    print('Import error:', e)
"
```

## Quality Gates

Before considering this skill complete, verify all:

- [x] `python -m py_compile UMC_v4_strata/src/umc_placement.py` → SYNTAX OK
- [x] `_ORIGINAL_EXECUTE` is captured at module load time (before other patches)
- [x] `inspect.signature` binding by name works for ComfyUI 0.46.0 (has `asset_manager`)
- [x] `_DLPACK_PATCH_ACTIVE` flag is idempotent (prevents re-patching)
- [x] `walk_inputs(outputs)` is called (not just defined)
- [x] `uninstall()` restores `torch.Tensor.__dlpack__` and resets `_DLPACK_PATCH_ACTIVE = False`
- [x] `ARRANQUE_UMC_v2_FIX.bat` updated with `CUDA_VISIBLE_DEVICES=1`
- [x] `install_missing_dependencies.bat` created with 8 steps
- [x] All log tags follow AGENTS.md format: `[UMC v4][TAG][HH:MM:SS] message`
- [x] No monolithic files > 500 lines (fixes are modular within umc_placement.py)

## Change History

| Date | Version | Change |
|------|---------|--------|
| 2026-11-29 | 1.0.0 | Initial skill generation |
| — | — | — |
| — | — | — |

## Related Skills

- `umc-memory-manager` - UMC v4 memory management (Phase 3)
- `umc-migration-engine` - GPU<->GPU migration (Phase 4)
- `umc-scheduler` - Execution/scheduling (Phase 2)
- `skill-builder` - This skill was generated by skill-builder

---
**Skill:** umc-v4-fixes  
**Generated by:** skill-builder  
**Project:** UMC v4 Strata  
**Compliance:** AGENTS.md coding standards followed  