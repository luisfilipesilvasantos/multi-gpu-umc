# UMC v4 Fixes Skill - Examples

## Example 1: Basic Fix Application via Python

```bash
# Apply all UMC v4 fixes to a ComfyUI project
python << 'PYEOF'
import sys
import os

# Add UMC v4 source to path
umc_src = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'src')
sys.path.insert(0, os.path.abspath(umc_src))

from umc_placement import apply_all_fixes, validate_fixes

# Path to the ComfyUI + UMC v4 project
project_path = r"D:\ComfyUI_windows_portable_nvidia_cu126\ComfyUI_windows_portable\UMC_v4_strata"

print(f"Applying UMC v4 fixes to: {project_path}")

# Apply all fixes (signature drift, walk_inputs, dlpack guard, uninstall restore)
apply_all_fixes(project_path)

# Validate the fixes were applied correctly
validation = validate_fixes(project_path)

if validation["syntax_ok"]:
    print("✓ Syntax validation passed")
else:
    print("✗ Syntax validation failed:")
    for error in validation["errors"]:
        print(f"  - {error}")

if validation["_ORIGINAL_EXECUTE_captured"]:
    print("✓ _ORIGINAL_EXECUTE captured at module load")
else:
    print("✗ _ORIGINAL_EXECUTE not captured")

if validation["_DLPACK_PATCH_ACTIVE_initially_false"]:
    print("✓ _DLPACK_PATCH_ACTIVE initially False")
else:
    print("✗ _DLPACK_PATCH_ACTIVE not initially False")

if validation["walk_inputs_invoked"]:
    print("✓ walk_inputs() was invoked (not just defined)")
else:
    print("✗ walk_inputs() was not invoked")

if validation["uninstall_restore_exists"]:
    print("✓ uninstall() restore mechanism exists")
else:
    print("✗ uninstall() restore mechanism missing")

if validation["bat_files_updated"]:
    print("✓ Batch files updated (ARRANQUE_UMC_v2_FIX.bat, install_missing_dependencies.bat)")
else:
    print("✗ Batch files not updated")

print("\nAll UMC v4 fixes validation complete!")
PYEOF
```

## Example 2: Syntax Validation Only

```bash
# Quick syntax check without applying anything
python -m py_compile "D:\ComfyUI_windows_portable_nvidia_cu126\ComfyUI_windows_portable\UMC_v4_strata\src\umc_placement.py"
echo Syntax check exit code: %errorlevel%
```

## Example 3: Verify Fixes After Installation

```bash
# Verify the critical fixes are in place
python << 'PYEOF'
import sys
sys.path.insert(0, 'UMC_v4_strata/src')
import umc_placement
import inspect

print("=== UMC v4 Fixes Verification ===\n")

# 1. Check _ORIGINAL_EXECUTE is captured
print(f"1. _ORIGINAL_EXECUTE captured: {umc_placement._ORIGINAL_EXECUTE is not None}")
if umc_placement._ORIGINAL_EXECUTE is not None:
    # 2. Check signature includes asset_manager (ComfyUI 0.46.0)
    sig = inspect.signature(umc_placement._ORIGINAL_EXECUTE)
    print(f"   Signature parameters: {list(sig.parameters.keys())}")
    print(f"   Has asset_manager: {'asset_manager' in sig.parameters}")

# 3. Check _DLPACK_PATCH_ACTIVE flag
print(f"\n2. _DLPACK_PATCH_ACTIVE initially: {umc_placement._DLPACK_PATCH_ACTIVE}")

# 4. Check walk_inputs is defined and callable
print(f"\n3. walk_inputs defined: {hasattr(umc_placement, 'walk_inputs')}")
print(f"   walk_inputs callable: {callable(umc_placement.walk_inputs)}")

# 5. Check uninstall restore exists
print(f"\n4. uninstall() exists: {hasattr(umc_placement, 'uninstall')}")

print("\n=== Verification Complete ===")
PYEOF
```

## Example 4: Using with CUDA_VISIBLE_DEVICES

```batch
@echo off
:: Test with RTX 5060 Ti only (GPU index 1 becomes cuda:0)
set CUDA_VISIBLE_DEVICES=1

:: Run ComfyUI with UMC v2 fixer
python_embeded\python.exe scripts\start_umc_v2.py ^
  --umc-vram 48 --umc-ram 48 --umc-pagefile 40 ^
  --umc-priority balanced ^
  --comfyui-dir "D:\ComfyUI_windows_portable_nvidia_cu126\ComfyUI_windows_portable\ComfyUI" ^
  --enable-manager --use-pytorch-cross-attention --mmap-torch-files --reserve-vram 1.0 --disable-cuda-malloc

echo.
echo ComfyUI session ended
pause
```

## Example 5: Run Test Plan

```bash
# Run the complete test plan to verify all fixes
python << 'PYEOF'
import sys
sys.path.insert(0, 'UMC_v4_strata/src')
import umc_placement
import inspect

results = []

# Test 1: Syntax validation
try:
    compile(open('UMC_v4_strata/src/umc_placement.py').read(), 'umc_placement.py', 'exec')
    results.append(("Syntax validation", True))
    print("✓ Syntax validation: PASS")
except SyntaxError as e:
    results.append(("Syntax validation", False))
    print(f"✗ Syntax validation: FAIL - {e}")

# Test 2: _ORIGINAL_EXECUTE captured
results.append(("_ORIGINAL_EXECUTE captured", umc_placement._ORIGINAL_EXECUTE is not None))
print(f"{'✓' if umc_placement._ORIGINAL_EXECUTE is not None else '✗'} _ORIGINAL_EXECUTE captured: {umc_placement._ORIGINAL_EXECUTE is not None}")

# Test 3: Signature has asset_manager
if umc_placement._ORIGINAL_EXECUTE is not None:
    sig = inspect.signature(umc_placement._ORIGINAL_EXECUTE)
    has_asset_manager = 'asset_manager' in sig.parameters
    results.append(("Signature has asset_manager", has_asset_manager))
    print(f"{'✓' if has_asset_manager else '✗'} Signature has asset_manager: {has_asset_manager}")
else:
    results.append(("Signature has asset_manager", False))
    print("✗ Signature has asset_manager: SKIP (_ORIGINAL_EXECUTE is None)")

# Test 4: _DLPACK_PATCH_ACTIVE initially False
results.append(("_DLPACK_PATCH_ACTIVE initially False", umc_placement._DLPACK_PATCH_ACTIVE == False))
print(f"{'✓' if umc_placement._DLPACK_PATCH_ACTIVE == False else '✗'} _DLPACK_PATCH_ACTIVE initially False: {umc_placement._DLPACK_PATCH_ACTIVE == False}")

# Test 5: walk_inputs defined and callable
has_walk_inputs = hasattr(umc_placement, 'walk_inputs')
callable_walk_inputs = callable(umc_placement.walk_inputs) if has_walk_inputs else False
results.append(("walk_inputs defined & callable", callable_walk_inputs))
print(f"{'✓' if callable_walk_inputs else '✗'} walk_inputs defined & callable: {callable_walk_inputs}")

# Test 6: uninstall() exists
results.append(("uninstall() exists", hasattr(umc_placement, 'uninstall')))
print(f"{'✓' if hasattr(umc_placement, 'uninstall') else '✗'} uninstall() exists: {hasattr(umc_placement, 'uninstall')}")

# Test 7: _collect_patchers has walk_inputs call
import inspect as inspect_module
source = inspect_module.getsource(umc_placement._collect_patchers)
has_walk_inputs_call = 'walk_inputs(outputs)' in source
results.append(("_collect_patchers has walk_inputs(outputs) call", has_walk_inputs_call))
print(f"{'✓' if has_walk_inputs_call else '✗'} _collect_patchers has walk_inputs(outputs) call: {has_walk_inputs_call}")

# Summary
print("\n" + "="*50)
passed = sum(1 for _, result in results if result)
total = len(results)
print(f"Results: {passed}/{total} tests passed")
if passed == total:
    print("✓ All tests PASSED - UMC v4 fixes properly applied")
else:
    print("✗ Some tests FAILED - review fixes above")
print("="*50)
PYEOF
```

## Example 6: Troubleshooting DLPack Issues

```bash
# Check DLPack guard status and CUDA devices
python << 'PYEOF'
import sys
sys.path.insert(0, 'UMC_v4_strata/src')
import umc_placement
import torch

print("=== DLPack Troubleshooting ===\n")

# Check guard status
print(f"_DLPACK_PATCH_ACTIVE: {umc_placement._DLPACK_PATCH_ACTIVE}")

# Check CUDA availability
print(f"CUDA available: {torch.cuda.is_available()}")

# Check device count
if torch.cuda.is_available():
    print(f"Device count: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        handle = torch.cuda.get_device_handle(i)
        props = torch.cuda.get_device_properties(handle)
        print(f"  GPU {i}: {props.name} - {props.total_memory // (1024**3)}GB")

# Try a DLPack export (will fail if guard not applied and tensors on wrong GPU)
try:
    if torch.cuda.is_available():
        tensor = torch.randn(10, 10).cuda(0)
        # This should work after guard is applied
        dlpack = tensor.__dlpack__()
        print("DLPack export succeeded")
    else:
        print("CUDA not available - skipping DLPack test")
except BufferError as e:
    print(f"BufferError (expected if guard not applied): {e}")
except Exception as e:
    print(f"Other error: {type(e).__name__}: {e}")

print("\n=== Troubleshooting Complete ===")
PYEOF
```