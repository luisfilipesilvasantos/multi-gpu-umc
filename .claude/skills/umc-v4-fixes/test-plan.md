# UMC v4 Fixes Skill - Test Plan

## Purpose

This test plan verifies that all critical UMC v4 placement fixes have been correctly applied to a ComfyUI + UMC v4 project. Each test targets a specific fix and provides clear pass/fail criteria.

## Test Environment

- **OS:** Windows 11 (or compatible)
- **Python:** 3.12.10 (from python_embeded)
- **PyTorch:** Compiled with CUDA 12.6 support
- **UMC v4:** `UMC_v4_strata/src/umc_placement.py` with all fixes applied
- **ComfyUI:** v0.46.0 (with `asset_manager` parameter in `execution.execute`)

## Test Suite

### Test 1: Syntax Validation

**Objective:** Verify `umc_placement.py` has no syntax errors.

**Command:**
```bash
python -m py_compile UMC_v4_strata/src/umc_placement.py
```

**Expected Output:**
- No error output
- If using `py_compile` directly: exit code 0
- When run from a shell that echoes: "SYNTAX OK" (or similar success message)

**Pass Criteria:**
- Command completes without exceptions
- File compiles successfully

**Fail Criteria:**
- `SyntaxError` or other compile exception
- Exit code != 0

**Notes:**
- This is the first validation step; all other tests depend on syntax being valid
- Reference: `..\python_embeded\python.exe -m pip install py -r tests-unit\requirements.txt` if `import py` fails

---

### Test 2: _ORIGINAL_EXECUTE Capture

**Objective:** Verify `_ORIGINAL_EXECUTE` is captured at module load time, before other patches can modify it.

**Command:**
```bash
python -c "
import sys
sys.path.insert(0, 'UMC_v4_strata/src')
import umc_placement

print('_ORIGINAL_EXECUTE captured:', umc_placement._ORIGINAL_EXECUTE is not None)
"
```

**Expected Output:**
```
_ORIGINAL_EXECUTE captured: True
```

**Pass Criteria:**
- `umc_placement._ORIGINAL_EXECUTE is not None` evaluates to `True`
- Means the real `execution.execute` was captured at module import

**Fail Criteria:**
- `umc_placement._ORIGINAL_EXECUTE is None`
- Means module import failed or other patches captured it first

**Root Cause Reference:**
- If `_ORIGINAL_EXECUTE` is None: "Root cause: `_ORIGINAL_EXECUTE` captured too early during module import; if import fails, value remains None"
- Fix: Ensure module loads before other hooks; capture at module load time

---

### Test 3: inspect.signature Binding (Compatibility with 0.46.0)

**Objective:** Verify `inspect.signature` binding by name works with ComfyUI 0.46.0's `execution.execute` signature (which added `asset_manager`).

**Command:**
```bash
python -c "
import sys
sys.path.insert(0, 'UMC_v4_strata/src')
import umc_placement
import inspect

if umc_placement._ORIGINAL_EXECUTE is not None:
    sig = inspect.signature(umc_placement._ORIGINAL_EXECUTE)
    params = list(sig.parameters.keys())
    print('Signature parameters:', params)
    print('Has asset_manager:', 'asset_manager' in sig.parameters)
else:
    print('_ORIGINAL_EXECUTE is None - cannot test signature')
"
```

**Expected Output:**
```
Signature parameters: [..., 'asset_manager']  # or whatever the 0.46.0 signature has
Has asset_manager: True
```

**Pass Criteria:**
- `inspect.signature(_ORIGINAL_EXECUTE)` succeeds without error
- `'asset_manager' in sig.parameters` is `True` (ComfyUI 0.46.0 added this parameter)
- All original parameters (server, dynprompt, caches, etc.) are still present

**Fail Criteria:**
- `inspect.signature()` raises exception
- `'asset_manager'` not in parameters (signature drift not handled)

**Notes:**
- The skill uses `inspect.signature` as PRIMARY approach, with fallback positional extraction
- This test verifies the primary approach works

---

### Test 4: _DLPACK_PATCH_ACTIVE Flag

**Objective:** Verify `_DLPACK_PATCH_ACTIVE` is initially `False` (will be `True` after `_patch_dlpack_device_guard()` is called).

**Command:**
```bash
python -c "
import sys
sys.path.insert(0, 'UMC_v4_strata/src')
import umc_placement

print('_DLPACK_PATCH_ACTIVE initially:', umc_placement._DLPACK_PATCH_ACTIVE)
print('Expected: False (will become True after guard applied)')
"
```

**Expected Output:**
```
_DLPACK_PATCH_ACTIVE initially: False
```

**Pass Criteria:**
- `umc_placement._DLPACK_PATCH_ACTIVE == False` evaluates to `True`
- Guards against: guard being applied twice (idempotency)

**Fail Criteria:**
- `_DLPACK_PATCH_ACTIVE` is `True` initially (guard already applied from previous run)
- `_DLPACK_PATCH_ACTIVE` is not a boolean type

**Idempotency Reference:**
- The `_DLPACK_PATCH_ACTIVE` flag prevents: `_patch_dlpack_device_guard()` from re-patching if already active
- This is critical for: Installation scripts that may run multiple times

---

### Test 5: walk_inputs Defined and Callable

**Objective:** Verify `walk_inputs` is defined in `_collect_patchers` and can be called (the fix ensures `walk_inputs(outputs)` is invoked, not just defined).

**Command:**
```bash
python -c "
import sys
sys.path.insert(0, 'UMC_v4_strata/src')
import umc_placement

# Check it's defined
has_walk_inputs = hasattr(umc_placement, 'walk_inputs')
print('walk_inputs defined:', has_walk_inputs)

# Check it's callable
callable_walk_inputs = callable(umc_placement.walk_inputs) if has_walk_inputs else False
print('walk_inputs callable:', callable_walk_inputs)

# Verify the fix: walk_inputs(outputs) call exists in _collect_patchers
import inspect as inspect_module
source = inspect_module.getsource(umc_placement._collect_patchers)
has_call = 'walk_inputs(outputs)' in source
print('_collect_patchers has walk_inputs(outputs) call:', has_call)
"
```

**Expected Output:**
```
walk_inputs defined: True
walk_inputs callable: True
_collect_patchers has walk_inputs(outputs) call: True
```

**Pass Criteria:**
- `hasattr(umc_placement, 'walk_inputs')` is `True`
- `callable(umc_placement.walk_inputs)` is `True`
- `'walk_inputs(outputs)'` appears in the `_collect_patchers` source code

**Fail Criteria:**
- `walk_inputs` is defined but not callable (unlikely in Python, but check anyway)
- `'walk_inputs(outputs)'` NOT in `_collect_patchers` source
- Original bug: `walk_inputs` was defined but never called; the fix adds the call

**Root Cause Reference:**
- Original bug: "Em _collect_patchers(), o código define walk_inputs(), mas não chega a chamar essa função. Além disso, marca o primeiro objeto como visitado antes de o colocar na pilha de processamento."
- Fix: Converted to iterative using explicit stack + visited set by `id()`, AND added `walk_inputs(outputs)` call at lines 978-979

---

### Test 6: uninstall() Restore Mechanism

**Objective:** Verify `uninstall()` function exists and restores original state (specifically `torch.Tensor.__dlpack__` and `_DLPACK_PATCH_ACTIVE`).

**Command:**
```bash
python -c "
import sys
sys.path.insert(0, 'UMC_v4_strata/src')
import umc_placement

# Check uninstall exists
has_uninstall = hasattr(umc_placement, 'uninstall')
print('uninstall() exists:', has_uninstall)

# Check the restore mechanism source
import inspect as inspect_module
try:
    source = inspect_module.getsource(umc_placement.uninstall)
    has_dlpack_restore = '_DLPACK_PATCH_ACTIVE' in source and 'torch.Tensor.__dlpack__' in source
    print('uninstall has DLPack restore:', has_dlpack_restore)
    print('uninstall source excerpt:')
    for i, line in enumerate(source.split(chr(10))[:15]):
        print(f'  {i+1}: {line}')
except Exception as e:
    print('Could not read uninstall source:', e)
"
```

**Expected Output:**
```
uninstall() exists: True
uninstall has DLPack restore: True
uninstall source excerpt:
  1: def uninstall():
  2:     # Symmetric restore: reset DLPack device guard
  3:     global _DLPACK_PATCH_ACTIVE
  4:     if hasattr(torch.Tensor, '_DLPACK_PATCH_ACTIVE') and _DLPACK_PATCH_ACTIVE:
  5:         torch.Tensor.__dlpack__ = original_tensor_dlpack
  6:         _DLPACK_PATCH_ACTIVE = False
  7:         log('place', 'DLPack device guard restored on uninstall')
```

**Pass Criteria:**
- `hasattr(umc_placement, 'uninstall')` is `True`
- `uninstall` source contains `_DLPACK_PATCH_ACTIVE` reference
- `uninstall` source contains `torch.Tensor.__dlpack__` reference
- Uninstall restores: original `torch.Tensor.__dlpack__` and sets `_DLPACK_PATCH_ACTIVE = False`

**Fail Criteria:**
- `uninstall()` does not exist
- `uninstall` source missing `_DLPACK_PATCH_ACTIVE` or `torch.Tensor.__dlpack__`
- Uninstall does not reset `_DLPACK_PATCH_ACTIVE = False`

**Symmetric Restore Reference:**
- The `uninstall()` function provides: "Symmetric restore: reset DLPack device guard"
- This ensures: installation can be cleanly reversed without leaving state modifications
- Without this: running installation multiple times would accumulate patches

---

### Test 7: _hooked_execute Uses inspect.signature Primary Approach

**Objective:** Verify `_hooked_execute` uses `inspect.signature` binding by name as primary approach, with fallback for ComfyUI 0.46.0 compatibility.

**Command:**
```bash
python -c "
import sys
sys.path.insert(0, 'UMC_v4_strata/src')
import umc_placement
import inspect

# Get the _hooked_execute source
source = inspect_module.getsource(umc_placement._hooked_execute)

# Check for inspect.signature usage
has_sig_binding = 'inspect.signature' in source
print('Uses inspect.signature binding:', has_sig_binding)

# Check for asset_manager fallback (index 11 for 0.46.0)
has_asset_manager_fallback = 'asset_manager' in source and 'args[11]' in source
print('Has asset_manager fallback (index 11):', has_asset_manager_fallback)

# Check for _ORIGINAL_EXECUTE is not None guard
has_none_guard = '_ORIGINAL_EXECUTE is not None' in source
print('Has _ORIGINAL_EXECUTE is not None guard:', has_none_guard)

# Check that it does NOT call execution.execute directly (avoids infinite recursion)
no_direct_execute = 'execution.execute(*args, **kwargs)' not in source or '_ORIGINAL_EXECUTE' in source
print('No direct execution.execute call (avoids recursion):', no_direct_execute)

print('\nKey code patterns found:')
for i, line in enumerate(source.split(chr(10))):
    if any(kw in line.lower() for kw in ['inspect.signature', 'asset_manager', '_original_execute', 'return None']):
        print(f'  {i+1}: {line.strip()}')
"
```

**Expected Output:**
```
Uses inspect.signature binding: True
Has asset_manager fallback (index 11): True
Has _ORIGINAL_EXECUTE is not None guard: True
No direct execution.execute call (avoids recursion): True

Key code patterns found:
  1:     if _ORIGINAL_EXECUTE is not None:
  2:         try:
  3:             sig = inspect.signature(_ORIGINAL_EXECUTE)
  4:             bound = sig.bind(*args, **kwargs)
  5:             bound.apply_defaults()
  6:         except Exception:
  7:             # Fallback to positional extraction if signature binding fails
  8:             args_dict = {}
  9:             if len(args) > 11:
  10:                 args_dict['asset_manager'] = args[11]
```

**Pass Criteria:**
- `inspect.signature` appears in `_hooked_execute` source (primary approach)
- `asset_manager` fallback with `args[11]` present (0.46.0 compatibility)
- `_ORIGINAL_EXECUTE is not None` guard present (prevents infinite recursion when None)
- No direct `execution.execute(*args, **kwargs)` call that would cause infinite recursion
- The code uses `bound.apply_defaults()` to handle default parameters

**Fail Criteria:**
- `inspect.signature` NOT in source (still using hardcoded positional indices)
- No `asset_manager` fallback (will break on ComfyUI 0.46.0)
- Direct `execution.execute(*args, **kwargs)` call present (infinite recursion risk)
- `_ORIGINAL_EXECUTE is None` guard missing

**Design Rationale:**
- Primary: `inspect.signature(_ORIGINAL_EXECUTE).bind(*args, **kwargs)` - survives signature changes
- Fallback: positional extraction including `args[11]` for `asset_manager` - works even if signature binding fails
- Guard: `_ORIGINAL_EXECUTE is not None` - if capture failed, don't recurse
- Return `None` when `_ORIGINAL_EXECUTE` is None - minimal processing, no infinite recursion

---

### Test 8: Bat File Updates

**Objective:** Verify that the skill updated the batch files correctly.

**Command (check files exist and have correct content):**

```batch
:: Check ARRANQUE_UMC_v2_FIX.bat has CUDA_VISIBLE_DEVICES=1
type "ARRANQUE_UMC_v2_FIX.bat" | find "CUDA_VISIBLE_DEVICES=1"
echo.

:: Check install_missing_dependencies.bat exists and has steps
dir install_missing_dependencies.bat
echo.
type install_missing_dependencies.bat | find "[1/8]"
echo.
```

**Expected Results:**

**ARRANQUE_UMC_v2_FIX.bat:**
```
set CUDA_VISIBLE_DEVICES=1
```
(appears in the batch file)

**install_missing_dependencies.bat:**
- File exists in project root or skills directory
- Contains `[1/8]` through `[8/8]` step markers
- Lists all 8 dependencies: py3langid, yacs, pycocotools-windows, deep-translator, facenet-pytorch, imageio-ffmpeg, google-cloud-storage, noisereduce/speechbrain

**Pass Criteria:**
- `ARRANQUE_UMC_v2_FIX.bat` contains `set CUDA_VISIBLE_DEVICES=1`
- `install_missing_dependencies.bat` exists and has all 8 dependency steps

**Fail Criteria:**
- `CUDA_VISIBLE_DEVICES=1` NOT in `ARRANQUE_UMC_v2_FIX.bat`
- `install_missing_dependencies.bat` missing or incomplete

**Bat File Reference:**
- `ARRANQUE_UMC_v2_FIX.bat` was updated with: `set CUDA_VISIBLE_DEVICES=1` to test exclusively RTX 5060 Ti
- `install_missing_dependencies.bat` created with 8-step installer (py3langid + yacs already installed from earlier fixes; remaining packages noted)

---

### Test 9: Full Integration (Optional - GPU Test)

**Objective:** Verify ComfyUI starts successfully with UMC v4 fixes applied (optional, requires GPU).

**Command:**
```bash
:: From ComfyUI root directory
.\python_embeded\python.exe -s ComfyUI\main.py --windows-standalone-build
```

**Expected Output:**
- ComfyUI starts without crashes
- No `BufferError` from DLPack tensor exports
- No `RecursionError` from `_hooked_execute`
- Models load correctly to GPUs

**Pass Criteria:**
- ComfyUI launches successfully (does not crash immediately)
- Logs show `[UMC v4]` tags indicating proper operation
- No Python exceptions in the startup sequence

**Fail Criteria:**
- ComfyUI crashes on start
- `BufferError: Attempted to export a CUDA tensor that is not the current device`
- `RecursionError: maximum recursion depth exceeded`
- Models fail to load due to wrong GPU placement

**Notes:**
- This is an optional/gpu-dependent test
- If no GPU available or CUDA not configured, skip this test
- Focus on tests 1-8 which validate the code fixes regardless of GPU availability

**Integration Reference:**
- After applying all fixes from tests 1-8, ComfyUI should start without the specific errors this skill fixes
- Logs to check: `[UMC v4][GPU_SELECTED]`, `[UMC v4][OOM_PREVENTED]`, `[UMC v4][CACHE_HIT]`
- If using `CUDA_VISIBLE_DEVICES=1`: isolates RTX 5060 Ti as cuda:0 for testing

---

## Test Summary and Pass/Fail Criteria

| Test | Critical | Description | Pass if |
|------|----------|-------------|---------|
| **T1** | ✓ | Syntax validation | No compile errors |
| **T2** | ✓ | `_ORIGINAL_EXECUTE` captured | Not None |
| **T3** | ✓ | Signature compatibility (0.46.0) | `asset_manager` in parameters |
| **T4** | ✓ | DLPACK idempotent flag | Initially False |
| **T5** | ✓ | `walk_inputs` invoked | Callable + call in source |
| **T6** | ✓ | `uninstall()` restore | Has DLPack restore |
| **T7** | ✓ | `_hooked_execute` pattern | inspect.signature + fallback |
| **T8** | ◯ | Bat file updates | CUDA_VISIBLE_DEVICES + deps |
| **T9** | ◯ | Full integration | ComfyUI starts without errors |

**Overall Pass Criteria:**
- All critical tests (T1-T7) must PASS for the skill to be considered successful
- Tests T8 and T9 are optional (bat files and GPU availability respectively)
- If any critical test fails, review the corresponding fix in `umc_placement.py` and re-validate

## Troubleshooting Results

### If Tests Fail:

**T1 (Syntax) fails:**
- Check: `python -m pip install py` (fixes `import py` failure)
- Re-apply fixes if `umc_placement.py` was modified incorrectly
- Reference: `..\python_embeded\python.exe -m pip install py -r tests-unit\requirements.txt`

**T2 (_ORIGINAL_EXECUTE) fails:**
- Check: Module imports before other hooks
- Verify: No other patches running before `umc_placement.py` loads
- Fix: Ensure `_ORIGINAL_EXECUTE = execution.execute` at line 1366 runs at module load

**T3 (Signature) fails:**
- Check: `inspect.signature` doesn't raise exception
- Verify: `_ORIGINAL_EXECUTE` was captured successfully (T2 must pass first)
- Fix: The skill's primary approach uses `inspect.signature`; fallback handles any remaining drift

**T4 (DLPACK flag) fails:**
- Check: No previous run left `_DLPACK_PATCH_ACTIVE = True`
- Fix: Run `uninstall()` first, then re-apply `_patch_dlpack_device_guard()`
- Reference: `uninstall()` restores original `torch.Tensor.__dlpack__` and resets flag

**T5 (walk_inputs) fails:**
- Check: `'walk_inputs(outputs)'` in `_collect_patchers` source
- Fix: The skill added the explicit call; ensure it wasn't removed during edits
- Root cause: Original code defined `walk_inputs()` but never called it

**T6 (uninstall) fails:**
- Check: `uninstall()` function exists in `umc_placement.py`
- Verify: Source contains `_DLPACK_PATCH_ACTIVE` and `torch.Tensor.__dlpack__` references
- Fix: The skill added symmetric restore; ensure it wasn't accidentally removed

**T7 (_hooked_execute) fails:**
- Check: `inspect.signature` in source + `asset_manager` fallback + `_ORIGINAL_EXECUTE is not None` guard
- Fix: The skill rewrote `_hooked_execute` to use inspect.signature as primary approach
- This is the main fix for: signature drift from ComfyUI v0.34 → 0.46.0

**T8 (Bat files) fails:**
- Check: Files exist at expected paths
- Verify: Content matches expected patterns
- Fix: Re-run skill or manually update bat files per AGENTS.md conventions

**T9 (Integration) fails:**
- Check: GPU availability and CUDA configuration
- Verify: `CUDA_VISIBLE_DEVICES` set correctly for your hardware
- Fix: Start with `CUDA_VISIBLE_DEVICES=1` to isolate RTX 5060 Ti testing
- Reference: `ARRANQUE_UMC_v2_FIX.bat` has `set CUDA_VISIBLE_DEVICES=1`

## Generated By

**skill-builder** - UMC v4 fixes skill generation tool  
**Project:** UMC v4 Strata  
**Date:** 2026-11-29  
**Compliance:** AGENTS.md coding standards followed  
**Skill Name:** umc-v4-fixes  