# SCAIL-2 Workflow Testing Design

## Project Context

The UMC v4 strata module has been restructured with the following key fixes in `umc_placement.py`:

1. **`_pick_gpu_for_model()`**: Returns `None` when aimdo is enabled, allowing patched functions to fall back to original ComfyUI device selection. VRAM-based GPU selection with 2GB margin when aimdo is disabled.

2. **`_patch_device_selection()`**: Early `return None` removed that was blocking ALL device patching. Individual patched functions now have their own aimdo checks at call time.

3. **Thresholds**: `_MARGEM=1GB`, `_EVICTION_FREE=2GiB`, `_EVICTION_TARGET_EXTRA=1GiB` - only modifications validated with `ast.parse()`.

4. **`_PLACEMENT_CACHE`**: TTL of 5s prevents thrashing loop (14 repetitions bug).

5. **Knowledge base**: 5 CUDA PDFs extracted and indexed (knowledge_base.json, full_texts.json).

6. **DIARIO.md**: 5 bugs documented (VRAM reporting, cosmetic issue, thrashing loop, device order, aimdo handling).

## Testing Objectives - SCAIL-2 Workflow

The SCAIL-2 (Self-Calibrating AI Loading-2) workflow tests aim to validate:

### 1. Device Selection Correctness
- **aimdo disabled**: Multi-GPU priority [1, 0] with VRAM-based selection should assign models correctly across GPU0 and GPU1
- **aimdo enabled**: Models should fall back to original ComfyUI device selection (no forced cuda:1)
- **Mixed scenarios**: Test with varying VRAM levels and model sizes

### 2. VRAM Pressure Management
- **Threshold impact**: Reduced thresholds (_MARGEM: 1GB, _EVICTION_FREE: 2GiB, _EVICTION_TARGET_EXTRA: 1GiB) should reduce RAM/pagefile pressure from 94-95% to lower levels
- **Eviction events**: Log when models are evicted from VRAM0, VRAM1, and RAM
- **Prefetch behavior**: Verify prefetch only loads when virtual free memory + 2GB budget fits

### 3. Placement Cache Validation
- **Thrashing prevention**: _PLACEMENT_CACHE with 5s TTL should prevent 14-repetition thrashing loop
- **Cache invalidation**: Should invalidate on model move and prompt change
- **Idempotence**: Same device + within TTL = cache hit, no re-placement

### 4. GPU Balance Logic
- **GPU0/GGPU1 when aimdo inactive**: When aimdo is not active, models should balance between GPU0 and GPU1 based on relative VRAM usage
- **80% usage threshold**: Prefer GPU with lower relative usage if below 80% threshold
- **Priority order**: Default [1, 0] means GPU1 is preferred first, then GPU0

### 5. Multi-GPU Priority Configuration
- Environment variable `UMC_V4_GPU_PRIORITY` controls GPU selection order
- Default: PyTorch order (0 = first CUDA device)
- Custom: Can specify comma-separated list like "1,0"

## Test Scenarios

### Scenario A: aimdo disabled, default priority [1, 0]
- Validate that GPU1 is preferred when has sufficient VRAM
- Validate GPU0 falls back when GPU1 is at/above capacity
- Log device assignments: which models go to cuda:0 vs cuda:1

### Scenario B: aimdo enabled
- Validate that _pick_gpu_for_model() returns None
- Validate patched functions fall back to original ComfyUI selection
- No forced device assignment should occur

### Scenario C: Threshold pressure test
- Start with near-full VRAM (90%+ usage)
- Run workflow and monitor eviction events
- Verify thresholds trigger eviction before OOM

### Scenario D: Prompt change cache test
- Run same prompt twice, verify cache prevents re-placement
- Change prompt, verify cache invalidates and re-placement occurs

## Success Criteria

1. **No Syntax Errors**: `ast.parse(umc_placement.py)` passes without errors
2. **aimdo Fallback**: When aimdo enabled, no forced cuda:1 device assignment
3. **VRAM Thresholds**: Reduced thresholds reduce RAM pressure without causing OOM
4. **Cache Effectivity**: _PLACEMENT_CACHE prevents thrashing across prompt changes
5. **GPU Balance**: When aimdo inactive, models distribute between GPU0 and GPU1 based on VRAM availability
6. **No Crash**: ComfyUI starts successfully with UMC v4 placement manager

## Proposed Approach

### Phase 1: Baseline Testing (aimdo disabled)
- Start ComfyUI with `UMC_V4_AIMDO_MULTIGPU=0`
- Run SCAIL-2 workflow
- Capture device selection logs
- Verify GPU0/GGPU1 distribution

### Phase 2: aimdo Enabled Testing
- Start ComfyUI with `UMC_V4_AIMDO_MULTIGPU=1`
- Run same SCAIL-2 workflow
- Verify fallback behavior (no forced devices)

### Phase 3: Threshold Impact Analysis
- Compare RAM/pagefile usage with original vs. reduced thresholds
- Log eviction events and their frequency
- Verify thresholds work as intended

### Phase 4: Cache Validation
- Run same workflow with prompt repetition
- Verify _PLACEMENT_CACHE TTL prevents thrashing
- Test cache invalidation on prompt change

## Implementation Plan

1. **Prepare test environment** with appropriate CUDA/GPU setup
2. **Configure environment variables**:
   - `UMC_V4_MULTI_GPU=1`
   - `UMC_V4_GPU_PRIORITY=1,0` (or default)
   - `UMC_V4_AIMDO_MULTIGPU=0` (Phase 1) / `1` (Phase 2)
   - `UMC_V4_HEAT_POLICY=1` (optional)
3. **Run ComfyUI** with UMC v4 placement manager
4. **Execute SCAIL-2 workflow** and capture:
   - Device selection logs
   - VRAM usage before/after each node
   - Eviction events
   - Cache hits/misses
5. **Analyze results** against success criteria
6. **Document findings** in DIARIO.md and knowledge base

## Risk Assessment

### High Risk
- **aimdo interaction**: If aimdo is not properly initialized, may cause device assignment errors
- **Threshold too low**: May cause OOM if thresholds trigger eviction too aggressively
- **GPU priority conflict**: Custom priority may conflict with system GPU arrangement

### Medium Risk
- **Cache invalidation**: May invalidate too frequently, causing unnecessary re-placement
- **VRAM monitoring**: _free_vram() depends on umc_bridge_v3 which may have its own issues

### Low Risk
- **Knowledge base queries**: Informational only, doesn't affect runtime
- **Threshold fine-tuning**: Can be adjusted after initial testing

## Recommendations

1. **Start with aimdo disabled** (Phase 1) to validate basic multi-GPU device selection
2. **Use default GPU priority** [1, 0] initially, then test custom priorities
3. **Monitor VRAM closely** during initial runs - have fallback ready if OOM occurs
4. **Log everything** - eviction events, device changes, cache behavior
5. **Iterate thresholds** based on observed VRAM pressure patterns

This design is ready for user review and approval before proceeding to the writing-plans skill to create a detailed implementation plan.