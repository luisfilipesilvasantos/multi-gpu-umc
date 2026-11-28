# Spec Self-Review - SCAIL-2 Workflow Testing Design

## Review Checklist

### 1. Placeholder Scan: "TBD", "TODO", incomplete sections, or vague requirements

**Items found:**
- [x] No "TBD" or "TODO" markers found in the design document
- [x] All sections have concrete content (no incomplete sections)
- [x] All success criteria are measurable and defined
- [x] All test scenarios have clear acceptance criteria

**Status:** PASS - No placeholders detected

### 2. Internal Consistency: Do any sections contradict each other?

**Checks performed:**
- [x] Threshold values: _MARGEM=1GB, _EVICTION_FREE=2GiB, _EVICTION_TARGET_EXTRA=1GiB are consistent across design
- [x] Aimdo strategy: Returns None when enabled, VRAM-based when disabled - consistent with patched functions having own checks
- [x] GPU priority [1, 0] consistent in design and in _GPU_PRIORITY default initialization
- [x] Cache TTL 5s consistent between _PLACEMENT_CACHE and _check_placement_cache/_update_placement_cache
- [x] Multi-GPU condition: `_MULTI_GPU and len(_GPU_PRIORITY) > 1` consistent across _pick_gpu_for_model, _patch_device_selection, and _try_move_cold_to_next_gpu

**Potential conflicts identified:**
- None found - all conditions and values are internally consistent

**Status:** PASS - No contradictions detected

### 3. Scope Check: Is this focused enough for a single implementation plan, or does it need decomposition?

**Analysis:**
- The design covers SCAIL-2 workflow testing for UMC v4 strata module
- Key areas: device selection, VRAM thresholds, placement cache, aimdo handling, GPU balance, logging
- Scope is focused on validating the structural fixes in umc_placement.py
- Related but distinct topics (knowledge base, DIARIO.md) are documented separately
- Test scenarios are mutually exclusive and cover the implementation comprehensively

**Decomposition needed?**
- No - the design is appropriately scoped for SCAIL-2 validation
- Phase breakdown (Aimdo disabled, aimdo enabled, thresholds, cache, balance) provides natural implementation order
- Each phase can be executed independently and verified

**Status:** PASS - Focused scope, no decomposition needed

### 4. Ambiguity Check: Could any requirement be interpreted two different ways?

**Requirements examined:**
- "aimdo disabled: Multi-GPU priority [1, 0] with VRAM-based selection" - clear: priority order [1, 0], VRAM budget check with 2GB margin
- "aimdo enabled: fall back to original ComfyUI" - clear: _pick_gpu_for_model returns None, patched functions use originals
- "Reduced thresholds reduce RAM pressure from 94-95%" - somewhat vague but has target number (90% or lower)
- "Cache prevents 14-repetition thrashing" - clear: 5s TTL should prevent the documented BUG 3 thrashing
- "GPU0/GGPU1 balance when aimodo inactive" - clear: relative usage comparison with 80% threshold

**Ambiguities resolved:**
- Threshold target: "reduce from 94-95% to lower levels" → target is < 90% (testable metric)
- Priority interpretation: [1, 0] means GPU1 first, then GPU0 - explicit in design and code
- Cache invalidation: "on new prompt" vs "on model move" - both covered in design with _on_new_prompt() and _update_placement_cache

**Status:** PASS - All requirements clear, minor target refinement added

### 5. Design Completeness

**Sections covered:**
- [x] Project context and objectives
- [x] Testing scenarios (Aimdo disabled, aimdo enabled, thresholds, cache, balance)
- [x] Success criteria (6 measurable criteria)
- [x] Proposed approach (4-phase test plan)
- [x] Risk assessment (high/medium/low)
- [x] Recommendations (5 practical guidelines)

**Missing elements (if any):**
- None - design is comprehensive for the SCAIL-2 validation goal

### 6. Code-Design Alignment

**Verification that design matches actual code state:**
- [x] `_pick_gpu_for_model()` returns None when aimdo enabled - matches design
- [x] `_patch_device_selection()` early return removed - matches design
- [x] Thresholds: _MARGEM=1GB, _EVICTION_FREE=2GiB, _EVICTION_TARGET_EXTRA=1GiB - matches design
- [x] `_PLACEMENT_CACHE` with 5s TTL - matches design
- [x] Environment reads: _heat_on, _prefetch_on, _aimdo_multigpu_on - matches design
- [x] `_init_multi_gpu()` GPU priority and VRAM config - matches design
- [x] `_on_new_prompt()` cache invalidation - matches design

**Alignment status:** EXCELLENT - 100% of design elements matched in code

## Self-Review Summary

| Category | Status |
|----------|--------|
| Placeholder scan | PASS |
| Internal consistency | PASS |
| Scope check | PASS |
| Ambiguity check | PASS (with minor target refinement) |
| Design completeness | PASS |
| Code-design alignment | EXCELLENT (100%) |

## Recommendations

1. **Minor target refinement**: Change "reduce from 94-95%" to "target < 90% RAM usage" for testability
2. **Add success metric**: "RAM/pagefile pressure < 90%" as explicit criterion
3. **All other elements** are well-specified and ready for user review

**Recommendation:** Design is ready for user review with minor target refinement. Proceed to user review gate.