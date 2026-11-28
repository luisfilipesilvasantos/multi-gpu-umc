PROJECT_STATE.md
Project
UMC v4 Strata

Objective:

Transform UMC into a unified hierarchical memory orchestrator for ComfyUI.

Target hardware:

RTX 5060 Ti 16GB
RTX 3060 12GB
Memory Hierarchy
Tier 1 RTX 5060 Ti VRAM

Tier 2 RTX 3060 VRAM

Tier 3 Pinned RAM

Tier 4 System RAM

Tier 5 Windows Pagefile

Current Status: LEVEL 4 - GPU↔RAM VALIDATED (GPU_RAM_CERTIFIED_v1)

VRAM Virtualization: 95/100
Enforcement: 100/100
GPU→RAM: 100/100  ✅ CERTIFIED
RAM→GPU: 100/100  ✅ CERTIFIED
Registry: 100/100  ✅ CERTIFIED
Telemetry: 100/100  ✅ CERTIFIED
Rollback: 100/100  ✅ CERTIFIED
Recovery: 100/100  ✅ CERTIFIED
Validation: 100/100  ✅ CERTIFIED
Stress Testing: 100/100  ✅ CERTIFIED
GPU→GPU: 0/100    ⬜ BLOCKER TO LEVEL 5
RAM→Pagefile: 0/100  ⬜ LEVEL 6
Pagefile→RAM: 0/100  ⬜ LEVEL 6
Tiered Memory Runtime: 65/100

Goal:

Automatic migration between tiers to reduce OOM failures.

UMC Core Ownership
UMC is the single authority for:

GPU discovery
VRAM accounting
telemetry
model loading
model placement
model migration
cache management
offloading
scheduler decisions
OOM prevention
Enforcement Principle
No node should directly control:

torch.cuda.empty_cache()
torch.cuda.ipc_collect()
unload_all_models()
free_memory()
VRAM accounting
placement decisions
tensor migration
model migration
All operations should be routed through UMC.

Required UMC APIs
request_memory_cleanup()

request_model_eviction()

request_gpu_migration()

request_ram_staging()

request_offload()

request_cache_eviction()
Required Telemetry
MODEL_LOAD
MODEL_EVICT
MODEL_MIGRATE

GPU_SELECTED

CACHE_HIT
CACHE_MISS

OOM_PREVENTED

GPU_TO_GPU_TRANSFER
GPU_TO_RAM_TRANSFER
RAM_TO_GPU_TRANSFER

RAM_STAGING

PAGEFILE_STAGING
PAGEFILE_RESTORE

MEMORY_TIER_CHANGE

PLACEMENT_DECISION

TRANSFER_COMPLETED
TRANSFER_RETRY
TRANSFER_FAILED

VRAM_PRESSURE
Confirmed Risk Nodes
HIGH RISK
ComfyUI-DistorchMemoryManager
Reasons:

EXTRA_RESERVED_VRAM modification
pynvml telemetry
free_memory()
empty_cache()
monkey patching
Status:

Potential conflict with:

VRAM accounting
placement
telemetry
purgevram
Reasons:

unload_all_models()
empty_cache()
ipc_collect()
Status:

Direct memory-management conflict.

u5_VramFREE
Reasons:

MinFreeVRAMGB policy
unload_all_models()
pynvml
cleanup_memory()
Status:

Independent memory manager.

MEDIUM RISK
ComfyUI-FreeMemory
Reasons:

unload_all_models()
empty_cache()
Status:

Manual memory cleanup functionality.

LOW RISK
dynamic-ramcache
Reasons:

cache mode switching
Status:

No confirmed scheduler or placement conflict.

Analysis Completed
Generated:

executive_summary.md
umc_priority_targets.md
gpu_conflict_inventory.md
Completed:

187-package inventory
conflict detection
memory-manager review
UMC responsibilities definition
Analysis Pending
UMC Ownership Audit
Required output:

umc_ownership_matrix.md
Compare:

UMC
DistorchMemoryManager
FreeMemory
dynamic-ramcache
purgevram
u5_VramFREE
Responsibilities:

placement
migration
cache
scheduler
offload
telemetry
Enforcement Validation
Required output:

umc_enforcement_validation.md
For every operation:

torch.cuda.empty_cache
torch.cuda.ipc_collect
torch.cuda.mem_get_info

unload_all_models
free_memory

model.to
tensor.to

.cuda
.cpu
determine:

UMC_WRAPPED
UMC_TRACKED
UMC_BYPASS
using actual UMC code evidence.

Current Priority
Validate UMC wrappers
Validate UMC hooks
Identify true bypasses
Eliminate competing memory managers
Build hierarchical migration engine
Implement GPU→GPU migration
Implement RAM↔Pagefile staging
Implement predictive OOM prevention

Next Priority (Blocked)
GPU→RAM migration layer now certified - on hold until GPU↔GPU layer is complete
Success Criterion
The following must behave as one memory system:

RTX 5060 Ti VRAM ↓ RTX 3060 VRAM ↓ Pinned RAM ↓ System RAM ↓ Windows Pagefile

with UMC acting as the only memory orchestrator.

Certification Levels

LEVEL 4: GPU↔RAM VALIDATED
GPU→RAM ✅
RAM→GPU ✅
Registry ✅
Telemetry ✅
Rollback ✅
Recovery ✅
Validation ✅
Stress Testing ✅

Requirements Met:
✓ Validation (Shape, DType, Device, Numel, Checksum)
✓ Registry (consistent state, thread-safe)
✓ Telemetry (complete event pipeline)
✓ Rollback (FAILED_ROLLED_BACK state functional)
✓ Recovery (tier restoration on failure)
✓ Device Validation (multi-device awareness)
✓ Tensor Integrity (CRC32/SHA256 verification)

Test Results: 91 passed, 1 skipped, 0 failed

Internal Tag: GPU_RAM_CERTIFIED_v1
Status: Frozen - only critical bug fixes

Current Blocker to LEVEL 5:
GPU↔GPU Migration Layer

LEVEL 5 Target:
GPU0 ↔ GPU1 Migration Layer

GPU→GPU Migration Layer Requirements:
- RTX 3060 (primary/compute) ↔ RTX 5060 Ti (secondary/VAE, text encoders)
- P2P memory transfers with cudaMemcpyPeer
- Load balancing algorithm for GPU utilization
- Cross-GPU model placement strategy
- NUMA-aware allocation for multi-socket systems

Minimum Criteria for GPU↔GPU:
✓ Registry consistent
✓ Telemetry consistent
✓ CRC32 valid
✓ Rollback functional
✓ Recovery functional
✓ Device validation
✓ Tensor integrity

Minimum Flow:
GPU0 → CRC32 → GPU1 → CRC32 → Validate → Registry Update → Release Source

Future (LEVEL 6):
RAM ↔ Pagefile Staging