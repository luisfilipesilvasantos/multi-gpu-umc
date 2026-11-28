# UMC CUDA Integration Plan
**Engineering Guidance from Advanced CUDA Programming (NVIDIA 2010) → UMC v4 Multi-GPU Development**

---

## Executive Summary

This document translates NVIDIA's Advanced CUDA Programming concepts (2010, Fermi-era) into actionable engineering guidance for UMC v4's multi-GPU VRAM management, placement decisions, memory migration, and transfer optimization. The document maps 16 CUDA concepts to UMC modules, provides a comparison table with priority/expected gains, and delivers a 4-phase implementation roadmap.

**Scope:** Engineering integration plan only — no code modifications.

---

## 1. CUDA Concept Extraction & UMC Mapping

### 1.1 SIMT Architecture & Warps

| Aspect | Details |
|--------|---------|
| **CUDA Concept** | Threads execute in groups of 32 (warps); divergent branches serialize within warp |
| **UMC Module Affected** | `umc_gpu_scheduler.py`, `umc_transfer_manager.py` |
| **Expected Benefit** | Optimal thread block sizing for copy kernels; avoid warp divergence in placement decision logic |
| **Implementation Difficulty** | Low — applies to custom CUDA kernels if UMC writes them; otherwise informational |

**UMC Application:** When implementing GPU-to-GPU transfer kernels, launch with warp-aligned thread counts (multiples of 32). Avoid conditional logic with granularity < warp size in hot paths.

---

### 1.2 Global Memory Throughput & Coalescing

| Aspect | Details |
|--------|---------|
| **CUDA Concept** | Transaction sizes: 32B, 64B, 128B. Half-warp (16 threads) coalescing. Alignment impact: 0 offset = 76 GB/s, 8-word offset = 57 GB/s (75%), other offsets = 46 GB/s (61%) |
| **UMC Module Affected** | `umc_transfer_manager.py`, `umc_memory_manager.py` |
| **Expected Benefit** | 20-40% bandwidth improvement for model weight transfers; critical for PCIe-limited multi-GPU |
| **Implementation Difficulty** | Medium — requires tensor layout analysis and padding strategies |

**UMC Application:**
- Ensure model weight tensors are aligned to 128B boundaries before transfer
- Use `cudaMemcpyPeerAsync` with properly aligned source/destination pointers
- For UNet/VAE weight loading, pad allocations to 128B multiples
- Monitor transaction size distribution via Visual Profiler counters (`gld_32/64/128b`)

---

### 1.3 Launch Configuration & Occupancy

| Aspect | Details |
|--------|---------|
| **CUDA Concept** | 512+ threads/SM optimal (GT200); <192 threads/SM fails to hide arithmetic latency; occupancy calculator for register/shared memory tradeoffs |
| **UMC Module Affected** | `umc_transfer_manager.py`, `umc_cuda_runtime.py` |
| **Expected Benefit** | Maximizes copy kernel throughput; hides PCIe latency during concurrent transfers |
| **Implementation Difficulty** | Low — configuration tuning for any custom kernels |

**UMC Application:**
- For async copy kernels: 256 threads/block, 4+ blocks/SM (512+ threads/SM)
- Use CUDA Occupancy Calculator for register/shared memory budgeting
- Prioritize occupancy over single-thread performance for memory-bound copy ops

---

### 1.4 Shared Memory & Bank Conflicts

| Aspect | Details |
|--------|---------|
| **CUDA Concept** | 16 banks (GT200), 32-bit wide. Successive 32-bit words → different banks. Broadcast: multiple threads read same word (no conflict). n-way conflict: n threads access same bank → serialization |
| **UMC Module Affected** | `umc_transfer_manager.py` (if custom copy kernels) |
| **Expected Benefit** | Eliminate shared memory bottlenecks in staged copy kernels |
| **Implementation Difficulty** | Low — design-time consideration for kernel writers |

**UMC Application:**
- If UMC implements custom copy kernels using shared memory staging: ensure threadIdx.x maps to unique banks
- Use padding (e.g., `__shared__ float smem[BLOCK_SIZE + 1]`) to avoid bank conflicts
- Leverage broadcast for common parameters (model size, offsets)

---

### 1.5 Instruction Throughput & Control Flow

| Aspect | Details |
|--------|---------|
| **CUDA Concept** | Warp divergence serializes execution paths. Branch granularity < warp size = bad. Branch granularity = multiple of warp size = good. |
| **UMC Module Affected** | `umc_gpu_scheduler.py`, `umc_placement.py` (Python logic) |
| **Expected Benefit** | Informational — Python host code not affected, but relevant for any CUDA kernels |
| **Implementation Difficulty** | N/A — host-side Python |

**UMC Application:**
- Avoid fine-grained conditionals in custom CUDA kernels
- Structure placement logic to minimize divergent paths within warps

---

### 1.6 Pinned (Non-Pageable) Memory

| Aspect | Details |
|--------|---------|
| **CUDA Concept** | `cudaHostAlloc`/`cudaFreeHost` enables ~6 GB/s PCIe 2.0 throughput, async memcopies with CPU/GPU, zero-copy mapping. Pinned memory removed from host virtual memory. |
| **UMC Module Affected** | `umc_transfer_manager.py`, `umc_memory_manager.py` |
| **Expected Benefit** | 2-3x faster host→device model loading; enables async overlap with computation |
| **Implementation Difficulty** | Medium — requires allocation strategy changes, memory pressure awareness |

**UMC Application:**
- **Host→GPU model loading**: Allocate staging buffers with `cudaHostAlloc` instead of `malloc`
- **Zero-copy for small tensors**: Map pinned host memory into GPU address space for fine-grained overlap
- **RAM spillover path**: Use pinned memory as intermediate staging for VRAM→RAM→VRAM transfers
- **Memory pressure**: Track pinned allocation count; limit to avoid exhausting physical RAM

---

### 1.7 Streams & Async Memory Copies

| Aspect | Details |
|--------|---------|
| **CUDA Concept** | Default API: kernel launches async, memcopies block CPU, calls serialized. Streams enable: async D2H/H2D memcopies, concurrent kernel+memcopy execution. Stream = ordered sequence on GPU. |
| **UMC Module Affected** | `umc_transfer_manager.py`, `umc_cuda_runtime.py`, `umc_gpu_scheduler.py` |
| **Expected Benefit** | Overlap weight loading with computation; pipeline multi-GPU transfers |
| **Implementation Difficulty** | High — requires stream lifecycle management, synchronization design |

**UMC Application:**
- **Per-GPU stream pools**: Compute stream + transfer stream per GPU
- **Pipeline transfers**: While GPU0 computes UNet, GPU1 loads VAE weights on transfer stream
- **Stream priorities**: High priority for critical path transfers, low for background prefetch
- **Synchronization**: Events for cross-stream dependencies (`cudaEventRecord`/`cudaEventSynchronize`)

---

### 1.8 Overlapping Kernel Execution with Memory Copies

| Aspect | Details |
|--------|---------|
| **CUDA Concept** | Requirements: pinned memory, CC ≥ 1.1, kernel+memcopy on different non-zero streams. Dispatch order matters: calls dispatched if resources available AND preceding calls in same stream finished. Blocking one type blocks all of that type across streams. |
| **UMC Module Affected** | `umc_transfer_manager.py`, `umc_gpu_scheduler.py` |
| **Expected Benefit** | Hide transfer latency behind computation; 30-50% effective throughput improvement |
| **Implementation Difficulty** | High — complex scheduling, dependency tracking |

**UMC Application:**
- **Prefetch pipeline**: Launch weight transfer on stream 1, computation on stream 0
- **Multi-GPU pipeline**: GPU0 computes while GPU1 receives next model component
- **Call sequencing**: Issue transfers early, compute later; use events for synchronization
- **Avoid**: Multiple concurrent memcopies of same type (they serialize)

---

### 1.9 Fermi Architecture: Cached Memory Hierarchy

| Aspect | Details |
|--------|---------|
| **CUDA Concept** | L1 cache per SM (configurable 16/48KB shared+L1), unified L2 cache (768KB). Helps unaligned/strided access, register spilling. |
| **UMC Module Affected** | `umc_memory_manager.py`, `umc_gpu_diagnostics.py` |
| **Expected Benefit** | Reduces pressure on perfect coalescing; improves performance for irregular access patterns |
| **Implementation Difficulty** | Low — automatic on Fermi+ (RTX 3060/5060 Ti are Ampere/Ada) |

**UMC Application:**
- Modern GPUs (RTX 3060/5060 Ti) have L1/L2 — less sensitive to perfect coalescing
- Still optimize for coalescing but L2 provides safety net
- Diagnostic: monitor L2 hit rate via profiler for transfer efficiency

---

### 1.10 Fermi: Concurrent Kernel Execution

| Aspect | Details |
|--------|---------|
| **CUDA Concept** | Multiple kernels execute simultaneously via GigaThread scheduler. 10x faster context switch. Dual DMA engines for simultaneous CPU↔GPU transfers. |
| **UMC Module Affected** | `umc_gpu_scheduler.py`, `umc_transfer_manager.py` |
| **Expected Benefit** | True multi-GPU concurrent execution; pipeline UNet on GPU0 + VAE on GPU1 simultaneously |
| **Implementation Difficulty** | High — requires ComfyUI execution engine modifications |

**UMC Application:**
- **True multi-GPU inference**: UNet on cuda:0, VAE on cuda:1 executing concurrently
- **Requires**: ComfyUI execution graph modifications to support parallel node execution
- **Dual DMA**: Simultaneous H2D on both GPUs for model loading phase

---

### 1.11 Fermi: Unified 64-bit Addressing

| Aspect | Details |
|--------|---------|
| **CUDA Concept** | Single 64-bit virtual address space across all GPUs + CPU. Enables `cudaMemcpyPeer` without staging. |
| **UMC Module Affected** | `umc_transfer_manager.py`, `umc_memory_manager.py` |
| **Expected Benefit** | Simplifies P2P transfers; direct GPU↔GPU pointers |
| **Implementation Difficulty** | Low — automatic on modern CUDA |

**UMC Application:**
- Direct `cudaMemcpyPeerAsync` between GPU buffers
- No need for host staging buffers for inter-GPU transfers
- Works with `cudaMallocManaged` for unified allocations

---

### 1.12 CUDA Memory Pools (CUDA 11.2+)

| Aspect | Details |
|--------|---------|
| **CUDA Concept** | `cudaMemPoolCreate` with `cudaMemPoolAttrAllocationLimit` for budget enforcement. Oversubscription flag for RAM fallback. `cudaMemPoolAlloc`/`Free` stream-ordered. |
| **UMC Module Affected** | `umc_memory_manager.py` (core), `umc_transfer_manager.py` |
| **Expected Benefit** | Per-GPU VRAM budget enforcement; automatic RAM/pagefile spillover; reduced allocation overhead |
| **Implementation Difficulty** | Medium — requires pool lifecycle management |

**UMC Application:**
- **Per-GPU pool creation**: One pool per GPU with budget = `UMC_V4_VRAM_PER_GPU[gpu]`
- **Allocation limit**: `cudaMemPoolSetAttribute(pool, cudaMemPoolAttrAllocationLimit, budget_bytes)`
- **Oversubscription**: Enable for RAM fallback via `cudaMemPoolCtorFlagEnableOversubscription`
- **Stream-ordered alloc**: Use `cudaMemPoolAlloc` on transfer stream for overlap

---

### 1.13 P2P / NVLink Direct GPU-to-GPU Transfers

| Aspect | Details |
|--------|---------|
| **CUDA Concept** | `cudaDeviceCanAccessPeer()` + `cudaDeviceEnablePeerAccess()`. `cudaMemcpyPeerAsync` with source GPU stream. 50-100 GB/s on NVLink vs 2-4 GB/s host-staged. Same PCIe root complex required. |
| **UMC Module Affected** | `umc_transfer_manager.py`, `umc_multigpu_tools.py`, `umc_nvml_bridge.py` |
| **Expected Benefit** | 10-25x faster inter-GPU model transfers; eliminates CPU bottleneck |
| **Implementation Difficulty** | Medium — topology detection, enablement, error handling |

**UMC Application:**
- **Startup**: Detect P2P capability between all GPU pairs
- **Enable**: `cudaDeviceEnablePeerAccess(peer, 0)` on both directions
- **Transfer**: Use source GPU stream: `cudaSetDevice(src); cudaMemcpyPeerAsync(dst, dst_gpu, src, src_gpu, size, stream)`
- **Fallback**: Host-staged copy if P2P not supported (different PCIe root complex)

---

### 1.14 Unified Memory & Prefetching

| Aspect | Details |
|--------|---------|
| **CUDA Concept** | `cudaMallocManaged` for single allocation across devices. `cudaMemPrefetchAsync(ptr, size, device, stream)` for explicit migration. `cudaMemAdvise` for hints (preferred location, accessed by, read-mostly). Page Migration Engine (PME) handles faults. |
| **UMC Module Affected** | `umc_memory_manager.py`, `umc_transfer_manager.py`, `umc_gpu_diagnostics.py` |
| **Expected Benefit** | Simplified spillover to RAM/pagefile; explicit prefetch eliminates page fault latency |
| **Implementation Difficulty** | Medium — requires migration strategy, prefetch scheduling |

**UMC Application:**
- **Model weights**: Allocate via `cudaMallocManaged` for automatic spillover
- **Prefetch**: Before inference, `cudaMemPrefetchAsync(unet_weights, size, target_gpu, stream)`
- **Advise**: `cudaMemAdviseSetPreferredLocation(gpu)` for UNet, `cudaMemAdviseSetReadMostly()` for weights
- **Diagnostic**: Monitor page faults in `UMC_DEBUG_GPU_PLACEMENT=1` mode

---

### 1.15 Memory Migration & Prefetching (PME)

| Aspect | Details |
|--------|---------|
| **CUDA Concept** | Migration cost model: PCIe bandwidth × size + page fault overhead. Prefetch eliminates faults. Explicit migration preferred over on-demand. |
| **UMC Module Affected** | `umc_transfer_manager.py`, `umc_gpu_scheduler.py` |
| **Expected Benefit** | Predictable latency; no surprise stalls during inference |
| **Implementation Difficulty** | Medium — requires transfer time estimation, scheduling |

**UMC Application:**
- **Transfer time estimator**: `estimate_transfer_time(src_gpu, dst_gpu, size_gb)` using PCIe/NVLink bandwidth
- **Prefetch scheduling**: Launch prefetch N seconds before model needed (based on estimate)
- **Fallback**: If prefetch incomplete, allow on-demand with warning

---

### 1.16 Concurrent Execution & Stream Overlap (Synthesis)

| Aspect | Details |
|--------|---------|
| **CUDA Concept** | Combine: streams for async copies, concurrent kernels, dual DMA, P2P, pinned memory. Pipeline: H2D on GPU0 stream 1, compute on GPU0 stream 0, P2P to GPU1 on GPU0 stream 1, compute on GPU1 stream 0. |
| **UMC Module Affected** | `umc_gpu_scheduler.py`, `umc_transfer_manager.py`, `umc_cuda_runtime.py` |
| **Expected Benefit** | End-to-end pipeline: load UNet on GPU0 while VAE loads on GPU1, compute both concurrently |
| **Implementation Difficulty** | Very High — requires full execution engine redesign |

**UMC Application:**
- **Phase 4 target**: True concurrent multi-GPU inference
- **Intermediate**: Phase 2-3 pipeline transfers with single-GPU compute

---

## 2. CUDA Feature Comparison Table

| CUDA Feature | Current UMC Status | Can Improve UMC? | Priority | Expected Gain |
|--------------|-------------------|------------------|----------|---------------|
| **SIMT/Warps** | Not applicable (Python) | Indirect (kernel design) | Low | N/A |
| **Memory Coalescing** | Not optimized | ✅ Yes | **High** | 20-40% bandwidth |
| **Launch Config/Occupancy** | Not applicable | Indirect | Low | N/A |
| **Shared Memory/Bank Conflicts** | Not applicable | Indirect | Low | N/A |
| **Pinned Memory** | Not used | ✅ **Critical** | **P0** | 2-3x H2D speed |
| **Streams/Async Copies** | Basic (single stream) | ✅ **Critical** | **P0** | Overlap transfer/compute |
| **Stream Priorities** | Not used | ✅ Yes | **P1** | Critical path priority |
| **Copy-Compute Overlap** | Not implemented | ✅ **Critical** | **P0** | 30-50% latency hide |
| **L1/L2 Cache (Fermi+)** | Automatic | Informational | Low | Safety net |
| **Concurrent Kernels** | Not used | ✅ Yes (Phase 4) | **P3** | True multi-GPU exec |
| **Unified 64-bit Addressing** | Automatic | ✅ Yes | **P1** | Simplifies P2P |
| **Memory Pools (CUDA 11.2+)** | Not used | ✅ **Critical** | **P0** | Budget enforcement + oversubscription |
| **P2P / NVLink** | Not enabled | ✅ **Critical** | **P0** | 10-25x inter-GPU speed |
| **Unified Memory** | Not used | ✅ Yes | **P1** | Simplified spillover |
| **Prefetch/Advise** | Not used | ✅ **Critical** | **P0** | Zero page fault latency |
| **Memory Migration (PME)** | Not used | ✅ Yes | **P1** | Predictable transfers |

**Priority Legend:**
- **P0** = Must have for functional multi-GPU
- **P1** = High value for performance
- **P2** = Nice to have
- **P3** = Future/Phase 4

---

## 3. NVIDIA Recommendations: UMC Improvement Analysis

### 3.1 GPU→GPU Transfers (P2P / cudaMemcpyPeerAsync)

**NVIDIA Recommendation:** Use `cudaMemcpyPeerAsync` with source GPU stream after enabling peer access. 50-100 GB/s on NVLink vs 2-4 GB/s host-staged.

**UMC Current State:** Not implemented. Transfers likely go through host (slow).

**Improvement Path:**
1. Detect P2P capability at startup (`cudaDeviceCanAccessPeer` for all pairs)
2. Enable peer access bidirectionally for capable pairs
3. Implement `transfer_manager.gpu_to_gpu_transfer(src_tensor, dst_gpu, stream)`
4. Use source GPU stream: `cudaSetDevice(src); cudaMemcpyPeerAsync(...)`
5. Fallback to host-staged for non-P2P pairs (different PCIe root)

**Expected Gain:** 10-25x faster model shard transfers between GPUs.

---

### 3.2 Concurrent Execution (Concurrent Kernels)

**NVIDIA Recommendation:** Fermi+ supports concurrent kernel execution via GigaThread scheduler. Multiple kernels + dual DMA transfers simultaneously.

**UMC Current State:** Single-GPU execution model. ComfyUI executes nodes sequentially.

**Improvement Path:**
- **Phase 2-3**: Pipeline transfers (overlap H2D with compute on same GPU)
- **Phase 4**: True concurrent multi-GPU — requires ComfyUI execution engine modification to support parallel node execution on different devices
- Use stream priorities to ensure critical path (UNet) gets resources

**Expected Gain:** Near-linear scaling for independent model components (UNet on GPU0 + VAE/TE on GPU1).

---

### 3.3 Stream Overlap (Copy-Compute Concurrency)

**NVIDIA Recommendation:** Pinned memory + async memcopy on stream 1 + kernel on stream 0. Dispatch order: issue transfers early, compute later.

**UMC Current State:** Synchronous blocking transfers.

**Improvement Path:**
1. Allocate pinned staging buffers for model loading
2. Create per-GPU stream pools: `compute_stream`, `transfer_stream`, `prefetch_stream`
3. Implement `prefetch_model(model_id, target_gpu)` using async copy on transfer stream
4. Schedule prefetch ahead of execution (dependency analysis from ComfyUI graph)
5. Synchronize with events before model use

**Expected Gain:** Hide 50-80% of model loading latency behind computation.

---

### 3.4 Pinned Memory (cudaHostAlloc)

**NVIDIA Recommendation:** Pinned memory enables ~6 GB/s PCIe 2.0, async copies, zero-copy mapping.

**UMC Current Standard:** Pageable `malloc`/`free` for host buffers.

**Improvement Path:**
1. Replace host staging buffers with `cudaHostAlloc` in `transfer_manager`
2. Track pinned memory usage; enforce limit (e.g., 4GB max) to avoid system pressure
3. Use zero-copy mapping for small/frequent tensors (embeddings, control nets)
4. Free with `cudaFreeHost` after transfer completes

**Expected Gain:** 2-3x faster host→GPU model loading; enables async overlap.

---

### 3.5 Memory Throughput Optimization (Coalescing)

**NVIDIA Recommendation:** Align to 128B boundaries. Perfect coalescing = 76 GB/s (GT200). Misaligned = 46-57 GB/s (61-75%).

**UMC Current State:** No alignment strategy for tensor transfers.

**Improvement Path:**
1. Analyze model weight tensor layouts (typically contiguous but may have odd sizes)
2. Pad allocations to 128B multiples in `memory_manager`
3. For `cudaMallocManaged` unified allocations, ensure alignment
4. Monitor via profiler counters (`gld_128b` vs `gld_32b/64b`)

**Expected Gain:** 20-40% bandwidth improvement for weight transfers.

---

### 3.6 Memory Coalescing (Detailed)

**NVIDIA Recommendation:** Half-warp (16 threads) coalescing. Transaction sizes 32B/64B/128B. Reduce transaction size when possible.

**UMC Application:** Primarily relevant if UMC implements custom CUDA copy kernels. For standard `cudaMemcpyPeerAsync`, the driver handles coalescing — but source/dest pointer alignment matters.

**Action:** Ensure all UMC-allocated buffers are 128B aligned.

---

### 3.7 Concurrent Kernel Execution

**NVIDIA Recommendation:** Multiple kernels execute simultaneously. 10x faster context switch on Fermi.

**UMC Application:** Phase 4 — true concurrent multi-GPU inference. Requires ComfyUI graph executor to launch independent nodes on different GPUs simultaneously.

**Blockers:** ComfyUI execution model is sequential. Major architectural change needed.

---

## 4. Four-Phase Implementation Roadmap

### Phase 1: Diagnostic Improvements (Foundation)
**Goal:** Complete observability of physical vs virtual memory, transfer performance, GPU utilization.

| Task | CUDA Concept | Module | Effort |
|------|-------------|--------|--------|
| NVML physical VRAM validation | Physical memory query | `umc_nvml_bridge.py` | 2h |
| Memory discrepancy detector | Virtual vs physical | `umc_gpu_diagnostics.py` | 3h |
| Transfer throughput benchmark | Memory throughput metric | `umc_transfer_manager.py` | 2h |
| P2P capability matrix | P2P / NVLink | `umc_multigpu_tools.py` | 2h |
| PCIe topology discovery | Topology | `umc_multigpu_tools.py` | 2h |
| Unified memory page fault monitor | PME / Unified Memory | `umc_gpu_diagnostics.py` | 3h |
| **Total Phase 1** | | | **~14h** |

**Deliverable:** `UMC_DEBUG_GPU_PLACEMENT=1` produces complete diagnostic report comparing virtual budgets, physical VRAM, transfer rates, P2P status.

---

### Phase 2: Placement Improvements (Core Multi-GPU)
**Goal:** Intelligent model placement using budgets, topology, and AIMDO coexistence.

| Task | CUDA Concept | Module | Effort |
|------|-------------|--------|--------|
| Per-GPU memory pool creation | Memory Pools | `umc_memory_manager.py` | 4h |
| Budget-aware device selector | Budget enforcement | `umc_memory_manager.py` | 3h |
| Topology-aware placer | NVLink / PCIe | `umc_gpu_scheduler.py` | 4h |
| AIMDO coexistence patch | (Integration) | `umc_placement.py` | 3h |
| Model sharding planner | Model distribution | `umc_gpu_scheduler.py` | 4h |
| Placement cache with invalidation | Caching | `umc_placement.py` | 2h |
| **Total Phase 2** | | | **~20h** |

**Deliverable:** UMC places UNet on GPU0 (16GB), VAE+TE on GPU1 (12GB) correctly. AIMDO manages VRAM per-GPU. Both GPUs show utilization > 0%.

---

### Phase 3: Transfer Manager Improvements (Performance)
**Goal:** High-performance async transfers with overlap, P2P, pinned memory, prefetch.

| Task | CUDA Concept | Module | Effort |
|------|-------------|--------|--------|
| Pinned memory allocator | Pinned Memory | `umc_transfer_manager.py` | 3h |
| Per-GPU stream pool | Streams | `umc_cuda_runtime.py` | 3h |
| Async H2D/D2H with overlap | Copy-Compute Overlap | `umc_transfer_manager.py` | 4h |
| P2P GPU→GPU transfers | P2P / NVLink | `umc_transfer_manager.py` | 4h |
| Prefetch scheduler | Prefetch/Advise | `umc_transfer_manager.py` | 4h |
| Transfer time estimator | Migration Cost Model | `umc_transfer_manager.py` | 3h |
| Memory advise hints (read-mostly) | cudaMemAdvise | `umc_transfer_manager.py` | 2h |
| **Total Phase 3** | | | **~23h** |

**Deliverable:** Model loading 2-3x faster. Transfers overlap with computation. P2P used for GPU↔GPU. Prefetch eliminates page faults.

---

### Phase 4: True Multi-GPU Execution (Advanced)
**Goal:** Concurrent kernel execution on multiple GPUs for single inference.

| Task | CUDA Concept | Module | Effort |
|------|-------------|--------|--------|
| ComfyUI execution graph parallelization | Concurrent Kernels | `ComfyUI/` (external) | High |
| Dual-GPU pipeline scheduler | Concurrent Execution | `umc_gpu_scheduler.py` | 8h |
| Inter-GPU tensor passing | P2P + Unified Addressing | `umc_transfer_manager.py` | 4h |
| Synchronization primitives | Events/Streams | `umc_cuda_runtime.py` | 3h |
| Load balancing with feedback | Memory Pressure | `umc_gpu_scheduler.py` | 4h |
| **Total Phase 4** | | | **~19h + ComfyUI changes** |

**Deliverable:** UNet on GPU0 and VAE/TE on GPU1 execute concurrently. Near-linear throughput scaling.

---

## 5. Updated UMC Engineering Skill References

Add these references to the UMC Engineering Skill's "Knowledge Base Index" section:

```markdown
### Knowledge Base Index (UPDATED)
- `cuda_basics.md` - Core CUDA concepts
- `cuda_multi_gpu.md` - Multi-GPU programming
- `cuda_memory_pools.md` - CUDA mempool API
- `unified_memory.md` - Unified memory & prefetch
- `umc_multigpu_reference.md` - Consolidated multi-GPU reference
- `umc_cuda_api_reference.md` - CUDA API mapping
- `umc_multigpu_design_patterns.md` - NVIDIA patterns
- `gtc09-multi-gpu.md` - Memory coalescing patterns
- `sc11-multi-gpu.md` - P2P transfer optimization
- `nvidia-technical-mpi.md` - CUDA-aware MPI
- `cuda-programming-guide.md` - Full CUDA guide
- `nvml_python_integration.md` - NVML integration patterns
- `high_impact_features.md` - UMC v4 feature priorities
- `pdf_concept_mapping.md` - PDF concepts to UMC integration
- **`umc_cuda_integration_plan.md`** - **NEW: This document - Advanced CUDA concepts mapped to UMC phases**
```

---

## 6. Key Implementation Principles (from Advanced CUDA Programming)

### Memory-First Design
> "Ao programar de raiz: Começar pelas operações de memória, atingir bom throughput. Adicionar a aritmética, medindo a performance à medida que se avança."

**UMC Application:** Design transfer paths and memory layouts before placement logic. Benchmark `cudaMemcpyPeerAsync` throughput first.

### Measure Against Theoretical Peak
> "Comparar com a largura de banda teórica: 70-80% é muito bom, ~50% é bom se a aritmética for não-trivial."

**UMC Application:** Track achieved vs theoretical PCIe/NVLink bandwidth in diagnostics. Target >70% for P2P, >50% for PCIe.

### Occupancy for Latency Hiding
> "Para a GT200, 50% de ocupação (512 threads por SM) é frequentemente suficiente."

**UMC Application:** For any custom copy kernels, target 512+ threads/SM. Use occupancy calculator.

### Explicit Prefetch Over On-Demand
> "Prefetch deve ser explícito — `cudaMemPrefetchAsync()` para dispositivo alvo."

**UMC Application:** Never rely on page faults. Schedule prefetch using transfer time estimates.

### P2P Requires Explicit Enablement
> "P2P requer ativação explícita — UMC deve configurar antes de transferências inter-GPU."

**UMC Application:** Enable peer access at startup for all capable pairs. Verify with `cudaDeviceCanAccessPeer`.

### Source GPU Stream for P2P
> "Use stream do GPU de origem para `cudaMemcpyPeerAsync()` para melhor performance."

**UMC Application:** `cudaSetDevice(src_gpu); cudaMemcpyPeerAsync(dst, dst_gpu, src, src_gpu, size, src_stream)`

---

## 7. Risk Assessment & Mitigation

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| ComfyUI execution model blocks Phase 4 | High | High | Phase 4 is optional; Phases 1-3 deliver value independently |
| AIMDO coexistence complexity | Medium | High | Phase 2 focuses on minimal patches (defer relocation only) |
| Pinned memory exhaustion | Medium | Medium | Enforce pinned pool limit (4GB); fallback to pageable |
| P2P not supported (different PCIe root) | Medium | Medium | Graceful fallback to host-staged; log topology |
| CUDA API version mismatch | Low | High | Target CUDA 11.2+ (cu126); validate APIs at runtime |
| NVML unavailable on some systems | Low | Medium | Fallback chain: NVML → torch.cuda → hardcoded defaults |

---

## 8. Success Metrics by Phase

| Phase | Metric | Target |
|-------|--------|--------|
| **Phase 1** | Diagnostic completeness | 100% metrics captured |
| **Phase 1** | Physical vs virtual discrepancy | < 10% alert threshold |
| **Phase 2** | Multi-GPU placement accuracy | 100% correct GPU assignment |
| **Phase 2** | AIMDO coexistence | Both GPUs utilized > 0% |
| **Phase 3** | Host→GPU transfer speed | > 10 GB/s (pinned) |
| **Phase 3** | P2P transfer speed | > 30 GB/s (NVLink) / > 8 GB/s (PCIe) |
| **Phase 3** | Prefetch success rate | > 95% |
| **Phase 3** | Copy-compute overlap | > 50% latency hidden |
| **Phase 4** | Concurrent GPU utilization | Both > 50% during inference |
| **Phase 4** | Throughput scaling | > 1.8x single-GPU |

---

## 9. Next Steps

1. **Review this plan** with stakeholders
2. **Prioritize Phase 1 tasks** — start with NVML bridge and diagnostics
3. **Create implementation tickets** for each task with acceptance criteria
4. **Establish baseline measurements** before Phase 1 implementation
5. **Schedule Phase 1 sprint** (2-3 weeks)

---

*Document created: 2026-11-25*
*Based on: Advanced CUDA Programming (NVIDIA 2010), UMC v4 architecture, runtime verification evidence*
*Status: Engineering Integration Plan — No Code Modifications*