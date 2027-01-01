# UMC ComfyUI Node Pack

Three ComfyUI nodes for the UMC multi-GPU memory manager. Install target:
copy this directory into `ComfyUI/custom_nodes/comfyui_umc/`.

## Nodes

| Node | Category | What it does |
|------|----------|--------------|
| **UMC Activate Shim** | UMC | Activates the UMC `CUDAPluggableAllocator` for the current process with per-device and host budgets. |
| **UMC Placement Plan (dry-run)** | UMC | Reads a safetensors header (no GPU work) and prints a tier placement plan: gpu0 / gpu1 / ram per tensor. |
| **UMC Pool State** | UMC | Reports UMC shim pool statistics: alloc, free, bytes, errors, overflow, reject, repair, corrupt, crc_fail, evict. |

## Inputs

### UMC Activate Shim
- `device0_mb` (INT, default 512) — budget for cuda:0 (RTX 5060 Ti)
- `device1_mb` (INT, default 256) — budget for cuda:1 (RTX 3060)
- `host_mb` (INT, default 256) — host RAM budget

### UMC Placement Plan (dry-run)
- `model_path` (STRING) — path to a `.safetensors` file
- `gpu0_mb`, `gpu1_mb`, `ram_mb` (INT) — tier capacities in MiB

### UMC Pool State
No inputs.

## Dependencies

- **torch** — required for allocator activation; absent → clean stub, no crash.
- **umc_torch_alloc.dll** — expected at `build/umc_torch_alloc.dll` relative to the
  repo root; absent → `shim unavailable` / `shim DLL missing` message.
- **umc_model_loader** (repo `src/`) — required for placement plan; absent →
  `umc_model_loader not importable`.

All three dependencies degrade to clean error strings. No side effects on import.

## Test

```bash
C:\Users\luisf\scoop\apps\python\current\python.exe -I teste_comfyui_pack.py
```

32 checks, no GPU, no ComfyUI, no install. Covers: pack import, mappings, node
schemas, dry-run placement plan on a local safetensors fixture, CRC/pool state
degradation, and allocator activation fallback.

## Legacy node

`nodes.py` contains the older `UMCWanDistribute` node (hard-coded paths, direct
torch import). It is kept for reference but is not exported by `__init__.py`.
The new pack in `umc_nodes_pack.py` replaces it.