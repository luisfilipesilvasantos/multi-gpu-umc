Create an enforcement audit.

Search the full source tree.

Find every occurrence of:

torch.cuda.empty_cache
torch.cuda.ipc_collect
torch.cuda.memory_allocated
torch.cuda.memory_reserved
torch.cuda.mem_get_info

unload_all_models
free_memory

model.to(
tensor.to(
.cuda(
.cpu(

For each occurrence determine:

1. UMC wrapped
2. UMC tracked
3. UMC bypass

Generate:

analysis/umc_enforcement_audit.md

Any operation classified as
UMC bypass
must be reported.

Goal:

No memory operation should occur
without UMC visibility.