import os
import re
from datetime import datetime

CUSTOM_NODES_DIR = 'ComfyUI/custom_nodes'
OUTPUT_FILE = 'UMC_v4_strata/analysis/gpu_conflict_inventory.md'

# First, get all valid directories
all_dirs = []
for d in sorted(os.listdir(CUSTOM_NODES_DIR)):
    dp = os.path.join(CUSTOM_NODES_DIR, d)
    if os.path.isdir(dp) and not d.endswith('.disabled') and not d.endswith('.bak') and d != '__pycache__':
        all_dirs.append(d)

print(f'Total packages to analyze: {len(all_dirs)}')

# Define patterns to search for
PATTERNS = {
    'python_imports': r'^import\s+\w+|^from\s+\w+',
    'torch_imports': r'import\s+torch|from\s+torch',
    'cuda_usage': r'torch\.cuda|\.cuda\(|cuda\.',
    'device_selection': r'device\s*=\s*(?:torch\.cuda|cuda:\d+)|to\(device|set_device',
    'memory_management': r'torch\.cuda\.empty_cache|torch\.cuda\.synchronize|cuda\.free|cuda\.malloc',
    'empty_cache': r'torch\.cuda\.empty_cache',
    'pynvml_usage': r'pynvml|nvml',
    'model_loading_hooks': r'load_models|on_load|before_unload',
    'monkey_patching': r'__ monkeypatch|monkey\.patch|setattr\(.*torch|patch\.',
    'startup_hooks': r'on_exec|before_execute|after_execute|execution\.hook',
    'scheduler_hooks': r'scheduler|schedule|step\(|update\.lr',
    'execution_hooks': r'execution_hook|on_step|after_step',
    'custom_memory_mgr': r'custom.*memory|memory.*manager|MemoryManager',
    'custom_cache': r'custom.*cache|cache.*system|LRUCache|cache_manager',
    'custom_model_loader': r'custom.*loader|model.*loader|Loader.*model',
    'custom_scheduler': r'custom.*scheduler|scheduler|load.*balance',
    'custom_gpu_selector': r'custom.*gpu|gpu.*selector|device.*selector',
    'custom_multi_gpu': r'multi.*GPU|GPU.*multi|cross.*gpu|cuda\.copy',
    'vram_management': r'vram|VRAM|vram_|VRAM_',
    'offload_systems': r'offload|Offload|cpu\.offload|cpu_offload',
    'scheduler_systems': r'scheduler|Scheduler|scheduling|SCHEDULING',
}

# For each package, collect findings
results = []

for dirname in all_dirs:
    dirpath = os.path.join(CUSTOM_NODES_DIR, dirname)
    findings = {
        'folder': dirname,
        'python_imports': [],
        'torch_imports': False,
        'cuda_usage': False,
        'device_selection': False,
        'memory_management': False,
        'empty_cache': False,
        'pynvml_usage': False,
        'model_loading_hooks': False,
        'monkey_patching': False,
        'startup_hooks': False,
        'scheduler_hooks': False,
        'execution_hooks': False,
        'custom_memory_mgr': False,
        'custom_cache': False,
        'custom_model_loader': False,
        'custom_scheduler': False,
        'custom_gpu_selector': False,
        'custom_multi_gpu': False,
        'vram_management': False,
        'offload_systems': False,
        'scheduler_systems': False,
        'gpu_impact_score': 0,
        'notes': []
    }

    # Collect all Python files
    py_files = []
    for root, dirs, files in os.walk(dirpath):
        for f in files:
            if f.endswith('.py'):
                py_files.append(os.path.join(root, f))

    if not py_files:
        results.append(findings)
        continue

    # Analyze each file
    all_content = ''
    for pf in py_files:
        try:
            with open(pf, 'r', errors='ignore') as f:
                content = f.read()
            all_content += content + '\n'
        except:
            pass

    # Check each pattern
    checks = {
        'torch_imports': r'import\s+torch|from\s+torch',
        'cuda_usage': r'torch\.cuda|\.cuda\(|cuda\.',
        'device_selection': r'device\s*=\s*(?:torch\.cuda|cuda:\d+)|to\(device|cuda\.set_device',
        'memory_management': r'torch\.cuda\.empty_cache|torch\.cuda\.synchronize',
        'empty_cache': r'torch\.cuda\.empty_cache',
        'pynvml_usage': r'pynvml|nvml',
        'model_loading_hooks': r'load_models|on_load|before_unload',
        'monkey_patching': r'__ monkeypatch|monkey\.patch|setattr\(.*torch|patch\.',
        'startup_hooks': r'on_exec|before_execute|after_execute|execution\.hook',
        'scheduler_hooks': r'scheduler|schedule|step\(|update\.lr',
        'execution_hooks': r'execution_hook|on_step|after_step',
        'custom_memory_mgr': r'custom.*memory|memory.*manager|MemoryManager',
        'custom_cache': r'custom.*cache|cache.*system|LRUCache|cache_manager',
        'custom_model_loader': r'custom.*loader|model.*loader|Loader.*model',
        'custom_scheduler': r'custom.*scheduler|scheduler|load.*balance',
        'custom_gpu_selector': r'custom.*gpu|gpu.*selector|device.*selector',
        'custom_multi_gpu': r'multi.*GPU|GPU.*multi|cross.*gpu|cuda\.copy',
        'vram_management': r'vram|VRAM|vram_|VRAM_',
        'offload_systems': r'offload|Offload|cpu\.offload|cpu_offload',
        'scheduler_systems': r'scheduler|Scheduler|scheduling|SCHEDULING',
    }

    for key, pattern in checks.items():
        if re.search(pattern, all_content, re.IGNORECASE):
            findings[key] = True
            findings['notes'].append(f'Has {key}')

    # Calculate GPU impact score
    score = 0
    if findings['torch_imports']: score += 1
    if findings['cuda_usage']: score += 1
    if findings['device_selection']: score += 1
    if findings['memory_management']: score += 1
    if findings['pynvml_usage']: score += 1
    if findings['model_loading_hooks']: score += 1
    if findings['monkey_patching']: score += 1
    if findings['startup_hooks']: score += 1
    if findings['scheduler_hooks']: score += 1
    if findings['execution_hooks']: score += 1
    if findings['custom_memory_mgr']: score += 2
    if findings['custom_cache']: score += 2
    if findings['custom_model_loader']: score += 2
    if findings['custom_scheduler']: score += 2
    if findings['custom_gpu_selector']: score += 2
    if findings['custom_multi_gpu']: score += 3
    if findings['vram_management']: score += 1
    if findings['offload_systems']: score += 2
    if findings['scheduler_systems']: score += 2

    findings['gpu_impact_score'] = min(score, 5)

    results.append(findings)

# Write the output file
with open(OUTPUT_FILE, 'w', errors='ignore') as f:
    f.write('# GPU Conflict Inventory for UMC Strata\n')
    f.write(f'Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}\n')
    f.write(f'Total packages analyzed: {len(results)}\n')
    f.write('\n## Summary\n')

    # Count by impact score
    score_counts = {i: 0 for i in range(6)}
    for r in results:
        score_counts[r['gpu_impact_score']] += 1

    f.write('\n### GPU Impact Score Distribution\n')
    for score, count in sorted(score_counts.items()):
        f.write(f'- Score {score}: {count} packages\n')

    f.write('\n## Detailed Inventory\n')

    for r in results:
        f.write(f'\n### {r["gpu_impact_score"]}. {r["folder"]}\n')
        f.write(f'- **Folder:** `{r["folder"]}`\n')
        f.write(f'- **GPU Impact Score:** {r["gpu_impact_score"]}/5\n')

        all_patterns = {
            'torch_imports': findings['torch_imports'],
            'torch.cuda usage': findings['cuda_usage'],
            'device selection logic': findings['device_selection'],
            'memory management calls': findings['memory_management'],
            'empty_cache usage': findings['empty_cache'],
            'pynvml usage': findings['pynvml_usage'],
            'model loading hooks': findings['model_loading_hooks'],
            'monkey patching': findings['monkey_patching'],
            'startup/execution hooks': findings['startup_hooks'] or findings['execution_hooks'],
            'scheduler hooks': findings['scheduler_hooks'],
            'custom memory managers': findings['custom_memory_mgr'],
            'custom cache systems': findings['custom_cache'],
            'custom model loaders': findings['custom_model_loader'],
            'custom schedulers': findings['custom_scheduler'],
            'custom GPU selectors': findings['custom_gpu_selector'],
            'multi-GPU logic': findings['custom_multi_gpu'],
            'VRAM management': findings['vram_management'],
            'offload systems': findings['offload_systems'],
            'scheduler systems': findings['scheduler_systems'],
        }

        for pattern_name, found in all_patterns.items():
            if found:
                f.write(f'- **{pattern_name}:** ✅\n')

        if r['notes']:
            f.write(f'- **Notes:** {"; ".join(r["notes"][:5])}\n')

print(f'Analysis complete. {len(results)} packages analyzed.')
print(f'Score distribution: {score_counts}')