import os
import re

# Look for pyproject.toml or setup.py to find repository URLs
def find_repo_info(path):
    repo_url = 'not found'
    for f in ['pyproject.toml', 'setup.py', 'setup.cfg', '.git/config']:
        fpath = os.path.join(path, f)
        if os.path.exists(fpath):
            if f == '.git/config':
                with open(fpath, 'r') as file:
                    content = file.read()
                    match = re.search(r'url\s*=\s*(.+)', content)
                    if match:
                        return match.group(1).strip()
            elif f in ['pyproject.toml', 'setup.cfg']:
                try:
                    with open(fpath, 'r') as file:
                        content = file.read()
                        match = re.search(r'url\s*=\s*["\'](.+?)["\']', content)
                        if match:
                            return match.group(1)
                        match = re.search(r'homepage\s*=\s*["\'](.+?)["\']', content)
                        if match:
                            return match.group(1)
                except:
                    pass
    return repo_url

# Check a few key packages
packages = [
    'ComfyUI-YOLO',
    'ComfyUI-Inspire-Pack',
    'ComfyUI-Stable-Video-Diffusion',
    'ComfyUI-LTXVideo',
    'ComfyUI-WanVideoWrapper',
    'comfyui-segment-anything',
    'comfyui-videohelpersuite',
    'ComfyUI-Impact-Pack',
    'ComfyUI-3D-Convert',
    'comfyui-logic-nodes',
    'ComfyUI-MediaMixer',
    'ComfyUI-NunchakuFluxLoraStacker',
    'ComfyUI-QwenImageLoraLoader',
    'ComfyUI-llama-cpp',
    'ComfyUI-ReActor',
    'ComfyUI-SAM2',
    'ComfyUI-GGUF',
    'ComfyUI-FreeMemory',
    'ComfyUI-mxToolkit',
    'ComfyUI-IPAdapter-Plus',
]

for pkg in packages:
    pkg_path = os.path.join('D:/ComfyUI_windows_portable_nvidia_cu126/ComfyUI_windows_portable/ComfyUI/custom_nodes', pkg)
    if os.path.exists(pkg_path):
        url = find_repo_info(pkg_path)
        print(f'{pkg}: {url}')