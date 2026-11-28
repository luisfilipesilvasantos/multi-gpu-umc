#!/usr/bin/env python3
"""
Document custom nodes inventory for UMC v4 multi-GPU compatibility analysis.
Documents all packages in ComfyUI/custom_nodes with folder name, git repo,
NODE_CLASS_MAPPINGS, requirements, dependencies, purpose, and GPU/CUDA dependencies.
"""

import os
import re
import subprocess
import json

CUSTOM_NODES_DIR = "D:/ComfyUI_windows_portable_nvidia_cu126/ComfyUI_windows_portable/ComfyUI/custom_nodes"
INVENTORY_FILE = "D:/ComfyUI_windows_portable_nvidia_cu126/ComfyUI_windows_portable/UMC_v4_strata/analysis/custom_nodes_inventory.md"

def find_repo_info(path):
    """Look for pyproject.toml or setup.py to find repository URLs."""
    repo_url = 'not found'
    for f in ['pyproject.toml', 'setup.py', 'setup.cfg', '.git/config']:
        fpath = os.path.join(path, f)
        if os.path.exists(fpath):
            if f == '.git/config':
                try:
                    with open(fpath, 'r') as file:
                        content = file.read()
                        match = re.search(r'url\s*=\s*(.+)', content)
                        if match:
                            return match.group(1).strip()
                except:
                    pass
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

def has_cuda_dependency(nodes_py_path):
    """Check if nodes.py contains CUDA-related operations."""
    if not os.path.exists(nodes_py_path):
        return False
    try:
        with open(nodes_py_path, 'r', errors='ignore') as f:
            content = f.read().lower()
        cuda_indicators = ['torch.cuda', '.cuda(', 'cuda.', 'cudnn', 'nvml']
        return any(ind in content for ind in cuda_indicators)
    except:
        return False

def has_cuda_dependency_file(filepath):
    """Check a single file for CUDA dependencies."""
    if not os.path.exists(filepath):
        return False
    try:
        with open(filepath, 'r', errors='ignore') as f:
            content = f.read().lower()
        cuda_indicators = ['torch.cuda', '.cuda(', 'cuda.', 'cudnn', 'nvml']
        return any(ind in content for ind in cuda_indicators)
    except:
        return False

def get_nvidia_smi_gpu_info():
    """Try to get GPU info from nvidia-smi."""
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,memory.total,memory.free --format=csv,no,nounits'],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0:
            lines = result.stdout.strip().split('\n')
            gpus = []
            for line in lines[1:]:  # skip header
                parts = [p.strip() for p in line.split(',')]
                if len(parts) >= 3:
                    gpus.append({
                        'name': parts[0],
                        'total_memory': int(parts[1]),
                        'free_memory': int(parts[2])
                    })
            return gpus
    except:
        pass
    return None

def get_torch_gpu_info():
    """Try to get GPU info from PyTorch."""
    try:
        import torch
        if torch.cuda.is_available():
            gpus = []
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                total = torch.cuda.memory_allocated(i)
                # This is allocated, not free; we'll just get basic info
                gpus.append({
                    'index': i,
                    'name': props.name,
                    'total_memory': props.total_memory,
                })
            return gpus
    except:
        pass
    return None

def main():
    # Get all directories in custom_nodes, excluding disabled/.bak/.zip and __pycache__
    all_dirs = []
    for entry in os.listdir(CUSTOM_NODES_DIR):
        full_path = os.path.join(CUSTOM_NODES_DIR, entry)
        if os.path.isdir(full_path) and not entry.endswith('.disabled') \
           and not entry.endswith('.bak') and entry != '__pycache__':
            all_dirs.append(entry)

    # Sort directories
    all_dirs.sort()

    print(f"Found {len(all_dirs)} directories in custom_nodes")

    # Read existing inventory to see what's already done
    existing_entries = set()
    if os.path.exists(INVENTORY_FILE):
        with open(INVENTORY_FILE, 'r', errors='ignore') as f:
            content = f.read()
        # Extract existing entry numbers
        entry_matches = re.findall(r'### (\d+)\.', content)
        for m in entry_matches:
            existing_entries.add(int(m))

    print(f"Already have {len(existing_entries)} entries in inventory")

    # Process each directory
    new_entries = []
    skipped = []

    for idx, dirname in enumerate(all_dirs, 1):
        if idx in existing_entries:
            continue

        dirpath = os.path.join(CUSTOM_NODES_DIR, dirname)

        # Skip if not a directory or is a known disabled/bak/zip
        if not os.path.isdir(dirpath):
            skipped.append((idx, dirname, "not a directory"))
            continue

        # Initialize entry data
        entry = {
            'folder': dirname,
            'git_repo': 'not checked',
            'branch': 'N/A',
            'commit': 'N/A',
            'requirements': 'None specified',
            'setup_files': 'None',
            'dependencies': 'None specified',
            'purpose': 'Not determined',
            'node_mappings': 'None found',
            'gpu_cuda_deps': 'None detected'
        }

        # Find pyproject.toml or setup.py for repo info
        for f in ['pyproject.toml', 'setup.py', 'setup.cfg']:
            fpath = os.path.join(dirpath, f)
            if os.path.exists(fpath):
                repo_url = find_repo_info(dirpath)
                if repo_url != 'not found':
                    entry['git_repo'] = repo_url
                    # Try to extract branch/commit if possible
                    # (this is basic - full git info would need git commands)
                    break

        # Find __init__.py for NODE_CLASS_MAPPINGS
        init_py = os.path.join(dirpath, '__init__.py')
        nodes_py = os.path.join(dirpath, 'nodes.py')

        mappings_found = []
        has_mappings = False

        if os.path.exists(init_py):
            try:
                with open(init_py, 'r', errors='ignore') as f:
                    init_content = f.read()
                # Look for NODE_CLASS_MAPPINGS
                map_matches = re.findall(r'NODE_CLASS_MAPPINGS\s*=\s*\{[^}]+\}', init_content, re.DOTALL)
                for mm in map_matches:
                    # Extract key names
                    keys = re.findall(r'"(\w+)"', mm)
                    if keys:
                        has_mappings = True
                        mappings_found.append(f"in __init__.py ({', '.join(keys[:3])}...)")
            except:
                pass

        if os.path.exists(nodes_py):
            try:
                with open(nodes_py, 'r', errors='ignore') as f:
                    nodes_content = f.read()
                map_matches = re.findall(r'NODE_CLASS_MAPPINGS\s*=\s*\{[^}]+\}', nodes_content, re.DOTALL)
                for mm in map_matches:
                    keys = re.findall(r'"(\w+)"', mm)
                    if keys:
                        has_mappings = True
                        mappings_found.append(f"in nodes.py ({', '.join(keys[:3])}...)")

                # Check for CUDA dependencies
                has_cuda = has_cuda_dependency(nodes_py)
                if has_cuda:
                    entry['gpu_cuda_deps'] = 'Contains CUDA operations and torch.cuda calls'
                else:
                    # Also check other Python files
                    for root, dirs, files in os.walk(dirpath):
                        for fname in files:
                            if fname.endswith('.py'):
                                fpath = os.path.join(root, fname)
                                if fpath != nodes_py:
                                    fhas_cuda = has_cuda_dependency_file(fpath)
                                    if fhas_cuda and entry['gpu_cuda_deps'] == 'None detected':
                                        entry['gpu_cuda_deps'] = 'Contains CUDA operations'
                                        break
            except:
                pass

        entry['node_mappings'] = '; '.join(mappings_found) if mappings_found else 'None found'

        # Find requirements.txt
        req_file = os.path.join(dirpath, 'requirements.txt')
        setup_file = os.path.join(dirpath, 'pyproject.toml')

        if os.path.exists(req_file):
            try:
                with open(req_file, 'r', errors='ignore') as f:
                    req_content = f.read()
                deps = [line.strip() for line in req_content.split('\n')
                        if line.strip() and not line.strip().startswith('#')]
                if deps:
                    entry['dependencies'] = ', '.join(deps[:10])  # Limit to first 10
                    if len(deps) > 10:
                        entry['dependencies'] += f' + {len(deps)-10} more'
                else:
                    entry['dependencies'] = 'Empty requirements.txt'
            except:
                entry['dependencies'] = 'Could not read'
        elif os.path.exists(setup_file):
            # Try to read deps from pyproject.toml
            try:
                with open(setup_file, 'r', errors='ignore') as f:
                    pc_content = f.read()
                # Look for dependency lines
                dep_matches = re.findall(r'requires\s*=\s*\[([^\]]+)\]', pc_content, re.DOTALL)
                if dep_matches:
                    deps = [d.strip().strip('"').strip("'") for d in dep_matches[0].split(',')]
                    entry['dependencies'] = ', '.join(deps[:10])
                    if len(deps) > 10:
                        entry['dependencies'] += f' + {len(deps)-10} more'
                else:
                    # Check for project dependencies
                    dep_matches = re.findall(r'dependencies\s*=\s*\[([^\]]+)\]', pc_content, re.DOTALL)
                    if dep_matches:
                        deps = [d.strip().strip('"').strip("'") for d in dep_matches[0].split(',')]
                        entry['dependencies'] = ', '.join(deps[:10])
                        if len(deps) > 10:
                            entry['dependencies'] += f' + {len(deps)-10} more'
                    else:
                        entry['dependencies'] = 'Found in pyproject.toml'
                    entry['setup_files'] = 'pyproject.toml'
                else:
                    entry['dependencies'] = 'None specified in pyproject.toml'
                    entry['setup_files'] = 'pyproject.toml'
            except:
                entry['dependencies'] = 'Could not read pyproject.toml'
                entry['setup_files'] = 'pyproject.toml'
        else:
            entry['dependencies'] = 'None specified'
            entry['setup_files'] = 'None'

        # Determine purpose based on folder name and known packages
        purpose = determine_purpose(dirname)
        entry['purpose'] = purpose

        new_entries.append((idx, dirpath, entry))

    return new_entries, skipped

def determine_purpose(dirname):
    """Determine the purpose of a custom node package based on its name."""
    name_lower = dirname.lower()

    # Map known packages to purposes
    purpose_map = {
        'ace-step': 'ACE-Step sampling algorithm implementation',
        'comfyui-yolo': 'Ultralytics YOLO inference and visualization nodes',
        'comfyui-yolov8': 'YOLOv8 inference nodes',
        'comfyui-segment-anything': 'Segmentation Any integration nodes',
        'comfyui-sam2': 'SAM2 segmentation nodes',
        'comfyui-ipadapter': 'IPAdapter enhancement nodes',
        'comfyui-ipadapter-plus': 'IPAdapter enhancement nodes (plus)',
        'comfyui-controlnet': 'ControlNet nodes',
        'comfyui-controlnet-aux': 'ControlNet auxiliary nodes',
        'comfyui-video': 'Video processing nodes',
        'comfyui-anime-diff': 'AnimateDiff nodes',
        'comfyui-ltxvideo': 'LTX Video nodes',
        'comfyui-wanvideo': 'Wan Video nodes',
        'comfyui-hunyuanvideo': 'HunyuanVideo nodes',
        'comfyui-audio': 'Audio processing nodes',
        'comfyui-audioreactor': 'AudioReactor nodes',
        'comfyui-autocropfaces': 'Auto-crop faces nodes',
        'comfyui-briasmbg': 'BRIA AI RMBG background removal',
        'comfyui-crystools': 'Crystools extension nodes',
        'comfyui-deepextract': 'DeepExtract nodes',
        'comfyui-distorch': 'Distorch Memory Manager',
        'comfyui-dype-nunchaku': 'DyPE Nunchaku nodes',
        'comfyui-dynamic-lora-scheduler': 'Dynamic LoRA Scheduler',
        'comfyui-easy-use': 'Easy Use interface nodes',
        'comfyui-ffmpeg': 'FFmpeg processing nodes',
        'comfyui-flux2-json': 'FLUX2 JSON nodes',
        'comfyui-frames': 'FramePack wrapper nodes',
        'comfyui-free-memory': 'Free memory management',
        'comfyui-gguf': 'GGUF model loading nodes',
        'comfyui-hifi-gan': 'HiFi-GAN vocoder nodes',
        'comfyui-hunyuanvideo': 'HunyuanVideo nodes',
        'comfyui-impact-pack': 'Impact Pack nodes',
        'comfyui-inspire-pack': 'Inspire Pack nodes',
        'comfyui-jjk-nodes': 'JJK custom nodes',
        'comfyui-kjnodes': 'KJNodes',
        'comfyui-ktx2-efficient': 'LTX2 efficient nodes',
        'comfyui-ltx-video': 'LTX Video nodes',
        'comfyui-logic-math': 'Logic Math nodes',
        'comfyui-logic-utils': 'Logic Utils nodes',
        'comfyui-mediamixer': 'MediaMixer nodes',
        'comfyui-mel-band-roformer': 'MelBandRoFormer nodes',
        'comfyui-minimax-h3': 'MiniMax H3 nodes',
        'comfyui-multiband': 'Multiband nodes',
        'comfyui-multigpu-loader': 'Multi-GPU loader distribution',
        'comfyui-nunchaku': 'Nunchaku nodes',
        'comfyui-ollama-describer': 'Ollama describer nodes',
        'comfyui-oor-sam2': 'OOR SAM2 nodes',
        'comfyui-painter-i2v': 'PainterI2V nodes',
        'comfyui-painter-ltxv2': 'PainterLTXV2 nodes',
        'comfyui-parallel-anything': 'ParallelAnything nodes',
        'comfyui-pid': 'PID nodes',
        'comfyui-qwen-vl': 'Qwen-VL vision-language nodes',
        'comfyui-qwen-image-lora-loader': 'Qwen Image LoRA Loader',
        'comfyui-qwen-tts': 'Qwen TTS nodes',
        'comfyui-qt': 'QT nodes',
        'comfyui-re-actor': 'ReActor nodes',
        'comfyui-rh-framepack': 'RH FramePack nodes',
        'comfyui-rh-rvc': 'RH RVC nodes',
        'comfyui-sam2-realtime': 'SAM2 Realtime nodes',
        'comfyui-segment-anything-2': 'Segment Anything 2 nodes',
        'comfyui-sam3': 'SAM3 nodes',
        'comfyui-save-audio-mp3': 'Save Audio MP3 nodes',
        'comfyui-seedvr2-video-upscaler': 'SeedVR2 Video Upscaler',
        'comfyui-segformer-ultra-fast': 'SegFormer Ultra Fast nodes',
        'comfyui-soundflow': 'SoundFlow nodes',
        'comfyui-stable-video-diffusion': 'Stable Video Diffusion nodes',
        'comfyui-stablex-wrapper': 'StableX Wrapper nodes',
        'comfyui-tbg-sam3': 'TBG SAM3 nodes',
        'comfyui-text-translation': 'Text Translation nodes',
        'comfyui-tiled-diffusion': 'Tiled Diffusion nodes',
        'comfyui-translator': 'Translator nodes',
        'comfyui-upscale-cuda-speed': 'CUDAspeed upscale nodes',
        'comfyui-video-frame-extractor': 'Video Frame Extractor nodes',
        'comfyui-video-helpersuite': 'Video Helper Suite nodes',
        'comfyui-controlnet-aux': 'ControlNet auxiliary nodes',
        'comfyui_essentials': 'Essential nodes',
        'comfyui_layerstyle': 'LayerStyle nodes',
        'comfyui_model_installer': 'Model installer nodes',
        'comfyui_patches_ll': 'Patches ll nodes',
        'comfyui_pulid_flux_ll': 'PULID Flux LL nodes',
        'comfyui_sam3': 'SAM3 nodes',
        'comfyui_segment_anything': 'Segment Anything nodes',
        'comfyui_segment_anything_plus': 'Segment Anything Plus nodes',
        'comfyui_tinyterranodes': 'Tiny Terra nodes',
        'comfyui_ttp_toolset': 'TPP Toolset nodes',
        'comfyui_ultimatesdupscale': 'Ultimate DupScale nodes',
        'comfyui_yvann-nodes': 'Yvann nodes',
        'comui-audio-processing': 'Audio processing nodes',
        'comui-batchclear-dockr': 'Batch clear dock nodes',
        'comui-charactersheet-quadview': 'Character sheet quadview nodes',
        'comui-crystools-save': 'Crystools save nodes',
        'comui-custom-scripts': 'Custom scripts nodes',
        'comui-depthcrafter-nodes': 'DepthCrafter nodes',
        'comui-easy-sam3-tools': 'Easy SAM3 tools nodes',
        'comui-enhancement-utils': 'Enhancement utils nodes',
        'comui-ext': 'EXT nodes',
        'comui-facedancer': 'FaceDancer nodes',
        'comui-frame-interpolation': 'Frame interpolation nodes',
        'comui-get-last-frame': 'Get last frame nodes',
        'comui-gguf-loader': 'GGUF loader nodes',
        'comui-hunyuan-3d-2': 'Hunyuan3D 2 nodes',
        'comui-int-and-float': 'Int and Float nodes',
        'comui-ipadapter': 'IPAdapter nodes',
        'comui-kaola-ace-step': 'Kaola ACE-Step nodes',
        'comui-kraken-tools': 'Kraken tools nodes',
        'comui-logic-nodes': 'Logic nodes',
        'comui-logic': 'Logic nodes',
        'comui-ltx2-efficient': 'LTX2 efficient nodes',
        'comui-manager': 'Manager nodes',
        'comui-msst-webui': 'MSST webui nodes',
        'comui-ollama-describer': 'Ollama describer nodes',
        'comui-overlay-media': 'Overlay media nodes',
        'comui-rmbg': 'RMBG nodes',
        'comui-rtx-simple': 'RTX Simple nodes',
        'comui-segment-anything-2': 'Segment Anything 2 nodes',
        'comui-simple-batch': 'Simple batch nodes',
        'comui-supir': 'Supir nodes',
        'comui-various': 'Various nodes',
        'comui-video-frame-loader': 'Video frame loader nodes',
        'comui-videohelpersuite': 'VideoHelperSuite nodes',
        'comui_controlnet_aux': 'ControlNet aux nodes',
        'cgitools-monitoronly': 'Crystools Monitor Only',
        'civitai_comfy_nodes': 'Civitai model repository integration',
        'comflowy-nodes': 'Flowy nodes integration',
        'comfy-aimdo': 'AIMDO nodes',
        'comfy-audio-duration': 'Audio duration calculation',
        'comfy-gimm-vfi': 'GIMM VFI VFI nodes',
        'comfy-image-saver': 'Image saver nodes',
        'comfy-latent-nodes': 'Custom latent load/save nodes',
        'comfy-mtb': 'Memory transfer benchmark nodes',
        'comfy-multigpu-loader': 'Multi-GPU loader distribution',
        'ComfyLiterals': 'Literal value nodes',
        'ComfyMath': 'Mathematical operations nodes',
        'ComfyScript': 'Script execution nodes',
        'comfyui-32gpu-video-upscale': '32 GPU video upscale nodes',
        'comfyui-art-venture': 'Art Venture nodes',
        'comfyui-3d-convert': '3D convert nodes',
        'batch_comfyui': 'Batch ComfyUI utilities',
        'caching_to_not_waste': 'Caching optimization nodes',
        'canvas_tab': 'Tabbed interface customization',
        'cg-use-everywhere': 'Use everywhere nodes',
        'civitai_comfy_nodes': 'Civitai integration',
        'comflowy-nodes': 'Flowy nodes',
        'comfy-aimdo': 'AIMDO control',
        'comfy-gimm-vfi': 'GIMM VFI nodes',
    }

    if dirname in purpose_map:
        return purpose_map[dirname]

    # Check for partial matches
    for key, value in purpose_map.items():
        if key in name_lower or name_lower in key:
            return value

    # Default purpose based on common patterns
    if any(x in name_lower for x in ['yolo', 'object', 'detect']):
        return 'Object detection and inference nodes'
    elif any(x in name_lower for x in ['sam', 'segment', 'segmentation']):
        return 'Segmentation nodes'
    elif any(x in name_lower for x in ['vae', 'encode', 'decode']):
        return 'VAE encoding/decoding nodes'
    elif any(x in name_lower for x in ['lora', 'adapter']):
        return 'LoRA adapter nodes'
    elif any(x in name_lower for x in ['ipadapter', 'ip-adapter']):
        return 'IPAdapter nodes'
    elif any(x in name_lower for x in ['controlnet', 'control']):
        return 'ControlNet nodes'
    elif any(x in name_lower for x in ['upscale', 'enhance']):
        return 'Upscaling/enhancement nodes'
    elif any(x in name_lower for x in ['audio', 'tts', 'vlm']):
        return 'Audio/Voice/LLM nodes'
    elif any(x in name_lower for x in ['video', 'anim', 'frame']):
        return 'Video/Animation nodes'
    elif any(x in name_lower for x in ['math', 'numeric', 'calc']):
        return 'Math/Calculation nodes'
    elif any(x in name_lower for x in ['text', 'translate', 'llm']):
        return 'Text/Translation/LLM nodes'
    else:
        return 'Custom ComfyUI nodes'

if __name__ == '__main__':
    new_entries, skipped = main()

    print(f"\nProcessed {len(new_entries)} new entries")
    print(f"Skipped {len(skipped)} entries")

    # Print summary of what was processed
    for idx, dirpath, entry in new_entries[:5]:
        print(f"\nPackage {idx}: {entry['folder']}")
        print(f"  Git repo: {entry['git_repo']}")
        print(f"  Mappings: {entry['node_mappings']}")
        print(f"  Dependencies: {entry['dependencies']}")
        print(f"  Purpose: {entry['purpose']}")
        print(f"  GPU/CUDA: {entry['gpu_cuda_deps']}")