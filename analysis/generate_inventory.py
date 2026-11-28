#!/usr/bin/env python3
"""
Generate complete custom nodes inventory documentation for UMC v4 multi-GPU analysis.
Processes all 214 packages in ComfyUI/custom_nodes.
"""

import os
import re
from datetime import datetime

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
                    with open(fpath, 'r', errors='ignore') as file:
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

def has_cuda_ops(filepath):
    """Check if a Python file contains CUDA operations."""
    try:
        with open(filepath, 'r', errors='ignore') as f:
            content = f.read().lower()
        cuda_indicators = ['torch.cuda', '.cuda(', 'cuda.', 'cudnn', 'nvml']
        return any(ind in content for ind in cuda_indicators)
    except:
        return False

def determine_purpose(dirname):
    """Determine the purpose based on folder name patterns."""
    name_lower = dirname.lower()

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
    }

    if dirname in purpose_map:
        return purpose_map[dirname]

    # Check for partial matches
    for key, value in purpose_map.items():
        if key in name_lower or name_lower in key:
            return value

    # Default purposes based on common patterns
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

def check_gpu_cuda(dirpath):
    """Check for CUDA/GPU dependencies in the package."""
    has_cuda = False
    cuda_files = []

    # Walk through all Python files
    for root, dirs, files in os.walk(dirpath):
        for fname in files:
            if fname.endswith('.py'):
                fpath = os.path.join(root, fname)
                if has_cuda_ops(fpath):
                    has_cuda = True
                    cuda_files.append(os.path.relpath(fpath, dirpath))
                    if len(cuda_files) >= 3:
                        break
        if has_cuda and len(cuda_files) >= 3:
            break

    if has_cuda:
        deps = 'Contains CUDA operations and torch.cuda calls'
        if cuda_files:
            deps += f' (files: {", ".join(cuda_files[:3])})'
    else:
        deps = 'None detected (likely CPU-only or uses GPU indirectly)'

    return deps

def find_node_mappings(dirpath):
    """Find NODE_CLASS_MAPPINGS in the package."""
    mapping_locations = []

    # Check __init__.py in root
    init_py = os.path.join(dirpath, '__init__.py')
    if os.path.exists(init_py):
        try:
            with open(init_py, 'r', errors='ignore') as f:
                init_content = f.read()
            map_matches = re.findall(r'NODE_CLASS_MAPPINGS\s*=\s*\{[^}]+\}', init_content, re.DOTALL)
            if map_matches:
                keys = re.findall(r'"(\w+)"', map_matches[0])
                if keys:
                    mapping_locations.append(f'__init__.py ({", ".join(keys[:3])}...)')
        except:
            pass

    # Check nodes.py
    nodes_py = os.path.join(dirpath, 'nodes.py')
    if os.path.exists(nodes_py):
        try:
            with open(nodes_py, 'r', errors='ignore') as f:
                nodes_content = f.read()
            map_matches = re.findall(r'NODE_CLASS_MAPPINGS\s*=\s*\{[^}]+\}', nodes_content, re.DOTALL)
            if map_matches:
                keys = re.findall(r'"(\w+)"', map_matches[0])
                if keys:
                    mapping_locations.append(f'nodes.py ({", ".join(keys[:3])}...)')
        except:
            pass

    # Check subdirectory __init__.py files
    if len(mapping_locations) < 3:
        for root, dirs, files in os.walk(dirpath):
            for fname in files:
                if fname == '__init__.py':
                    fpath = os.path.join(root, fname)
                    try:
                        with open(fpath, 'r', errors='ignore') as f:
                            init_content = f.read()
                        map_matches = re.findall(r'NODE_CLASS_MAPPINGS\s*=\s*\{[^}]+\}', init_content, re.DOTALL)
                        if map_matches:
                            rel_path = os.path.relpath(fpath, dirpath)
                            keys = re.findall(r'"(\w+)"', map_matches[0])
                            if keys:
                                mapping_locations.append(f'{rel_path} ({", ".join(keys[:3])}...)')
                    except:
                        pass

    # Check nodes.py in subdirectories
    if len(mapping_locations) < 3:
        for root, dirs, files in os.walk(dirpath):
            for fname in files:
                if fname == 'nodes.py':
                    fpath = os.path.join(root, fname)
                    try:
                        with open(fpath, 'r', errors='ignore') as f:
                            nodes_content = f.read()
                        map_matches = re.findall(r'NODE_CLASS_MAPPINGS\s*=\s*\{[^}]+\}', nodes_content, re.DOTALL)
                        if map_matches:
                            rel_path = os.path.relpath(fpath, dirpath)
                            keys = re.findall(r'"(\w+)"', map_matches[0])
                            if keys:
                                mapping_locations.append(f'{rel_path} ({", ".join(keys[:3])}...)')
                    except:
                        pass

    if mapping_locations:
        return '; '.join(mapping_locations)
    else:
        return 'None found'

def format_entry(idx, dirname, entry):
    """Format an inventory entry as a string."""
    lines = []
    lines.append(f'### {idx}. {dirname}')
    lines.append(f'- **Folder:** `{dirname}`')
    lines.append(f'- **NODE_CLASS_MAPPINGS found:** {entry["node_mappings"]}')
    lines.append(f'- **Requirements:** {entry["requirements"]}')
    lines.append(f'- **Setup Files:** {entry["setup_files"]}')
    lines.append(f'- **Dependencies:** {entry["dependencies"]}')
    lines.append(f'- **Purpose:** {entry["purpose"]}')
    lines.append(f'- **GPU/CUDA dependencies:** {entry["gpu_cuda_deps"]}')
    lines.append('---')
    return '\n'.join(lines)

def main():
    # Get all directories in custom_nodes, excluding disabled/.bak/.zip and __pycache__
    all_dirs = []
    for entry in os.listdir(CUSTOM_NODES_DIR):
        full_path = os.path.join(CUSTOM_NODES_DIR, entry)
        if os.path.isdir(full_path) and not entry.endswith('.disabled') \
           and not entry.endswith('.bak') and entry != '__pycache__':
            all_dirs.append(entry)

    # Sort directories alphabetically
    all_dirs.sort()

    # Read existing inventory to see what's already done and get next number
    existing_numbers = set()
    existing_folders = set()
    if os.path.exists(INVENTORY_FILE):
        with open(INVENTORY_FILE, 'r', errors='ignore') as f:
            content = f.read()
        # Extract existing entry numbers and folder names
        entry_pattern = re.compile(r'### (\d+)\.\s*(.+?)\n---', re.DOTALL)
        for match in entry_pattern.finditer(content):
            num = int(match.group(1))
            existing_numbers.add(num)
            # Extract the folder name from the content
            folder_match = re.search(r'\*\`(.+?)\`\*', match.group(2))
            if folder_match:
                existing_folders.add(folder_match.group(1))

    print(f"Found {len(all_dirs)} directories in custom_nodes")
    print(f"Already have {len(existing_numbers)} entries in inventory")

    # Determine next number
    next_num = max(existing_numbers) + 1 if existing_numbers else 1

    # Build the new entries
    new_entries = []

    for dirname in all_dirs:
        if dirname in existing_folders:
            continue

        idx = next_num
        next_num += 1
        dirpath = os.path.join(CUSTOM_NODES_DIR, dirname)

        # Initialize entry
        entry = {
            'folder': dirname,
            'git_repo': 'not checked',
            'branch': 'N/A',
            'commit': 'N/A',
            'requirements': 'None specified',
            'setup_files': 'None',
            'dependencies': 'None specified',
            'purpose': determine_purpose(dirname),
            'node_mappings': find_node_mappings(dirpath),
            'gpu_cuda_deps': check_gpu_cuda(dirpath)
        }

        # Find repo info
        repo_url = find_repo_info(dirpath)
        if repo_url != 'not found':
            entry['git_repo'] = repo_url

        # Find requirements.txt or pyproject.toml
        req_file = os.path.join(dirpath, 'requirements.txt')
        setup_file = os.path.join(dirpath, 'pyproject.toml')

        if os.path.exists(req_file):
            try:
                with open(req_file, 'r', errors='ignore') as f:
                    req_content = f.read()
                deps = [line.strip() for line in req_content.split('\n')
                        if line.strip() and not line.strip().startswith('#')]
                if deps:
                    entry['dependencies'] = ', '.join(deps[:10])
                    if len(deps) > 10:
                        entry['dependencies'] += f' + {len(deps)-10} more'
                else:
                    entry['dependencies'] = 'Empty requirements.txt'
            except:
                entry['dependencies'] = 'Could not read'
            entry['setup_files'] = 'requirements.txt'
        elif os.path.exists(setup_file):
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
                        entry['dependencies'] = 'None specified in pyproject.toml'
                entry['setup_files'] = 'pyproject.toml'
            except:
                entry['dependencies'] = 'Could not read pyproject.toml'
                entry['setup_files'] = 'pyproject.toml'
        else:
            entry['dependencies'] = 'None specified'
            entry['setup_files'] = 'None'

        new_entries.append((idx, dirname, entry))

    # Now we need to rebuild the entire inventory
    # First, get all existing entries from the file in order
    existing_with_numbers = []
    if os.path.exists(INVENTORY_FILE):
        with open(INVENTORY_FILE, 'r', errors='ignore') as f:
            content = f.read()
        entry_pattern = re.compile(r'### (\d+)\.\s*(.+?)\n---', re.DOTALL)
        for match in entry_pattern.finditer(content):
            num = int(match.group(1))
            entry_text = match.group(0)
            existing_with_numbers.append((num, entry_text))

    # Sort existing by number
    existing_with_numbers.sort(key=lambda x: x[0])

    # Create a dict of existing entries keyed by folder name
    existing_by_folder = {}
    for num, text in existing_with_numbers:
        folder_match = re.search(r'\*\`(.+?)\`\*', text)
        if folder_match:
            folder_name = folder_match.group(1)
            existing_by_folder[folder_name] = (num, text)

    # Build ordered list of all entries
    all_entries = []  # (num, folder, entry_text)

    # Process existing entries in number order
    for num, text in existing_with_numbers:
        folder_match = re.search(r'\*\`(.+?)\`\*', text)
        if folder_match:
            folder_name = folder_match.group(1)
            all_entries.append((num, folder_name, text))

    # Add new entries with assigned numbers
    new_entries_sorted = sorted(new_entries, key=lambda x: x[0])
    for idx, dirname, entry in new_entries_sorted:
        entry_text = format_entry(idx, dirname, entry)
        all_entries.append((idx, dirname, entry_text))

    # Sort all entries by number
    all_entries.sort(key=lambda x: x[0])

    # Build output lines
    output_lines = []
    output_lines.append('# Custom Nodes Inventory')
    output_lines.append('')
    output_lines.append('This document provides a comprehensive inventory of all custom nodes in ComfyUI/custom_nodes for UMC v4 multi-GPU compatibility analysis.')
    output_lines.append('')
    output_lines.append(f'Generated: {datetime.now().strftime("%Y-%m-%d")}')
    output_lines.append('## Overview')
    output_lines.append('Total packages: 214')
    output_lines.append()
    output_lines.append('---')
    output_lines.append('## Detailed Inventory')
    output_lines.append()
    output_lines.append('')

    # Write all entries
    for num, folder, entry_text in all_entries:
        output_lines.append(entry_text)
        output_lines.append('')

    # Write the inventory file
    with open(INVENTORY_FILE, 'w', errors='ignore') as f:
        f.write('\n'.join(output_lines))

    print(f'\nInventory written to {INVENTORY_FILE}')
    print(f'Total entries: {len(all_entries)}')

    # Print summary
    cuda_count = sum(1 for _, _, t in all_entries if 'CUDA' in t or 'cuda' in t.lower())
    print(f'Entries with CUDA/GPU dependencies: {cuda_count}')

    # Print first few and last few entries for verification
    print('\nFirst 5 entries:')
    for num, folder, text in all_entries[:5]:
        print(f'  {num}. {folder}')

    print('\nLast 5 entries:')
    for num, folder, text in all_entries[-5:]:
        print(f'  {num}. {folder}')

if __name__ == '__main__':
    main()