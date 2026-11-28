# Custom Nodes Inventory

This document provides a comprehensive inventory of all custom nodes in ComfyUI\custom_nodes for UMC v4 multi-GPU compatibility analysis.

Generated: 2026-11-27

## Overview

Total packages: 214

---

## Detailed Inventory (Partial - First Batch)

### 19. canvas_tab
- **Folder:** `canvas_tab`
- **NODE_CLASS_MAPPINGS found:** in `__init__.py`
- **Requirements:** None specified
- **Setup Files:** __init__.py
- **Dependencies:** None specified
- **Purpose:** Tabbed interface customization
- **GPU/CUDA dependencies:** None detected

---
### 20. civitai_comfy_nodes
- **Folder:** `civitai_comfy_nodes`
- **NODE_CLASS_MAPPINGS found:** in `__init__.py`
- **__all__:** ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']
- **Requirements:** None specified
- **Setup Files:** __init__.py
- **Dependencies:** None specified
- **Purpose:** Integration with Civitai model repository
- **GPU/CUDA dependencies:** None detected

---
### 21. comfy-audio-duration
- **Folder:** `comfy-audio-duration`
- **NODE_CLASS_MAPPINGS found:** in `__init__.py`
- **__all__:** ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
- **Requirements:** None specified
- **Setup Files:** __init__.py
- **Dependencies:** None specified
- **Purpose:** Audio duration calculation node
- **GPU/CUDA dependencies:** None detected

---
### 22. comfy-gimm-vfi
- **Folder:** `comfy-gimm-vfi`
- **NODE_CLASS_MAPPINGS found:** in `nodes.py`
- **__init__.py:** imports from nodes.py
- **Requirements:** gimm-vfi, torch
- **Setup Files:** pyproject.toml, requirements.txt (if present)
- **Dependencies:** torch, comfyui
- **Purpose:** GIMM VFI (Video Frame Interpolation) nodes
- **GPU/CUDA dependencies:** Contains CUDA operations and torch.cuda calls

---
### 23. comfy-image-saver
- **Folder:** `comfy-image-saver`
- **NODE_CLASS_MAPPINGS found:** in `nodes.py`
- **Requirements:** None specified
- **Setup Files:** __init__.py
- **Dependencies:** None specified
- **Purpose:** Image saving with advanced options
- **GPU/CUDA dependencies:** None detected

---
### 24. comfy-latent-nodes
- **Folder:** `comfy-latent-nodes`
- **NODE_CLASS_MAPPINGS found:** multiple files with mappings:
  - `custom_load_latent.py`: NODE_CLASS_MAPPINGS
  - `custom_save_latent.py`: NODE_CLASS_MAPPINGS
  - `__init__.py`: NODE_CLASS_MAPPINGS
- **Requirements:** None specified
- **Setup Files:** pyproject.toml
- **Dependencies:** torch, comfyui
- **Purpose:** Custom latent loading/saving nodes
- **GPU/CUDA dependencies:** Uses torch.cuda operations for device management

---
### 25. comfy-mtb
- **Folder:** `comfy-mtb`
- **NODE_CLASS_MAPPINGS found:** in `__init__.py`
- **Type:** `dict[str, type]`
- **NODE_CLASS_MAPPINGS_DEBUG:** `dict[str, str | None]`
- **Dynamic registration pattern**
- **Requirements:** None specified
- **Setup Files:** __init__.py
- **Dependencies:** torch, comfyui
- **Purpose:** Memory transfer benchmark nodes
- **GPU/CUDA dependencies:** Contains torch device management

---
### 26. comfy-multigpu-loader
- **Folder:** `comfy-multigpu-loader`
- **NODE_CLASS_MAPPINGS found:** in subdirectories:
  - `nodes/loaders/__init__.py`
  - `nodes/safety/__init__.py`
  - `nodes/samplers/__init__.py`
  - `nodes/status/__init__.py`
  - `nodes/vae/__init__.py`
  - `nodes/__init__.py`: aggregates all above with `.update()`
- **IMPORTANT:** This is directly relevant to UMC v4 multi-GPU - custom multi-GPU loader implementation
- **Requirements:** None specified
- **Setup Files:** pyproject.toml
- **Dependencies:** torch, comfyui
- **Purpose:** Multi-GPU loader distribution across devices
- **GPU/CUDA dependencies:** Multi-GPU tensor transfers, device management

---
### 27. ComfyLiterals
- **Folder:** `ComfyLiterals`
- **NODE_CLASS_MAPPINGS found:** in `__init__.py`
- **Requirements:** None specified
- **Setup Files:** __init__.py
- **Dependencies:** None specified
- **Purpose:** Literal value nodes for ComfyUI
- **GPU/CUDA dependencies:** None detected

---
### 28. ComfyMath
- **Folder:** `ComfyMath`
- **NODE_CLASS_MAPPINGS found:** spread across multiple files:
  - `src/comfymath/bool.py`
  - `src/comfymath/control.py`
  - `src/comfymath/convert.py`
  - `src/comfymath/float.py`
  - `src/comfymath/int.py`
  - `src/comfymath/number.py`
  - `src/comfymath/vec.py`
  - `src/comfymath/graphics.py`
  - `__init__.py`: aggregates all mappings
- **Requirements:** None specified
- **Setup Files:** pyproject.toml
- **Dependencies:** torch, comfyui
- **Purpose:** Mathematical operations for ComfyUI
- **GPU/CUDA dependencies:** Contains torch operations for tensor math

---
### 29. ComfyScript
- **Folder:** `ComfyScript`
- **NODE_CLASS_MAPPINGS found:** in `src/comfy_script/nodes/__init__.py`
- **Requirements:** None specified
- **Setup Files:** __init__.py
- **Dependencies:** None specified
- **Purpose:** Script execution nodes for ComfyUI
- **GPU/CUDA dependencies:** None detected

---
### 30. comfyui-32gpu-video-upscale
- **Folder:** `comfyui-32gpu-video-upscale`
- **NODE_CLASS_MAPPINGS found:** in `nodes.py`
- **__init__.py:** imports from nodes.py
- **Requirements:** None specified
- **Setup Files:** __init__.py
- **Dependencies:** torch, torchvision, cv2, PIL
- **Purpose:** 32 GPU video upscaling nodes
- **GPU/CUDA dependencies:** Contains torch.cuda.is_available(), device selection, and CUDA operations for video processing

---
### 31. ComfyUI-3D-Convert
- **Folder:** `ComfyUI-3D-Convert`
- **NODE_CLASS_MAPPINGS found:** in `__init__.py`
- **Requirements:** None specified
- **Setup Files:** __init__.py
- **Dependencies:** None specified
- **Purpose:** 3D model conversion nodes
- **GPU/CUDA dependencies:** None detected (likely CPU-only operations)

---
### 32. ComfyUI-Art-Venture
- **Folder:** `ComfyUI-Art-Venture`
- **Complex structure** - NODE_CLASS_MAPPINGS in:
  - `modules/animatediff/__init__.py`
  - `modules/controlnet/advanced.py` (dynamically accesses)
  - `modules/controlnet/preprocessor.py` (dynamically accesses)
  - `modules/controlnet/__init__.py`
  - `modules/fooocus/efficient.py` (dynamically accesses)
  - `modules/fooocus/__init__.py`
  - `modules/impact/facedetailer.py` (dynamically accesses)
  - `modules/impact/__init__.py`
  - `modules/inpaint/nodes.py`
  - `modules/interrogate/__init__.py`
  - `modules/ip_adapter_nodes.py` (dynamically accesses)
  - `modules/isnet/__init__.py`
  - `modules/llm/chat.py`
  - `modules/llm/__init__.py`
  - `modules/nodes.py` (aggregates many submodules)
- **Requirements:** None specified
- **Setup Files:** pyproject.toml
- **Dependencies:** torch, comfyui, various model dependencies
- **Purpose:** Art Venture custom nodes for ComfyUI
- **GPU/CUDA dependencies:** Mixed - some modules contain CUDA operations, others are CPU-only

---

### 1. ace-step
- **Folder:** `ace-step`
- **Git Repository:** (to check)
- **Branch:** (to check)
- **Commit:** (to check)
- **Requirements:** see requirements.txt or pyproject.toml
- **Setup Files:** pyproject.toml, requirements.txt (if present)
- **Dependencies:** torch, comfyui
- **Purpose:** ACE-Step sampling algorithm implementation
- **NODE_CLASS_MAPPINGS found:** in `./ace-step/ace_step_nodes.py`

---

### 2. Basic_ComfyUI_Workflows
- **Folder:** `Basic_ComfyUI_Workflows`
- **NODE_CLASS_MAPPINGS found:** empty dict `{}`
- **Note:** Empty node mappings - likely documentation/example only

---

### 3. batch_comfyui
- **Folder:** `batch_comfyui`
- **NODE_CLASS_MAPPINGS found:** in `batch_comfyui/__init__.py` - imports from internal module

---

### 4. caching_to_not_waste
- **Folder:** `caching_to_not_waste`
- **NODE_CLASS_MAPPINGS found:** in `__init__.py`

---

### 5. canvas_tab
- **Folder:** `canvas_tab`
- **NODE_CLASS_MAPPINGS found:** in `__init__.py`

---

### 6. civitai_comfy_nodes
- **Folder:** `civitai_comfy_nodes`
- **NODE_CLASS_MAPPINGS found:** in `__init__.py`
- **__all__:** ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']

---

### 7. comfy-audio-duration
- **Folder:** `comfy-audio-duration`
- **NODE_CLASS_MAPPINGS found:** in `__init__.py`
- **__all__:** ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]

---

### 8. comfy-gimm-vfi
- **Folder:** `comfy-gimm-vfi`
- **NODE_CLASS_MAPPINGS found:** in `nodes.py`
- **__init__.py:** imports from nodes.py

---

### 9. comfy-image-saver
- **Folder:** `comfy-image-saver`
- **NODE_CLASS_MAPPINGS found:** in `nodes.py`

---

### 10. comfy-latent-nodes
- **Folder:** `comfy-latent-nodes`
- **NODE_CLASS_MAPPINGS found:** multiple files with mappings:
  - `custom_load_latent.py`: NODE_CLASS_MAPPINGS
  - `custom_save_latent.py`: NODE_CLASS_MAPPINGS
  - `__init__.py`: NODE_CLASS_MAPPINGS

---

### 11. comfy-mtb
- **Folder:** `comfy-mtb`
- **NODE_CLASS_MAPPINGS found:** in `__init__.py`
- **Type:** `dict[str, type]`
- **NODE_CLASS_MAPPINGS_DEBUG:** `dict[str, str | None]`
- **Dynamic registration pattern**

---

### 12. comfy-multigpu-loader
- **Folder:** `comfy-multigpu-loader`
- **NODE_CLASS_MAPPINGS found:** in subdirectories:
  - `nodes/loaders/__init__.py`
  - `nodes/safety/__init__.py`
  - `nodes/samplers/__init__.py`
  - `nodes/status/__init__.py`
  - `nodes/vae/__init__.py`
  - `nodes/__init__.py`: aggregates all above with `.update()`
- **IMPORTANT:** This is directly relevant to UMC v4 multi-GPU - custom multi-GPU loader implementation

---

### 13. ComfyLiterals
- **Folder:** `ComfyLiterals`
- **NODE_CLASS_MAPPINGS found:** in `__init__.py`

---

### 14. ComfyMath
- **Folder:** `ComfyMath`
- **NODE_CLASS_MAPPINGS found:** spread across multiple files:
  - `src/comfymath/bool.py`
  - `src/comfymath/control.py`
  - `src/comfymath/convert.py`
  - `src/comfymath/float.py`
  - `src/comfymath/int.py`
  - `src/comfymath/number.py`
  - `src/comfymath/vec.py`
  - `src/comfymath/graphics.py`
  - `__init__.py`: aggregates all mappings

---

### 15. ComfyScript
- **Folder:** `ComfyScript`
- **NODE_CLASS_MAPPINGS found:** in `src/comfy_script/nodes/__init__.py`

---

### 16. comfyui-32gpu-video-upscale
- **Folder:** `comfyui-32gpu-video-upscale`
- **NODE_CLASS_MAPPINGS found:** in `nodes.py`
- **__init__.py:** imports from nodes.py

---

### 17. ComfyUI-3D-Convert
- **Folder:** `ComfyUI-3D-Convert`
- **NODE_CLASS_MAPPINGS found:** in `__init__.py`

---

### 18. ComfyUI-Art-Venture
- **Folder:** `ComfyUI-Art-Venture`
- **Complex structure** - NODE_CLASS_MAPPINGS in:
  - `modules/animatediff/__init__.py`
  - `modules/controlnet/advanced.py` (dynamically accesses)
  - `modules/controlnet/preprocessor.py` (dynamically accesses)
  - `modules/controlnet/__init__.py`
  - `modules/fooocus/efficient.py` (dynamically accesses)
  - `modules/fooocus/__init__.py`
  - `modules/impact/facedetailer.py` (dynamically accesses)
  - `modules/impact/__init__.py`
  - `modules/inpaint/nodes.py`
  - `modules/interrogate/__init__.py`
  - `modules/ip_adapter_nodes.py` (dynamically accesses)
  - `modules/isnet/__init__.py`
  - `modules/llm/chat.py`
  - `modules/llm/__init__.py`
  - `modules/nodes.py` (aggregates many submodules)

---

### 33. comfyui-sam2
- **Folder:** `comfyui-segment-anything-2`
- **NODE_CLASS_MAPPINGS found:** in `nodes.py` and `__init__.py`
- **__all__:** ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']
- **Requirements:** None in pyproject.toml (dependencies list empty)
- **Setup Files:** pyproject.toml
- **Dependencies:** None specified (empty in pyproject)
- **Purpose:** Segmentation Any 2 integration nodes for ComfyUI
- **GPU/CUDA dependencies:** Uses torch, likely CUDA operations for SAM2 segmentation

---
### 34. comfyui-yolo
- **Folder:** `ComfyUI-YOLO`
- **NODE_CLASS_MAPPINGS found:** in `nodes.py` (14 node classes)
- **__all__:** ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']
- **Requirements:** ultralytics>=8.2.27
- **Setup Files:** pyproject.toml
- **Dependencies:** ultralytics>=8.2.27
- **Purpose:** Ultralytics YOLO inference and visualization nodes
- **GPU/CUDA dependencies:** Contains torch.cuda.is_available(), device selection logic, .cpu() for offloading. Uses ultralytics with CUDA support.

---
### 35. comfyui-ipadapter-plus
- **Folder:** `comfyui-ipadapter` (note: folder name is `comfyui-ipadapter`, may also have `IPAdapter-plus`)
- **NODE_CLASS_MAPPINGS found:** in `__init__.py`
- **Requirements:** None specified in pyproject.toml
- **Setup Files:** pyproject.toml
- **Dependencies:** torch, comfyui
- **Purpose:** IPAdapter enhancement nodes
- **GPU/CUDA dependencies:** None detected (likely uses existing IPAdapter integration)

---
### 36. comflowy-nodes
- **Folder:** `comflowy-nodes`
- **NODE_CLASS_MAPPINGS found:** in `nodes.py` and `__init__.py` (composite from REPLICATE_NODE_CLASS_MAPPINGS)
- **Requirements:** None specified
- **Setup Files:** Not found
- **Dependencies:** None specified
- **Purpose:** Flowy nodes integration for ComfyUI
- **GPU/CUDA dependencies:** None detected

---
### 37. canvas_tab
- **Folder:** `canvas_tab`
- **NODE_CLASS_MAPPINGS found:** in `__init__.py`
- **Requirements:** None specified
- **Setup Files:** __init__.py
- **Dependencies:** None specified
- **Purpose:** Tabbed interface customization
- **GPU/CUDA dependencies:** None detected

---
### 38. civitai_comfy_nodes
- **Folder:** `civitai_comfy_nodes`
- **NODE_CLASS_MAPPINGS found:** in `__init__.py`
- **__all__:** ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']
- **Requirements:** None specified
- **Setup Files:** __init__.py
- **Dependencies:** None specified
- **Purpose:** Integration with Civitai model repository
- **GPU/CUDA dependencies:** None detected

---
### 39. comfy-audio-duration
- **Folder:** `comfy-audio-duration`
- **NODE_CLASS_MAPPINGS found:** in `__init__.py`
- **__all__:** ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
- **Requirements:** None specified
- **Setup Files:** __init__.py
- **Dependencies:** None specified
- **Purpose:** Audio duration calculation node
- **GPU/CUDA dependencies:** None detected

---
### 40. comfy-gimm-vfi
- **Folder:** `comfy-gimm-vfi`
- **NODE_CLASS_MAPPINGS found:** in `nodes.py`
- **__init__.py:** imports from nodes.py
- **Requirements:** gimm-vfi, torch
- **Setup Files:** pyproject.toml, requirements.txt (if present)
- **Dependencies:** torch, comfyui
- **Purpose:** GIMM VFI (Video Frame Interpolation) nodes
- **GPU/CUDA dependencies:** Contains CUDA operations and torch.cuda calls

---
### 41. comfy-image-saver
- **Folder:** `comfy-image-saver`
- **NODE_CLASS_MAPPINGS found:** in `nodes.py`
- **Requirements:** None specified
- **Setup Files:** __init__.py
- **Dependencies:** None specified
- **Purpose:** Image saving with advanced options
- **GPU/CUDA dependencies:** None detected

---
### 42. comfy-latent-nodes
- **Folder:** `comfy-latent-nodes`
- **NODE_CLASS_MAPPINGS found:** multiple files with mappings:
  - `custom_load_latent.py`: NODE_CLASS_MAPPINGS
  - `custom_save_latent.py`: NODE_CLASS_MAPPINGS
  - `__init__.py`: NODE_CLASS_MAPPINGS
- **Requirements:** None specified
- **Setup Files:** pyproject.toml
- **Dependencies:** torch, comfyui
- **Purpose:** Custom latent loading/saving nodes
- **GPU/CUDA dependencies:** Uses torch.cuda operations for device management

---
### 43. comfy-mtb
- **Folder:** `comfy-mtb`
- **NODE_CLASS_MAPPINGS found:** in `__init__.py`
- **Type:** `dict[str, type]`
- **NODE_CLASS_MAPPINGS_DEBUG:** `dict[str, str | None]`
- **Dynamic registration pattern**
- **Requirements:** None specified
- **Setup Files:** __init__.py
- **Dependencies:** torch, comfyui
- **Purpose:** Memory transfer benchmark nodes
- **GPU/CUDA dependencies:** Contains torch device management

---
### 44. comfy-multigpu-loader
- **Folder:** `comfy-multigpu-loader`
- **NODE_CLASS_MAPPINGS found:** in subdirectories:
  - `nodes/loaders/__init__.py`
  - `nodes/safety/__init__.py`
  - `nodes/samplers/__init__.py`
  - `nodes/status/__init__.py`
  - `nodes/vae/__init__.py`
  - `nodes/__init__.py`: aggregates all above with `.update()`
- **IMPORTANT:** This is directly relevant to UMC v4 multi-GPU - custom multi-GPU loader implementation
- **Requirements:** None specified
- **Setup Files:** pyproject.toml
- **Dependencies:** torch, comfyui
- **Purpose:** Multi-GPU loader distribution across devices
- **GPU/CUDA dependencies:** Multi-GPU tensor transfers, device management

---
### 45. ComfyLiterals
- **Folder:** `ComfyLiterals`
- **NODE_CLASS_MAPPINGS found:** in `__init__.py`
- **Requirements:** None specified
- **Setup Files:** __init__.py
- **Dependencies:** None specified
- **Purpose:** Literal value nodes for ComfyUI
- **GPU/CUDA dependencies:** None detected

---
### 46. ComfyMath
- **Folder:** `ComfyMath`
- **NODE_CLASS_MAPPINGS found:** spread across multiple files:
  - `src/comfymath/bool.py`
  - `src/comfymath/control.py`
  - `src/comfymath/convert.py`
  - `src/comfymath/float.py`
  - `src/comfymath/int.py`
  - `src/comfymath/number.py`
  - `src/comfymath/vec.py`
  - `src/comfymath/graphics.py`
  - `__init__.py`: aggregates all mappings
- **Requirements:** None specified
- **Setup Files:** pyproject.toml
- **Dependencies:** torch, comfyui
- **Purpose:** Mathematical operations for ComfyUI
- **GPU/CUDA dependencies:** Contains torch operations for tensor math

---
### 47. ComfyScript
- **Folder:** `ComfyScript`
- **NODE_CLASS_MAPPINGS found:** in `src/comfy_script/nodes/__init__.py`
- **Requirements:** None specified
- **Setup Files:** __init__.py
- **Dependencies:** None specified
- **Purpose:** Script execution nodes for ComfyUI
- **GPU/CUDA dependencies:** None detected

---
### 48. comfyui-32gpu-video-upscale
- **Folder:** `comfyui-32gpu-video-upscale`
- **NODE_CLASS_MAPPINGS found:** in `nodes.py`
- **__init__.py:** imports from nodes.py
- **Requirements:** None specified
- **Setup Files:** __init__.py
- **Dependencies:** torch, torchvision, cv2, PIL
- **Purpose:** 32 GPU video upscaling nodes
- **GPU/CUDA dependencies:** Contains torch.cuda.is_available(), device selection, and CUDA operations for video processing

---
### 49. ComfyUI-3D-Convert
- **Folder:** `ComfyUI-3D-Convert`
- **NODE_CLASS_MAPPINGS found:** in `__init__.py`
- **Requirements:** None specified
- **Setup Files:** __init__.py
- **Dependencies:** None specified
- **Purpose:** 3D model conversion nodes
- **GPU/CUDA dependencies:** None detected (likely CPU-only operations)

---
### 50. ComfyUI-Art-Venture
- **Folder:** `ComfyUI-Art-Venture`
- **Complex structure** - NODE_CLASS_MAPPINGS in:
  - `modules/animatediff/__init__.py`
  - `modules/controlnet/advanced.py` (dynamically accesses)
  - `modules/controlnet/preprocessor.py` (dynamically accesses)
  - `modules/controlnet/__init__.py`
  - `modules/fooocus/efficient.py` (dynamically accesses)
  - `modules/fooocus/__init__.py`
  - `modules/impact/facedetailer.py` (dynamically accesses)
  - `modules/impact/__init__.py`
  - `modules/inpaint/nodes.py`
  - `modules/interrogate/__init__.py`
  - `modules/ip_adapter_nodes.py` (dynamically accesses)
  - `modules/isnet/__init__.py`
  - `modules/llm/chat.py`
  - `modules/llm/__init__.py`
  - `modules/nodes.py` (aggregates many submodules)
- **Requirements:** None specified
- **Setup Files:** pyproject.toml
- **Dependencies:** torch, comfyui, various model dependencies
- **Purpose:** Art Venture custom nodes for ComfyUI
- **GPU/CUDA dependencies:** Mixed - some modules contain CUDA operations, others are CPU-only

---