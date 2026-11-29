# Skill Builder Examples

## Example 1: Create a GPU Memory Manager Skill

**Input:**
```
/skill skill-builder "Create skill for multi-GPU VRAM budget allocation and monitoring"
```

**Output Structure:**
```
skills/
└── gpu_memory_manager/
    ├── SKILL.md
    ├── README.md
    ├── examples.md
    ├── test-plan.md
    ├── tests/
    │   └── test_gpu_memory.py
    └── src/
        ├── gpu_detection.py
        ├── memory_monitor.py
        ├── tensor_migration.py
        └── cuda_topology.py
```

---

## Example 2: Create a ComfyUI Node Integration Skill

**Input:**
```
/skill skill-builder "Create skill for ComfyUI custom node development with UMC v4 integration"
```

**Output Structure:**
```
skills/
└── comfyui-node-dev/
    ├── SKILL.md
    ├── README.md
    ├── examples.md
    ├── test-plan.md
    ├── tests/
    │   └── test_node_integration.py
    └── src/
        ├── node_base.py
        ├── umc_integration.py
        └── model_hooks.py
```

---

## Example 3: Create a CUDA Migration Engine Skill

**Input:**
```
/skill skill-builder "Create skill for GPU-to-GPU tensor migration with peer-to-peer copy optimization"
```

**Output Structure:**
```
skills/
└── cuda-migration-engine/
    ├── SKILL.md
    ├── README.md
    ├── examples.md
    ├── test-plan.md
    ├── tests/
    │   └── test_migration.py
    └── src/
        ├── peer_copy.py
        ├── stream_manager.py
        └── async_transfer.py
```

---

## Example 4: Create a Telemetry/Monitoring Skill

**Input:**
```
/skill skill-builder "Create skill for real-time GPU telemetry collection and metrics export"
```

**Output Structure:**
```
skills/
└── gpu-telemetry/
    ├── SKILL.md
    ├── README.md
    ├── examples.md
    ├── test-plan.md
    ├── tests/
    │   └── test_telemetry.py
    └── src/
        ├── collector.py
        ├── exporters/
        │   ├── prometheus.py
        │   └── json.py
        └── metrics.py
```

---

## Usage Patterns

### Pattern 1: Interactive Mode
```
/skill skill-builder "Create skill for X"
```
The builder will ask clarifying questions about:
- Target domain (CUDA/ComfyUI/VRAM/Migration)
- Expected inputs/outputs
- Integration points

### Pattern 2: Direct Specification
```
/skill skill-builder "Create skill for X" --domain cuda --inputs "GPU indices" --outputs "VRAM allocation map"
```
Skip interactive questions with explicit flags.

### Pattern 3: From Template
```
/skill skill-builder "Create skill for X" --template gpu_memory_manager
```
Use an existing skill as a template.

---

## Generated SKILL.md Template

```markdown
---
name: skill-name
description: Clear description of what this skill does and when to use it
---

# Skill Name

[Instructions that Claude will follow when this skill is active]

## Inputs
- Input 1: Description
- Input 2: Description

## Outputs
- Output 1: Description
- Output 2: Description

## Dependencies
- Dependency 1
- Dependency 2

## Use Cases
1. Primary use case
2. Secondary use case

## Failure Modes
- Failure 1: Mitigation
- Failure 2: Mitigation

## Examples
- Example 1
- Example 2

## Guidelines
- Guideline 1
- Guideline 2
```