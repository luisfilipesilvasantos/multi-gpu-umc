# Skill Builder

## Overview

The Skill Builder generates new skills for the UMC v4 Multi-GPU Memory Coordinator project. It follows a structured, multi-phase process to ensure quality, consistency, and maintainability.

## Purpose

When you need to create a new skill for:
- UMC v4 memory management
- CUDA operations
- ComfyUI integration
- Multi-GPU strategies
- Migration engine extensions

## How to Use

Invoke the skill-builder skill with your objective:

```
/skill skill-builder "Objective description here"
```

Example:
```
/skill skill-builder "Create skill for multi-GPU VRAM budget allocation"
```

## Process Flow

```
┌─────────────────┐
│  Phase 1:       │
│  Objective      │
│  Analysis       │
└─────────────────┘
         │
         ▼
┌─────────────────┐
│  Phase 2:       │
│  Requirements   │
│  Identification │
└─────────────────┘
         │
         ▼
┌─────────────────┐
│  Phase 3:       │
│  Existing Skill │
│  Check          │
└─────────────────┘
         │
         ▼
┌─────────────────┐
│  Phase 4:       │
│  Artifact       │
│  Generation     │
└─────────────────┘
         │
         ▼
┌─────────────────┐
│  Phase 5:       │
│  Domain-Specific│
│  Requirements   │
└─────────────────┘
         │
         ▼
┌─────────────────┐
│  Phase 6:       │
│  Final Report   │
└─────────────────┘
```

## Output Files

| File | Purpose |
|------|---------|
| `SKILL.md` | Main skill definition with YAML frontmatter and instructions |
| `README.md` | Human-readable documentation |
| `examples.md` | Usage examples and best practices |
| `test-plan.md` | Test scenarios and verification criteria |
| `modules/*.py` | Python implementation modules |

## Quality Gates

Before a skill is considered complete:
- [ ] Clear responsibility scope
- [ ] Follows AGENTS.md coding standards
- [ ] Includes error handling and logging
- [ ] Has testable acceptance criteria
- [ ] No duplication of existing skills
- [ ] Extensible design
- [ ] Proper type hints and docstrings