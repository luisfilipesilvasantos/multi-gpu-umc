---
name: skill-builder
description: Generates new skills for this project following a structured analysis and generation process. Use when you need to create a new skill for UMC v4 multi-GPU memory management, ComfyUI integration, CUDA operations, or any other project-specific functionality.
---

# Skill Builder

This skill generates new skills for the UMC v4 project. It follows a rigorous process:

1. **Analyze the objective** - Understand what the skill needs to accomplish
2. **Identify requirements** - Inputs, outputs, dependencies, use cases, failure modes
3. **Check existing skills** - Avoid duplication, reuse components
4. **Generate artifacts** - SKILL.md, README.md, examples.md, test plan, module structure
5. **Produce final report** - Name, objective, dependencies, risks, benefits, integrations

## Process

### Phase 1: Objective Analysis

Before generating anything, answer:
- What specific problem does this skill solve?
- What is the expected input/output?
- What domain is it for (CUDA, ComfyUI, VRAM management, migration, etc.)?
- What existing skills/components could be reused?

### Phase 2: Requirements Identification

**Inputs:** Configuration, data sources, environment variables, CLI args
**Outputs:** Generated files, logs, metrics, modified state
**Dependencies:** Python modules, native DLLs, external tools, other skills
**Use Cases:** Primary and secondary scenarios
**Failure Modes:** What can go wrong and how to handle it

### Phase 3: Existing Skill Check

Search `.claude/skills/` and `skills-lock.json` for:
- Similar functionality
- Reusable components
- Conflicting names or purposes

### Phase 4: Artifact Generation

Generate these files in the new skill directory:

1. **SKILL.md** - Main skill definition with frontmatter and instructions
2. **README.md** - Human-readable documentation
3. **examples.md** - Usage examples
4. **test-plan.md** - Test scenarios and verification steps
5. **modules/** - Python module structure if applicable

### Phase 5: Domain-Specific Requirements

**For CUDA skills:**
- Scan workspace for NVIDIA PDFs (cuda_programming_guide.pdf, etc.)
- Identify relevant CUDA APIs (cudaMalloc, cudaMemcpy, cudaStreamCreate, etc.)
- Generate reusable ctypes/cffi wrappers
- Include error checking and logging

**For ComfyUI skills:**
- Scan `ComfyUI/custom_nodes/` for existing nodes
- Check for naming conflicts
- Suggest integration points (model_management, execution, nodes)
- Follow ComfyUI node conventions

### Phase 6: Final Report

Produce a summary with:
- Skill name and objective
- Dependencies (internal/external)
- Risks (breaking changes, performance, compatibility)
- Benefits (what problem it solves)
- Possible integrations (other skills, ComfyUI nodes, UMC modules)

## Usage

To create a new skill, invoke this skill with the objective:

```
/skill skill-builder "Create skill for VRAM multi-GPU management"
```

The skill will guide you through the analysis and generate all required artifacts.

## Example Generated Structure

```
.claude/skills/vram-multi-gpu/
├── SKILL.md
├── README.md
├── examples.md
├── test-plan.md
├── modules/
│   ├── __init__.py
│   ├── gpu_discovery.py
│   ├── memory_manager.py
│   └── placement_engine.py
└── templates/
    └── node_template.py
```

## Quality Gates

Each generated skill must:
- [ ] Have clear, single-responsibility objective
- [ ] Follow project coding standards (AGENTS.md)
- [ ] Include proper error handling and logging
- [ ] Have testable acceptance criteria
- [ ] Not duplicate existing functionality
- [ ] Be extensible for future needs
- [ ] Include type hints and docstrings