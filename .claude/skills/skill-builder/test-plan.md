# Skill Builder Test Plan

## Test Scenarios

### Scenario 1: Create GPU Memory Manager Skill
**Objective:** Generate a complete skill for multi-GPU VRAM management
**Steps:**
1. Invoke skill-builder with "Create skill for multi-GPU VRAM budget allocation"
2. Verify all output files are created
3. Verify SKILL.md has correct frontmatter
4. Verify modules follow project coding standards
5. Verify tests are included

**Acceptance Criteria:**
- [ ] All 5 required files generated
- [ ] SKILL.md has name and description
- [ ] Modules use proper type hints
- [ ] Tests can run with pytest
- [ ] No syntax errors in generated code

### Scenario 2: Create ComfyUI Node Skill
**Objective:** Generate a skill for ComfyUI custom node development
**Steps:**
1. Invoke skill-builder with "Create skill for ComfyUI custom node with UMC integration"
2. Verify ComfyUI-specific patterns are followed
3. Check for node naming conventions
4. Verify UMC integration hooks are present

**Acceptance Criteria:**
- [ ] Node base class follows ComfyUI conventions
- [ ] UMC hooks properly integrated
- [ ] No naming conflicts with existing nodes

### Scenario 3: Create CUDA Migration Skill
**Objective:** Generate a skill for GPU-to-GPU tensor migration
**Steps:**
1. Invoke skill-builder with "Create skill for GPU-to-GPU tensor migration"
2. Verify CUDA API wrappers are generated
3. Check for proper error handling
4. Verify async transfer patterns

**Acceptance Criteria:**
- [ ] cudaMalloc/cudaFree/cudaMemcpyPeer wrappers present
- [ ] Error checking on all CUDA calls
- [ ] Stream management for async operations

### Scenario 4: Skill with Existing Dependencies
**Objective:** Generate a skill that reuses existing UMC modules
**Steps:**
1. Invoke skill-builder with objective requiring UMC modules
2. Verify imports reference existing modules
3. Check no duplication of existing functionality

**Acceptance Criteria:**
- [ ] Imports from src/umc_common.py, src/umc_placement.py
- [ ] No re-implementation of existing functions

### Scenario 5: Error Handling
**Objective:** Verify skill builder handles invalid input gracefully
**Steps:**
1. Invoke with empty objective
2. Invoke with conflicting skill name
3. Invoke with non-existent domain

**Acceptance Criteria:**
- [ ] Clear error messages
- [ ] No partial file generation on error
- [ ] Suggestions for valid alternatives

## Regression Tests

### Test: Skill Builder Self-Test
Verify the skill-builder skill can generate a skill for itself:
```
/skill skill-builder "Create skill for generating skills"
```

### Test: Generated Skill Validation
Each generated skill must pass:
```bash
# Syntax check
python -m py_compile skill_dir/modules/*.py

# Import test
python -c "import skill_dir.modules.*"

# Lint check
ruff check skill_dir/
```

## CI Integration

Add to `.github/workflows/skill-test.yml`:
```yaml
on:
  push:
    paths:
      - '.claude/skills/**/*'
jobs:
  test-skills:
    runs-on: windows-latest
    steps:
      - uses: actions/checkout@v4
      - name: Test all skills
        run: |
          for skill in .claude/skills/*/; do
            python -m pytest "$skill/tests/" -v
          done
```