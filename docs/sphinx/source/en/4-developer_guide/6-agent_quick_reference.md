# Agent Quick Reference

This page is for maintainers and agents who need the shortest route to current
repo facts.

## Start Here

- Install and smoke check: {doc}`../1-getting_started/2-installation`
- Backend choice: {doc}`../2-user_guide/3-backends/0-index`
- Task index: {doc}`../2-user_guide/4-tasks/0-index`
- Algorithms index: {doc}`../2-user_guide/2-algorithms/0-index`
- PPO entrypoint: `src/unilab/scripts/train_rsl_rl.py`
- APPO entrypoint: `src/unilab/scripts/train_appo.py`
- SAC / FlashSAC entrypoints: `src/unilab/scripts/train_sac.py` /
  `src/unilab/scripts/train_flashsac.py`
- Codex smoke Skill: `.agents/skills/unilab-smoke-train-eval/SKILL.md`; its dry-run
  boundary is defined by {doc}`ADR-0024 </adr/ADR-0024-static-train-eval-dry-run>`

## Contracts To Keep In Mind

- Env lifecycle: `src/unilab/base/torch_env.py`; RL injection contract:
  `src/unilab/base/contracts/env.py`
- Backend contract: `unisim.backend.base`
- RL internal layering guard: `tests/test_library_import_boundary.py`
- Sim2Sim snapshot/validation: `src/unilab/utils/sim2sim.py`
- Training helpers: `src/unilab/training/run.py`
- Config schema: `src/unilab/structured_configs.py`
- Developer standard: {doc}`1-architecture/1-overview`
- High-risk areas: see the repo-root `AGENTS.md`.

Use `uv run train`, `uv run eval`, or `uv run demo` for command examples.
Choose algorithm, task, and backend through `--algo`, `--task`, and `--sim`;
write only facts that can be traced to code, config, tests, or current docs.
