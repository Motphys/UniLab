# Agent 速查

本页面向需要以最短路径获取当前仓库事实的维护者与 agent。

## 从这里开始

- 安装与 smoke 检查：{doc}`../1-getting_started/2-installation`
- 后端选择：{doc}`../2-user_guide/3-backends/0-index`
- 任务索引：{doc}`../2-user_guide/4-tasks/0-index`
- 算法索引：{doc}`../2-user_guide/2-algorithms/0-index`
- PPO 入口：`src/unilab/scripts/train_rsl_rl.py`
- APPO 入口：`src/unilab/scripts/train_appo.py`
- SAC / FlashSAC 入口：`src/unilab/scripts/train_sac.py` /
  `src/unilab/scripts/train_flashsac.py`
- Codex smoke Skill：`.agents/skills/unilab-smoke-train-eval/SKILL.md`；dry-run 边界见
  {doc}`ADR-0024 </adr/ADR-0024-static-train-eval-dry-run>`

## 需要记住的契约

- Env 生命周期：`src/unilab/base/torch_env.py`；RL 注入契约：
  `src/unilab/base/contracts/env.py`
- Backend 契约：`unisim.backend.base`
- RL 内部分层守卫：`tests/test_library_import_boundary.py`
- Sim2Sim snapshot/validation：`src/unilab/utils/sim2sim.py`
- 训练辅助工具：`src/unilab/training/run.py`
- Config schema：`src/unilab/structured_configs.py`
- Developer 标准：{doc}`1-architecture/1-overview`
- 高风险区域：见仓库顶层 `AGENTS.md`。

命令示例请使用 `uv run train`、`uv run eval` 或 `uv run demo`。
通过 `--algo`、`--task` 与 `--sim` 选择算法、任务与后端；
只写能够追溯到代码、config、测试或当前文档的事实。
