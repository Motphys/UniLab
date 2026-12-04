---
orphan: true
---

# ADR-0024 Static Train/Eval Dry-Run Contract

语言: 简体中文

- Status: Proposed
- Date: 2026-12-04
- Owners: CLI / Training maintainers
- Supersedes: None
- Superseded by: None

## Context

Agent 和自动化调用方需要在启动训练前检查现有 CLI 选择的 owner、目标脚本、Hydra
overrides 和预期产物。直接调用 `build_command()` 会执行后端依赖探测，并可能解析
macOS viewer launcher；在 Skill 中重新拼命令则会复制 ADR-0003 的 owner 路由契约。
因此，命令预览必须与真实执行同源，同时保持静态、无副作用。

## Decision

- 只在现有 `train` / `eval` 命令上提供 `--dry-run` 和 `--json`，不新增平行 Agent
  命令或路由层。`--json` 必须与 `--dry-run` 同时使用。
- `src/unilab/cli.py` 的内部 `Plan` 是 owner、argv、overrides、warnings 和
  expected outputs 的唯一静态表示。`build_command()` 从同一 `Plan` 返回 argv，并
  保留真实执行所需的 runtime dependency checks 和 stderr 兼容行为。
- dry-run 只执行参数、路由、脚本和 owner YAML 的静态检查。它不得构造环境，导入
  torch/env/backend，执行 runtime probe，访问网络或 Hugging Face，下载资产或写文件。
- JSON envelope 的 `schema_version` 从 `1` 开始。已有字段只做 additive 扩展；删除、
  改义或其他 breaking change 必须升级 major schema 并新增或更新 ADR。
- `runtime_checks_executed=false` 和 warnings 必须明确静态预览未验证依赖、设备、
  checkpoint 或支持等级。`expected_outputs` 只是产物提示，不是运行状态或成功保证。
- dry-run 不是 plan/apply 协议。真实 `train/eval` 重新解析当前命令，不消费或校验
  之前的 Plan 指纹。
- macOS interactive eval 的 `mjpython` 解析属于真实执行。dry-run 保留当前 Python
  executable 并输出 launcher 未解析 warning；这是静态 argv 与真实 argv 的唯一允许差异。

## Stable Contracts

- dry-run stdout 在 `--json` 模式下只包含一个 JSON object；人类诊断走 stderr。
  参数或路由错误返回非零退出码和结构化 `errors`，不得启动子进程。
- 普通 `train/eval` 的 runtime checks、路由、退出码和中断语义不变。
- 静态 Plan 与真实命令的 target argv 必须同源；测试覆盖普通路由、eval fallback 和
  dedicated viewer 的目标 parser/Hydra 接受性。
- 自动化的真实 eval 证据必须来自实际 playback 产物。`--render-mode none` 跳过
  playback，不能作为 rollout 成功证据；headless smoke 使用 `record` 并验证视频。

## Alternatives Considered

- **新增 `unilab agent discover/plan/run/status`：** 拒绝。首期会同时引入状态、
  证据和分发契约，且容易与 completion、registry 和 support matrix 形成第二事实源。
- **在 Skill 中拼底层训练脚本和 owner overrides：** 拒绝。该方案绕过统一 CLI，
  会让路由契约随文档漂移。
- **dry-run 调用完整 `build_command()`：** 拒绝。runtime imports、依赖探测和 launcher
  解析违背静态无副作用边界。
- **让真实执行消费 dry-run Plan：** 本期拒绝。Plan fingerprint、失效检查和执行授权
  属于独立的 plan/apply 契约，不是静态预览的必要条件。

## Consequences

- dry-run JSON 是公共调用契约，修改字段必须保持 additive，并由 focused CLI 测试守护。
- 任何新增 runtime probe 都只能进入真实执行包装，不能进入静态 Plan 路径。
- 静态可路由不得被描述为 runtime ready、已测试支持或 checkpoint 可用。
- 后续 discover/status、launcher state、heartbeat 和 Skill 分发均需独立决策；本 ADR
  不为这些能力预留隐含的兼容承诺。

## Evidence In Repo

- 同源实现：`src/unilab/cli.py`。
- dry-run、错误 envelope、runtime 隔离和无副作用测试：`tests/test_cli_dry_run.py`。
- 目标 parser/Hydra 接受性：`tests/scripts/test_train_scripts.py`。
- Codex 垂直消费者：`.agents/skills/unilab-smoke-train-eval/SKILL.md`。
- CLI 使用契约：`docs/sphinx/source/en/2-user_guide/1-training/1-cli_reference.md`。

## Related Documents

- {doc}`ADR Index </adr/ADR-0000-index>`
- {doc}`ADR-0003 Task Owner And Config Compose Contract </adr/ADR-0003-task-owner-and-config-compose-contract>`
- {doc}`RL Infrastructure 开发标准 </zh_CN/4-developer_guide/0-index>`
