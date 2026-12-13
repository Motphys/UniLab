# Motion 资产迁移指南（Hugging Face）

## 背景

motion 资产（`.npz` / `.csv`）已从 Git 仓库迁移到 Hugging Face 数据集仓库
[unilabsim/unilab-motions](https://huggingface.co/datasets/unilabsim/unilab-motions)，
以降低仓库体积、改善 clone 和 CI 体验。

本地目录 `src/unilab/assets/motions/g1/` 保留，作为下载落盘位置，原有路径引用保持有效。

## 首次使用

1. 安装依赖（`huggingface_hub` 已包含在核心依赖中）：

   ```bash
   uv sync
   ```

2. 直接运行训练 / 评估命令，motion 文件会在 `MotionLoader` 初始化时按需下载：

   ```bash
   uv run train --algo ppo --task g1_motion_tracking --sim mujoco
   ```

   首次下载时日志会输出：

   ```
   INFO:unilab.assets.hub:Downloading motions/g1/dance1_subject2_part.npz from HF repo unilabsim/unilab-motions ...
   INFO:unilab.assets.hub:Downloaded to /path/to/src/unilab/assets/motions/g1/dance1_subject2_part.npz
   ```

3. 下载完成后文件缓存在本地，后续运行不再触发下载。

## 离线使用

设置环境变量禁止网络请求：

```bash
export HF_HUB_OFFLINE=1
```

此时 resolver 只查找本地文件，找不到则报错。

在有网络的环境中提前下载全部资产：

```bash
uv run hf download unilabsim/unilab-motions \
  --repo-type dataset \
  --local-dir src/unilab/assets
```

下载完成后即可在离线环境中正常使用。

## CI 缓存

resolver 使用 `local_dir=ASSETS_ROOT_PATH` 下载，因此 CI 应持久化
`src/unilab/assets/motions/` 与已注册的机器人资产目录，以便在 resolver 检查的
原路径直接复用。这些下载内容已被 `.gitignore` 排除。此外，也可以让 `HF_HOME`
指向持久化的 Hugging Face 缓存：

```yaml
env:
  HF_HOME: /cache/huggingface
```

## 新增 motion 文件

1. 按现有流程生成 `.npz`（见 `scripts/motion/README.md`）。
2. 上传到 HF 仓库，保持目录结构一致：

   ```bash
   uv run hf upload unilabsim/unilab-motions \
     src/unilab/assets/motions motions \
     --repo-type dataset
   ```

3. 在 env config 中引用新文件路径即可。

## 机器人二进制资产

机器人二进制网格和纹理（例如 `.STL`、`.obj`、`.png`）采用相同方式外置，
托管在 Hugging Face 数据集仓库
[unilabsim/unilab-robots](https://huggingface.co/datasets/unilabsim/unilab-robots)。
核心已注册机器人为 g1、go2、franka（见
`src/unilab/assets/hub.py` 的 `ROBOT_ASSET_SPECS`）。Unitree production
机器人元数据由 `unitree_rl_unilab` 解析。它们的
mesh/纹理目录在首次使用时按需下载，落盘到原始路径（例如 G1 的
`src/unilab/assets/robots/g1/assets/` 与 `robots/g1/textures/`），因此 XML 中的
原始相对路径保持有效。这些目录通过 `pyproject.toml` 的
`tool.uv.build-backend.source-exclude` 排除在 wheel/sdist 之外；pip 安装后首次
使用会下载到已安装的包目录内，之后离线复用该本地缓存。无需运行任务即可提前预拉取：

```bash
uv run unilab-pull-assets --robot g1
uv run unilab-pull-assets --robot franka
uv run unilab-pull-assets --robot all   # 所有已注册机器人
```

拉取 fail closed：已注册的目录不在 hub 上，或其标记文件不在 hub 上时，命令以
`FileNotFoundError` 停止，错误信息指明目录、仓库与机器人。因此机器人只有在上传之后才能
拉取；`--robot all` 会在第一个缺失的已注册机器人处停止。

新增某个机器人的二进制资产：

1. 按目录上传到 HF 仓库，保持目录结构一致。一个机器人有多个资产目录时，
   每个目录分别上传。例如 G1：

   ```bash
   uv run hf upload unilabsim/unilab-robots \
     src/unilab/assets/robots/g1/assets robots/g1/assets \
     --repo-type dataset
   uv run hf upload unilabsim/unilab-robots \
     src/unilab/assets/robots/g1/textures robots/g1/textures \
     --repo-type dataset
   ```

   Franka 注册 Menagerie 网格目录，并把场景孪生所用的精简视觉网格作为第二个
   目录：

   ```bash
   uv run hf upload unilabsim/unilab-robots \
     src/unilab/assets/robots/franka/assets robots/franka/assets \
     --repo-type dataset
   uv run hf upload unilabsim/unilab-robots \
     src/unilab/assets/robots/franka/assets/decimated robots/franka/assets/decimated \
     --repo-type dataset
   ```

   上传的精简网格必须与
   `src/unilab/assets/robots/franka/decimation_plan.json` 中的 SHA256 清单一致；
   `uv run python -m scripts.tools.franka_visual_twin --check` 会把本地副本与该
   清单比对。

2. 在 `.gitignore` 中忽略下载目录，在
   `tool.uv.build-backend.source-exclude` 中排除该目录，并在 `ROBOT_ASSET_SPECS`
   中注册。
3. 经由 `create_backend` 构建的 scene 会被自动覆盖：
   `ensure_robot_assets_for_paths` 在 backend 解析 XML 之前的冷路径解析已注册目录。

## 架构说明

- 资产解析模块：`src/unilab/assets/hub.py`（`resolve_motion_files`）。
- motion 集成点：`src/unilab/tasks/motion_tracking/common/motion_loader.py` 中的
  `MotionLoader.__init__`，在冷路径上调用一次 resolver。
- 机器人 mesh 集成点：`src/unilab/base/backend_factory.py` 的 `create_backend`
  对 scene 的 `model_file`、`visual_model_file` 与 `fragment_files` 调用
  `ensure_robot_assets_for_paths`，然后再分发给具体 backend。
- 热路径（`step` / `reset`）**不会**触发任何文件下载或解析。
- `ASSETS_ROOT_PATH` 定义不变，下载落盘位置与原始本地路径完全一致。
- 机器人二进制资产使用同一目录 resolver（`resolve_robot_asset_dir`）；同一
  resolver 也通过 `unilab-pull-assets` CLI 暴露。

## 在风险点附近验证

- Motion、scene 与机器人 resolver 行为：`tests/assets/test_hub.py`
- 机器人预拉取 CLI：`tests/test_pull_assets.py`
- Motion CSV 转换：`tests/scripts/test_csv_to_npz.py`
