# 安装

本页仅涉及依赖配置。训练命令和回放细节请参阅快速上手与算法相关页面。

## 环境要求

- Python `>=3.11,<3.14`，来自 `pyproject.toml`。
- `uv`，用于依赖同步和命令执行。
- Git 和 `curl`，用于克隆仓库及下载 runtime asset。
- 使用 `mujoco` 和 `mjwarp` extra 时：对应 MuJoCo 4.2 版本线。`mujoco` extra
  安装发布版 `mjbatch-uni==0.4.0` 原生引擎，其为 Linux、
  macOS 和 Windows 上的 CPython 3.11–3.13 提供预编译 wheel。若需要从源码
  构建，请安装 C++17 工具链和 Python 开发头文件：
  - macOS：`xcode-select --install`
  - Ubuntu / Debian：`sudo apt-get install build-essential python3-dev`
  - Fedora / RHEL：`sudo dnf install gcc-c++ make python3-devel`
  - Windows：MSVC Build Tools
  - 提示：使用 uv 托管的 Python（`uv python install`）自带头文件，
    只有系统 Python 才需要额外安装 `python3-dev`。

## 克隆与同步

```bash
# Linux / macOS：
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows PowerShell：
# powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

git clone https://github.com/unilabsim/UniLab.git
cd UniLab
# 推荐的主环境解释器：
uv python install 3.13
```

UniLab 支持 Python `3.11` 到 `3.13`；主环境推荐使用 `3.13`。

选择一条核心安装路径：

```bash
# 完整默认环境：MuJoCo 后端，并安装 shell 自动补全。
make setup
```

`make setup` 会同步默认环境（MuJoCo 后端与内置 RL 栈）并安装 shell 自动
补全。如果无法使用 `make`，可运行对应的底层命令：

```bash
uv sync --extra mujoco
uv run --no-sync unilab-complete install
```

## conda 与 pip

推荐路径是源码仓库内的 `make setup`（或 `uv`）工作流。conda 可以作为外层
Python、CUDA 或系统库的隔离环境，但进入环境后仍建议继续使
用本仓库的 `make` / `uv` 命令：

```bash
conda create -n unilab python=3.13
conda activate unilab
pip install uv
git clone https://github.com/unilabsim/UniLab.git
cd UniLab
make setup
```

ROCm / XPU 仍走下方专用的 `make` 路径。

从源码 checkout 使用 pip 时，这是备用路径。请先安装 package，再显式添加所需 runtime：

```bash
# 本地开发的 editable install：
pip install -e .

# wheel 风格的常规安装（去掉 -e）：
# pip install .

# 需要 MuJoCo 时（Python >=3.11）：
pip install "mujoco~=4.2.0" "mjbatch-uni==0.4.0"
```

editable install 会指向源码 checkout；常规安装会把 package 和任务配置
（`unilab/conf/`）复制进环境。两种方式都支持在任意目录运行 `train` / `eval` / `demo`，
日志与 checkpoint 写入当前工作目录。MJWarp、Genesis、平台相关 torch index、
ROCm / XPU profile 请优先使用上面的 uv 路径。机器人 mesh 和纹理不会打进 wheel，而是在 cold path 从
`unilabsim/unilab-robots` 数据集下载。请确保安装位置可写，或从源码 checkout 使用
`uv run unilab-pull-assets` 预拉取。

## 运行时 Asset

大型 asset 不打包进 wheel，而是在 cold path（所属功能首次使用时）从 Hugging Face
数据集仓库懒加载：

- [机器人网格与纹理](https://huggingface.co/datasets/unilabsim/unilab-robots)
- [动作片段](https://huggingface.co/datasets/unilabsim/unilab-motions)
- [场景](https://huggingface.co/datasets/unilabsim/unilab-scenes)
- [Demo checkpoint](https://huggingface.co/datasets/unilabsim/unilab-checkpoints)

机器人 asset 可通过 `uv run unilab-pull-assets` 预拉取。中国大陆用户在默认
Hugging Face endpoint 无法访问时，可设置 `HF_ENDPOINT=https://hf-mirror.com`。

## 后端 Extras

当前 CLI 可路由十个后端名称：`mujoco`、`mjwarp`、`genesis`、`newton`、
`motrix`、`mtxwarp`、`superdex`、`drake`、`isaacsim` 和 `isaacgym`。各自的
仿真依赖均为可选。名称可路由并不代表任务受支持；每个算法/任务/后端组合的
证据等级请查看生成的支持矩阵。

```bash
# 可组合的 MuJoCo 4.2 版本线后端：
uv sync --extra mujoco --extra mjwarp --extra genesis --extra motrix

# Motrix Warp 钉定 warp-lang 1.17（与 mjwarp 的 warp-lang>=1.20 冲突）：
uv sync --extra mtxwarp

# Newton 和 SuperDex 使用 MuJoCo 3.11，需与上面一组分开同步：
uv sync --extra newton
uv sync --extra superdex
```

| 后端 | 安装路径 | 重要前置条件 |
| --- | --- | --- |
| MuJoCo | `make setup` 或 `uv sync --extra mujoco` | Python >=3.11；在可用平台上安装预编译 `mjbatch-uni==0.4.0` wheel |
| MJWarp | `uv sync --extra mujoco --extra mjwarp` | Python >=3.11 与 NVIDIA CUDA；单 GPU 主机默认使用当前 CUDA 设备，多卡拓扑仍需显式配置 |
| Genesis | `uv sync --extra genesis` | Linux x86_64 + NVIDIA CUDA；Linux ROCm 使用 HIP Torch 和 exact `gs.amdgpu`（见下方 ROCm 说明） |
| Newton | `uv sync --extra newton` | Linux CUDA，并钉定 newton / MuJoCo-Warp / Warp 版本；需与 `mujoco`、`mjwarp` 使用独立环境 |
| Motrix | `uv sync --extra motrix` | CPU-authoritative MotrixSim 与 packed Torch HOST_BRIDGE 传输 |
| Motrix Warp | `uv sync --extra mtxwarp` | Linux x86_64 + NVIDIA CUDA 上的 CUDA-resident MotrixSim；需与 `mjwarp` 分开环境安装 |
| SuperDex | `uv sync --extra superdex` | Linux x86_64 上的 Python 3.12 或 3.13；当前 scoped 到已配置的 PPO `go2_joystick_flat` owner，并与 MuJoCo 4.2 版本线 extras 分开安装 |
| Drake | `make setup-drake` | 本地 Drake C++ 前缀与 DrakeUni native batch extension；当前 scoped 到 PPO `go2_joystick_flat` |
| IsaacGym | `bash scripts/tools/setup_isaacgym_env.sh` | Linux CUDA 上隔离的外部 Python 3.8 IsaacGym Preview 4 worker |
| IsaacSim | `bash scripts/tools/setup_isaacsim_env.sh` | Linux CUDA 上隔离的外部 Python 3.11 IsaacSim/IsaacLab worker |

UniLab 侧统一使用 `mtxwarp` 命名 CUDA-resident MotrixSim；上游 extra 改名
对齐见 unilabsim/unisim#578。

runtime 变量、渲染器要求和验证命令见 scoped 后端页面：

- {doc}`MuJoCo <../2-user_guide/3-backends/1-mujoco>`
- {doc}`MJWarp 与 Motrix Warp <../2-user_guide/3-backends/0-index>`
- {doc}`Genesis <../2-user_guide/3-backends/5-genesis>`
- {doc}`Newton <../2-user_guide/3-backends/7-newton>`
- {doc}`Motrix <../2-user_guide/3-backends/2-motrix>`
- {doc}`SuperDex <../2-user_guide/3-backends/8-superdex>`
- {doc}`Drake <../2-user_guide/3-backends/6-drake>`
- {doc}`IsaacGym <../2-user_guide/3-backends/3-isaacgym>`
- {doc}`IsaacSim <../2-user_guide/3-backends/4-isaacsim>`

## 算法 Extras

训练所需的 RL 运行时依赖（`rsl-rl-lib`、`tensordict`、`tensorboard`、`wandb`）
定义在 `unirl` extra 中；在源码 checkout 里，它们还通过默认依赖组 `rl`
（`unilab[unirl]`）随每一次 `uv sync` / `uv run` 自动安装。因此切换后端
extra（例如从 `mujoco` 换到 `newton`）不会再卸载训练栈，
`uv sync --extra <backend>` 即可，无需再加 `--extra unirl`。缺少这些依赖时
`uv run train` 会在 import 阶段失败（例如 `ModuleNotFoundError: tensordict`）。

依赖组是 uv 的概念：通过 pip 安装发布包时不生效，仍需显式选择
`pip install "unilab[unirl]"`。原 `unilab-rl` 包已并入本仓库
（issue #2372，决策见
{doc}`/adr/ADR-0016-rl-reintegration-into-unilab-rl`）。

旧 `uni_rl` extra 已移除。不要再将其传给 `uv sync` 或 `pip install`；
改用 `unirl`。

如果你的代码直接 `import uni_rl`，请参见
{doc}`../3-deployment/3-framework_migration/7-from_unilab_rl` 中的
`uni_rl.*` → `unilab.rl.*` 迁移映射。

## 切换本地 MuJoCo 版本

在 Python 3.11 及更高版本上，`mujoco` extra 声明 `mujoco~=4.2.0` 和
`mjbatch-uni==0.4.0`。引擎会记录编译时的 mujoco 版本，加载时检测到不一致
会拒绝导入（见「安装错误特征对照表」中的 watchdog 行）。因此切换本地
MuJoCo 版本需要兼容的 `mjbatch` 发布版本，而不是修改 UniLab 配置：

1. 在 `pyproject.toml`（并同步镜像 `pyproject.rocm.toml`）中提升 `mujoco`
   边界和 `mjbatch-uni` 钉版；
2. 重新锁定（`uv lock`，ROCm lockfile 通过 `make sync-rocm`）并重新同步
   （`uv sync --extra mujoco`）。

默认安装路径使用预编译 `mjbatch-uni` wheel。新的 MuJoCo/引擎版本组合需要与
[集成 fork](https://github.com/unilabsim/mjbatch) 协调。

## 安装错误特征对照表

按报错文本反查原因与修复方式。

| 报错特征 | 触发场景 | 修复 |
| --- | --- | --- |
| `fatal error: Python.h: No such file or directory` | 从源码构建 `mjbatch` 时缺少 Python 开发头文件 | uv 托管的 Python（`uv python install`）自带头文件；系统 Python 需安装 `python3-dev`（Debian/Ubuntu）或 `python3-devel`（Fedora/RHEL） |
| `error: [Errno 2] No such file or directory: 'c++'`（或 `c++: No such file or directory`） | 缺少编译器，无法从源码构建 `mjbatch` | 安装 C++ 工具链（见「环境要求」）后重试 `uv sync --extra mujoco` |
| `mjbatch was built against MuJoCo <version> but <other> is installed` | 版本 watchdog：引擎的编译期 mujoco 钉版与已安装的 mujoco 不一致 | 用 `uv sync --extra mujoco` 恢复 lock 钉住的组合；更换 mujoco 版本需要兼容的 `mjbatch` 发布版本（见「切换本地 MuJoCo 版本」） |

## 平台配置档

Linux CUDA 和 macOS 使用默认的 `pyproject.toml`。默认的 Linux torch
wheel 来源是在 `pyproject.toml` 中配置的 PyTorch `cu130` 索引。

在 Apple Silicon macOS 上，使用 `make setup` 安装 MuJoCo 训练路径。MuJoCo 回放
使用官方 MuJoCo wheel 自带的 `mjpython` application。可用时 Torch 会自动选择 `mps` device；为保持配置可移植，
没有 CUDA 时，`cuda` alias 会解析到 MPS。

在 Windows 上，如果没有 GNU `make` 和 Bash，请使用上面的直接 `uv sync` 命令。
`mjbatch-uni` 0.4.0 已发布 Windows wheel，但 MuJoCo 物理后端尚未形成经过验证的
Windows 支持通道；纯 `mujoco`（MJCF 转换、其他后端的回放渲染）仍可安装。
如果要使用 Makefile，请另行安装 GNU Make 和 Bash（例如通过 Chocolatey 或 WSL）。

ROCm 和 Intel XPU 有各自显式的 Makefile 目标：

```bash
make sync-rocm
make sync-xpu
```

`make sync-rocm` 会将 `pyproject.rocm.toml` 复制为 `pyproject.toml` 并同步
ROCm 配置档。`make sync-xpu` 会同步 scoped 后端依赖但不安装默认的 torch 包，然后通过 `uv pip` 安装 XPU 版本的 torch wheel。

ROCm 说明：

- `make sync-rocm` 从仓库配置的 `rocm7.2` 索引安装钉定的 `torch==2.14.0`
  和 `triton-rocm==3.8.0`。
- 它会把 `pyproject.rocm.toml` / `uv.rocm.lock` 激活为当前的 `pyproject.toml` /
  `uv.lock`，因此之后可以直接运行裸 `uv run ...`。
- 切回默认 CUDA / macOS 配置档时，运行 `git restore -- pyproject.toml uv.lock`，然
  后重新执行 `make setup`；提交任何非 ROCm 依赖改动前先确认当前配置档。
- 训练配置里的设备字段仍沿用 `cuda` 语义，不要改成 `rocm`。
- 如果手工安装了 ROCm wheel，但项目仍使用默认依赖配置档，验证时使用
  `uv run --no-sync`（或 `UV_NO_SYNC=1 make ...`）；自动同步会重新安装默认配置档的
  CUDA wheel。
- 安装 ROCm PyTorch 且 GPU 可用时，声明并接受 `cuda` buffer 的
  `HOST_BRIDGE` 后端会在训练 learner 解析到 CUDA 时让 Manager/TorchEnv
  tensor 使用当前 GPU：默认的 `training.collector_tensor_device=auto` 跟随 learner
  设备，显式
  `training.collector_tensor_device=cuda` 也可对其他 learner 设备强制同样的路由。
  直接构造环境仍为 CPU。host-bridge 物理仿真仍在 CPU 上，通过 packed 传输连接
  GPU observation、action、reward 与 reset。Genesis 还支持 HIP/ROCm Torch +
  exact `gs.amdgpu` 的既有 device-resident direct 生命周期；其他 CUDA-only
  物理后端仍不支持 ROCm。见
  {doc}`/adr/ADR-0012-sole-tensor-manager-and-scoped-backends`。
- `render` extra 在本配置档同样可用：执行 `make sync-rocm` 之后，`uv sync --extra mujoco
  --extra render` 安装 `uniraster~=0.3.4`，其 `splitspace` 光栅化器在 ROCm PyTorch 构建上
  通过 HIP 渲染。uniraster 不带预编译的 HIP 二进制：第一张相机图像会用主机上的 `hipcc`
  （在 `PATH` 上，或位于 `ROCM_PATH/bin`，默认 `/opt/rocm`）编译内核，并缓存到
  `~/.cache/uniraster`，因此要在 PyTorch wheel 之外另装 ROCm 工具链。ROCm 上请把
  `mdp.CameraImage` 与 `mujoco` host bridge 搭配；`mjwarp` 仅支持 CUDA。`optix` 与
  `ray` 未在本配置档声明。本仓库的测试没有覆盖 HIP 路径：真实渲染器只在 `mjwarp` +
  CUDA 上运行。
- 从 PyPI 安装（不克隆仓库）时，`make sync-rocm` 不适用；先从 PyTorch ROCm 索引
  安装仓库验证过的 torch build，再安装 `unilab`。发布的依赖范围是
  `torch>=2.9,<2.15`，pip 会保留已安装的 ROCm build，不会替换为 CUDA wheel：

  ```bash
  pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/rocm7.2
  pip install "unilab[unirl]"
  ```

Intel XPU 说明：

- 保持使用 `uv run --no-sync ...`，避免把默认的 Linux 依赖重新同步回来。
- Ubuntu 24.04+ 上还需要系统驱动包 `intel-opencl-icd` 和 `libze-intel-gpu1`。
- off-policy 训练可按需加 `training.use_amp=true`。

## 软件包镜像

如需使用本地软件包镜像，请在同步前设置 uv 索引：

```bash
export UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
uv sync --extra mujoco \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple
```

## 冒烟检查

同步完成后，通过顶层 CLI 运行一次小型检查：

```bash
uv run train --algo ppo --task go2_joystick_flat --sim mujoco \
  algo.max_iterations=1 \
  algo.num_envs=16 \
  training.no_play=true
```

不要单独使用 `training.sim_backend` 字段来切换后端；请通过 `--sim` 选择后端。
