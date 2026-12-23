# Installation

This page covers dependency setup only. Training commands and playback details
live in the getting-started and algorithm pages.

## Requirements

- Python `>=3.11,<3.14`, from `pyproject.toml`.
- `uv`, used for dependency sync and command execution.
- Git and `curl`, used to clone the repository and fetch runtime assets.
- For the `mujoco` and `mjwarp` extras: the MuJoCo 4.2 line. The `mujoco`
  extra installs the published
  `mjbatch-uni==0.4.0` native engine, which provides prebuilt wheels for
  CPython 3.11–3.13 on Linux, macOS, and Windows. If a source build is needed,
  install a C++17 toolchain and Python development headers:
  - macOS: `xcode-select --install`
  - Ubuntu / Debian: `sudo apt-get install build-essential python3-dev`
  - Fedora / RHEL: `sudo dnf install gcc-c++ make python3-devel`
  - Windows: MSVC Build Tools
  - Tip: a uv-managed Python (`uv python install`) already bundles the
    headers, so `python3-dev` is only needed for system Pythons.

## Clone And Sync

```bash
# Linux / macOS:
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows PowerShell:
# powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

git clone https://github.com/unilabsim/UniLab.git
cd UniLab
# Recommended main-environment interpreter:
uv python install 3.13
```

UniLab accepts Python `3.11` through `3.13`; `3.13` is the recommended main
environment.

Choose one core setup path:

```bash
# Full default setup: MuJoCo backend, with shell completion.
make setup
```

`make setup` syncs the default environment (MuJoCo backend and the built-in
RL stack) and installs shell completion. If `make` is unavailable, run the
matching commands directly:

```bash
uv sync --extra mujoco
uv run --no-sync unilab-complete install
```

## Conda And Pip

The recommended path is the in-repo `make setup` (or `uv`) workflow. Conda
can serve as an outer environment for Python, CUDA, or system-library isolation,
but once the environment is active keep using the repository's `make` / `uv`
commands inside it:

```bash
conda create -n unilab python=3.13
conda activate unilab
pip install uv
git clone https://github.com/unilabsim/UniLab.git
cd UniLab
make setup
```

ROCm and XPU still go through the platform-specific `make` targets below.

From a source checkout, pip is a fallback path. Install the package first, then
add optional runtimes explicitly:

```bash
# Editable install for local development:
pip install -e .

# Regular install (omit -e) for a wheel-style deployment:
# pip install .

# MuJoCo (Python >=3.11):
pip install "mujoco~=4.2.0" "mjbatch-uni==0.4.0"
```

The editable install points at the checkout; the regular install copies the
package and its task configs (`unilab/conf/`) into the environment. In both
cases, `train`, `eval`, and `demo` work from any directory, while logs and
checkpoints are written under the current working directory. For MJWarp,
Genesis, platform-specific torch indexes, and ROCm/XPU profiles, prefer the uv
paths above. Robot meshes and
textures are intentionally excluded from the wheel and downloaded on the cold
path from the `unilabsim/unilab-robots` dataset. Ensure the installed package
location is writable, or pre-fetch assets with `uv run unilab-pull-assets` from a
source checkout.

## Runtime Assets

Large assets are not bundled into the wheel; they are downloaded lazily on
cold paths (first use of the owning feature) from Hugging Face dataset repos:

- [Robot meshes and textures](https://huggingface.co/datasets/unilabsim/unilab-robots)
- [Motion clips](https://huggingface.co/datasets/unilabsim/unilab-motions)
- [Scenes](https://huggingface.co/datasets/unilabsim/unilab-scenes)
- [Demo checkpoints](https://huggingface.co/datasets/unilabsim/unilab-checkpoints)

Pre-fetch robot assets with `uv run unilab-pull-assets`. For mainland China,
set `HF_ENDPOINT=https://hf-mirror.com` when the default Hugging Face endpoint
is unreachable.

## Backend Extras

The CLI currently routes ten backend names: `mujoco`, `mjwarp`, `genesis`,
`newton`, `motrix`, `mtxwarp`, `superdex`, `drake`, `isaacsim`, and `isaacgym`.
Their simulator dependencies are optional. A routable name is not a task support
claim; use the generated support matrix for the evidence grade of each
algorithm/task/backend combination.

```bash
# Compatible MuJoCo 4.2-line backends:
uv sync --extra mujoco --extra mjwarp --extra genesis --extra motrix

# Motrix Warp pins warp-lang 1.17 (conflicts with mjwarp's warp-lang>=1.20):
uv sync --extra mtxwarp

# Newton and SuperDex use MuJoCo 3.11; sync them separately from the set above:
uv sync --extra newton
uv sync --extra superdex
```

| Backend | Install path | Important prerequisites |
| --- | --- | --- |
| MuJoCo | `make setup` or `uv sync --extra mujoco` | Python >=3.11; installs prebuilt `mjbatch-uni==0.4.0` wheels where available |
| MJWarp | `uv sync --extra mujoco --extra mjwarp` | Python >=3.11 and NVIDIA CUDA; on a single-GPU host the current CUDA device is used by default, while multi-GPU topology remains explicit |
| Genesis | `uv sync --extra genesis` | Linux x86_64 with NVIDIA CUDA; Linux ROCm uses HIP Torch and exact `gs.amdgpu` (see the ROCm notes) |
| Newton | `uv sync --extra newton` | Linux CUDA with the pinned newton / MuJoCo-Warp / Warp versions; use a separate environment from `mujoco` and `mjwarp` |
| Motrix | `uv sync --extra motrix` | CPU-authoritative MotrixSim with packed Torch HOST_BRIDGE transfers |
| Motrix Warp | `uv sync --extra mtxwarp` | CUDA-resident MotrixSim on Linux x86_64 with NVIDIA CUDA; use a separate environment from `mjwarp` |
| SuperDex | `uv sync --extra superdex` | Python 3.12 or 3.13 on Linux x86_64; scoped to the configured PPO `go2_joystick_flat` owner and separate from the MuJoCo 4.2-line extras |
| Drake | `make setup-drake` | Local Drake C++ prefix plus the DrakeUni native batch extension; currently scoped to PPO `go2_joystick_flat` |
| IsaacGym | `bash scripts/tools/setup_isaacgym_env.sh` | Isolated external Python 3.8 IsaacGym Preview 4 worker on Linux CUDA |
| IsaacSim | `bash scripts/tools/setup_isaacsim_env.sh` | Isolated external Python 3.11 IsaacSim/IsaacLab worker on Linux CUDA |

The UniLab-side name for CUDA-resident MotrixSim is `mtxwarp` end to end; the
upstream extra rename is tracked at unilabsim/unisim#578.

Read the scoped backend pages for runtime variables, renderer requirements, and
verification commands:

- {doc}`MuJoCo <../2-user_guide/3-backends/1-mujoco>`
- {doc}`MJWarp and Motrix Warp <../2-user_guide/3-backends/0-index>`
- {doc}`Genesis <../2-user_guide/3-backends/5-genesis>`
- {doc}`Newton <../2-user_guide/3-backends/7-newton>`
- {doc}`Motrix <../2-user_guide/3-backends/2-motrix>`
- {doc}`SuperDex <../2-user_guide/3-backends/8-superdex>`
- {doc}`Drake <../2-user_guide/3-backends/6-drake>`
- {doc}`IsaacGym <../2-user_guide/3-backends/3-isaacgym>`
- {doc}`IsaacSim <../2-user_guide/3-backends/4-isaacsim>`

## Algorithm Extras

Training needs the RL runtime dependencies (`rsl-rl-lib`, `tensordict`,
`tensorboard`, `wandb`), which are defined in the `unirl` extra. In a source
checkout they are also installed on every `uv sync` / `uv run` through the
default dependency group `rl` (`unilab[unirl]`), so switching backend extras
(for example from `mujoco` to `newton`) no longer uninstalls the training
stack — `uv sync --extra <backend>` is enough, without an extra `--extra
unirl`. Without these dependencies `uv run train` fails at import time (e.g.
`ModuleNotFoundError: tensordict`).

Dependency groups are a uv concept: they do not apply when installing the
published package with pip, so opt in explicitly with
`pip install "unilab[unirl]"`. The former `unilab-rl` package is merged into
this repository (issue #2372, decision in
{doc}`/adr/ADR-0016-rl-reintegration-into-unilab-rl`).

The legacy `uni_rl` extra has been removed. Do not pass it to `uv sync` or
`pip install`; use `unirl` instead.

If your code imports `uni_rl` directly, see
{doc}`../3-deployment/3-framework_migration/7-from_unilab_rl` for the
`uni_rl.*` → `unilab.rl.*` migration mapping.

## Switching The Local MuJoCo Version

On Python 3.11 and newer, the `mujoco` extra declares `mujoco~=4.2.0` and
`mjbatch-uni==0.4.0`. The engine records its build-time mujoco version and
refuses to import against a different one (see the watchdog row in "Install
Error Signatures"). Switching the local MuJoCo version therefore requires a
compatible `mjbatch` release — it is not a UniLab config change:

1. bump the `mujoco` bound and the `mjbatch-uni` pin in `pyproject.toml` (and
   mirror `pyproject.rocm.toml`),
2. re-lock (`uv lock`, plus the ROCm lockfile via `make sync-rocm`) and
   re-sync (`uv sync --extra mujoco`).

Prebuilt `mjbatch-uni` wheels are the default installation path. Coordinate
new MuJoCo/engine version pairs with the
[integration fork](https://github.com/unilabsim/mjbatch).

## Install Error Signatures

Reverse-lookup from error text to cause and fix.

| Error signature | Where it comes from | Fix |
| --- | --- | --- |
| `fatal error: Python.h: No such file or directory` | Missing Python development headers during an `mjbatch` source build | A uv-managed Python (`uv python install`) bundles the headers; system Pythons need `python3-dev` (Debian/Ubuntu) or `python3-devel` (Fedora/RHEL) |
| `error: [Errno 2] No such file or directory: 'c++'` (or `c++: No such file or directory`) | Building `mjbatch` from source without a compiler | Install a C++ toolchain (see "Requirements") and retry `uv sync --extra mujoco` |
| `mjbatch was built against MuJoCo <version> but <other> is installed` | Version watchdog: the engine's build-time mujoco pin does not match the installed mujoco | Restore the locked pair with `uv sync --extra mujoco`; a different mujoco version requires a compatible `mjbatch` release (see "Switching The Local MuJoCo Version") |

## Platform Profiles

Linux CUDA and macOS use the default `pyproject.toml`. The default Linux torch
wheel source is the PyTorch `cu130` index configured in `pyproject.toml`.

On Apple Silicon macOS, use `make setup` for the MuJoCo training path. MuJoCo
playback uses the `mjpython` application bundled by the official MuJoCo wheel. Torch's
`mps` device is selected automatically when available, and the portable
`cuda` alias resolves to MPS when CUDA is absent.

On Windows, use the direct `uv sync` commands from above unless GNU `make` and
Bash are available. `mjbatch-uni` 0.4.0 publishes Windows wheels, but the
MuJoCo physics backend is not a validated Windows support lane; plain
`mujoco` (MJCF conversion and playback rendering via other backends) still
installs. If you want to use the Makefile, install GNU Make and Bash separately
(for example through Chocolatey or WSL).

ROCm and Intel XPU have explicit Makefile targets:

```bash
make sync-rocm
make sync-xpu
```

`make sync-rocm` copies `pyproject.rocm.toml` into `pyproject.toml` and syncs the
ROCm profile. `make sync-xpu` syncs the scoped backend dependencies without
installing the default torch package, then installs the XPU torch wheel through
`uv pip`.

ROCm notes:

- `make sync-rocm` installs the pinned `torch==2.14.0` and
  `triton-rocm==3.8.0` packages from the repository's `rocm7.2` index.
- It swaps `pyproject.rocm.toml` / `uv.rocm.lock` in as the active
  `pyproject.toml` / `uv.lock`, so afterwards you can run bare `uv run ...`.
- To return to the default CUDA / macOS profile, run
  `git restore -- pyproject.toml uv.lock` and then re-run `make setup`; confirm
  the active profile before committing any non-ROCm dependency change.
- The training device field keeps `cuda` semantics; do not set it to `rocm`.
- If you installed ROCm wheels manually while retaining the default project
  profile, use `uv run --no-sync` (or `UV_NO_SYNC=1 make ...`) for validation;
  automatic synchronization would reinstall that profile's CUDA wheels.
- With ROCm PyTorch and an available GPU, a `HOST_BRIDGE` backend declaring
  and accepting `cuda` buffers uses the current GPU for Manager/TorchEnv
  tensors whenever the training learner resolves to CUDA: the default
  `training.collector_tensor_device=auto` follows the learner device, and an
  explicit `training.collector_tensor_device=cuda` forces the same routing for
  other learner devices. Direct environment construction remains CPU.
  Host-bridge physics stays on CPU; packed transfers connect it to the GPU
  observations, actions, rewards, and resets. Genesis additionally supports its
  existing device-resident direct lifecycle with HIP/ROCm Torch and exact
  `gs.amdgpu`; other CUDA-only physics backends remain unsupported on ROCm. See
  {doc}`/adr/ADR-0012-sole-tensor-manager-and-scoped-backends`.
- The `render` extra exists on this profile: after `make sync-rocm`, `uv sync
  --extra mujoco --extra render` installs `uniraster~=0.3.4`, whose `splitspace`
  rasterizer renders through HIP on a ROCm PyTorch build. uniraster ships no
  compiled HIP binary: the first camera image compiles the kernels with the host's
  `hipcc` (on `PATH`, or under `ROCM_PATH/bin`, `/opt/rocm` by default) and caches
  them under `~/.cache/uniraster`, so install a ROCm toolkit beside the PyTorch
  wheels. On ROCm, pair `mdp.CameraImage` with the `mujoco` host bridge; `mjwarp`
  is CUDA-only. `optix` and `ray` are not declared on this profile. This
  repository's tests do not exercise the HIP path: they run the real renderer on
  `mjwarp` with CUDA only.
- When installing from PyPI instead of a source checkout, `make sync-rocm` does
  not apply. Install the torch build validated by the repository from the
  PyTorch ROCm index first, then `unilab`. The published dependency range is
  `torch>=2.9,<2.15`, so pip keeps the installed ROCm build instead of
  replacing it with the CUDA wheel:

  ```bash
  pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/rocm7.2
  pip install "unilab[unirl]"
  ```

Intel XPU notes:

- Keep using `uv run --no-sync ...` so the default Linux dependencies are not
  synced back in.
- Ubuntu 24.04+ also needs the system driver packages `intel-opencl-icd` and
  `libze-intel-gpu1`.
- Off-policy training can add `training.use_amp=true` as needed.

## Package Mirrors

For a local package mirror, set the uv index before syncing:

```bash
export UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
uv sync --extra mujoco \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple
```

## Smoke Check

After sync, run a small check through the top-level CLI:

```bash
uv run train --algo ppo --task go2_joystick_flat --sim mujoco \
  algo.max_iterations=1 \
  algo.num_envs=16 \
  training.no_play=true
```

Do not use the `training.sim_backend` field by itself to switch backends; choose
the backend with `--sim`.
