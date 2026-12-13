# Motion Asset Migration (Hugging Face)

## Background

Motion assets (`.npz` / `.csv`) are no longer stored in the Git repository.
They are hosted on the Hugging Face dataset repo
[unilabsim/unilab-motions](https://huggingface.co/datasets/unilabsim/unilab-motions)
to keep the repo small and to improve clone and CI experience.

The local directory `src/unilab/assets/motions/g1/` is preserved as the
download target, so existing path references stay valid.

## First Use

1. Install dependencies (`huggingface_hub` is part of the core dependencies):

   ```bash
   uv sync
   ```

2. Run any training or evaluation command. Motion files are downloaded
   lazily when `MotionLoader` is initialized:

   ```bash
   uv run train --algo ppo --task g1_motion_tracking --sim mujoco
   ```

   On first download the log shows:

   ```
   INFO:unilab.assets.hub:Downloading motions/g1/dance1_subject2_part.npz from HF repo unilabsim/unilab-motions ...
   INFO:unilab.assets.hub:Downloaded to /path/to/src/unilab/assets/motions/g1/dance1_subject2_part.npz
   ```

3. Once downloaded, files are cached locally and later runs do not trigger
   another download.

## Offline Use

Set the environment variable to forbid network requests:

```bash
export HF_HUB_OFFLINE=1
```

The resolver then only looks up local files and raises if a file is missing.

To pre-download every asset in an environment that does have network access:

```bash
uv run hf download unilabsim/unilab-motions \
  --repo-type dataset \
  --local-dir src/unilab/assets
```

After this completes the assets are available for offline use.

## CI Caching

The resolvers download with `local_dir=ASSETS_ROOT_PATH`, so CI should persist
`src/unilab/assets/motions/` and the registered robot asset directories for
direct reuse at the paths checked by the resolver. These downloaded contents
are excluded by `.gitignore`. `HF_HOME` can additionally point at a persistent
Hugging Face cache:

```yaml
env:
  HF_HOME: /cache/huggingface
```

## Adding New Motion Files

1. Generate the `.npz` with the existing pipeline (see
   `scripts/motion/README.md`).
2. Upload to the HF repo, keeping the directory layout identical:

   ```bash
   uv run hf upload unilabsim/unilab-motions \
     src/unilab/assets/motions motions \
     --repo-type dataset
   ```

3. Reference the new file path in the env config.

## Robot Binary Assets

Robot binary meshes and textures (for example `.STL`, `.obj`, and `.png`) are
externalized the same way, on the Hugging Face dataset repo
[unilabsim/unilab-robots](https://huggingface.co/datasets/unilabsim/unilab-robots).
The registered core robots are g1, go2 and franka
(`ROBOT_ASSET_SPECS` in `src/unilab/assets/hub.py`). Unitree production robot
metadata is resolved by `unitree_rl_unilab`.
Their mesh/texture directories download lazily on first use and land under
their original paths (for example `src/unilab/assets/robots/g1/assets/` and
`robots/g1/textures/` for G1), so the original relative XML paths remain
valid. These directories are excluded from the wheel/sdist via
`tool.uv.build-backend.source-exclude` in `pyproject.toml`; after a pip
install, first use downloads them into the installed package tree, and later
runs reuse that local copy offline. Pre-fetch them without running a task:

```bash
uv run unilab-pull-assets --robot g1
uv run unilab-pull-assets --robot franka
uv run unilab-pull-assets --robot all   # every registered robot
```

The pull fails closed. When a registered directory is not on the hub, or its
marker file is not, the command stops with a `FileNotFoundError` that names the
directory, the repository and the robot. A robot pulls only after its upload;
`--robot all` stops at the first registered robot that is missing.

To add a new robot's binary assets:

1. Upload each directory to the HF repo while keeping the directory layout
   identical. A robot with multiple asset directories requires one upload per
   directory. For example, G1 uses:

   ```bash
   uv run hf upload unilabsim/unilab-robots \
     src/unilab/assets/robots/g1/assets robots/g1/assets \
     --repo-type dataset
   uv run hf upload unilabsim/unilab-robots \
     src/unilab/assets/robots/g1/textures robots/g1/textures \
     --repo-type dataset
   ```

   Franka registers the Menagerie meshes and, as a second directory, the
   decimated visual meshes of its scene twin:

   ```bash
   uv run hf upload unilabsim/unilab-robots \
     src/unilab/assets/robots/franka/assets robots/franka/assets \
     --repo-type dataset
   uv run hf upload unilabsim/unilab-robots \
     src/unilab/assets/robots/franka/assets/decimated robots/franka/assets/decimated \
     --repo-type dataset
   ```

   The uploaded decimated files have to match the SHA256 list of
   `src/unilab/assets/robots/franka/decimation_plan.json`;
   `uv run python -m scripts.tools.franka_visual_twin --check` compares a
   local copy with that list.

2. Ignore the downloaded directory contents in `.gitignore`, exclude the
   directory in
   `tool.uv.build-backend.source-exclude`, and register it in
   `ROBOT_ASSET_SPECS`.
3. Scenes built through `create_backend` are then covered automatically:
   `ensure_robot_assets_for_paths` resolves the registered directories on a
   cold path before any backend parses the XML.

## Architecture Notes

- Asset resolver module: `src/unilab/assets/hub.py`
  (`resolve_motion_files`).
- Motion integration point: `MotionLoader.__init__` in
  `src/unilab/tasks/motion_tracking/common/motion_loader.py`, which calls the
  resolver once on a cold path.
- Robot mesh integration point: `create_backend` in
  `src/unilab/base/backend_factory.py` calls
  `ensure_robot_assets_for_paths` on the scene's `model_file`,
  `visual_model_file`, and `fragment_files` before dispatching to a backend.
- Hot paths (`step` / `reset`) never trigger any file download or parsing.
- `ASSETS_ROOT_PATH` is unchanged, so the download target matches the
  original local path exactly.
- Robot binary assets use the same directory resolver
  (`resolve_robot_asset_dir`). The resolver is also exposed through the
  `unilab-pull-assets` CLI.

## Validation Near Risk

- Motion, scene, and robot resolver behavior: `tests/assets/test_hub.py`
- Robot prefetch CLI: `tests/test_pull_assets.py`
- Motion CSV conversion: `tests/scripts/test_csv_to_npz.py`
