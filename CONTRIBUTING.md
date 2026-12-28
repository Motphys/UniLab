# Contributing to UniLab

Languages: English | [简体中文](docs/sphinx/source/zh_CN/4-developer_guide/4-contributing.md)

## Development Environment Setup

1. Fork and clone the repository.
2. Install dependencies for your platform:
   - macOS (MPS, installs PyPI torch wheels): `uv sync --extra motrix` (or `uv sync --extra mujoco`)
   - Linux default (installs PyTorch cu130 wheels; requires an NVIDIA GPU/driver supported by current PyTorch cu130 wheels): `make setup`
   - Linux AMD / ROCm workstation: `make sync-rocm`, then run commands with `uv run --no-sync ...`
   - For direct uv setup, use `uv sync --extra mujoco --extra motrix`; replace it
     with `--extra mujoco` or `--extra motrix` for a single backend
   - Physics adapters are supplied by the pinned production PyPI package
     `unisim-core` (import namespace `unisim`).
3. Create a branch such as `git checkout -b docs/improve-readme` or `git checkout -b fix/backend-bug`.

## Development Rules

Soft-body training currently supports finite element meshes (FEM) only. The locked `unisim-core` 2.13.0 lacks the FEM contract and EnJade adapter. For development, use the matching UniSim checkout with FEM support. After environment setup, run `uv pip install --no-deps -e ../unisim` and use `uv run --no-sync` for paired tests. Run `uv sync --extra mujoco` to restore the published packages.

- Always use `uv run`; do not invoke `python` outside `uv run`
- Run `make check` before code-related commits
- Keep backup files, temporary exports, and legacy compatibility copies out of the source tree; do not commit artifacts such as `*.bak`, `*.tmp`, `*.old`, `*.orig`, or editor backup files ending in `~`
- For user-facing workflow changes, keep `README.md`, `CONTRIBUTING.md`, and the matching localized docs under `docs/` in sync
- Do not add new owner logic under `src/unilab/utils/`; the current `src/unilab/utils/*.py` files are transition shims only and are scheduled for removal in `0.2.0`
- Name new owner modules and packages after their responsibility: prefer singular nouns, use plural only for collection-valued contracts, and reserve suffixes such as `_factory` for factory modules
- Use English for code comments, public API docstrings, internal implementation notes, TODO/FIXME entries, and config comments. Keep Chinese prose in Chinese documentation under `docs/sphinx/source/zh_CN/`; do not duplicate localized explanations inside source comments.

## Read Before You Start

- Before changing training entrypoints, runners, env contracts, or backend paths, read [RL Infrastructure Development Standard](docs/sphinx/source/zh_CN/4-developer_guide/0-index.md)
- Before changing collaboration flow or issue / milestone rules, read [Collaboration Workflow](docs/sphinx/source/en/4-developer_guide/5-contributing_workflow.md)

## Common Commands

```bash
make format         # ruff format + ruff check --fix
make sync-rocm      # Linux AMD / ROCm: sync the ROCm dependency track
make type           # mypy src/unilab + pyright
make check          # format + type (required before code-related commits)
make test           # non-slow tests
make test-cov       # non-slow tests + coverage report
make test-slow      # slow integration and training smoke tests
make test-all       # make check + make test-cov + benchmark entrypoint smoke
```

## Commit Conventions

Use Conventional Commits:

- `feat:` new feature
- `fix:` bug fix
- `docs:` documentation update
- `style:` formatting only, no logic change
- `refactor:` code refactor
- `test:` test-related change
- `chore:` build or tooling

## Changelog Discipline

Every PR with user-visible changes must add an entry to the `## Unreleased`
section at the top of
[docs/sphinx/source/changelog.md](docs/sphinx/source/changelog.md), grouped
under the bilingual subsections `### Added / 新增`, `### Changed / 变更`, or
`### Fixed / 修复` (create the subsection when it is missing). Entries follow
the released-version style below: English prose first, then the Chinese
translation, with the driving GitHub issue or PR linked (for example
`([#706](https://github.com/unilabsim/UniLab/issues/706))`). Purely internal
changes (refactors, test-only, or CI plumbing) may skip the changelog. Release
maintainers rename `## Unreleased` to the version number and PyPI upload date
at release time.

## Pull Request Workflow

1. Choose and record the intended PR base before development.
2. Run focused checks for the changed contract, then `make test-all` on the
   final local head before creating or updating the PR.
3. Link the driving issue and record the exact validation commands, results, and
   backend/platform impact in the PR template.
4. Complete review. A PR to `main` also waits for applicable current-head remote
   CI; another base uses local validation and review, with remote CI run by the
   later PR that reaches `main`.

Scope, authorization, roadmap branch, ADR, and release rules live in the
[Collaboration Workflow](docs/sphinx/source/en/4-developer_guide/5-contributing_workflow.md).

## Issue Reports

Use GitHub Issues to report bugs or propose features.

## Deep References

- **Architecture & contracts**: [RL Infrastructure Development Standard](docs/sphinx/source/zh_CN/4-developer_guide/0-index.md)
- **Collaboration & ADR governance**: [Collaboration Workflow](docs/sphinx/source/en/4-developer_guide/5-contributing_workflow.md)
- **Test layout & markers**: [Development Standard §Testing](docs/sphinx/source/zh_CN/4-developer_guide/0-index.md)
- **Configuration system**: [Development Standard §Configuration](docs/sphinx/source/zh_CN/4-developer_guide/0-index.md)
