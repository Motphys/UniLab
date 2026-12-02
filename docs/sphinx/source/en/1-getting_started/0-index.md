# Getting Started

Start here if you are setting up UniLab from a fresh checkout or want the
shortest path to a first smoke run.

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} Quick Demo
:link: 1-quick_demo
:link-type: doc
Clone the repo, sync MuJoCo dependencies, run PPO, then evaluate or demo.
:::

:::{grid-item-card} Installation
:link: 2-installation
:link-type: doc
Set up `uv`, sync dependencies, and choose the platform profile for your
machine.
:::

:::{grid-item-card} Evaluation and playback
:link: 3-evaluation_and_playback
:link-type: doc
Replay checkpoints, export video, and use demo mode.
:::

:::{grid-item-card} Project structure
:link: 4-project_structure
:link-type: doc
Find the directories that own scripts, configs, envs, backends, and docs.
:::

:::{grid-item-card} FAQ
:link: 5-faq
:link-type: doc
Install and first-run issues: SOCKS proxy support, optional native extension
diagnostics, conda proxy settings, and video export.
:::

:::{grid-item-card} Migrating from 1.4 to 1.5
:link: 6-migration_1_4_to_1_5
:link-type: doc
Reset contract back to `env_ids`, deprecation timeline, and porting
mask-preserving terms.
:::

::::

For daily training options after the first run, use
{doc}`../2-user_guide/1-training/0-index`.

```{toctree}
:hidden:
:caption: Getting Started

1-quick_demo
2-installation
3-evaluation_and_playback
4-project_structure
5-faq
6-migration_1_4_to_1_5
```
