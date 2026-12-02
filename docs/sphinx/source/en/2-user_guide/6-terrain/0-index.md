# Terrain

Terrain support is provided by the shared generator, scene configuration, and
backend materialization contracts. No registered owner under `src/unilab/conf`
currently declares `env.scene.terrain`; the examples below are integration
patterns backed by generator, materialization, and Manager runtime tests.

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} Procedural terrain
:link: 1-procedural
:link-type: doc
Configure and materialize generated heightfields for rough-terrain tasks.
:::

:::{grid-item-card} Heightfield import
:link: 2-heightfield_import
:link-type: doc
Find the files and smoke commands for heightfield-backed scene materialization.
:::

::::

```{toctree}
:hidden:

1-procedural
2-heightfield_import
```
