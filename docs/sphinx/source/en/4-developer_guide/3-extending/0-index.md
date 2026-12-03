# Extending

Extension guides show where to add tasks, backends, algorithms, and terrain
without moving behavior across ownership boundaries.

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} New task
:link: 1-new_task
:link-type: doc
Add env config, registration, owner YAMLs, and tests.
:::

:::{grid-item-card} New backend
:link: 2-new_backend
:link-type: doc
Add a `SimBackend` implementation and declared capabilities.
:::

:::{grid-item-card} New algorithm
:link: 3-new_algorithm
:link-type: doc
Add owner configs, `unilab.rl` code, and thin entrypoint assembly.
:::

:::{grid-item-card} New terrain
:link: 4-new_terrain
:link-type: doc
Extend terrain generation on cold paths.
:::

::::

```{toctree}
:hidden:

1-new_task
2-new_backend
3-new_algorithm
4-new_terrain
```
