# `unilab.base` — Core Contracts

The shared substrate everything else stands on. If you only read one module
in this reference, read this one.

| Symbol | Role |
|---|---|
| `TorchEnv` / `TorchEnvState` | The sole environment and state contract |
| `SimBackend` | Abstract backend interface (MuJoCo / Motrix implement it) |
| `unilab.base.registry` | Environment / backend registration and lookup |
| `SceneCfg` | Cold-path scene declaration and materialization |
| `base.contracts.env` | Dictionary observations and terminal `final_observation` handling |
| `curriculum` | Curriculum schedule primitives |

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :template: autosummary/module.rst
   :recursive:

   unilab.base
```

## Selected detail

```{eval-rst}
.. autoclass:: unilab.base.torch_env.TorchEnv
   :members:
   :show-inheritance:
   :member-order: bysource
```

```{eval-rst}
.. autoclass:: unisim.backend.base.SimBackend
   :members:
   :show-inheritance:
   :member-order: bysource
```

```{eval-rst}
.. automodule:: unilab.base.registry
   :members:
```

```{eval-rst}
.. autoclass:: unilab.base.scene.SceneCfg
   :members:
   :show-inheritance:
```
