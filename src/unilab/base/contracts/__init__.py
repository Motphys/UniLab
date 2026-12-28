"""Env injection contracts and observation semantics (single owner).

Cold-path contract definitions only; this subpackage depends on stdlib,
typing, and Torch types, never on concrete envs, registries, or algorithms.
"""

from unilab.base.contracts.env import (
    EnvAlgoCapabilities,
    EnvAlgoCapabilitiesProtocol,
    EnvFactory,
    EnvPlayCapabilitiesProtocol,
    EnvProtocol,
    EnvStateProtocol,
    SupportsAlgoCapabilitiesProtocol,
    SupportsBackendDiagnosticsProtocol,
    SupportsCompletionReceiptsProtocol,
    SupportsObsImageSpecProtocol,
    get_algo_capabilities,
    get_backend_runtime_diagnostics,
    get_obs_image_spec,
    get_produces_completion_receipts,
)
from unilab.base.contracts.observations import (
    ImageTermLayout,
    get_obs_dims,
    image_from_flat,
    split_obs_dict,
)
from unilab.base.contracts.probe import EnvContractProbe, probe_env_contract
from unilab.base.contracts.rollout import (
    CompiledRolloutEnv,
    CompiledStepRuntime,
    RolloutTensorBuffers,
)

__all__ = [
    "CompiledRolloutEnv",
    "CompiledStepRuntime",
    "EnvAlgoCapabilities",
    "EnvAlgoCapabilitiesProtocol",
    "EnvContractProbe",
    "EnvFactory",
    "EnvPlayCapabilitiesProtocol",
    "EnvProtocol",
    "EnvStateProtocol",
    "ImageTermLayout",
    "RolloutTensorBuffers",
    "SupportsAlgoCapabilitiesProtocol",
    "SupportsBackendDiagnosticsProtocol",
    "SupportsCompletionReceiptsProtocol",
    "SupportsObsImageSpecProtocol",
    "get_algo_capabilities",
    "get_backend_runtime_diagnostics",
    "get_obs_dims",
    "get_obs_image_spec",
    "get_produces_completion_receipts",
    "image_from_flat",
    "probe_env_contract",
    "split_obs_dict",
]
