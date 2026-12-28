"""SDK-free backend choices shared by the CLI, registry, factory and docs."""

from __future__ import annotations

DEFAULT_BACKEND_ORDER = ("mujoco", "mjwarp", "motrix", "mtxwarp")
SUPPORTED_SIMS = (*DEFAULT_BACKEND_ORDER, "newton", "enjade", "libuipc", "isaacsim")
