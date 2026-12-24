# Copied from ComfyUI-OldTimeRadio nodes/_otr_shared/engine_registry_base.py at OTR commit b6d272690984006dfaf44fa4ed09083434b81ee1 (2026-12-19).
# Changes for Santa Flight: kept only EngineUsabilityReason and EngineUnusable (no registry class); added ModelFilesMissing and PROVISION_HINT.
"""The error types the Santa Flight video lane raises.

OTR's engine registry is not ported: Santa Flight has exactly three lanes, keyed by
VRAM tier in :mod:`flight_deck._video.render`. What survives is the fail-closed error
taxonomy the copied adapters raise, plus :class:`ModelFilesMissing`, the one
error a user is expected to act on.

Stdlib only.
"""
from __future__ import annotations

import enum

#: What every missing-weight message tells the user to run. Nodes never
#: download; provisioning is a separate, explicit step.
PROVISION_HINT = "run `python get_models.py` with ComfyUI's Python in the folder custom_nodes/comfyui-santa-flight, to fetch and verify the model files"


class EngineUsabilityReason(str, enum.Enum):
    """The reasons an engine may be refused (fail-closed)."""

    MISSING_MODEL = "missing_model"
    MISSING_HF_TOKEN = "missing_hf_token"  # noqa: S105 - a reason code, not a secret
    INCOMPATIBLE_PROFILE = "incompatible_profile"
    MALFORMED_CONFIG = "malformed_config"


class EngineUnusable(RuntimeError):
    """Raised when an engine cannot serve a role; FAIL CLOSED.

    Carries the classified ``reason`` (an :class:`EngineUsabilityReason`) plus
    the engine + role so a node can surface a clear, named error instead of
    crashing or silently substituting another engine.
    """

    def __init__(
        self,
        engine: str,
        role: str,
        reason,
        detail: str = "",
        *,
        kind: str = "engine",
    ):
        self.engine = engine
        self.role = role
        self.reason = EngineUsabilityReason(reason)
        self.detail = detail
        self.kind = kind
        msg = (
            f"{kind} engine '{engine}' is not usable for role '{role}': "
            f"{self.reason.value}"
        )
        if detail:
            msg += f" -- {detail}"
        super().__init__(msg)


class ModelFilesMissing(RuntimeError):
    """One or more model files a tier needs are absent or truncated.

    ``missing`` is a list of ``(file_name, models_subfolder, problem)``. The
    message names every file and tells the user to run the provision script;
    it never offers to download.
    """

    def __init__(self, tier: str, missing, options: str = ""):
        self.tier = tier
        self.missing = list(missing)
        hint = PROVISION_HINT.replace("get_models.py`", "get_models.py %s`" % (options or "--card " + tier))
        lines = ["  - models/%s/%s (%s)" % (sub, name, problem)
                 for name, sub, problem in self.missing]
        super().__init__(
            "%s cannot start: %d model file(s) missing or incomplete:\n%s\n"
            "Nodes never download models. Close ComfyUI and %s, then start ComfyUI again."
            % (tier if options else "The %s video lane" % tier, len(self.missing), "\n".join(lines), hint))


__all__ = ["PROVISION_HINT", "EngineUsabilityReason", "EngineUnusable", "ModelFilesMissing"]
