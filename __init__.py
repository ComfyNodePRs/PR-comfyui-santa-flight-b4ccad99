"""Santa Flight for ComfyUI.

Type any place on Earth, or let it pick one, and get a film of Santa's flight over its real
streets tonight, in local clothes and with music of the area. A language model on your own
computer writes the prompts. Every data feed is free and needs no account or key.

Loading rules for this pack:
  * Only the standard library at module scope; heavy imports inside nodes.
  * One broken node module must not stop the others from registering.
  * No installer, download or network call runs at import time.
"""

from __future__ import annotations

import importlib
import logging

_LOG = logging.getLogger("santa_flight")

# ComfyUI always loads this file as a package. A flat load (pytest collecting
# the repo root, for one) has no parent package, so relative imports cannot
# resolve; register nothing in that case instead of failing.
_IS_PACKAGE = bool(__package__)

if _IS_PACKAGE:
    from .flight_deck.version import VERSION
else:  # pragma: no cover -- flat load
    VERSION = "unknown"

NODE_CLASS_MAPPINGS: dict = {}
NODE_DISPLAY_NAME_MAPPINGS: dict = {}

#: node id -> (module path relative to this package, class name, display name).
_NODE_MODULES: dict[str, tuple[str, str, str]] = {
    "SantaFlight_Plan": (".flight_deck.nodes.plan", "SantaFlightPlan", "Santa Flight: Pick a Place"),
    "SantaFlight_Director": (".flight_deck.nodes.director", "SantaFlightDirector", "Santa Flight: Director (local LLM)"),
    "SantaFlight_Clips": (".flight_deck.nodes.clips", "SantaFlightClips", "Santa Flight: Make the Clips"),
    "SantaFlight_Film": (".flight_deck.nodes.film", "SantaFlightFilm", "Santa Flight: Finish the Film"),
}


def _register_nodes() -> None:
    for node_id, (module_path, class_name, display_name) in _NODE_MODULES.items():
        try:
            module = importlib.import_module(module_path, package=__name__)
            NODE_CLASS_MAPPINGS[node_id] = getattr(module, class_name)
            NODE_DISPLAY_NAME_MAPPINGS[node_id] = display_name
        except Exception as exc:  # one bad node must not take down the pack
            _LOG.warning("[Santa Flight] node %s did not load: %s", node_id, exc)


if _IS_PACKAGE:
    _register_nodes()

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "VERSION"]
