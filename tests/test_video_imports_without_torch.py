"""Every module imports with no torch and no ComfyUI.

Each import runs in a fresh interpreter in which ``torch``, ``comfy``,
``nodes`` and ``folder_paths`` are blocked, so a module-scope heavy import
fails loudly here instead of at ComfyUI start-up.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

MODULES = [
    "flight_deck.nodes.plan",
    "flight_deck.nodes.director",
    "flight_deck.nodes.clips",
    "flight_deck.nodes.film",
    "flight_deck.director",
    "flight_deck.music_notes",
    "flight_deck.assemble.mux",
    "flight_deck._video",
    "flight_deck._video.errors",
    "flight_deck._video._tmp",
    "flight_deck._video.frame_contract",
    "flight_deck._video.ltx25_recipe",
    "flight_deck._video.motion_common",
    "flight_deck._video.wan_shared",
    "flight_deck._video.wrapper_bridge",
    "flight_deck._video.vram_levers",
    "flight_deck._video.ai_still",
    "flight_deck._video.eng_ltx25",
    "flight_deck._video.eng_ltx_8gb",
    "flight_deck._video.weights",
    "flight_deck._video.render",
]

_BLOCKER = r"""
import importlib, importlib.abc, sys
BLOCKED = {"torch", "comfy", "nodes", "folder_paths", "comfy_execution"}
class _Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ImportError("blocked heavy import: " + name)
        return None
sys.meta_path.insert(0, _Block())
sys.path.insert(0, sys.argv[1])
mod = importlib.import_module(sys.argv[2])
if sys.argv[2] == "flight_deck.nodes.clips":
    from flight_deck import contracts
    cls = mod.SantaFlightClips
    assert cls.CATEGORY == "Santa Flight" and cls.RETURN_TYPES == (contracts.T_CLIPS,)
    assert list(cls.INPUT_TYPES()["required"]) == ["story", "card", "seed"]      # a saved graph's widgets keep their places
if sys.argv[2] == "flight_deck._video.render":
    mod.lane_class("16gb"); mod.lane_class("24gb"); mod.lane_class("8gb_lite")
leaked = sorted(m for m in sys.modules if m.split(".")[0] in BLOCKED)
assert not leaked, leaked
print("OK")
"""


@pytest.mark.parametrize("module", MODULES)
def test_module_imports_without_heavy_deps(module):
    proc = subprocess.run(
        [sys.executable, "-I", "-c", _BLOCKER, str(REPO), module],
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0 and proc.stdout.strip() == "OK", proc.stderr[-2000:]
