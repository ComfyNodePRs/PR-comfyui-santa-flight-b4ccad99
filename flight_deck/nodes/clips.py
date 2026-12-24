"""Turns the planned scenes into silent clips: real films, drawings, and AI clips where asked."""
from __future__ import annotations

from .. import contracts
from .plan import CATEGORY


class SantaFlightClips:
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = (contracts.T_CLIPS,)
    RETURN_NAMES = ("clips",)
    DESCRIPTION = ("Makes every clip of the film. Satellite and camera pictures stay real, the town is drawn through its last 24 hours. "
                   "AI clips are painted by Z-Image Turbo and moved by LTX-2.5 (16 GB and 24 GB cards) or LTX-Video 2B (8 GB cards). "
                   "Get their files first with get_models.py in this node's folder.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "story": (contracts.T_STORY,),
                "card": (list(contracts.TIERS), {"default": contracts.TIER_16GB, "tooltip": "The memory of your graphics card. Only matters for AI clips"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffff, "control_after_generate": True}),
            },
        }

    def run(self, story, card, seed):
        from .._video.render import render_shots
        from ..director import direct
        from ..stagelog import stage

        if any(shot.get("ai") and not shot["ai"].get("written") for shot in story["shots"]):
            story = direct(story, None, int(seed))[0]        # no director in the workflow: built-in words
        with stage("clips", story["bundle"].get("run_id", "")):
            return (render_shots(story["shots"], card, int(seed)),)
