"""The director node: a local language model, loaded by ComfyUI itself, writes the prompts."""
from __future__ import annotations

import logging

from ..contracts import T_STORY
from .plan import CATEGORY

log = logging.getLogger("santa_flight.director")

MAX_TOKENS = 1400
#: What each family was tuned with: (temperature, top_p, top_k).
SAMPLING = {"gemma": (1.0, 0.95, 64), "other": (0.7, 0.8, 20)}
MUSIC_SPARE_S, MUSIC_MOST_S = 14.0, 120.0


def writer_from(clip):
    """A function (system, prompt, seed) -> text from the CLIP of ComfyUI's own loader."""
    if not callable(getattr(clip, "generate", None)):
        raise RuntimeError("[Santa Flight] this ComfyUI cannot generate text yet: update ComfyUI, or leave the language_model input empty")
    model = type(getattr(clip, "cond_stage_model", None)).__name__.lower()
    temperature, top_p, top_k = SAMPLING["gemma" if "gemma" in model else "other"]

    def generate(system: str, prompt: str, seed: int) -> str:
        try:
            tokens = clip.tokenize(prompt, skip_template=False, min_length=1, thinking=False, system_prompt=system)
        except TypeError:                                    # an older ComfyUI has no place for the system prompt
            tokens = clip.tokenize(system + "\n\n" + prompt, skip_template=False, min_length=1)
        ids = clip.generate(tokens, do_sample=True, max_length=MAX_TOKENS, temperature=temperature, top_k=top_k, top_p=top_p, min_p=0.0,
                            repetition_penalty=1.0, seed=int(seed) & 0xffffffff)
        text = clip.decode(ids)
        log.debug("[Santa Flight] director: %s", text)
        return text

    return generate


class SantaFlightDirector:
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = (T_STORY, "STRING", "FLOAT", "STRING")
    RETURN_NAMES = ("story", "music_prompt", "music_seconds", "notes")
    DESCRIPTION = ("A language model on your own computer writes the prompts for the clips, Santa's local clothes, the presents and the "
                   "music, fresh for every place and every seed. Connect ComfyUI's own Load CLIP node with a Gemma or Qwen text model. "
                   "Every answer is checked against the real weather, map and season. With nothing connected, built-in words are used.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "story": (T_STORY,),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffff, "control_after_generate": True,
                                 "tooltip": "A new number gives new pictures, presents, tempo and music for the same place"}),
            },
            "optional": {
                "language_model": ("CLIP", {"tooltip": "From ComfyUI's Load CLIP node: Gemma 4 12B on 16 GB cards, Qwen3.5 4B on 8 GB cards"}),
            },
        }

    def run(self, story, seed, language_model=None):
        from ..director import direct
        from ..record import write_stage
        from ..stagelog import stage

        run_id = story["bundle"].get("run_id", "")
        with stage("direct", run_id):
            told, music, notes = direct(story, writer_from(language_model) if language_model is not None else None, int(seed))
        if run_id:
            write_stage(run_id, "director", {"seed": int(seed), "music": music, "notes": notes.splitlines()})
        for line in notes.splitlines():
            log.info("[Santa Flight] director: %s", line)
        return {"ui": {"text": [notes]}, "result": (told, music, min(MUSIC_MOST_S, float(story["seconds"]) + MUSIC_SPARE_S), notes)}
