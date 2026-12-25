"""Pick a place: finds it, fetches tonight's weather and map, and plans the film."""
from __future__ import annotations

import logging
import time

from ..contracts import SANTA_NOW, SANTA_OLD, T_STORY

CATEGORY = "Santa Flight"
log = logging.getLogger("santa_flight.plan")
RADIUS_KM = 50.0


def _show_on_node(text: str, node_id) -> None:
    """Show the chosen place on the node itself. Only a display: outside ComfyUI
    there is nothing to show it on, and an older ComfyUI has no such call."""
    if node_id is None:
        return
    try:
        from server import PromptServer

        PromptServer.instance.send_progress_text(text, node_id)
    except (ImportError, AttributeError) as exc:
        log.debug("[Santa Flight] place not shown on the node: %s", exc)


def _with_santa(bundle: dict, era: str) -> dict:
    """A copy of the bundle with tonight's traveller in it, and the weather forecast for the night."""
    from .. import santa
    from ..contracts import LIVE
    from ..providers import base
    from ..providers.feeds import OpenMeteoHours

    feed = OpenMeteoHours()
    feed.ahead = 26
    lanes, credits = dict(bundle["lanes"]), list(bundle.get("credits", []))
    try:
        lane = feed.fetch(bundle["location"])
        if lane["status"] == LIVE:
            lanes["hours"] = lane
            if feed.credit not in credits:
                credits.append(feed.credit)
    except Exception as exc:  # noqa: BLE001 -- the weather of right now will do
        log.info("[Santa Flight] no forecast for tonight: %s", exc)
    out = dict(bundle, lanes=lanes, credits=credits)
    out["santa"] = santa.plan(out, era, bundle.get("created_at") or base.now(), True)
    return out


class SantaFlightPlan:
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = (T_STORY, "STRING")
    RETURN_NAMES = ("story", "summary")
    DESCRIPTION = ("Type any place on Earth, or let it pick one at random. Fetches tonight's real forecast, the real streets and "
                   "houses, a satellite film and a nearby public camera, finds out who brings the presents in that country and "
                   "how they travel, and plans the film.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "place": ("STRING", {"default": "Puno, PE", "multiline": False,
                                     "tooltip": "City name, 'City, Region', 'City, Country', or 'lat, lon'"}),
                "random_place": ("BOOLEAN", {"default": False, "tooltip":
                                 "Ignore the typed place: pick a random point on Earth and go to the closest town"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffff, "control_after_generate": True,
                                 "tooltip": "Which random place, and small details of the drawings"}),
                "ai_clips": ("INT", {"default": 3, "min": 0, "max": 6, "tooltip":
                             "How many clips the AI models make, each at another stop of the flight path. More take longer. 0 draws the whole film from data: no model, no graphics card"}),
                "seconds": ("INT", {"default": 60, "min": 40, "max": 105, "step": 5, "tooltip": "About how long the film is"}),
                "era": ([SANTA_NOW, SANTA_OLD], {"default": SANTA_NOW, "tooltip":
                        "around 1900 uses the older customs where they are known"}),
            },
            "optional": {
                "use_cameras": ("BOOLEAN", {"default": True, "tooltip": "Show a public live camera when there is one close by"}),
                "use_satellite": ("BOOLEAN", {"default": True, "tooltip": "Show NASA's satellite pictures of the last 24 hours"}),
                "allow_online_lookup": ("BOOLEAN", {"default": True, "tooltip":
                                        "Ask Open-Meteo's geocoder when the offline table has no such place, and Wikipedia for the sights of the flight path"}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    @classmethod
    def IS_CHANGED(cls, **_kwargs):
        return time.time()  # the weather and the camera change all the time

    def run(self, place, random_place, seed, ai_clips, seconds, era, use_cameras=True, use_satellite=True, allow_online_lookup=True,
            unique_id=None):
        from ..gather import gather
        from ..geo import LAND, LocateError, country_name, locate, random_location, setting_of
        from ..record import new_run_id, write_stage
        from ..scene import choose_scenes
        from ..stagelog import set_current_run, stage

        picked = ""
        if random_place:
            loc, picked = random_location(int(seed), radius_km=RADIUS_KM)
        else:
            try:
                loc = locate(place, radius_km=RADIUS_KM, allow_online=bool(allow_online_lookup))
            except LocateError as exc:
                raise ValueError(f"[Santa Flight] {exc}") from None
        country = country_name(loc["country"]) if loc["country"] else "far from any town" if setting_of(loc) == LAND else "at sea"
        text = f"{loc['name']}, {loc['admin1'] + ', ' if loc['admin1'] else ''}{country} ({loc['lat']:.4f}, {loc['lon']:.4f})"
        _show_on_node(text, unique_id)
        log.info("[Santa Flight] %s%s", picked + ": " if picked else "", text)

        run_id = new_run_id(loc["name"])
        set_current_run(run_id)
        with stage("plan", run_id):
            bundle = _with_santa(dict(gather(loc), run_id=run_id), era)
            shots, credits, notes = choose_scenes(bundle, ai_clips=int(ai_clips), use_cameras=bool(use_cameras),
                                                  use_satellite=bool(use_satellite), seed=int(seed) % 2**31,
                                                  look_up_sights=bool(allow_online_lookup))
        bundle["credits"] = list(dict.fromkeys([*bundle.get("credits", []), *credits]))
        write_stage(run_id, "plan", {"bundle": bundle, "shots": shots, "notes": notes})
        visitor = bundle["santa"]
        lines = [f"{picked}: {text}" if picked else text, f"Who comes: {visitor['who']}, {visitor['team']}. {visitor['until']}"]
        lines += [f"{s['shot_id']}  {'made by AI' if s.get('ai') else s['label']}" for s in shots] + [f"note: {n}" for n in notes]
        return ({"bundle": bundle, "shots": shots, "seconds": int(seconds)}, "\n".join(lines))
