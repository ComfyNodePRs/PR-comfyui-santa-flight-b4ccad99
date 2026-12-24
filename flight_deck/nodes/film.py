"""Joins the clips into the finished film: globe opener, the clips, Santa's flight over the real
streets, and music at an even loudness. There is no voice."""
from __future__ import annotations

import logging
import math

from ..contracts import T_CLIPS, T_STORY
from .plan import CATEGORY

log = logging.getLogger("santa_flight.film")
CLOSING_ZOOM_S = 8.0  # about how long each closing picture stays up
SHORTEST_VIEW_S = 4.0  # less than this is not worth a look from above


def _music_to_wav(music) -> str | None:
    """A ComfyUI AUDIO dict -> a float WAV in the state folder (relative path)."""
    if not music:
        return None
    import hashlib

    import numpy as np

    from .. import paths
    from ..wav import write_float_wav

    waveform, rate = music.get("waveform"), int(music.get("sample_rate") or 0)
    if waveform is None or rate <= 0:
        return None
    data = waveform.detach().cpu().float().numpy() if hasattr(waveform, "detach") else np.asarray(waveform)
    data = np.asarray(data, dtype=np.float32)
    if data.ndim == 3:   # [batch, channels, samples] -> first item
        data = data[0]
    if data.ndim == 2:   # [channels, samples] -> [samples, channels]
        data = data.T
    if not data.size or not np.isfinite(data).all() or float(np.abs(data).max()) < 1e-4:
        log.warning("[Santa Flight] film: the connected music is empty; using the built-in tune")
        return None
    digest = hashlib.sha256(data.tobytes() + str(data.shape).encode("utf-8")).hexdigest()[:16]
    out = paths.sub_dir("assemble", "music") / ("music_%s.wav" % digest)
    if not out.is_file():
        write_float_wav(out, data, rate)
    return paths.to_rel(out)


def _closing_zooms(shots: list, run_id: str, seconds: float, size: tuple, fps: float) -> list:
    """The last resort with no network: slow zooms over this film's own pictures,
    satellite first, for ``seconds`` once joined."""
    import time

    from .. import paths
    from ..assemble.mux import CROSSFADE_S
    from ..contracts import CAMERA_LABEL, CAMERA_ZOOM_LABEL, SRC_SATELLITE
    from ..still_zoom import write_zoom

    shots = sorted((s for s in shots if paths.from_rel(s["still_path"]).is_file()), key=lambda s: s["source_kind"] != SRC_SATELLITE)
    count = max(1, round(seconds / CLOSING_ZOOM_S)) if shots else 0
    clips = []
    for i in range(count):
        started, shot = time.perf_counter(), shots[i % len(shots)]
        out = paths.sub_dir("clips", run_id) / f"closing{i + 1}.mp4"
        frames = math.ceil((seconds + CROSSFADE_S * (count - 1)) / count * fps)
        write_zoom(paths.from_rel(shot["still_path"]), out, size, frames, fps, inward=i % 2 == 0)
        clips.append({"shot_id": f"closing{i + 1}", "mp4_path": paths.to_rel(out), "frames": frames, "fps": fps,
                      "source_kind": shot["source_kind"], "label": shot["label"].replace(CAMERA_LABEL, CAMERA_ZOOM_LABEL, 1),
                      "seconds_to_render": round(time.perf_counter() - started, 3), "peak_vram_gib": 0.0})
    return clips


def _region_from_space(bundle: dict, now: float, seconds: float, size: tuple, fps: float) -> tuple[list, list]:
    """The whole region over the last 24 hours, or nothing. Returns (clips, credits)."""
    import time

    from .. import films, paths
    from ..contracts import SRC_SATELLITE
    from ..providers.cameras import GIBS_CREDIT

    started, out = time.perf_counter(), paths.sub_dir("clips", bundle.get("run_id", "")) / "closing.mp4"
    try:
        film, label, _last = films.satellite_day(bundle["location"], now, size, out, films.WIDE_HALF_KM, seconds)
    except films.NoFilm as exc:
        log.info("[Santa Flight] film: no wide satellite film: %s", exc)
        return [], []
    return [{"shot_id": "closing", "mp4_path": paths.to_rel(out), "peak_vram_gib": 0.0, "frames": film["frames"], "fps": film["fps"],
             "source_kind": SRC_SATELLITE, "label": label, "film": {k: film[k] for k in ("times", "show", "clock")},
             "seconds_to_render": round(time.perf_counter() - started, 3)}], [GIBS_CREDIT, films.GEOCOLOR_CREDIT]


def _from_above(story: dict, now: float, seconds: float, size: tuple, fps: float) -> tuple[list, list]:
    """The town from the air, or the region from space where there is none, or the pictures
    of this film once more. Returns (clips, credits)."""
    from .. import globe

    bundle = story["bundle"]
    run_id, weather = bundle.get("run_id", ""), (bundle["lanes"].get("weather") or {}).get("data") or {}
    made = globe.render_flyover(bundle["location"], weather, now, seconds, size, fps, run_id)
    if made:
        return [made[0]], list(made[1])
    clips, owed = _region_from_space(bundle, now, seconds, size, fps)
    return clips or _closing_zooms(story["shots"], run_id, seconds, size, fps), owed


def _whole_film(clips: list, story: dict, opener: bool) -> tuple[list, dict]:
    """The clips with the globe in front and the flight at the end, as long as the story asks for.
    Returns (clips, the bundle with everybody who has to be named)."""
    import time

    from .. import flight, globe, paths
    from ..assemble.mux import CROSSFADE_S, _video_size

    bundle, wanted = story["bundle"], float(story["seconds"])
    size, fps = _video_size(paths.from_rel(clips[0]["mp4_path"])), float(clips[0].get("fps") or 25)
    now, run_id, out, credits = bundle.get("created_at") or time.time(), bundle.get("run_id", ""), list(clips), list(bundle.get("credits", []))

    def missing() -> float:
        return wanted - sum(float(c["frames"]) / float(c.get("fps") or fps) for c in out) + CROSSFADE_S * len(out)

    if opener:
        clip, owed = globe.render_opener(bundle["location"], now, size, fps, run_id, bundle["santa"].get("home"))
        out.insert(0, clip)
        credits += owed
    if (rest := missing() - flight.LONGEST_S) > 0:             # few clips: a look from above first, not one endless flight
        more, owed = _from_above(story, now, max(SHORTEST_VIEW_S, rest + CROSSFADE_S), size, fps)
        out += more
        credits += owed
    clip, owed = flight.render_flight(bundle, now, missing(), size, fps, None)
    return [*out, clip], dict(bundle, credits=list(dict.fromkeys([*credits, *owed])))


def _postcard(clip: dict, film: str, credits: list) -> None:
    """A still of the flight next to the film, with the credits it owes."""
    from PIL import Image

    from .. import paths
    from ..assemble.mux import _ffmpeg, _run
    from ..hud import overlay_image

    out = (paths.output_dir() / film).with_name((paths.output_dir() / film).stem + "_postcard.jpg")
    still = paths.sub_dir("clips_hud") / (out.stem + ".png")
    end = clip["frames"] / float(clip["fps"]) - clip["credits_s"] - 1.0
    _run([_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-ss", "%.2f" % max(0.0, min(clip["postcard_s"], end)),
          "-i", str(paths.from_rel(clip["mp4_path"])), "-frames:v", "1", str(still)], "saving the postcard")
    owed = " \u00b7 ".join(c for c in credits if c.startswith(("Place names", "Weather:", "Elevation", "Map")))
    with Image.open(still) as src:
        img = src.convert("RGBA")
    Image.alpha_composite(img, overlay_image(img.size, "", credits=owed)).convert("RGB").save(out, quality=92)


class SantaFlightFilm:
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("film_path",)
    OUTPUT_NODE = True
    DESCRIPTION = ("Joins everything into the finished film: the globe that turns to the place, the clips, and Santa's flight over the real "
                   "streets. Lays the music under it at an even loudness and writes the MP4, a postcard and a record of its sources "
                   "to the output folder.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "story": (T_STORY,),
                "clips": (T_CLIPS,),
                "filename": ("STRING", {"default": "santa_flight"}),
                "globe_opener": ("BOOLEAN", {"default": True, "tooltip": "Start on the globe, which turns and zooms down to the place"}),
                "built_in_tune": ("BOOLEAN", {"default": True, "tooltip":
                                  "Play a small tune made by code when no music is connected. Off: a silent film"}),
            },
            "optional": {
                "music": ("AUDIO", {"tooltip": "Music from any music model or file. Looped when it is too short"}),
            },
        }

    def run(self, story, clips, filename, globe_opener=True, built_in_tune=True, music=None):
        from ..acceptance import check_clips
        from ..assemble import mux_film
        from ..hud import burn_overlays
        from ..paths import redact
        from ..record import write_stage
        from ..stagelog import read as read_stages
        from ..stagelog import stage

        if not clips:
            raise ValueError("[Santa Flight] there are no clips to join")
        run_id = story["bundle"].get("run_id", "")
        with stage("film", run_id):
            whole, bundle = _whole_film(list(clips), story, bool(globe_opener))
            burned = burn_overlays(whole, bundle=bundle)       # the labels are part of the film, not an option
            check_clips(burned)
            wav = _music_to_wav(music)
            if wav is None and built_in_tune:
                from ..music import write_bed

                total = sum(float(c["frames"]) / float(c.get("fps") or 25) for c in burned)
                wav = write_bed(total + 1.0, (bundle["lanes"].get("weather") or {}).get("data") or {}, bells=True)
            rel = mux_film(burned, wav, filename, bundle["credits"])
            try:
                _postcard(burned[-1], rel, bundle["credits"])
            except Exception as exc:  # noqa: BLE001 -- the film itself is finished
                log.warning("[Santa Flight] film: no postcard: %s: %s", type(exc).__name__, redact(str(exc)))
        if run_id:
            write_stage(run_id, "film", {"film": rel, "clips": burned, "stages": read_stages(run_id)})
        folder, _, name = rel.rpartition("/")
        return {"ui": {"images": [{"filename": name, "subfolder": folder, "type": "output"}], "animated": (True,)}, "result": (rel,)}
