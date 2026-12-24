"""Pictures that move by a plain zoom: nothing invented, no model, no frozen ending."""
from __future__ import annotations

import shutil

import numpy as np
import pytest
from PIL import Image

from flight_deck import contracts, globe, paths
from flight_deck._video import render
from flight_deck.still_zoom import write_zoom

needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg not found")
SATELLITE = contracts.SATELLITE_LABEL + ", 2026-12-21"


@pytest.fixture()
def state(tmp_path):
    paths.set_state_dir_for_tests(tmp_path / "state")
    yield tmp_path
    paths.set_state_dir_for_tests(None)


def _picture(path):
    """A dark picture with one bright square in the middle."""
    img = Image.new("RGB", (832, 480), (20, 30, 60))
    img.paste((240, 200, 90), (366, 190, 466, 290))
    img.save(path)
    return path


def _shot(shot_id, kind, label, motion):
    still = _picture(paths.sub_dir("stills") / (shot_id + ".jpg"))
    return {"shot_id": shot_id, "role": "wide", "source_kind": kind, "still_path": paths.to_rel(still),
            "label": label, "camera": {}, "prompt": "", "frames": 97, "motion": motion}


def test_zoom_moves_every_frame_and_keeps_the_picture(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(globe, "_write_clip", lambda frames, *a: seen.extend(np.asarray(f, int) for f in frames) or len(seen))
    still = _picture(tmp_path / "s.png")
    assert write_zoom(still, tmp_path / "o.mp4", (416, 240), 50, 25.0) == 50
    bright = [int((f[..., 0] > 130).sum()) for f in seen]
    assert bright == sorted(bright) and bright[-1] > bright[0] * 1.08
    assert all(np.abs(a - b).max() > 0 for a, b in zip(seen, seen[1:]))
    assert {f.shape for f in seen} == {(240, 416, 3)}
    assert max(f.max() for f in seen) <= 255 and all(tuple(f[2, 2]) == tuple(seen[0][2, 2]) for f in seen)


@needs_ffmpeg
def test_zoom_shots_need_no_model_and_keep_their_place(state, monkeypatch):
    tier = contracts.TIER_8GB_LITE
    zoomed = _shot("s02", contracts.SRC_SATELLITE, SATELLITE, contracts.MOVE_ZOOM)

    def refuse(*_a, **_k):
        raise AssertionError("a zoomed still must not touch the video model")

    for name in ("_require_weights", "_make_lane", "evict_other_heavy_models"):
        monkeypatch.setattr(render, name, refuse)
    [clip] = render.render_shots([zoomed], tier, seed=1)
    assert (clip["frames"], clip["source_kind"], clip["label"]) == (97, contracts.SRC_SATELLITE, SATELLITE)

    asked = []

    def model(plan, _tier, _seed, _tick, _size):
        asked.extend(p[0] for p in plan)
        return {p[0]: {"shot_id": p[1]["shot_id"]} for p in plan}

    monkeypatch.setattr(render, "_require_weights", lambda _tier: {})
    monkeypatch.setattr(render, "_render_with_model", model)
    camera = [_shot(s, contracts.SRC_CAMERA, contracts.CAMERA_LABEL, contracts.MOVE_MODEL) for s in ("s01", "s03")]
    clips = render.render_shots([camera[0], zoomed, camera[1]], tier, seed=1, video_model=contracts.MODEL_AUTO)
    assert [c["shot_id"] for c in clips] == ["s01", "s02", "s03"] and asked == [0, 2]


def test_one_clock_from_the_opener_to_the_last_shot(state, monkeypatch):
    from flight_deck import hud
    from flight_deck import flight
    from flight_deck.nodes import film

    seen, bundle = [], {"run_id": "", "location": {}, "lanes": {}, "credits": [], "created_at": 1797979273.0, "santa": {}}
    monkeypatch.setattr("flight_deck.assemble.mux._video_size", lambda _p: (416, 240))
    monkeypatch.setattr(globe, "render_opener", lambda _loc, now, *_a: (seen.append(now), ({"shot_id": "opener", "frames": 200}, []))[1])
    monkeypatch.setattr(flight, "render_flight", lambda _b, now, *_a: (seen.append(now), ({"shot_id": "flight"}, []))[1])
    monkeypatch.setattr(hud, "data_lines", lambda _b, now: (seen.append(now), ("", ""))[1])
    film._whole_film([{"mp4_path": "x.mp4", "frames": 500}], {"bundle": bundle, "shots": [], "seconds": 40}, True)
    hud.burn_overlays([], bundle=bundle)
    assert seen == [1797979273.0] * 3
