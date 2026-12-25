"""AI clips: told only what the data says, always labelled, and never in the way of a film
when a model fails."""
from __future__ import annotations

import json
import shutil
from types import SimpleNamespace

import pytest

from flight_deck import acceptance, contracts, imagine, paths, santa
from flight_deck._video import ai_still, render, weights
from flight_deck._video.errors import ModelFilesMissing
from tests.test_santa import _at, _bundle, _everyone

np = pytest.importorskip("numpy")
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
SEA = {"name": "At sea", "lat": 0.0, "lon": -140.0, "country": "", "timezone": "UTC"}


def _told(place: str = "Rome, IT", **weather) -> dict:
    return imagine.brief(_bundle(place, now=_at(2027, 1, 5, 20), **{"condition": "clear sky", "cloud_pct": 5, **weather}), None, 0.0)


def _by_day(place: str, hour: int = 10, **weather) -> dict:
    bundle = _bundle(place, now=_at(2026, 12, 24, hour), **weather)
    del bundle["santa"]
    return imagine.brief(bundle, None, bundle["created_at"])


# ---------------- the facts ----------------


@pytest.mark.parametrize("lat, month, season", [(55, 12, "winter"), (55, 4, "spring"), (55, 9, "autumn"), (-33, 12, "summer"), (-33, 7, "winter"), (1, 7, "")])
def test_the_season_is_that_of_the_place(lat, month, season):
    assert imagine._season(lat, month) == season


def test_every_traveller_can_be_put_into_words():
    for country, one in _everyone():
        words = imagine.traveller_in_words(one)
        assert "{" not in words and "a old" not in words and all(ord(c) < 128 for c in words), (country, words)
        assert imagine.RIDES.get(one["team"], "with") in words, (country, words)
        if one["team"] == "bell":
            assert "nobody" in words


@pytest.mark.parametrize("spot, setting, where", [
    ("23.5, 11", "land", "empty land far from any town"), ("42.5, 105", "land", "empty land near Dalandzadgad, Mongolia"),
    ("0, -160", "water", "the open sea"), ("-17, 179", "water", "the open sea near Labasa, Fiji"),
])
def test_far_from_towns_the_map_tells_land_from_sea(spot, setting, where):
    told = _told(spot)
    assert told["setting"] == setting and told["where"] == where and json.loads(json.dumps(told)) == told and told["light"] == "night"


# ---------------- which shots ----------------
@pytest.mark.parametrize("ai_clips", [0, 1, 3])
def test_the_ai_clips_come_last_and_the_drawn_ones_show_the_whole_day(monkeypatch, state_dir, ai_clips):
    from flight_deck import net
    from flight_deck.scene import base, choose_scenes

    def refuse(url, **_k):
        raise net.FetchError("no network in this test: " + url)

    monkeypatch.setattr(net, "fetch", refuse)
    now = 1797979200.0
    monkeypatch.setattr(base, "now", lambda: now)
    hours = {"time": [now - 90000 + 3600 * k for k in range(28)], "temp_c": [25.0] * 28, "humidity_pct": [20] * 28, "code": [0] * 28, "cloud_pct": [0] * 28, "wind_kmh": [5] * 28}
    bundle = {"run_id": "", "location": SEA, "lanes": {"hours": {"status": "live", "data": hours}}, "credits": [], "created_at": now}
    bundle["santa"] = santa.plan(bundle, contracts.SANTA_NOW, now, use_map=False)
    shots, _credits, _notes = choose_scenes(bundle, ai_clips, use_cameras=False, use_satellite=False)
    assert [("ai" in s) for s in shots] == [False] * 2 + [True] * ai_clips
    assert [s["drawing"]["part"] for s in shots[:2]] == [[0, 0.5], [0.5, 1]], "without AI clips or with them, the two drawn shots share the day"
    assert all(s["ai"]["place"] == "the open sea" and "reindeer" in s["ai"]["traveller"]["words"] for s in shots[2:])
    json.dumps(shots)


@pytest.mark.parametrize("cameras", [0, 1, 2])
@pytest.mark.parametrize("satellite", [True, False])
@pytest.mark.parametrize("ai_clips", range(7))
def test_every_ai_clip_is_made_and_nothing_real_is_replaced(monkeypatch, state_dir, ai_clips, satellite, cameras):
    from PIL import Image

    from flight_deck import net, scene

    def refuse(url, **_k):
        raise net.FetchError("no network in this test: " + url)

    picture = Image.new("RGB", (1664, 960))
    camera = (SimpleNamespace(name="Quay", provider="x", id="1", distance_km=1.0), SimpleNamespace(jpeg=b"", observed_at=None),
              SimpleNamespace(name="Road office", drives_on_left=False, credit_on=lambda _day: "Road office"))
    monkeypatch.setattr(net, "fetch", refuse)
    monkeypatch.setattr(scene, "_satellite_film", lambda *_a: ({"frames": 240}, scene.SATELLITE_LABEL, picture) if satellite else None)
    monkeypatch.setattr(scene, "_satellite", lambda *_a: None)
    monkeypatch.setattr(scene.synthetic_still, "render", lambda *_a, **_k: picture)
    monkeypatch.setattr(scene, "_save_still", lambda _img, _run, sid: f"stills/{sid}.png")
    monkeypatch.setattr(scene, "_try_cameras", lambda _bundle, wanted, _notes: [camera] * min(wanted, cameras))
    monkeypatch.setattr(scene.camera_health, "decode", lambda _jpeg: picture)
    bundle = {"run_id": "", "location": SEA, "lanes": {}, "credits": [], "created_at": 1797979200.0}
    bundle["santa"] = santa.plan(bundle, contracts.SANTA_NOW, 1797979200.0, use_map=False)
    shots, _credits, _notes = scene.choose_scenes(bundle, ai_clips, use_map=False)
    assert [("ai" in s) for s in shots] == [False] * 2 + [True] * ai_clips
    assert sum(s["source_kind"] == contracts.SRC_SATELLITE for s in shots) == int(satellite) and all(s["source_kind"] == contracts.SRC_SYNTHETIC for s in shots[2:])


# ---------------- the files ----------------
def _install(folder, *names):
    entries = {f.name: f for choices in weights.STILL_FILES.values() for f in choices}
    for name in names:
        d = folder / entries[name].subfolder
        d.mkdir(parents=True, exist_ok=True)
        with open(d / name, "wb") as fh:
            fh.truncate(1)


@pytest.fixture()
def models(tmp_path, monkeypatch):
    monkeypatch.setattr(weights, "resolve", lambda e: str(p) if (p := tmp_path / e.subfolder / e.name).is_file() else None)
    monkeypatch.setattr(weights, "problem_with", lambda e: "" if weights.resolve(e) else "not found")
    return tmp_path


def test_the_smallest_file_the_card_can_run_is_used(models):
    _install(models, "z_image_turbo_nvfp4.safetensors", "z_image_turbo_bf16.safetensors", "qwen_3_4b.safetensors", "ae.safetensors")
    assert ai_still.find_files(fp4=True)["unet"] == "z_image_turbo_nvfp4.safetensors"
    assert ai_still.find_files(fp4=False)["unet"] == "z_image_turbo_bf16.safetensors"


def test_missing_files_name_the_command_and_the_ones_it_fetches(models):
    with pytest.raises(ModelFilesMissing) as info:
        ai_still.find_files(fp4=True)
    text = str(info.value)
    assert "AI pictures cannot start" in text and "get_models.py --no-writer --no-music`" in text
    assert [m[0] for m in info.value.missing] == [f.name for f in weights.still_downloads()]


def test_every_file_is_pinned():
    for choices in weights.STILL_FILES.values():
        assert sum(f.fetch for f in choices) == 1
        for f in choices:
            assert len(f.sha256) == 64 and len(f.revision) == 40 and f.size > 0 and "fp4_mixed" not in f.name


def test_a_paper_edge_is_cut_off_and_nothing_else():
    noise = np.random.default_rng(1).integers(0, 200, (240, 416, 3), dtype=np.uint8)
    framed = np.full((240, 416, 3), 246, np.uint8)
    framed[12:228, 16:402] = noise[12:228, 16:402]
    out = ai_still.without_margin(framed)
    assert out.shape == framed.shape and max(out[:3].mean(), out[-3:].mean(), out[:, :3].mean(), out[:, -3:].mean()) < 150
    assert ai_still.without_margin(noise) is noise
    lonely = np.full((240, 416, 3), 246, np.uint8)
    lonely[100:140, 200:240] = 20
    assert ai_still.without_margin(lonely) is lonely, "a small subject on plain paper is not a frame"


# ---------------- the video step ----------------
SMALL = (208, 120)


@pytest.fixture()
def painting(state_dir, monkeypatch):
    """A drawn shot with a brief, a camera shot, and stand-ins for every model."""
    from PIL import Image

    from flight_deck import drawing

    calls = SimpleNamespace(tier=None, requests=[], picture=np.full((120, 208, 3), 90, np.uint8), clip=True)
    stills = paths.sub_dir("stills")
    for name in ("s01", "s02"):
        Image.new("RGB", SMALL, (40, 60, 90)).save(stills / (name + ".jpg"))
    calls.drawn = {"shot_id": "s02", "role": "wide", "source_kind": contracts.SRC_SYNTHETIC, "still_path": paths.to_rel(stills / "s02.jpg"),
                   "label": contracts.SYNTHETIC_LABEL, "camera": {}, "prompt": "", "motion": contracts.MOVE_ZOOM, "frames": 97,
                   "ai": dict(_told(), written={"still": "A painted night.", "motion": "The broom flies.", "by": "ai"})}

    def rendered(lane, request, _prepared, _still):
        calls.requests.append(request)
        out = state_dir / "raw.mp4"
        out.write_bytes(b"clip")
        return {"out_path": str(out), "frame_count": 97} if calls.clip else None

    def lane(tier):
        calls.tier = tier
        return SimpleNamespace(render_canvas=(832, 480), target_fps=25, assert_usable=lambda *a, **k: "ok", prepare=lambda *a, **k: {}, teardown=lambda *_a: None)

    monkeypatch.setattr(ai_still, "find_files", lambda: {"unet": "u", "clip": "c", "vae": "v"})
    monkeypatch.setattr(ai_still, "make", lambda _files, jobs: [calls.picture for _job in jobs])
    monkeypatch.setattr(render, "_require_weights", lambda tier: {})
    monkeypatch.setattr(render, "_make_lane", lane)
    monkeypatch.setattr(render, "_render_faithful", rendered)
    monkeypatch.setattr(render, "evict_other_heavy_models", lambda **_k: {})
    monkeypatch.setattr(render, "_resize", lambda src, size, dst: shutil.copyfile(src, dst))
    monkeypatch.setattr(render, "_clip_without_model", lambda i, shot, still, tier, size: {
        "shot_id": shot["shot_id"], "source_kind": shot["source_kind"], "label": shot["label"], "mp4_path": "clips/x.mp4", "frames": 97, "fps": 25.0})
    monkeypatch.setattr(drawing, "helper_count", lambda _count: 0)
    return calls


@pytest.mark.parametrize("tier", contracts.TIERS)
def test_a_painted_shot_is_moved_by_the_model_and_says_what_it_is(painting, tier):
    [clip] = render.render_shots([painting.drawn], tier, 3)
    assert painting.tier == render.lane_tier(tier, contracts.MODEL_AUTO)
    assert clip["source_kind"] == contracts.SRC_GENERATED and clip["label"] == contracts.GENERATED_SANTA_LABEL
    assert clip["prompts"]["by"] == "ai" and painting.requests[0]["text_prompt"] == clip["prompts"]["motion"]
    assert painting.requests[0]["asset_refs"]["init_image"].endswith("s02_ai.jpg")
    assert clip["film"]["times"] == [painting.drawn["ai"]["at"]] and painting.requests[0]["camera"] is False
    assert acceptance.clip_problems([dict(clip, label_burned=True)]) == []
    assert acceptance.clip_problems([dict(clip, label_burned=True, label="")])


@pytest.mark.parametrize("lost", ["picture", "clip"])
def test_when_a_picture_or_its_movement_fails_the_drawing_is_shown(painting, lost):
    setattr(painting, lost, None)
    [clip] = render.render_shots([painting.drawn], "16gb", 3)
    assert clip["source_kind"] == contracts.SRC_SYNTHETIC and clip["label"] == contracts.SYNTHETIC_LABEL and "prompts" not in clip


@pytest.mark.parametrize("step", ["_render_faithful", "_make_lane", "_require_weights"])
def test_an_error_while_a_picture_is_moved_costs_only_that_shot(painting, monkeypatch, step):
    def broken(*_a, **_k):
        raise MemoryError("CUDA out of memory")

    if step == "_require_weights":           # the files are looked for before any work, so that error stays
        monkeypatch.setattr(render, "_require_weights", broken)
        with pytest.raises(MemoryError):
            render.render_shots([painting.drawn], "16gb", 3)
        return
    monkeypatch.setattr(render, step, broken)
    clips = render.render_shots([painting.drawn, dict(painting.drawn, shot_id="s01")], "16gb", 3)
    assert [c["source_kind"] for c in clips] == [contracts.SRC_SYNTHETIC] * 2 and all("prompts" not in c for c in clips)


def test_a_camera_shot_the_model_cannot_move_still_stops_the_step(painting, monkeypatch):
    def broken(*_a, **_k):
        raise MemoryError("CUDA out of memory")

    monkeypatch.setattr(render, "_render_faithful", broken)
    camera = {k: v for k, v in painting.drawn.items() if k != "ai"}
    camera.update(shot_id="s01", source_kind=contracts.SRC_CAMERA, label=contracts.CAMERA_LABEL, motion=contracts.MOVE_MODEL, still_path=paths.to_rel(paths.sub_dir("stills") / "s01.jpg"))
    with pytest.raises(MemoryError):
        render.render_shots([camera, painting.drawn], "16gb", 3, video_model=contracts.MODEL_AUTO)


@pytest.mark.parametrize("broken", ["lease", "nodes"])
def test_a_busy_card_or_a_missing_node_gives_no_picture_but_no_error(monkeypatch, broken):
    from flight_deck._shared import gpu_residency
    from flight_deck._video import wrapper_bridge

    def refuse(*_a, **_k):
        raise RuntimeError("held by another program")

    monkeypatch.setattr(wrapper_bridge, "resolve_graph_classes", refuse if broken == "nodes" else lambda _names: {})
    monkeypatch.setattr(gpu_residency, "acquire", refuse)
    assert ai_still.make({"unet": "u", "clip": "c", "vae": "v"}, [("a", 1), ("b", 2)]) == [None, None]


def test_missing_files_stop_the_step_before_any_work(painting, monkeypatch):
    def gone():
        raise ModelFilesMissing("AI pictures", [("x", "vae", "not found")], "--no-writer --no-music")

    monkeypatch.setattr(ai_still, "find_files", gone)
    monkeypatch.setattr(render, "_clip_without_model", lambda *_a: pytest.fail("work before the check"))
    with pytest.raises(ModelFilesMissing):
        render.render_shots([dict(painting.drawn, shot_id="s01", ai=None), painting.drawn], "16gb", 3)


def test_the_labels_never_claim_a_live_view():
    assert all("AI picture" in label for label in contracts.GENERATED_LABELS)
    assert imagine.label_for(_told()) == contracts.GENERATED_SANTA_LABEL
    others = {*contracts.CAMERA_LABELS, *contracts.MAP_LABELS, *contracts.SYNTHETIC_LABELS}
    assert not others & set(contracts.GENERATED_LABELS)
