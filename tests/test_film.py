"""The last node: opener, clips and flight as long as asked, no voice, and a postcard that may fail."""
from __future__ import annotations

import math

import pytest

from tests.test_santa import _bundle

ONE = {"shot_id": "s01", "mp4_path": "x.mp4", "frames": 100, "fps": 25.0}


@pytest.fixture
def ending(monkeypatch, state_dir):
    """Stand-ins for every clip, in the order they were asked for."""
    from flight_deck import flight, globe
    from flight_deck.assemble.mux import CROSSFADE_S
    from flight_deck.nodes import film

    def clip(name):
        def make(*args, **_k):
            seconds = next((a for a in args if isinstance(a, float) and 0 < a < 1000), 8.0) if name != "opener" else 8.0
            seconds = min(max(seconds, flight.SHORTEST_S), flight.LONGEST_S) if name == "flight" else seconds
            return {"shot_id": name, "frames": math.ceil(seconds * 25), "fps": 25.0}, []
        return make

    monkeypatch.setattr("flight_deck.assemble.mux._video_size", lambda _p: (416, 240))
    monkeypatch.setattr(globe, "render_opener", clip("opener"))
    monkeypatch.setattr(globe, "render_flyover", clip("flyover"))
    monkeypatch.setattr(flight, "render_flight", clip("flight"))

    def run(seconds, opener, shots=1):
        clips, _b = film._whole_film([ONE] * shots, {"bundle": _bundle("Rome, IT"), "shots": [], "seconds": seconds}, opener)
        return [c["shot_id"] for c in clips], sum(c["frames"] / c["fps"] for c in clips) - CROSSFADE_S * (len(clips) - 1)
    return run


@pytest.mark.parametrize("seconds, opener, shots, names", [
    (50, True, 1, ["opener", "s01", "flight"]), (70, True, 1, ["opener", "s01", "flyover", "flight"]), (60, False, 5, ["s01"] * 5 + ["flight"]),
])
def test_the_film_is_as_long_as_asked_and_ends_with_the_flight(ending, seconds, opener, shots, names):
    got, shown = ending(seconds, opener, shots)
    assert got == names and seconds <= shown < seconds + 6


def test_many_clips_make_it_longer_but_never_drop_the_flight(ending):
    from flight_deck import flight

    got, shown = ending(40, True, 8)
    assert got[-1] == "flight" and shown > 40 and flight.SHORTEST_S > 5


@pytest.fixture
def finishing(monkeypatch, state_dir):
    from flight_deck.nodes import film

    seen = {}
    monkeypatch.setattr(film, "_whole_film", lambda clips, story, _opener: (clips, story["bundle"]))
    monkeypatch.setattr("flight_deck.hud.burn_overlays", lambda clips, **_k: clips)
    monkeypatch.setattr("flight_deck.acceptance.check_clips", lambda _clips: None)
    monkeypatch.setattr("flight_deck.assemble.mux_film", lambda _clips, music, name, _credits: seen.update(music=music) or f"sub/{name}.mp4")

    def run(**options):
        return film.SantaFlightFilm().run({"bundle": _bundle("Rome, IT"), "shots": [], "seconds": 60}, [ONE], "santa", **options), seen
    return run


def test_a_postcard_that_fails_does_not_cost_the_film_and_the_node_shows_it(finishing):
    out, seen = finishing(built_in_tune=False)
    assert out["result"] == ("sub/santa.mp4",) and seen["music"] is None
    assert out["ui"]["images"] == [{"filename": "santa.mp4", "subfolder": "sub", "type": "output"}] and out["ui"]["animated"] == (True,)


def test_connected_music_is_used_and_empty_music_gives_the_built_in_tune(finishing):
    np = pytest.importorskip("numpy")
    tone = np.sin(np.linspace(0, 900, 44100, dtype=np.float32))[None, None].repeat(2, axis=1)
    _out, seen = finishing(music={"waveform": tone, "sample_rate": 44100})
    assert "music_" in seen["music"]
    _out, seen = finishing(music={"waveform": tone * 0, "sample_rate": 44100})
    assert seen["music"] and "music_" not in seen["music"]
    _out, seen = finishing()
    assert seen["music"].endswith(".wav")


def test_no_clips_is_said_plainly():
    from flight_deck.nodes.film import SantaFlightFilm

    with pytest.raises(ValueError, match="no clips"):
        SantaFlightFilm().run({"bundle": {}, "shots": [], "seconds": 60}, [], "x")
