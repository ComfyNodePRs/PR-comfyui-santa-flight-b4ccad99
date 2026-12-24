"""The terminal mux with real (tiny) clips made by ffmpeg. Skipped without ffmpeg."""
from __future__ import annotations

import json
import os
import shutil
import subprocess

import pytest

from flight_deck._shared.ffmpeg import resolve_ffmpeg
from flight_deck import paths
from flight_deck.assemble import mux as mx

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
pytestmark = pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="ffmpeg/ffprobe not installed")

FPS = 25


def _ff(*args):
    subprocess.run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", *args], check=True)


def _dur(path, stream):
    out = subprocess.run([FFPROBE, "-v", "error", "-select_streams", stream, "-show_entries",
                          "stream=duration", "-of", "json", str(path)],
                         check=True, capture_output=True, text=True).stdout
    return float(json.loads(out)["streams"][0]["duration"])


@pytest.fixture
def state(tmp_path):
    paths.set_state_dir_for_tests(tmp_path / "state")
    yield tmp_path / "state"
    paths.set_state_dir_for_tests(None)


def _clip(state, name, seconds, size="160x120"):
    out = paths.sub_dir("clips") / (name + ".mp4")
    _ff("-f", "lavfi", "-i", "testsrc=size=%s:rate=%d:duration=%s" % (size, FPS, seconds),
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out))
    frames = int(round(seconds * FPS))
    return {"shot_id": name, "mp4_path": paths.to_rel(out), "frames": frames, "fps": float(FPS),
            "source_kind": "synthetic", "label": "Scene drawn from data",
            "seconds_to_render": 0.0, "peak_vram_gib": 0.0}


def _music(seconds, level=0.1):
    out = paths.sub_dir("music") / ("m_%s_%s.wav" % (seconds, level))
    _ff("-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=%s" % seconds,
        "-af", "volume=%s" % level, "-ac", "2", "-c:a", "pcm_f32le", str(out))
    return paths.to_rel(out)


@pytest.fixture
def recorded(monkeypatch):
    resolve_ffmpeg()         # asks an installed ffmpeg once what it can write; that call is not counted
    from flight_deck._shared import proc

    seen = []
    real = proc.run

    def spy(argv, **kw):
        seen.append(list(argv))
        return real(argv, **kw)

    monkeypatch.setattr(proc, "run", spy)
    return seen


def _assert_published(state, rel, recorded):
    final = paths.output_dir() / rel
    assert final.is_file() and not os.path.isabs(rel)
    v, a = _dur(final, "v:0"), _dur(final, "a:0")
    assert abs(v - a) <= 1.0 / FPS + 1e-6, (v, a)
    ffmpeg_calls = [c for c in recorded if "ffmpeg" in os.path.basename(c[0])]
    assert len(ffmpeg_calls) in (3, 4)  # join, measure the music, prepare it, mux
    assert all("-shortest" not in c for c in ffmpeg_calls)
    manifest_path = final.with_suffix(".json")
    text = manifest_path.read_text(encoding="utf-8")
    manifest = json.loads(text)
    assert manifest["film"] == rel
    assert str(state) not in text and str(state.parent) not in text
    home = os.path.expanduser("~")
    assert home not in text
    for value in _strings(manifest):
        assert not os.path.isabs(value) and ":\\" not in value, value
    # nothing but the film and its manifest in output/
    assert sorted(p.name for p in paths.output_dir().iterdir()) == sorted([final.name, manifest_path.name])
    return v, a, manifest


def _strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)


def test_a_second_film_does_not_overwrite_the_first(state):
    clips = [_clip(state, "s01", 0.6)]
    assert mx.mux_film(clips, None, "same") == "same.mp4"
    assert mx.mux_film(clips, None, "same") == "same_0001.mp4"


def test_gate_refuses_more_than_one_frame():
    mx.check_av_match(2.00, 2.039, FPS)
    with pytest.raises(mx.AssembleError):
        mx.check_av_match(2.00, 2.05, FPS)
    with pytest.raises(mx.AssembleError):
        mx.check_av_match(-1.0, 2.0, FPS)


def test_commands_never_use_shortest(tmp_path):
    from pathlib import Path

    plan = mx.plan_timeline([1.0, 1.0], 25.0)
    from fractions import Fraction

    cmds = [
        mx.video_command("ffmpeg", [Path("a.mp4"), Path("b.mp4")], [1.0, 1.0], plan, Fraction(25), (160, 120),
                         tmp_path / "v.mp4"),
        mx.audio_command("ffmpeg", Path("m.wav"), plan["target_s"], -3.0, tmp_path / "a.wav"),
        mx.mux_command("ffmpeg", Path("v.mp4"), Path("a.wav"), tmp_path / "o.mp4"),
    ]
    assert all("-shortest" not in c for c in cmds)
    assert "tpad=stop_mode=clone" in cmds[0][cmds[0].index("-filter_complex") + 1]


def test_missing_inputs_refused(state):
    with pytest.raises(mx.AssembleError):
        mx.mux_film([], None, "x")


def test_a_sharp_s_is_not_swapped_for_random_noise(tmp_path):
    """It went 2 dB over the limit in a film made on Linux on December 24, 2026."""
    argv = mx.mux_command(FFMPEG, tmp_path / "v.mp4", tmp_path / "a.wav", tmp_path / "o.mp4")
    assert argv[argv.index("-aac_pns") + 1] == "0"


def test_the_music_is_looped_even_in_loudness_and_as_long_as_the_film(state, recorded):
    clips = [_clip(state, "s01", 4.0), _clip(state, "s02", 4.0), _clip(state, "s03", 4.0)]
    rel = mx.mux_film(clips, _music(2.5, 0.02), "two", credits=["Weather: Open-Meteo.com (CC BY 4.0)"])
    v, _a, manifest = _assert_published(state, rel, recorded)
    assert abs(v - (12.0 - 2 * mx.CROSSFADE_S)) <= 1.0 / FPS + 1e-6
    assert manifest["music"] is True and manifest["credits"] == ["Weather: Open-Meteo.com (CC BY 4.0)"]
    heard = subprocess.run([FFMPEG, "-hide_banner", "-nostats", "-i", str(paths.output_dir() / rel), "-af", "ebur128=framelog=quiet", "-f", "null", "-"],
                           capture_output=True, text=True).stderr
    assert float(heard.split("I:")[1].split("LUFS")[0]) == pytest.approx(mx.LUFS, abs=0.7)


def test_without_music_the_track_is_silent(state, recorded):
    rel = mx.mux_film([_clip(state, "s01", 1.0), _clip(state, "s02", 1.0, size="320x240")], None, "film one")
    assert rel == "film_one.mp4"
    _v, _a, manifest = _assert_published(state, rel, recorded)
    assert manifest["music"] is False
    level = subprocess.run([FFMPEG, "-hide_banner", "-nostats", "-i", str(paths.output_dir() / rel), "-af", "volumedetect", "-f", "null", "-"],
                           capture_output=True, text=True).stderr
    assert float(level.split("max_volume:")[1].split("dB")[0]) < -80


def test_silent_music_is_not_turned_up_to_noise(state):
    assert mx.mux_film([_clip(state, "s01", 1.0)], _music(1.0, 0.0), "quiet") == "quiet.mp4"


def test_plan_timeline():
    plan = mx.plan_timeline([1.0, 1.0], 25.0)
    assert plan["frames"] == 44 and plan["target_s"] == 44 / 25 and plan["crossfade_s"] == mx.CROSSFADE_S
    assert mx.plan_timeline([2.0], 25.0)["frames"] == 50


def test_the_manifest_names_the_credits_as_they_are():
    owed = ["Powered by TfL Open Data", "Map: https://openfreemap.org/ \u00a9 OpenStreetMap contributors"]
    plan = {"frames": 25, "target_s": 1.0, "crossfade_s": 0.0, "hold_s": 0.0}
    assert mx.build_manifest("r.mp4", [], False, plan, 25.0, {}, owed)["credits"] == owed
    assert mx.build_manifest("r.mp4", [], False, plan, 25.0, {})["credits"] == []
