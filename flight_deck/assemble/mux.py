# Copied from ComfyUI-OldTimeRadio nodes/otr_master_audio_mux.py at OTR commit b6d272690984006dfaf44fa4ed09083434b81ee1 (2026-12-19).
# Changes for Santa Flight: kept the terminal-mux rules (duration gate before mux, no -shortest, candidate then rename); new concat/mix steps and manifest.
"""The last step: silent clips + music -> one MP4. There is no voice.

THE ONLY PLACE Santa Flight ADDS AUDIO TO VIDEO. Three steps, each through ``flight_deck._shared.proc``:

1. VIDEO. The silent clips are joined with a short crossfade (``xfade``) and scaled to the
   first clip's size, to a whole number of frames.
2. AUDIO. The music is looped when it is too short, brought to -14 LUFS and cut to exactly
   ``N / fps`` seconds, with a fade at both ends. Without music the track is silent.
3. MUX. Before muxing, the two files are measured and must agree within ONE frame, or
   nothing is muxed. The video stream is copied, the audio is encoded to AAC. ``-shortest``
   is FORBIDDEN (it silently truncates whichever stream is longer) and the command asserts
   its absence. The muxed result is measured again and refused if the streams drifted.

Only the finished MP4 and its manifest go to ``output/``; working files stay in the state
folder. The manifest records names relative to ``output/`` and nothing else about the
machine: no absolute path, user name or environment detail. The final file is written under
a candidate name and renamed into place, so a failed run never leaves a half file.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import time
import uuid
from fractions import Fraction
from pathlib import Path
from typing import Optional

from .. import paths
from ..contracts import Clip

log = logging.getLogger("santa_flight.assemble")

CROSSFADE_S = 0.25
#: A crossfade never takes more than this share of the shortest clip.
CROSSFADE_MAX_SHARE = 0.4
LUFS = -14.0                               # as loud as streaming services play films
LOUDEST = 0.84                             # peaks: AAC adds a little on top
FADE_IN_S, FADE_OUT_S = 0.4, 3.0
OUTPUT_SAMPLE_RATE = 48000
AAC_BITRATE = "192k"
FFMPEG_TIMEOUT_S = 1800
MANIFEST_VERSION = 1

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


class AssembleError(RuntimeError):
    """A step of the assembly failed or a gate refused; nothing was published."""


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _ffmpeg() -> str:
    from .._shared.ffmpeg import resolve_ffmpeg

    binary = resolve_ffmpeg()
    if not binary:
        raise AssembleError("ffmpeg was not found (set OTR_FFMPEG or put ffmpeg on PATH)")
    return binary


def _run(argv: list, step: str) -> None:
    from .._shared import proc as own_proc

    if "-shortest" in argv:
        raise AssembleError("-shortest must never appear in a Santa Flight ffmpeg call")
    try:
        result = own_proc.run(argv, capture_output=True, text=True, timeout=FFMPEG_TIMEOUT_S)
    except own_proc.TimeoutExpired as exc:
        raise AssembleError("%s: ffmpeg timed out after %ss" % (step, FFMPEG_TIMEOUT_S)) from exc
    if result.returncode != 0:
        raise AssembleError("%s: ffmpeg failed: %s" % (step, paths.redact((result.stderr or "").strip())[-600:]))


def _run_fed(argv: list, chunks, step: str) -> None:
    """Run ffmpeg with ``chunks`` of raw pixels written to its stdin."""
    import tempfile

    from .._shared import proc as own_proc

    with tempfile.TemporaryFile() as errors:
        child = own_proc.popen(argv, stdin=own_proc.PIPE, stdout=own_proc.DEVNULL, stderr=errors)
        try:
            for chunk in chunks:
                try:
                    child.stdin.write(chunk)
                except OSError:              # ffmpeg stopped reading: report why below
                    break
            try:
                child.stdin.close()
            except OSError:
                pass
            code = child.wait(timeout=600)
        except BaseException:
            child.kill()
            child.wait()
            raise
        if code != 0:
            errors.seek(0)
            raise AssembleError("%s failed: %s" % (step, paths.redact(errors.read().decode("utf-8", "replace"))[-400:]))


def probe_duration(path, stream: str) -> float:
    """Seconds of the first ``stream`` (``v:0`` / ``a:0``); the container
    duration when the stream has none; -1.0 when nothing could measure it."""
    from .._shared import ffprobe as ffp

    try:
        doc = ffp.probe_json(str(path), ["stream=duration,codec_type", "format=duration"],
                             select_streams=stream)
    except Exception as exc:  # noqa: BLE001 -- reported as unmeasured
        log.warning("[Santa Flight] assemble: probe failed: %s", paths.redact(str(exc)))
        return -1.0
    streams = doc.get("streams")
    if isinstance(streams, list) and not streams:
        return -1.0
    for value in ((streams or [{}])[0].get("duration"), (doc.get("format") or {}).get("duration")):
        try:
            seconds = float(value)
        except (TypeError, ValueError):
            continue
        if seconds > 0:
            return seconds
    return -1.0


def safe_stem(name: str) -> str:
    stem = Path(str(name or "")).name
    if stem.lower().endswith(".mp4"):
        stem = stem[:-4]
    stem = _SAFE_NAME.sub("_", stem).strip("._-")
    return stem[:80] or "santa_flight"


def _resolve_state_path(value: str) -> Path:
    p = Path(str(value))
    return p if p.is_absolute() else paths.from_rel(str(value))


def crossfade_seconds(durations: list) -> float:
    if len(durations) < 2:
        return 0.0
    return max(0.0, min(CROSSFADE_S, CROSSFADE_MAX_SHARE * min(durations)))


def plan_timeline(durations: list, fps: float) -> dict:
    """The frame budget: ``video_s`` is the joined clips' length after the crossfades,
    ``frames`` the final frame count, and ``target_s`` the exact length both streams are built to."""
    xf = crossfade_seconds(durations)
    video_s = sum(durations) - xf * max(0, len(durations) - 1)
    frames = max(1, int(math.ceil(video_s * fps - 1e-6)))
    return {"crossfade_s": xf, "video_s": video_s, "frames": frames, "target_s": frames / fps, "hold_s": max(0.0, frames / fps - video_s)}


def check_av_match(video_s: float, audio_s: float, fps: float) -> None:
    """The gate before the mux: both streams measured, within one frame."""
    if video_s < 0 or audio_s < 0:
        raise AssembleError("could not measure the streams before the mux (video=%.3f s, audio=%.3f s)"
                            % (video_s, audio_s))
    frame = 1.0 / fps
    if abs(video_s - audio_s) > frame + 1e-6:
        raise AssembleError(
            "audio and video lengths differ by %.4f s, more than one frame (%.4f s): "
            "video %.4f s, audio %.4f s" % (abs(video_s - audio_s), frame, video_s, audio_s))


# --------------------------------------------------------------------------- #
# The three ffmpeg steps
# --------------------------------------------------------------------------- #
def video_command(ffmpeg: str, clip_paths: list, durations: list, plan: dict,
                  fps: Fraction, size: tuple, out: Path) -> list:
    width, height = size
    xf = plan["crossfade_s"]
    parts = []
    for i in range(len(clip_paths)):
        parts.append(
            "[%d:v]fps=%s,scale=%d:%d:force_original_aspect_ratio=decrease,"
            "pad=%d:%d:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p[v%d]"
            % (i, fps, width, height, width, height, i))
    last = "v0"
    elapsed = durations[0]
    for i in range(1, len(clip_paths)):
        offset = elapsed - xf * i
        label = "x%d" % i
        parts.append("[%s][v%d]xfade=transition=fade:duration=%.6f:offset=%.6f[%s]"
                     % (last, i, xf, offset, label))
        last = label
        elapsed += durations[i]
    parts.append("[%s]tpad=stop_mode=clone:stop_duration=%.6f[vout]" % (last, plan["hold_s"] + 1.0))
    argv = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
    for p in clip_paths:
        argv += ["-i", str(p)]
    argv += [
        "-filter_complex", ";".join(parts), "-map", "[vout]",
        "-frames:v", str(plan["frames"]), "-r", str(fps), "-an",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-map_metadata", "-1", str(out),
    ]
    return argv


def _shape(target_s: float) -> str:
    """The music looped, cut to length and faded at both ends."""
    fade = min(FADE_OUT_S, target_s / 4)
    return ("aformat=sample_fmts=fltp:sample_rates=%d:channel_layouts=stereo,atrim=duration=%.6f,asetpts=PTS-STARTPTS,"
            "afade=t=in:d=%.3f,afade=t=out:st=%.6f:d=%.6f" % (OUTPUT_SAMPLE_RATE, target_s, min(FADE_IN_S, fade), target_s - fade, fade))


def loudness(ffmpeg: str, music_wav: Path, target_s: float) -> float:
    """LUFS of the music as it will be heard; -70 is silence."""
    from .._shared import proc as own_proc

    result = own_proc.run([ffmpeg, "-hide_banner", "-nostats", "-stream_loop", "-1", "-i", str(music_wav), "-af",
                           _shape(target_s) + ",ebur128=framelog=quiet", "-f", "null", "-"], capture_output=True, text=True, timeout=FFMPEG_TIMEOUT_S)
    found = re.findall(r"I:\s+(-?[\d.]+|-inf) LUFS", result.stderr or "")
    if result.returncode != 0 or not found:
        raise AssembleError("measuring the music: ffmpeg failed: %s" % paths.redact((result.stderr or "").strip())[-300:])
    return max(-70.0, float(found[-1]))


def audio_command(ffmpeg: str, music_wav: Optional[Path], target_s: float, gain_db: float, out: Path) -> list:
    argv = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
    exact = "apad=whole_dur=%.6f,atrim=duration=%.6f" % (target_s, target_s)
    if music_wav is None:
        argv += ["-f", "lavfi", "-i", "anullsrc=r=%d:cl=stereo" % OUTPUT_SAMPLE_RATE, "-af", exact]
    else:
        # The limiter looks 5 ms ahead and is late by that; older ffmpegs cannot make up for it themselves.
        late = OUTPUT_SAMPLE_RATE * 5 // 1000 - 1
        argv += ["-stream_loop", "-1", "-i", str(music_wav), "-af",
                 "%s,volume=%.2fdB,apad=pad_len=%d,alimiter=limit=%.2f:attack=5:release=80:level=0,atrim=start_sample=%d,asetpts=PTS-STARTPTS,%s"
                 % (_shape(target_s), gain_db, late, LOUDEST, late, exact)]
    return argv + ["-c:a", "pcm_s16le", "-ar", str(OUTPUT_SAMPLE_RATE), "-map_metadata", "-1", str(out)]


def mux_command(ffmpeg: str, video: Path, audio: Path, out: Path) -> list:
    argv = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(video), "-i", str(audio),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", AAC_BITRATE,
            "-aac_pns", "0",        # else a sharp "s" becomes random noise, now and then louder than the limit
            "-map_metadata", "-1", "-movflags", "+faststart", str(out)]
    if "-shortest" in argv:
        raise AssembleError("-shortest must never appear in the mux")
    if argv[argv.index("-c:v") + 1] != "copy":
        raise AssembleError("the mux must copy the video stream, never re-encode it")
    return argv


# --------------------------------------------------------------------------- #
# Publishing
# --------------------------------------------------------------------------- #
def _unique_output(stem: str) -> Path:
    out_dir = paths.output_dir()
    candidate = out_dir / (stem + ".mp4")
    n = 1
    while any(candidate.with_suffix(end).exists() for end in (".mp4", ".json")):
        candidate = out_dir / ("%s_%04d.mp4" % (stem, n))
        n += 1
    return candidate


def _video_size(path: Path) -> tuple:
    from .._shared import ffprobe as ffp

    try:
        doc = ffp.probe_json(str(path), "stream=width,height", select_streams="v:0")
        s = doc["streams"][0]
        w, h = int(s["width"]), int(s["height"])
    except Exception as exc:  # noqa: BLE001
        raise AssembleError("could not read the size of clip %s: %s"
                            % (path.name, paths.redact(str(exc)))) from exc
    return (w - w % 2, h - h % 2)


def build_manifest(final_name: str, clips: list, music: bool, plan: dict, fps: float, measured: dict, credits=()) -> dict:
    """The record written beside the MP4. Names relative to output/ only."""
    from ..version import VERSION

    return {
        "manifest_version": MANIFEST_VERSION,
        "version": VERSION,
        "film": final_name,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fps": fps,
        "frames": plan["frames"],
        "duration_s": round(plan["target_s"], 6),
        "crossfade_s": round(plan["crossfade_s"], 6),
        "measured": {k: round(v, 6) for k, v in measured.items()},
        "music": bool(music),
        "credits": [str(c) for c in credits],         # who has to be named when the film is shown
        "clips": [{
            "shot_id": str(c.get("shot_id", "")),
            "source_kind": str(c.get("source_kind", "")),
            "label": paths.redact(str(c.get("label", ""))),
            "frames": int(c.get("frames", 0)),
            **({"prompts": {k: paths.redact(str(v)) for k, v in c["prompts"].items()}} if c.get("prompts") else {}),
        } for c in clips],
    }


def mux_film(clips: list[Clip], music_wav: Optional[str], out_name: str, credits=()) -> str:
    """Join the film and return its path RELATIVE to the output folder.

    ``clips`` have paths relative to the state folder. ``music_wav`` is a WAV path relative to
    the state folder (or an absolute path inside it), or None for a silent film.
    """
    clips = list(clips or [])
    if not clips:
        raise AssembleError("there are no clips to assemble")
    fps_value = float(clips[0].get("fps") or 0)
    if fps_value <= 0:
        raise AssembleError("the first clip has no frame rate")
    fps = Fraction(fps_value).limit_denominator(1001)
    fps_f = float(fps)

    clip_paths = [_resolve_state_path(c["mp4_path"]) for c in clips]
    for c, p in zip(clips, clip_paths):
        if not p.is_file():
            raise AssembleError("clip %s is missing" % c.get("shot_id", "?"))
    music = _resolve_state_path(music_wav) if music_wav else None
    if music is not None and not music.is_file():
        raise AssembleError("the music file is missing")

    durations = []
    for c, p in zip(clips, clip_paths):
        d = probe_duration(p, "v:0")
        if d <= 0:
            d = float(c.get("frames") or 0) / float(c.get("fps") or fps_f)
        if d <= 0:
            raise AssembleError("clip %s has no measurable length" % c.get("shot_id", "?"))
        durations.append(d)
    plan = plan_timeline(durations, fps_f)

    ffmpeg = _ffmpeg()
    work = paths.sub_dir("assemble", "job_%s" % uuid.uuid4().hex[:12])
    try:
        video = work / "video.mp4"
        audio = work / "audio.wav"
        _run(video_command(ffmpeg, clip_paths, durations, plan, fps, _video_size(clip_paths[0]), video),
             "joining the clips")
        level = loudness(ffmpeg, music, plan["target_s"]) if music else LUFS
        gain = LUFS - level if level > -60 else 0.0          # silence stays silent
        _run(audio_command(ffmpeg, music, plan["target_s"], gain, audio), "preparing the music")

        v_s, a_s = probe_duration(video, "v:0"), probe_duration(audio, "a:0")
        check_av_match(v_s, a_s, fps_f)  # BEFORE the mux, or nothing is muxed

        candidate = work / "final.mp4"
        _run(mux_command(ffmpeg, video, audio, candidate), "muxing")
        fv, fa = probe_duration(candidate, "v:0"), probe_duration(candidate, "a:0")
        check_av_match(fv, fa, fps_f)

        final = _unique_output(safe_stem(out_name))
        tmp_final = final.with_name(".%s.%s.part" % (final.stem, uuid.uuid4().hex[:8]))
        shutil.move(str(candidate), str(tmp_final))
        os.replace(tmp_final, final)
        rel = final.relative_to(paths.output_dir()).as_posix()
        manifest = build_manifest(rel, clips, music is not None, plan, fps_f, {"video_s": fv, "audio_s": fa}, credits)
        tmp_manifest = final.with_suffix(".json.part")
        with open(tmp_manifest, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        os.replace(tmp_manifest, final.with_suffix(".json"))
        log.info("[Santa Flight] assemble: film written: %s (%.2f s, %d frames)", rel, plan["target_s"], plan["frames"])
        return rel
    finally:
        shutil.rmtree(work, ignore_errors=True)


__all__ = ["mux_film", "AssembleError", "plan_timeline", "check_av_match", "build_manifest",
           "video_command", "audio_command", "mux_command", "probe_duration", "safe_stem"]
