"""The music of each part of the world: checked notes for the director, and a plain backup.

``sounds.txt`` lists for every area what its folk music is called, the instruments, and the
modern styles that people make there today, each with its usual tempo. ``pick`` rolls the
dice, so no two films sound the same; the language model puts the pick into words.
"""
from __future__ import annotations

import random
import re
from functools import lru_cache
from pathlib import Path

from . import area

SLOWEST, FASTEST = 58, 158
#: Speeds, each with its share of a style's usual tempo.
SPEEDS = (("slow", 0.68, 0.84), ("laid-back", 0.84, 0.95), ("mid-tempo", 0.95, 1.08), ("upbeat", 1.10, 1.24), ("fast", 1.24, 1.42))
BEATS = ("with drums and bass guitar", "with deep bass and a crisp beat", "with a soft electronic beat", "with hand percussion and round bass",
         "with live band drums")
MOODS = {"water": ("bright and open", "rolling like waves", "sunny and barefoot"), "town": ("lively night streets", "full of energy", "warm and communal"),
         "land": ("majestic", "full of wonder", "calm and shimmering")}
#: Words that made the music model play an orchestra with church bells, whatever the place.
HOLIDAY = r"\bchristmas|\bsanta\b|\bsleigh|\bjingle|\bholiday|\bfestive|\bcarols?\b|\bxmas|\bbells?\b|\breindeer|\bwinter"
#: What the music must not have.
NOT_THIS = ("speech, spoken word, narration, vocals, singing, lyrics, rap, noise, static, hiss, crackle, distortion, clipping, "
            "low quality, muffled, harsh, aggressive, metronome, click track")
#: For a place that is not in the list, such as the open sea.
ANYWHERE = {"called": "seafaring", "played": ["concertina", "fiddle", "acoustic guitar", "frame drum", "wooden flute"], "modern": [("ambient folktronica", 88), ("indie folk", 104)]}


@lru_cache(maxsize=1)
def sounds() -> dict[str, dict]:
    out = {}
    for row in (Path(__file__).parent / "sounds.txt").read_text(encoding="utf-8").splitlines():
        if not row.strip() or row.startswith("#"):
            continue
        areas, called, played, modern = (part.strip() for part in row.split("|"))
        entry = {"called": called, "played": [p.strip() for p in played.split(",")],
                 "modern": [(m[1], int(m[2])) for m in (re.match(r"\s*(.+?) (\d+)\s*$", one) for one in modern.split(","))]}
        for one in areas.split():
            out[one] = entry
    return out


def of(country: str, lat: float, lon: float) -> dict:
    """The most local entry for a spot."""
    known = sounds()
    return known.get(area.code(country, lat, lon)) or known.get(country) or ANYWHERE


def pick(country: str, lat: float, lon: float, setting: str, seed: int, old: bool = False) -> dict:
    """What tonight's piece is made of. ``old``: around 1900, so without the modern half."""
    dice, here = random.Random(int(seed)), of(country, lat, lon)  # noqa: S311 -- music, not security
    style, usual = dice.choice(here["modern"])
    feel, low, high = dice.choice(SPEEDS)
    return {"called": here["called"], "played": dice.sample(here["played"], min(dice.choice((3, 4, 4)), len(here["played"]))),
            "style": "" if old else style, "beat": "" if old else dice.choice(BEATS), "feel": feel, "mood": dice.choice(MOODS[setting]),
            "tempo": max(SLOWEST, min(FASTEST, round(usual * dice.uniform(low, high))))}


def facts(piece: dict) -> str:
    """The pick as lines for the language model."""
    rows = [f"Folk music of the area (checked): {piece['called']}", f"Instruments (checked): {', '.join(piece['played'])}",
            f"Modern style from the same country (checked): {piece['style']}, {piece['beat']}" if piece["style"] else "Time: around 1900, so no modern style",
            f"Feeling: {piece['feel']}, {piece['mood']}"]
    return "\n".join("- " + row for row in rows)


def finish(words: str, piece: dict) -> str:
    """The sentence with the ending the music model needs. The tempo is always the rolled one."""
    words = re.sub(r"[,.;]?\s*\b(?:at |around |about )?\d+\s*(?:-\s*\d+\s*)?bpm\b", "", " ".join(words.split()), flags=re.I)
    words = re.sub(r"[,.;]?\s*\b(?:fully |purely )?instrumental\b[ ,.;]*$", "", words, flags=re.I).strip(" ,.;")
    return f"{words}. Instrumental, {piece['tempo']} BPM."


def plain(piece: dict) -> str:
    """The backup, written by code. Short and plain on purpose: long prompts made the music less local."""
    fusion = f" Fusion with {piece['style']} {piece['beat']}." if piece["style"] else ""
    words = f"{piece['called']} folk music with {', '.join(piece['played'])}.{fusion} {piece['feel'].capitalize()}, {piece['mood']}"
    return finish(words[0].upper() + words[1:], piece)


def problem(words, piece: dict, free: bool = False) -> str | None:
    """Why a sentence of the language model cannot be used, or None. ``free``: somebody wished for
    something, so it may have other instruments than those of the area."""
    if not isinstance(words, str) or not 6 <= len(words.split()) <= 50:
        return '"music" must be one sentence of 12 to 30 words'
    rest = re.sub("|".join(re.escape(p) for p in piece["played"]), "", words, flags=re.I)       # "sleigh bells" may be one of the instruments
    if found := re.search(HOLIDAY, rest, re.I):
        return f'"music" must not say "{found.group(0)}"'
    if found := re.search(r"\bvocals?\b|\bsing(?:s|ing|ers?)?\b|\blyrics\b|\bchoir\b|\bvoices?\b|\bchant\w*", words, re.I):
        return f'"music" is without any voice: leave out "{found.group(0)}"'
    if free:
        return None
    named = [p for p in piece["played"] if any(len(w) > 2 and w.lower() in words.lower() for w in p.split() if w.lower() not in ("drum", "drums", "flute", "lute"))]
    if len(named) < 2:
        return f'"music" must name at least two of these instruments: {", ".join(piece["played"])}'
    return None
