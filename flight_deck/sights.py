"""Real sights for the flight path: the places people know around a spot, and a zigzag past them.

Wikipedia's search gives the articles that have coordinates near the spot, the best known first,
each with a few words on what it is. The language model picks from this list, so a flight only
ever passes places that exist. The map's own sights fill up a short list, and do alone when
Wikipedia cannot be reached.
"""
from __future__ import annotations

import itertools
import json
import math
import random
import re
import unicodedata
import urllib.parse

from . import geo, maptiles

HOSTS = ("en.wikipedia.org",)
CREDIT = "Sights: Wikipedia (CC BY-SA 4.0)"
KEEP_S = 30 * 86400
ARTICLES = 200
#: So far around the spot, in kilometres: a sleigh crosses a town, and more of the open land.
REACH_KM = {geo.TOWN: 5, geo.LAND: 12}
#: Farther out there are sights too: for somebody who asks for one by name, and for small towns.
FAR_KM = 15
#: So many are kept, near and far, the best known first. A flight chooses from the first of them.
MOST, WELL_KNOWN = 60, 24
#: Fewer than this, and the sights of the map join in.
FEW = 8
#: Two sights closer than this look the same from the air.
APART_M = 120.0

#: What a sight can be, as Wikipedia puts it in the first words of its short description.
_SIGHT = re.compile(
    r"\b(?:tower|skyscraper|(?:office|landmark|historic(?:al)?) building|cathedral|church|basilica|abbey|monastery|chapel|bridge|viaduct|aqueduct|square|plaza|palace|castle|fort|fortress|citadel|kasbah|city walls?"
    r"|opera house|theatre|theater|museum|art gallery|lighthouse|market|bazaar|souk|arch|gate|city gate|statue|sculpture|fountain|monument|landmark|city hall|town hall"
    r"|street|avenue|boulevard|promenade|garden|gardens|park|old town|historic cent(?:re|er)|(?:historic|geisha|entertainment|shopping|waterfront) district"
    r"|quarter|pier|wharf|harbou?r|marina|canal|river|lake|lagoon|island|beach|bay|fjord|mountain|mountain range|hill|volcano|peak|cliffs?|waterfalls?|glacier|windmill"
    r"|aerial tramway|cable car|funicular|ferris wheel|observatory|pyramid|ruins|archaeological site|(?:central|main|major|terminal) .*station)$", re.I)
#: The same for an article without a description: the last word of its title has to say it.
_BY_TITLE = re.compile(r"\b(?:tower|cathedral|church|basilica|bridge|square|plaza|palace|castle|fort|museum|lighthouse|market|gate|fountain|monument|street|avenue|park|gardens?|pier|harbou?r|lake|island|beach|falls)$", re.I)
#: Not for a Christmas film for the whole family, whoever asks for it.
UNFIT = re.compile(
    r"\bbattle|\battack|\bshooting|\bbomb|\bmassacre|\bsiege|\bcamp\b|\bprison|\bjail|\bcrash|\briot|\bdisaster|\bmurder|\bdeath|\bcemeter|\bcremator|\bslave|\bexecution"
    r"|\bholocaust|\bgenocide|\bconcentration|\bwars?\b|\bwartime|\bnazi|\bgestapo|\bstasi\b|\bkgb\b|\bgulag|\bterror|\btortur|\banne frank|\bcheckpoint|\bcatacomb|\bossuar|\bfuneral"
    r"|\bsex|\berotic|\bphall|\bpenis|\bporn|\bstrip club|\bbrothel|\bred[- ]light(?!house)|\bcannabis|\bmarijuana|\bhash\b|\bbrewer|\bdistiller", re.I)
#: Not offered either: not there any more, or not to be flown over for fun.
_NOT = re.compile(
    r"\brevolution|\buprising|\brebellion|\bmemorial|\bmausoleum|\btomb\b|\bmosque|\btemple|\bshrine|\bsynagogue|\bjewish|\bjoods|\bmandir|\bgurdwara|\bpagoda"
    r"|\bproposed|\bplanned|\bunbuilt|\bdemolished|\bdestroyed|\bdefunct|\bcancelled|\bfictional|\bmilitary|\bnuclear|\bconvention cent|\boriginal\b"
    r"|\(\d{3,4}\s*[-\u2013]\s*\d{3,4}\)", re.I)
#: Letters that do not come apart into a plain one and an accent.
_LETTERS = str.maketrans({"\u00f8": "o", "\u00d8": "O", "\u00e6": "ae", "\u00c6": "Ae", "\u00df": "ss", "\u0142": "l", "\u0141": "L", "\u0111": "d", "\u0110": "D",
                          "\u00f0": "d", "\u00fe": "th", "\u00de": "Th", "\u0131": "i", "\u0153": "oe", "\u0152": "Oe", "\u2019": "'", "\u2018": "'", "\u2013": "-"})
_WINDS = ("north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west")


def plain(name: str) -> str:
    """A name in plain letters, which language and picture models read best."""
    return unicodedata.normalize("NFKD", name.translate(_LETTERS)).encode("ascii", "ignore").decode("ascii")


def kind_of(title: str, said: str) -> str:
    """What a sight is, in a few words ("art museum"), or "" for all that is none."""
    if any(words.search(text) for words in (UNFIT, _NOT) for text in (title, said)):
        return ""
    if not said:
        found = _BY_TITLE.search(title)
        return found.group(0).lower() if found else ""
    head = re.split(r",| (?:in|of|on|near|at|between|located|along|across|over|and former|that|which|with|from|by)\b|\(", said, maxsplit=1)[0].strip()
    return plain(head.lower()) if len(head.split()) <= 6 and _SIGHT.search(head) else ""


def _named(title: str) -> str:
    """"Christ Church Cathedral, Zanzibar" and "Sanjo Bridge (Kyoto)" without what follows the name."""
    return " ".join(plain(re.sub(r"\s*\(.*$|,.*$", "", title)).split())


def _url(lat: float, lon: float, km: float) -> str:
    asked = {"action": "query", "format": "json", "formatversion": 2, "generator": "search", "gsrsearch": f"nearcoord:{km}km,{lat:.3f},{lon:.3f}", "gsrsort": "incoming_links_desc",
             "gsrlimit": ARTICLES, "gsrnamespace": 0, "prop": "description|coordinates", "colimit": "max"}
    return f"https://{HOSTS[0]}/w/api.php?" + urllib.parse.urlencode(asked)


def _whole(body: bytes) -> bool:
    try:
        told = json.loads(body)
        return isinstance(told, dict) and "error" not in told
    except ValueError:
        return False


def _of_wikipedia(lat: float, lon: float, km: float) -> list[tuple]:
    """(name, kind, metres east, metres north) of the articles that are a sight, the best known first."""
    told = json.loads(maptiles._cached(_url(lat, lon, km), HOSTS, KEEP_S, good=_whole))
    rows = []
    for page in sorted((told.get("query") or {}).get("pages") or [], key=lambda p: p.get("index", 0)):
        name, spot = _named(str(page.get("title") or "")), (page.get("coordinates") or [{}])[0]
        kind = kind_of(str(page.get("title") or ""), str(page.get("description") or ""))
        if kind and 3 <= len(name) <= 45 and "lat" in spot and "lon" in spot:
            rows.append((name, kind, ((spot["lon"] - lon + 540) % 360 - 180) * 111320.0 * math.cos(math.radians(lat)), (spot["lat"] - lat) * 110540.0))
    return rows


def _of_the_map(place) -> list[tuple]:
    from .director import NO_SIGHT

    rows = [(_named(name), "", x, y) for name, x, y in (place.landmarks if place is not None else [])]
    return [row for row in rows if len(row[0]) >= 3 and not UNFIT.search(row[0]) and not _NOT.search(row[0]) and not re.search(NO_SIGHT, row[0], re.I)]


def around(loc: dict, place, online: bool = True) -> tuple[list[dict], str, str]:
    """(the sights around a place, the credit owed, what went wrong). Plain data, the best known first."""
    here, trouble, found = geo.setting_of(loc), "", {}
    if here not in REACH_KM:
        return [], "", ""
    for km in (REACH_KM[here], FAR_KM) if online else ():
        try:
            found[km] = _of_wikipedia(loc["lat"], loc["lon"], km)
        except (maptiles.MapUnavailable, ValueError, KeyError, TypeError, AttributeError) as exc:
            trouble = str(exc)
            break
    rows, far = list(found.get(REACH_KM[here], [])), [row for row in found.get(FAR_KM, []) if math.hypot(*row[2:]) > REACH_KM[here] * 1000]
    credit = CREDIT if rows or far else ""                  # owed for the first list too when the second one does not come
    if len(rows) < FEW:
        rows += _of_the_map(place)
    out: list[dict] = []
    for name, kind, east, north in rows[:MOST] + far[:MOST]:
        said = geo.fold(name)
        if said and all(not said.startswith(k) and not k.startswith(said) for k in (geo.fold(s["name"]) for s in out)) \
                and all(math.hypot(east - s["east"], north - s["north"]) >= APART_M for s in out):
            out.append({"name": name, "kind": kind, "east": round(east), "north": round(north), "far": (name, kind, east, north) in far})
    return out, credit, trouble


#: After these words comes a place, however it is written.
_PAST = r"(?:past|visit(?:s|ing)?|fl(?:y|ies|ying) (?:over|by|to|around|near|through|above|along))"
#: After these it is one when it is written like a name.
_AT = r"(?:over|around|above|by|near|at|to|through|along|see|show|pass(?:es|ing)?)"
#: What follows a name that is complete: nothing, a stop, or one of these.
_THEN = r"(?=\s*(?:$|[^\w\s]|(?:and|or|then|at|in|on|with|while|before|after|please|by|near|to|from)\b))"


def flown_past(name: str, wishes: str) -> bool:
    """Whether the wishes speak of ``name`` as a place on the way: "past the flatiron", "over
    the Flatiron", but not the green of "a green suit"."""
    text, words = " ".join(plain(wishes).split()), r"\W+".join(map(re.escape, geo.fold(plain(name)).split()))
    if not words:
        return False
    if re.search(rf"\b{_PAST} (?:the |a |an )?{words}\b{_THEN}", text, re.I):
        return True
    found = re.search(rf"\b{_AT} (?:the |a |an )?({words})\b", text, re.I)
    return bool(found) and found.group(1)[:1].isupper() and not text.isupper()


def wished(sights: list[dict], wishes: str, town: str = "") -> list[dict]:
    """The sights that somebody asks for: "past the Flatiron" means the Flatiron Building. The
    name of the town alone means none of them: "over London" is not London Bridge."""
    said, found = f" {geo.fold(plain(wishes))} ", []
    for sight in sights:
        name = geo.fold(sight["name"])
        short = name.rsplit(" ", 1)[0]
        if f" {name} " in said or (short != name and len(short) > 4 and (_SIGHT.search(name) or name.endswith(" building"))
                                   and f" {short} " not in f" {geo.fold(plain(town))} " and flown_past(short, wishes)):
            found.append(sight)
    return found


def is_a_place(name: str, wishes: str) -> bool:
    """Whether a name that is on no list, but in the wishes, can be a stop: a place, and one fit for everybody."""
    said = geo.fold(plain(name))
    return len(said) > 3 and f" {said} " in f" {geo.fold(plain(wishes))} " and not UNFIT.search(plain(name)) \
        and bool(_SIGHT.search(said) or _BY_TITLE.search(said) or flown_past(name, wishes))


def offer(sights: list[dict], seed: int, count: int, wishes: str = "", town: str = "") -> list[dict]:
    """Some of the sights, for the language model to choose ``count`` from. Every seed offers
    others, the well-known ones more often, so the same town gets a new flight each time. The
    ones that somebody asks for are always there."""
    near = [s for s in sights if not s.get("far")]
    asked, known = wished(sights, wishes, town)[:count], near[:WELL_KNOWN] if len(near) >= FEW else sights[:FEW]
    others = [s for s in known if s not in asked]
    dice, wanted = random.Random(int(seed) + 11), max(0, min(len(known), max(7, count + 4)) - len(asked))  # noqa: S311 -- art, not security
    drawn = asked + [others[rank] for rank in sorted(range(len(others)), key=lambda rank: -(dice.random() ** (rank + 3)))[:wanted]]
    dice.shuffle(drawn)
    return drawn


def whereabouts(sight: dict) -> str:
    """"art museum, 1.2 km north-east": what it is and how to find it."""
    away = math.hypot(sight["east"], sight["north"])
    wind = _WINDS[round(math.degrees(math.atan2(sight["east"], sight["north"])) / 45) % 8]
    return ", ".join(filter(None, (sight["kind"], "in the middle of it all" if away < 250 else f"{away / 1000:.1f} km {wind}")))


def _way(stops: list[dict]) -> float:
    """How far a flight past these stops goes, in metres, with a price on every bend that is no zigzag."""
    legs = [(b["east"] - a["east"], b["north"] - a["north"]) for a, b in itertools.pairwise(stops)]
    bends = [math.atan2(p[0] * q[1] - p[1] * q[0], p[0] * q[0] + p[1] * q[1]) for p, q in itertools.pairwise(legs)]
    dull = sum(abs(bend) < 0.4 for bend in bends) + sum(a * b > 0 for a, b in itertools.pairwise(bends))
    return sum(math.hypot(*leg) for leg in legs) + 1500.0 * dull


def zigzag(stops: list[dict], fixed: int | None = None) -> list[dict]:
    """The stops in the order that makes one lively zigzag without long ways back. The one at
    ``fixed`` stays where it is, and so does one that nobody knows the position of."""
    free = [n for n, stop in enumerate(stops) if n != fixed and "east" in stop]
    if len(stops) < 3 or len(free) < 2:
        return list(stops)
    orders = []
    for turn in itertools.permutations(free):
        order = list(stops)
        for spot, n in zip(free, turn, strict=True):
            order[spot] = stops[n]
        orders.append(order)
    return min(orders, key=lambda order: _way([s for s in order if "east" in s]))
