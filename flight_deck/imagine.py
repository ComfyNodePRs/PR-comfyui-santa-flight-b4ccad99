"""What the data says about a shot that AI models will make: the place, its hour and weather,
what the map knows of its houses, and who comes and how. :mod:`flight_deck.director` turns
this brief into prompts, and checks them with the word lists in here.

The style must be a painting, a print or some other craft, never a photograph: a generated
picture should not pass for a live view, even before anyone reads its label.
"""
from __future__ import annotations

import calendar
import math
import re
from datetime import datetime

from . import geo, santa as customs, sun
from .contracts import GENERATED_BARE_LABEL, GENERATED_LABEL, GENERATED_SANTA_LABEL, SANTA_OLD
from .providers.feeds import rain_falls

#: How each team travels, in words. "They" fits one traveller or several.
RIDES = {
    "nine reindeer": "in a big red sleigh full of parcels, pulled by nine reindeer in pairs, the first one with a glowing red nose",
    "eight reindeer": "in a big sleigh full of parcels, pulled by eight reindeer in pairs",
    "four reindeer": "in a sleigh full of parcels, pulled by four reindeer in pairs",
    "two reindeer": "in a sleigh full of parcels, pulled by two reindeer side by side",
    "one reindeer": "in a small sleigh, pulled by one reindeer",
    "troika": "in a painted sleigh pulled by a troika, three white horses side by side",
    "horse sleigh": "in a sleigh pulled by one white horse",
    "kangaroos": "in a red sleigh full of parcels, pulled by six brown kangaroos in pairs",
    "goats": "in a wooden sleigh full of parcels, pulled by two goats side by side",
    "white horse": "riding a white horse",
    "donkey": "riding a donkey",
    "three camels": "riding three camels, one behind the other",
    "three horses": "riding three horses, one behind the other",
    "camel, horse and elephant": "one riding a camel, one a horse and one an elephant, one behind the other",
    "broom": "riding a broomstick, with a sack of presents on it",
    "canoe": "paddling a wooden outrigger canoe full of parcels",
    "on foot": "walking, with a sack of presents",
}
#: What the way of travelling means for the picture, in a town and out in the open.
WAYS = {"air": "flying through the air, low between the houses", "roofs": "riding over the rooftops", "street": "on the ground, coming down the street"}
WAYS_OUTSIDE = {"air": "flying low over the ground", "roofs": "flying low over the ground", "street": "on the ground, coming across the open land"}

_COLOURS = {"red": (190, 28, 34), "dark red": (120, 30, 36), "white": (242, 242, 238), "cream": (222, 206, 180), "grey": (128, 126, 128),
            "dark brown": (90, 66, 48), "brown": (132, 84, 52), "reddish brown": (150, 80, 60), "gold": (226, 180, 70), "straw": (224, 196, 128),
            "green": (40, 100, 60), "teal": (40, 110, 90), "blue": (40, 84, 170), "light blue": (150, 200, 232), "purple": (112, 44, 128),
            "dark violet": (74, 58, 76), "ochre": (200, 140, 40), "black": (30, 30, 34), "yellow": (240, 210, 120), "pink": (226, 160, 150)}
_HATS = {"pompom": "a {c} cap with a white pompom", "mitre": "a tall {c} bishop's mitre", "crown": "a golden crown", "fur": "a round {c} hat with a white fur edge",
         "scarf": "a {c} headscarf", "holly": "a crown of holly", "hood": "a {c} hood", "straw": "a straw sun hat", "horns": "a fur hood with goat horns",
         "felt": "a small felt cap"}
_STAFFS = {"crosier": "a golden bishop's staff", "ice": "a staff with an ice crystal on top", "wood": "a wooden staff"}
#: Weather a picture may only show when the data has it.
_WET = {"rain": r"\brain(?!bow|deer)\w*|\bdrizzl\w*|\bdownpour|\bpuddle\w*", "snow": r"\bsnow(?!-white)\w*|\bblizzard",
        "fog": r"\bfog\w*|\bmists?\b|\bmisty\b", "thunder": r"\bthunder(?!ous)\w*|\blightning\b|\bstorm\w*"}
_HAS = {"snow": ("snow",), "fog": ("fog",), "thunder": ("thunder", "storm")}
#: What belongs to one season. Kyoto had cherry blossoms in December until this was checked.
_SEASONS = {"spring": r"\bblossom\w*|\bsakura|\btulips?\b", "summer": r"\bmid-?summer|\bsunflowers?\b",
            "autumn": r"\bautumn\w*|\bmaple leaves|\bfallen leaves|\bgolden leaves", "winter": r"\bmid-?winter|\bwintry"}
_NEVER = r"\bphoto\w*|\bfootage\b|\blive (?:view|camera|feed)|\bwebcam|\bcctv\b|\bwatermark"


def colour_name(rgb) -> str:
    return min(_COLOURS, key=lambda name: math.dist(_COLOURS[name], rgb))


def _dressed(look: dict, clothes: str = "") -> str:
    """One traveller in words, from the same description the drawn figure is made of. ``clothes``:
    what somebody wants to see instead of the robe and the hat."""
    if look.get("clothes") and not clothes:        # Santa in the dress of the place (see flight_deck.costumes)
        return f"Santa Claus, a jolly man with a full white beard, wearing {look['clothes']}, and {look['hat_words']}"
    woman = look.get("hat") == "scarf" or (look.get("hair") and not look.get("beard"))
    beard = f"a {'long' if look.get('beard_long', 0.3) >= 0.36 else 'short' if look.get('beard_long', 0.3) < 0.2 else 'full'} {colour_name(look['beard'])} beard" if look.get("beard") else ""
    small = "very small " if look.get("tall", 1) < 0.7 else ""
    who = f"{'a ' + small if small else 'an '}old woman with a kind face" if woman else f"a {small}man with {beard}" if beard else f"a {small}man"
    if clothes:
        parts = [f"{who}, wearing {clothes}"]
    else:
        parts = [f"{who}, in a long {colour_name(look['robe'])} {'dress and shawl' if woman else 'robe'}",
                 _HATS[look.get("hat", "pompom")].format(c=colour_name(look.get("hat_colour", look["robe"])))]
    if look.get("cape") and not clothes:
        parts.append(f"a {colour_name(look['cape'])} cape")
    if look.get("staff"):
        parts.append(_STAFFS[look["staff"]] + " in one hand")
    if look.get("tree"):
        parts.append("a little fir tree with lit candles in one arm")
    text = ", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]
    if look.get("beside"):
        text += f", with a {look['beside']} beside"
    if look.get("friend"):
        text += ", next to a young woman in a light blue coat with white fur"
    return text


def traveller_in_words(plan: dict, clothes: str = "") -> str:
    """Who is in the picture, how dressed and how travelling, from the plan, or in other ``clothes``."""
    look, team = plan["look"], plan["team"]
    if team == "bell":
        return "a small golden bell with a red ribbon, ringing by itself in the air, with a few parcels floating behind it, and nobody to be seen"
    if team == "camel":
        return "a camel walking alone, with colourful parcels on its back and no rider"
    if look.get("file"):
        each = [_dressed({**look, **one}) for one in look["file"]]
        people = f"{len(each)} travellers, each wearing {clothes}" if clothes else f"{len(each)} travellers: " + "; ".join(each) + ";"
    else:
        people = _dressed(look, clothes)
    return f"{people.rstrip(';')}; {RIDES[team]}" if look.get("file") else f"{people}, {RIDES[team]}"


def _covered(weather: dict) -> bool:
    """Whether clouds hide the sun, the moon and the stars."""
    said, cloud = weather.get("condition") or "", weather.get("cloud_pct")
    return "overcast" in said or (cloud >= 85 if cloud is not None else any(w in said for w in ("rain", "drizzle", "shower", "snow", "fog", "thunder")))


def _light(alt: float, covered: bool = False) -> str:
    if covered:
        return "night" if alt < -8 else "dusk, grey under the clouds" if alt < 0 else "dim daylight, the low sun behind clouds" if alt < 12 else "grey daylight"
    return "night" if alt < -8 else "dusk, the sky still blue" if alt < 0 else "low golden sun" if alt < 12 else "daylight"


def _season(lat: float, month: int) -> str:
    """The season, or "" in the tropics, where the four do not fit."""
    return "" if abs(lat) < 23.5 else ("winter", "spring", "summer", "autumn")[(month % 12 // 3 + (2 if lat < 0 else 0)) % 4]


def _of_the_map(place) -> list[str]:
    """What the open map knows of the houses around here, in a few words."""
    import numpy as np

    if place is None or not place.buildings:
        return ["open land with hardly any buildings"] if place is not None else []
    near = [b for b in place.buildings if math.hypot(*b.centre) < 700 and b.height - b.base > 2.5] or place.buildings
    floors = max(1, round(float(np.median([b.height for b in near])) / 3.2))
    facts = [f"most houses here have {floors} floor{'s' if floors > 1 else ''}"]
    tallest = max(b.height for b in near)
    if tallest > 60:
        facts.append(f"the tallest building near is about {round(tallest, -1):.0f} metres high")
    sloping = [b for b in near if b.roof]
    if len(sloping) >= 8:
        facts.append("many pitched roofs" if len(sloping) > len(near) / 4 else "some pitched roofs")
    for what, colours in (("walls", [b.colour for b in near if b.colour]), ("roofs", [b.roof_colour for b in near if b.roof_colour])):
        names = [{"gold": "yellow", "straw": "light yellow"}.get(name, name) for name in map(colour_name, colours)]
        if len(names) >= 8:
            facts.append(f"{what} often {max(set(names), key=names.count)}")
    if any(np.hypot(*np.asarray(ring, float)[:, :2].T).min() < 600 for ring in place.water):
        facts.append("water close by")
    return facts


def brief(bundle: dict, place, now: float, flight: list[dict] | None = None) -> dict:
    """Everything the prompts of one shot are made of. Plain data, so it travels with the shot.
    ``flight``: the sights around, to plan the flight past (:mod:`flight_deck.sights`)."""
    loc, plan = bundle["location"], bundle.get("santa")
    weather = (plan or {}).get("weather") or ((bundle.get("lanes") or {}).get("weather") or {}).get("data") or {}
    at = plan["at"] if plan else now
    country = geo.country_name(loc["country"]) if loc.get("country") else ""
    old = bool(plan) and plan.get("mode") == SANTA_OLD
    local = datetime.fromtimestamp(at, sun._zone(loc.get("timezone") or "UTC"))
    here, covered = geo.setting_of(loc), _covered(weather)
    if here == geo.WATER and place is not None:
        here = geo.LAND                      # an island too small for the outlines of the Earth
    near = re.sub(r"^(?:Open water near|Near) ", "", loc["name"]) if country and here != geo.TOWN else ""
    # ``place`` is what the still has to say, ``where`` the whole of it
    if here == geo.TOWN:
        name = loc["name"]
        where = ", ".join(dict.fromkeys(p for p in (name, loc.get("admin1"), country and customs.in_a_sentence(country)) if p))
    else:
        name = "the open sea" if here == geo.WATER else "empty land" if place is None else "countryside"
        where = name + (f" near {near}, {customs.in_a_sentence(country)}" if near else "" if here == geo.WATER else " far from any town")
        name = near if near and here == geo.LAND else name
    out = {
        "place": name, "where": where, "setting": here, "near": near, "region": loc.get("admin1") or "", "country": country, "at": at,
        "position": "" if country else f"{abs(loc['lat']):.0f} degrees {'north' if loc['lat'] >= 0 else 'south'}, "
                                       f"{abs(loc['lon']):.0f} degrees {'east' if loc['lon'] >= 0 else 'west'}",
        "hour": local.strftime("%H:%M"), "month": calendar.month_name[local.month], "season": _season(loc["lat"], local.month),
        "light": _light(sun.sun_position(loc["lat"], loc["lon"], at)[0], covered), "covered": covered, "condition": weather.get("condition") or "",
        "temp_c": weather.get("temp_c"), "wind_kmh": weather.get("wind_kmh"), "snow_cm": round((weather.get("snow_m") or 0) * 100),
        "map": ["water to the horizon and no land"] if here == geo.WATER else ["open land with no town and no houses"] if here == geo.LAND and place is None
        else _of_the_map(place),
        "sights": [name for name, *_at in place.landmarks[:3]] if place is not None and not old else [], "old": old,
        "flight": [] if old else list(flight or []),               # what stands there now may not have stood there in 1900
    }
    if plan:
        way = "gliding through the air by itself" if plan["team"] == "bell" else "flying low over the waves" if here == geo.WATER \
            else (WAYS if here == geo.TOWN else WAYS_OUTSIDE)[plan["way"]]
        out["traveller"] = {"who": plan["who"], "words": traveller_in_words(plan), "team": plan["team"], "way": way}
    return out


def _weather_known(told: dict) -> bool:
    return bool(told["condition"]) and told["condition"] != "no weather reported"


def label_for(told: dict) -> str:
    """What a picture made from this brief has to say about itself."""
    if told.get("traveller"):
        return GENERATED_SANTA_LABEL
    return GENERATED_LABEL if told["map"] and _weather_known(told) else GENERATED_BARE_LABEL


def _not_here(told: dict) -> list[str]:
    """The kinds of weather the data does not have. Snow may also lie on the ground."""
    has = {kind: any(word in told["condition"] for word in words) for kind, words in _HAS.items()}
    has.update(rain=rain_falls(told["condition"]), snow=has["snow"] or bool(told["snow_cm"]))
    return [kind for kind in _WET if not has[kind]]

