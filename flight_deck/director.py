"""The director: a language model on this computer writes the film's prompts, fresh each time.

``direct`` asks the model twice. First for the flight path: it gets some of the real sights
around the place (:mod:`flight_deck.sights`), says what the flight is about, and picks the ones to
pass. Code puts them in the order of one zigzag. Then for the film: with checked notes about
the place (tonight's forecast, the map, the path, the local clothes, the local music) it writes
one flat list of short answers: an art style, what Santa wears, the presents, what happens in
each scene, and the music. What the person at the computer wishes for goes into both questions
and counts more than the model's own ideas.

Every answer is checked. One that breaks a rule is asked for once more, and after that code
writes that one, so a small model can never stop the film. Without a model, code writes all of them.

Two things the model does not decide, because video models only get them right in one way:
which direction the sleigh flies, and how the night sky looks (``staged`` and ``sky_of``).

``generate`` is any function (system, prompt, seed) -> text. The node makes it from the CLIP
that ComfyUI's own loader hands over; nothing in here loads a model.
"""
from __future__ import annotations

import json
import logging
import random
import re

from . import geo, imagine, music_notes, sights
from .contracts import SANTA_OLD

log = logging.getLogger("santa_flight.director")

SYSTEM = ("You direct a short, magical Christmas film. You know the crafts, houses, landscapes and customs of every country. "
          "You answer with one JSON object and nothing else.")
#: What happens in each scene. The model says it in its own words, with things that belong to the place.
BEATS = {"arrive": "{who} arrives: {mover} comes down out of the sky towards the place", "pass": "{mover} swings low through the place, close to what stands there", "leave": "{mover} climbs away over the place and is gone",
         "give": "the presents float down over the place, seen from close by, each with a trail of golden sparks. {who} is far away in this one"}
#: The same for those who stay on the ground, on foot or behind animals that do not fly.
BEATS_ON_THE_GROUND = dict(BEATS, arrive="{who} arrives: {mover} comes along on the ground, into the place", **{"pass": "{mover} goes on along the ground, through the middle of the place"}, leave="{mover} goes on along the ground, out into the night, and is gone")
#: Built-in words, used field by field when there is no model or its answer keeps breaking a rule.
STYLES = ("Painted storybook illustration with clear outlines, flat warm colours and visible brushstrokes",
          "Gouache travel poster with bold simple shapes, rich colours and a soft paper grain",
          "Handmade paper diorama with layered cut-outs, tiny lamps and deep shadows",
          "Stop-motion puppet film with felt figures, painted wooden houses and warm lamplight",
          "Hand-carved woodblock print with strong lines, few deep colours and visible wood grain")
OLD_STYLE = "Hand-coloured print of about 1900 with fine black outlines, flat faded colours and paper grain"
GIFTS = ("a carved wooden toy boat", "a painted spinning top", "a knitted striped scarf", "a small drum with red cords", "a rag doll in a bright dress",
         "a tin of golden biscuits", "a wooden pull-along horse", "a round woven basket of sweets")
_NOT_FOR_CHILDREN = (r"\bwines?\b|\bbeers?\b|\brum\b|\bwhisk\w*|\bvodka|\bgin\b|\bliquor|\balcohol\w*|\bcocktail|\bcigar\w*|\btobacco|\bcoca\b|\bguns?\b|\brifle"
                     r"|\bknife|\bknives|\bdaggers?|\bswords?\b|\bmachete|\bblood\w*|\bskulls?\b|\bnaked|\bnude")
_DAYLIGHT = r"\bsunset|\bsunrise|\bsunlit|\bsunlight|\bsunshine|\bdaylight|\bmidday|\bnoon\b|\bgolden hour|(?<!dark )\bblue sky"
_COVERED = r"\bmoon\w*|\bstars?\b|\bstarry|\bstarlit|\bstarlight"
#: Said again, the traveller is painted twice.
_AGAIN = r"\bsanta\b|\breindeer|\bbearded|\bbeard\b|\bwearing|\bvanish\w*|\bdisappear\w*"
_NOT_THE_PLACE = _AGAIN + r"|\bsleighs?\b|\bpresents?\b|\bgifts?\b|\bparcels?\b|\bsparks?\b|\bfamous\b|\bknown for\b"
#: So many letters of a wish are read.
MOST_WISHES = 2000
#: Words of a wish that is about clothes. Only then does a gift-bringer with clothes of their own get others.
_CLOTHES = (r"\bcloth(?:es|ing)\b|\bcostumes?\b|\boutfits?\b|\bwear(?:s|ing)?\b|\bdress(?:es|ed)?\b|\b(?:over|rain|space)?(?:coat|suit)s?\b|\bcloaks?\b|\bcapes?\b|\brobes?\b|\bgowns?\b|\bjackets?\b|\bjumpers?\b"
            r"|\bsweaters?\b|\bshirts?\b|\btrousers\b|\bponchos?\b|\bkimonos?\b|\bkilts?\b|\buniforms?\b|\bhats?\b|\bcaps?\b|\bhoods?\b|\bscar(?:f|ves)\b|\bboots\b|\bgloves\b|\bgoggles\b|\bsanta in\b")
#: Stands for the clothes in the words about a gift-bringer until the model has written them.
_THE_CLOTHES = "<clothes>"
#: Names on the map that are no sight, or no place to drop Christmas presents.
NO_SIGHT = (r"stadi|estadio|librar|bibliot|court|college|school|escuela|universi|station|office|bank|hospital|clinic|police|council|museum of|terminal|market hall|parking|hotel|embassy"
             r"|masjid|mosque|temple|mandir|gurdwara|synagogue|shrine|cemetery|memorial|prison|barrack")
_DIRECTION = r"\bto the (?:left|right)\b|\bleftwards?\b|\brightwards?\b|\bfacing (?:left|right)\b|\b(?:pan|move|drift|turn|glide|tilt|slide)s? (?:slowly |softly |gently )?(?:left|right)\b"


# ---------------- what the model does not decide ----------------
def sky_of(told: dict) -> str:
    """Tonight's sky in words an image model understands, from the real forecast."""
    said, bits = told["condition"] or "", []
    if "thunder" in said:
        bits.append("a dark stormy night sky")
    elif "snow" in said:
        bits.append("a dark night sky with falling snow")
    elif any(word in said for word in ("rain", "drizzle", "shower")):
        bits.append("a dark cloudy night sky with light rain and wet shining roofs")
    elif "fog" in said:
        bits.append("a dark night sky with soft fog between the houses")
    elif told["covered"]:
        bits.append("a dark cloudy night sky")
    elif "cloud" in said:
        bits.append("a dark blue night sky with a few clouds and stars")
    else:
        bits.append("a clear dark blue night sky full of stars")
    if told["light"] != "night":
        bits = [told["light"] + (", " + said if said else "")]
    if told["snow_cm"]:
        bits.append("with snow lying on the ground and the roofs")
    return " ".join(bits)


def night_of(told: dict) -> str:
    """Said once more at the end of a picture's words: with the sky alone, two of three pictures of
    Lisbon came out in bright daylight."""
    if told["light"] != "night":
        return ""
    lights = (["lamps", "windows"] if told["setting"] == geo.TOWN else ["a few lanterns"]) + ["the stars"] * ("stars" in sky_of(told))
    return f" It is deep night: the sky is dark, and the only light comes from {', '.join(lights[:-1])}{' and ' if lights[1:] else ''}{lights[-1]}."


_BEASTS = {"reindeer": ("heads and antlers", "gallop"), "goats": ("heads and horns", "trot"), "brown kangaroos": ("heads", "leap along"), "white horses": ("heads", "gallop"), "white horse": ("head", "trots")}


def staged(words: str, way: str, ground: bool = False) -> tuple[str, str]:
    """The traveller and the ride, seen from the side with a clear direction, and the start of the
    movement. Without this the picture model turns the animals towards the driver."""
    found = re.match(r"(.*), in an? ((?:[a-z]+ ){0,2}sleigh)\b.*?,? pulled by (.*)$", words)
    if not found:
        return words, ""
    man, sleigh, team = found.groups()
    other, beast = {"right": "left", "left": "right"}[way], next(b for b in _BEASTS if b in team)
    heads, moves = _BEASTS[beast]
    count = {"one": "one", "two": "two", "a": "three"}.get(team.split()[0], "four")          # "a troika, three white horses"
    row = "one " + beast + ", its " if count == "one" else f"{count} {beast} in a line, their "
    nose = ", the first with a glowing red nose" if "red nose" in team else ""
    return (f"a {'' if ground else 'flying '}team seen exactly from the side, everything facing {way} and {'running along the ground' if ground else 'flying'} to the {way}: "
            f"at the {way} edge {row}{heads} pointing {way}{nose}, and behind {'it' if count == 'one' else 'them'} at the {other} the {sleigh} full of parcels "
            f"{'it pulls' if count == 'one' else 'they pull'}, with {man}, sitting in it and looking {way}",
            f"The {beast.split()[-1]} {moves} and {'pulls' if count == 'one' else 'pull'} the sleigh steadily to the {way}. ")


# ---------------- the notes ----------------
def beats(count: int) -> list[str]:
    """Which part of the story each scene tells: a start, a middle and an end."""
    if count < 3:
        return ["arrive", "give"][:count]
    more = count - 3
    return ["arrive", *["pass"] * ((more + 1) // 2), "give", *["pass"] * (more // 2), "leave"]


def notes_for(story: dict, seed: int, wishes: str = "") -> dict:
    """Everything the model may rely on, from checked lists and tonight's data, and what the
    person at the computer wishes for. Plain data."""
    bundle, loc = story["bundle"], story["bundle"]["location"]
    santa, scenes = bundle["santa"], [shot["ai"] for shot in story["shots"] if shot.get("ai")]
    told = scenes[0] if scenes else imagine.brief(bundle, None, bundle["created_at"])
    told = dict(told, sights=[name for name in told["sights"] if not re.search(NO_SIGHT, name, re.I) and not sights.UNFIT.search(name)])
    old = santa["mode"] == SANTA_OLD
    setting = "town" if told["setting"] == geo.TOWN else "water" if told["setting"] == geo.WATER else "land"
    if setting == "land" and "water close by" in told["map"]:
        setting = "water"
    own_dress = not santa["look"].get("suit")               # a gift-bringer with clothes of their own keeps them
    clothes = santa["look"].get("clothes") or "a red suit with white fur trim, a wide black belt and black boots"
    hat = santa["look"].get("hat_words") or ("a straw sun hat" if santa["look"].get("hat") == "straw" else "a red cap with a white pompom")
    piece = music_notes.pick(loc.get("country") or "", loc["lat"], loc["lon"], setting, seed, old)
    travels = imagine.traveller_in_words(santa)
    who = sights.plain(santa["who"][:1].upper() + santa["who"][1:])
    parts, wishes = beats(len(scenes)), " ".join(wishes.split())[:MOST_WISHES]
    dress_as = imagine.traveller_in_words(santa, _THE_CLOTHES) if (own_dress or old) and re.search(_CLOTHES, wishes, re.I) else ""
    return {"told": told, "beats": parts, "wishes": wishes, "sights": sights.offer(told.get("flight") or [], seed, len(parts), wishes, told["place"]), "path": [], "who": who, "dress_as": dress_as, "ground": santa["way"] == "street",
            "mover": "the sleigh" if staged(travels, "right")[1] else "the bell" if "nobody" in travels else who, "own_dress": own_dress or old, "clothes": clothes, "hat": hat, "old": old, "travels": travels, "piece": piece}


#: What a wish can be about, by the first word of the field.
_ABOUT = {"style": "the look of the film, in 10 to 20 words with its colours and materials", "costume": "Santa's clothes, in 10 to 25 words with their colours",
          "present": "the presents, one of them in 3 to 7 words, starting with \"a\"", "scene": "the places, in one sentence on what can be seen below", "music": "the music, in one plain sentence with instruments"}


def _first_asked(notes: dict) -> dict[str, str]:
    """What the model thinks of before it writes anything, and the sights it flies past."""
    if not notes["beats"]:
        return {}
    fields = {"known_for": "one sentence of 10 to 30 words: what this place and its landscape are known for all over the world, such as its lake, coast, mountains, old town, boats, trees and buildings",
              "idea": "one sentence of 10 to 25 words: a fresh, surprising idea for this one flight that fits this place, something that nobody has seen in a Santa film before"}
    for n, beat in enumerate(notes["beats"][:len(notes["sights"])], 1):
        fields[f"stop_{n}"] = "a name from the list of real sights, written exactly as it stands there" + (", or a sight that the WISHES name" if notes["wishes"] else "") + (", different from the others" if n > 1 else "") + \
            {"give": ": a place where people live and meet, if there is one", "leave": ": the one with the best view for the farewell"}.get(beat, "")
    return fields


def _asked(notes: dict) -> dict[str, str]:
    """The fields of the main answer, and what each has to be."""
    fields = {}
    if notes["beats"]:
        fields["style"] = "an art style in 10 to 20 words: one painting, print, textile, puppet or paper craft that comes from this very region, with its name, its colours and its materials. Never a photo, no artist's name"
        if _THE_CLOTHES in notes["dress_as"]:
            fields["costume"] = "the clothes from the notes, in 12 to 25 words, starting with \"a\""
        elif not notes["own_dress"]:
            fields["costume"] = "what Santa wears, in 12 to 25 words, starting with \"a\": the local clothes and hat from the notes, in red and white"
        for n in (1, 2, 3):
            fields[f"present_{n}"] = "a traditional present for a child from this region, a toy, a sweet or a craft, in 3 to 7 words, starting with \"a\"" + (", different from the others" if n > 1 else "")
    for n, beat in enumerate(notes["beats"], 1):
        stop = notes["path"][n - 1]["name"] if n <= len(notes["path"]) else ""
        seen = f"{stop} and what stands around it: shape, material, colours and lights tonight" if stop else f"{'other' if n > 1 else 'some'} things from known_for and how they look tonight"
        fields[f"scene_{n}_place"] = f"one sentence of 12 to 25 words on what can be seen below in scene {n}: {seen}. Only the place: no Santa, no sleigh, no presents"
        those = f"the {stop}" if stop else "those things"
        fields[f"scene_{n}_action"] = "8 to 18 words that start with a verb in -ing: how " + {
            "arrive": f"{notes['mover']} comes along past {those}" + ("" if notes["ground"] else ", such as for Venice: sweeping low along the canal, just above the gondolas and the striped poles"),
            "pass": f"{notes['mover']} {'goes on past' if notes['ground'] else 'swings around'} {those} in its own lively way, different from the other scenes",
            "give": f"the presents float down past {those}", "leave": f"{notes['mover']} {'goes on past' if notes['ground'] else 'climbs away over'} {those}"}[beat]
        fields[f"scene_{n}_motion"] = "two short sentences: what else moves in the picture, then how the camera moves slowly"
    fields["music"] = "one plain sentence of 15 to 30 words for a music generator: the folk music of the area with the instruments from the notes, and how the modern style joins in. " \
        "Do not mention Christmas, bells, winter or singing"
    if notes["wishes"]:                                     # said here again: a small model follows the line it is just answering
        for name in fields:
            if (about := _ABOUT.get(name.split("_")[0])) and not name.endswith(("_motion", "_action")):
                about = about.replace("Santa's clothes", f"the clothes of {notes['who']}") if notes["own_dress"] else about
                fields[name] = f"what the WISHES say about {about}. Only if they say nothing about it: {fields[name]}"
    return fields


def _wishes(notes: dict) -> list[str]:
    return [f"WISHES of the person who makes this film. They count more than your own ideas and more than what is asked for below, as long as the rules are kept:\n{notes['wishes']}"] if notes["wishes"] else []


def _again(wrong: dict[str, str] | None) -> list[str]:
    return ["Your last answer broke these rules, so write these again:\n" + "\n".join(f"- {why}" for why in wrong.values())] if wrong else []


def _as_json(fields: dict[str, str]) -> str:
    return "Answer with one flat JSON object with exactly these keys, and a text in quotes for each:\n" + "\n".join(f'"{name}": {what}' for name, what in fields.items())


def first_question(notes: dict, fields: dict[str, str], wrong: dict[str, str] | None = None) -> str:
    """The question about the flight path."""
    told = notes["told"]
    text = [f"You plan Santa's flight tonight over {told['where']}{' ' + told['position'] if told['position'] else ''}, in {told['month']}, under {sky_of(told)}. Who comes: {notes['travels']}."]
    if notes["sights"]:
        text.append("REAL SIGHTS (from the map, with their distance from the middle)\n" + "\n".join(f"- {s['name']} ({sights.whereabouts(s)})" for s in notes["sights"]))
    text += _wishes(notes)
    text.append("RULES\n- " + ("Pick a lively mix, such as something tall, something by the water, and an old street or square.\n- " if notes["sights"] else "")
                + ("Around 1900: nothing modern.\n- " if notes["old"] else "") + "For the whole family: no alcohol, tobacco, weapons or danger.\n- Plain English.")
    return "\n\n".join([*text, *_again(wrong), _as_json(fields)])


def question(notes: dict, fields: dict[str, str], wrong: dict[str, str] | None = None) -> str:
    """The question about the film."""
    told = notes["told"]
    known = [f"Place: {told['where']}{' ' + told['position'] if told['position'] else ''}", f"Tonight's sky (forecast): {sky_of(told)}",
             f"Date and season there: {told['month']}{', ' + told['season'] if told['season'] else ', in the tropics'}"
             + (f", {round(told['temp_c'])} degrees C" if told["temp_c"] is not None else "")]
    if told["map"]:
        known.append("From the map: " + "; ".join(told["map"]))
    if told["sights"] and not notes["path"]:
        known.append("Real sights close by: " + ", ".join(told["sights"]))
    if notes["old"]:
        known.append("The film plays around 1900: no cars, no electric light, nothing modern")
    known.append(f"Who comes: {notes['travels']}" if notes["own_dress"] else f"Local clothes for Santa ({'only if the wishes name no clothes' if notes['wishes'] else 'checked'}): {notes['clothes']}; {notes['hat']}")
    if notes.get("known_for"):
        known.append(f"Known for: {notes['known_for']}")
    if notes.get("idea"):
        known.append(f"The idea of this flight: {notes['idea']}")
    text = ["NOTES\n" + "\n".join("- " + row for row in known) + "\n" + music_notes.facts(notes["piece"])]
    if any(name.startswith("scene_") for name in fields):
        told_as = BEATS_ON_THE_GROUND if notes["ground"] else BEATS
        text.append("SCENES\n" + "\n".join(f"{n}. {told_as[b].format(who=notes['who'], mover=notes['mover'])}" + (f". At: {_stop(notes['path'][n - 1])}" if n <= len(notes["path"]) else "")
                                            for n, b in enumerate(notes["beats"], 1)))
    text += _wishes(notes)
    text.append("RULES\n- Use what is typical of this very place. If you do not know the place, use its landscape and the notes, and invent no names. Name a sight only if you know what it looks like.\n"
                "- Keep to tonight's sky: no other weather, no daylight.\n- For the whole family: no alcohol, tobacco or weapons.\n- Plain English. Never say left or right.")
    return "\n\n".join([*text, *_again(wrong), _as_json(fields)])


def _stop(sight: dict) -> str:
    """"Eiffel Tower" says what it is; "Louvre (art museum)" needs a word more."""
    kind = sight.get("kind") or ""
    return sight["name"] if not kind or kind.split()[-1] in sight["name"].lower() else f"{sight['name']} ({kind})"


# ---------------- the answer ----------------
def read_answer(text: str) -> dict[str, str]:
    """Every "name": "text" in a model's answer, however it is wrapped. Read pair by pair, so a
    bracket too many or too few costs nothing. Of a name that comes twice the first one counts."""
    text = re.sub(r"^.*</think>", "", text or "", flags=re.S)
    found: dict[str, str] = {}
    for name, value in re.findall(r'"(\w+)"\s*:\s*"((?:[^"\\]|\\.)*)"', text, re.S):
        try:
            found.setdefault(name.lower(), json.loads(f'"{value}"', strict=False))
        except ValueError:                                  # a stray backslash
            found.setdefault(name.lower(), value.replace("\\", ""))
    return found


def _clean(value) -> str:
    return re.sub(r"\s+", " ", value).strip(" \"'") if isinstance(value, str) else ""


def _without_names(text: str, names) -> str:
    """The text without the names of sights, whole or cut short: there is no Santa in "Santa
    Croce", and no daylight on "Sunset Boulevard"."""
    text = sights.plain(text)
    for name in names:
        words = [re.escape(word) for word in geo.fold(sights.plain(name)).split()]
        parts = {tuple(words), *(tuple(words[k:]) for k in range(len(words) - 1)), *(tuple(words[:k]) for k in range(2, len(words)))}
        for part in sorted(parts, key=len, reverse=True):
            text = re.sub(r"\b" + r"\W+".join(part) + r"\b", "it", text, flags=re.I)
    return text


def _names(notes: dict) -> list[str]:
    return [s["name"] for s in (*notes["path"], *notes["sights"])] + list(notes["told"]["sights"])


def _words_wrong(text: str, told: dict | None, low: int, high: int, names=()) -> str | None:
    """What is wrong with a piece of picture text, or None. ``told`` is None for things that have
    no weather or hour, such as clothes and toys. ``names`` of sights may have any word in them."""
    count = len(text.split())
    if not low <= count <= high:
        return f"has {count} words instead of {low} to {high}"
    text = _without_names(text, names)
    rules = [(imagine._NEVER, "must not look like a photo"), (_NOT_FOR_CHILDREN, "is for the whole family"), (_DIRECTION, "must not name a direction")]
    if told and told["light"] == "night":
        rules.append((_DAYLIGHT, "takes place at night"))
    if told:
        rules += [(imagine._WET[kind], f"has no {kind} tonight") for kind in imagine._not_here(told)]
    if told and told["covered"] and told["light"] == "night":
        rules.append((_COVERED, "has a sky full of clouds tonight"))
    if told and told["season"]:
        rules += [(pattern, f"takes place in {told['season']}") for season, pattern in imagine._SEASONS.items() if season != told["season"]]
    for pattern, why in rules:
        if found := re.search(pattern, text, re.I):
            return f'{why}: leave out "{found.group(0)}"'
    return None


_COLOURS = ("red", "white", "gold", "golden", "green", "blue", "black", "brown", "yellow", "purple", "cream")


def _costume_wrong(text: str, notes: dict) -> str | None:
    if why := _words_wrong(text, None, 6, 45):
        return why
    if notes["wishes"]:                                     # the person may want him in blue
        return None
    missing = [c for c in ("red", "white") if not re.search(rf"\b{c}\b", text, re.I)]
    if missing:
        return f"must be in red and white: {' and '.join(missing)} is missing"
    nouns = [w for w in re.findall(r"[a-z]+", notes["hat"].lower()) if len(w) > 2 and w not in _COLOURS and w not in ("with", "and", "small", "wide", "round", "knitted", "tall")]
    if not any(w in text.lower() for w in nouns + ["hat", "cap"]):
        return f"must include the hat: {notes['hat']}"
    return None


def scene_wrong(part: str, text: str, told: dict, names=()) -> str | None:
    """What is wrong with one part of one scene, or None. ``names``: the sights it may speak of."""
    bare = _without_names(text, names)
    if part == "action" and (found := re.search(_AGAIN, bare, re.I)):
        return f'only says how it moves: leave out "{found.group(0)}"'
    if part == "place" and (found := re.search(_NOT_THE_PLACE, bare, re.I)):
        return f'only says what lies below: leave out "{found.group(0)}"'
    return _words_wrong(text, told, *{"place": (5, 45), "action": (3, 32), "motion": (5, 50)}[part], names)


def _wrong(name: str, text: str, notes: dict) -> str | None:
    told = notes["told"]
    if name.startswith("scene_"):
        return scene_wrong(name.rsplit("_", 1)[1], text, told, _names(notes))
    if name == "costume":
        return _costume_wrong(text, notes)
    if name == "music":
        return music_notes.problem(text, notes["piece"], free=bool(notes["wishes"]))
    if name.startswith("stop_"):
        return None if _found(text, notes) else "must be a name from the list of real sights"
    if name == "idea":
        return _words_wrong(text, told, 5, 45, _names(notes))
    return _words_wrong(text, None, *((4, 40) if name == "style" else (2, 14)))


def _found(name: str, notes: dict) -> dict | None:
    """The sight that a name in an answer means: one of the list, or one the person wished for."""
    name = sights.plain(re.sub(r"\s*\(.*$", "", name))
    said = geo.fold(name)
    if not said:
        return None
    listed = {geo.fold(sight["name"]): sight for sight in notes["sights"]}
    if said in listed:
        return listed[said]
    for known, sight in listed.items():
        if len(said) > 5 and (f" {said} " in f" {known} " or f" {known} " in f" {said} "):
            return sight
    return {"name": name, "kind": ""} if sights.is_a_place(name, notes["wishes"]) and not re.search(_NOT_FOR_CHILDREN, name, re.I) else None


def path_of(answer: dict, notes: dict) -> list[dict]:
    """The flight path: the sights the model picked, gaps filled from the list, as one zigzag."""
    count = min(len(notes["beats"]), len(notes["sights"]))
    picked = [_found(_clean(answer.get(f"stop_{n}")), notes) for n in range(1, count + 1)]
    picked = [s if s not in picked[:n] else None for n, s in enumerate(picked)]        # "Louvre" and "The Louvre" are one stop
    town = notes["told"]["place"]
    asked = [s for s in sights.wished(notes["sights"], notes["wishes"], town) if s not in picked]
    for n in reversed(range(count)):                        # what the person asks for is on the path, whatever the model picked
        if asked and (picked[n] is None or not sights.wished([picked[n]], notes["wishes"], town)):
            picked[n] = asked.pop(0)
    used = {s["name"] for s in picked if s}
    spare = [s for s in notes["sights"] if s["name"] not in used]
    path = [s or spare.pop(0) for s in picked]
    return sights.zigzag(path, notes["beats"].index("give") if "give" in notes["beats"][:count] else None)


def problems(answer: dict, notes: dict, fields: dict) -> dict[str, str]:
    """{name: what is wrong with it}. Tidies the answers in place."""
    wrong, seen = {}, set()
    for name in fields:
        text = _clean(answer.get(name)).rstrip(".")
        if name.startswith("present_"):
            text = text[:1].lower() + text[1:]
        if name == "costume":                               # "Santa wears a green suit" follows on "wearing"
            text = re.sub(r"^(?:santa(?: claus)?,? )?(?:wears|is wearing|wearing|is dressed in|dressed in|in) ", "", text, flags=re.I)
            text = text[:1].lower() + text[1:]
        answer[name] = text
        if name == "known_for":                             # only there to make the model think first; it is not shown
            continue
        why = _wrong(name, text, notes) or ("is there twice" if text.lower() in seen else None)
        seen.add(text.lower())
        if why:
            wrong[name] = f'"{name}" {why}'
    return wrong


def built_in(notes: dict, seed: int) -> dict:
    """Every field, written by code."""
    told, dice = notes["told"], random.Random(int(seed) + 7)  # noqa: S311 -- art, not security
    sea = told["setting"] == geo.WATER
    houses = "; ".join(told["map"]) or "the houses of the place with lit windows"
    where = "long dark waves with silver crests" if sea else f"the streets and roofs of {told['place']} with lit windows, {houses}" if told["setting"] == geo.TOWN \
        else f"the wide dark land around {told['place']}, {houses}"
    over = "the waves" if sea else "the lit roofs" if told["setting"] == geo.TOWN else "the quiet land"
    scene = {"arrive": {"place": f"Below lie {where}", "action": f"swooping down out of the sky towards {over}",
                        "motion": "Golden sparks trail behind. The camera glides slowly along"},
             "pass": {"place": f"Below lie {where}", "action": f"swinging in a wide bend, low over {over}",
                      "motion": "Golden sparks trail behind. The camera glides along beside"},
             "give": {"place": f"Below lie {where}", "action": f"floating gently down towards {over}",
                      "motion": "The presents sway softly and golden sparks drift around them. The camera sinks slowly with them"},
             "leave": {"place": f"Below lie {where}", "action": f"climbing away into the night over {over}",
                       "motion": "A trail of golden sparks fades behind. The camera rises slowly"}}
    if notes["ground"]:
        scene["arrive"]["action"], scene["leave"]["action"] = "coming along on the ground, past lit lanterns", "going on along the ground, out into the night"
        scene["pass"]["action"] = "going along on the ground, around a corner with lit windows"
    words = {"style": OLD_STYLE if notes["old"] else dice.choice(STYLES), "costume": "" if notes["own_dress"] else f"{notes['clothes']}, and {notes['hat']}", "music": music_notes.plain(notes["piece"])}
    words.update({f"present_{n}": gift for n, gift in enumerate(dice.sample(GIFTS, 3), 1)})
    words.update({f"scene_{n}_{part}": text for n, b in enumerate(notes["beats"], 1) for part, text in scene[b].items()})
    return words


def _sentence(text: str) -> str:
    text = text.strip(" .")
    return text[:1].upper() + text[1:] + "." if text else ""


def _doing(subject: str, action: str) -> str:
    """"swooping down" -> "The sleigh is swooping down."; a whole sentence stays as it is."""
    action = action.strip(" .")
    return f"{subject} {action[:1].lower()}{action[1:]}." if re.match(r"[A-Za-z]+ing\b", action) else _sentence(action)


def put_together(plan: dict, notes: dict) -> list[dict]:
    """The still and the movement of each scene: the model's words around the fixed composition."""
    out = []
    travels = notes["travels"]
    if notes["own_dress"]:
        travels = notes["dress_as"].replace(_THE_CLOTHES, plan["costume"]) if plan["costume"] else travels
    else:
        travels = re.sub(r"^.*?(?=, in an? (?:big |small )?(?:red )?sleigh|, riding|, paddling|, walking)", lambda _m: f"Santa Claus, a jolly man with a full white beard, wearing {plan['costume']}", travels, count=1)
    side = "left"
    for n, beat in enumerate(notes["beats"], 1):
        place, action, motion_too = (plan[f"scene_{n}_{part}"] for part in ("place", "action", "motion"))
        told = notes["told"]
        at = f", with the landmark {_stop(notes['path'][n - 1])} in full view behind" if n <= len(notes["path"]) else ""
        above = f"{'On' if told['setting'] == geo.WATER else 'In' if notes['ground'] else 'Above'} {told['where']}{at}, under {sky_of(told)}"
        if beat == "give":
            a, b, c = (plan[f"present_{i}"] for i in (1, 2, 3))
            still = (f"{above}, three big traditional presents in the air, close to the viewer: {a}, {b} and {c}, each tied with a red ribbon and with a trail of golden sparks above it. "
                     + _doing("The presents are", action))
            motion = "The three presents float slowly down. "
        else:
            side = "left" if side == "right" else "right"          # there and back again: a zigzag
            who, motion = staged(travels, side, notes["ground"])
            subject = notes["mover"][:1].upper() + notes["mover"][1:]
            still = f"{above}, {who}. " + _doing(f"{subject} is", action)
        out.append({"still": f"The whole picture, from edge to edge, is made in this one style: {plan['style'].strip(' .')}. {still} {_sentence(place)}{night_of(told)}", "motion": motion + _sentence(motion_too), "scene": n})
    return out


def _answers(generate, ask, notes: dict, fields: dict, seed: int) -> dict[str, str]:
    """The good answers of the model to ``fields``, after one more try for the others."""
    good, todo, wrong = {}, dict(fields), None
    for attempt in range(2 if generate and fields else 0):
        try:
            answer = read_answer(generate(SYSTEM, ask(notes, todo, wrong), int(seed) + attempt))
        except Exception as exc:  # noqa: BLE001 -- the film goes on with the built-in words
            if type(exc).__name__ == "InterruptProcessingException":      # Cancel in ComfyUI
                raise
            from .paths import redact

            log.warning("[Santa Flight] director: the language model stopped (%s: %s)", type(exc).__name__, redact(str(exc)))
            break
        wrong = problems(answer, notes, todo)
        good.update({name: answer[name] for name in todo if name not in wrong and answer[name]})
        if not wrong:
            break
        for why in wrong.values():
            log.info("[Santa Flight] director: %s", why)
        todo = {name: fields[name] for name in wrong}
    return good


def direct(story: dict, generate=None, seed: int = 0, wishes: str = "") -> tuple[dict, str, str]:
    """Returns (the story with a still and a movement written for each AI scene, the music
    prompt, a report of who wrote what). ``wishes``: the ideas of the person at the computer."""
    notes = notes_for(story, seed, wishes)
    first = _first_asked(notes)
    thought = _answers(generate, first_question, notes, first, seed)
    notes.update(known_for=thought.get("known_for", ""), idea=thought.get("idea", ""), path=path_of(thought, notes))
    fields, plan = _asked(notes), built_in(notes, seed)
    good = _answers(generate, question, notes, fields, seed)
    plan.update(good)
    by = {name for name in (*thought, *good) if name != "known_for"}
    fields = {**{name: what for name, what in first.items() if name != "known_for"}, **fields}
    plan["music"] = music_notes.finish(plan["music"], notes["piece"])
    written = put_together(plan, notes)
    shots, turn = [], iter(written)
    everything = by == set(fields)
    for shot in story["shots"]:
        if shot.get("ai"):
            words = next(turn)
            shot = dict(shot, ai=dict(shot["ai"], written={"still": words["still"], "motion": words["motion"], "by": "ai" if everything else "ai and code" if by else "code"}))
        shots.append(shot)
    lines = []
    for what, called in (("stop", "flight path"), ("style", "style"), ("costume", "costume"), ("present", "presents"), ("scene", "scenes"), ("music", "music")):
        names = {name for name in fields if name.startswith(what)}
        if names:
            lines.append(f"{called}: " + ("language model" if names <= by else "partly the language model" if names & by else "built-in words"))
    if notes["wishes"]:
        lines.append(f"YOUR IDEAS  {notes['wishes']}" if generate else "YOUR IDEAS were not used: they need a language model. Connect one to language_model")
    if "style" in fields:
        lines += [""] + [f"IDEA  {notes['idea']}"] * bool(notes["idea"]) + ["FLIGHT PATH  " + " > ".join(map(_stop, notes["path"]))] * bool(notes["path"])
        lines += [f"STYLE  {plan['style']}", f"PRESENTS  {', '.join(plan[f'present_{n}'] for n in (1, 2, 3))}"]
        if plan["costume"]:
            lines.append(f"COSTUME  {plan['costume']}")
        elif generate and notes["dress_as"]:                             # the wishes speak of clothes, and there are none to change, or the model wrote none
            lines.append(f"COSTUME  as always for {notes['who']}: " + ("the model wrote no others that can be used" if "costume" in fields else "nobody is there to dress"))
        lines += [f"SCENE {w['scene']}  {w['still']}\n  MOVES  {w['motion']}" for w in written]
    lines.append(f"MUSIC  {plan['music']}")
    return dict(story, shots=shots, music=plan["music"]), plan["music"], "\n".join(lines)
