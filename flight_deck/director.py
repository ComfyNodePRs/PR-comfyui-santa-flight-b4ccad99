"""The director: a language model on this computer writes the film's prompts, fresh each time.

``direct`` hands the model checked notes about the place (tonight's forecast, the map, the
sights, the local clothes, the local music) and asks for one flat list of short answers: an art
style, what Santa wears, the presents, what happens in each scene, and the music. Every answer
is checked. One that breaks a rule is asked for once more, and after that code writes that one,
so a small model can never stop the film. Without a model, code writes all of them.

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
import unicodedata

from . import geo, imagine, music_notes
from .contracts import SANTA_OLD

log = logging.getLogger("santa_flight.director")

SYSTEM = ("You direct a short, magical Christmas film. You know the crafts, houses, landscapes and customs of every country. "
          "You answer with one JSON object and nothing else.")
#: What happens in each scene. The model says it in its own words, with things that belong to the place.
BEATS = {"arrive": "{who} arrives: {mover} comes down out of the sky towards the place", "leave": "{mover} climbs away over the place and is gone",
         "give": "the presents float down over the place, seen from close by, each with a trail of golden sparks. {who} is far away in this one"}
#: The same for those who stay on the ground, on foot or behind animals that do not fly.
BEATS_ON_THE_GROUND = dict(BEATS, arrive="{who} arrives: {mover} comes along on the ground, into the place", leave="{mover} goes on along the ground, out into the night, and is gone")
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
#: Names on the map that are no sight, or no place to drop Christmas presents.
_NO_SIGHT = (r"stadi|estadio|librar|bibliot|court|college|school|escuela|universi|station|office|bank|hospital|clinic|police|council|museum of|terminal|market hall|parking|hotel|embassy"
             r"|masjid|mosque|temple|mandir|gurdwara|synagogue|shrine|cemetery|memorial|prison|barrack")
_DIRECTION = r"\bto the (?:left|right)\b|\bleftwards?\b|\brightwards?\b|\bfacing (?:left|right)\b"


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
def _plain(name: str) -> str:
    """A name in plain letters, which picture models read best."""
    return unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")


def beats(count: int) -> list[str]:
    """Which part of the story each scene tells: a start, a middle and an end."""
    return ["arrive", *["give"] * (count - 2), "leave"] if count > 2 else ["arrive", "give"][:count]


def notes_for(story: dict, seed: int) -> dict:
    """Everything the model may rely on, from checked lists and tonight's data. Plain data."""
    bundle, loc = story["bundle"], story["bundle"]["location"]
    santa, scenes = bundle["santa"], [shot["ai"] for shot in story["shots"] if shot.get("ai")]
    told = scenes[0] if scenes else imagine.brief(bundle, None, bundle["created_at"])
    told = dict(told, sights=[name for name in told["sights"] if not re.search(_NO_SIGHT, name, re.I)])
    old = santa["mode"] == SANTA_OLD
    setting = "town" if told["setting"] == geo.TOWN else "water" if told["setting"] == geo.WATER else "land"
    if setting == "land" and "water close by" in told["map"]:
        setting = "water"
    own_dress = not santa["look"].get("suit")               # a gift-bringer with clothes of their own keeps them
    clothes = santa["look"].get("clothes") or "a red suit with white fur trim, a wide black belt and black boots"
    hat = santa["look"].get("hat_words") or ("a straw sun hat" if santa["look"].get("hat") == "straw" else "a red cap with a white pompom")
    piece = music_notes.pick(loc.get("country") or "", loc["lat"], loc["lon"], setting, seed, old)
    travels = imagine.traveller_in_words(santa)
    who = _plain(santa["who"][:1].upper() + santa["who"][1:])
    return {"told": told, "beats": beats(len(scenes)), "who": who, "ground": santa["way"] == "street",
            "mover": "the sleigh" if staged(travels, "right")[1] else "the bell" if "nobody" in travels else who, "own_dress": own_dress or old, "clothes": clothes, "hat": hat, "old": old, "travels": travels, "piece": piece}


def _asked(notes: dict) -> dict[str, str]:
    """The fields of the answer, and what each has to be."""
    fields = {}
    if notes["beats"]:
        fields["known_for"] = "one sentence of 10 to 30 words: what this place and its landscape are known for all over the world, such as its lake, coast, mountains, old town, boats, trees and buildings"
        fields["style"] = "an art style in 10 to 20 words: one painting, print, textile, puppet or paper craft that comes from this very region, with its name, its colours and its materials. Never a photo, no artist's name"
        if not notes["own_dress"]:
            fields["costume"] = "what Santa wears, in 12 to 25 words, starting with \"a\": the local clothes and hat from the notes, in red and white"
        for n in (1, 2, 3):
            fields[f"present_{n}"] = "a traditional present for a child from this region, a toy, a sweet or a craft, in 3 to 7 words, starting with \"a\"" + (", different from the others" if n > 1 else "")
    for n, beat in enumerate(notes["beats"], 1):
        fields[f"scene_{n}_place"] = f"one sentence of 12 to 25 words on what can be seen below in scene {n}: {'other' if n > 1 else 'some'} things from known_for and how they look tonight. Only the place: no Santa, no sleigh, no presents"
        fields[f"scene_{n}_action"] = "8 to 18 words that start with a verb in -ing: how " + {"arrive": f"{notes['mover']} comes along past those things" + ("" if notes["ground"] else ", such as for Venice: sweeping low along the canal, just above the gondolas and the striped poles"),
                                                                                             "give": "the presents float down past those things", "leave": f"{notes['mover']} {'goes on past' if notes['ground'] else 'climbs away over'} those things"}[beat]
        fields[f"scene_{n}_motion"] = "two short sentences: what else moves in the picture, then how the camera moves slowly"
    fields["music"] = "one plain sentence of 15 to 30 words for a music generator: the folk music of the area with the instruments from the notes, and how the modern style joins in. " \
        "Do not mention Christmas, bells, winter or singing"
    return fields


def question(notes: dict, fields: dict[str, str], wrong: dict[str, str] | None = None) -> str:
    told = notes["told"]
    known = [f"Place: {told['where']}{' ' + told['position'] if told['position'] else ''}", f"Tonight's sky (forecast): {sky_of(told)}",
             f"Date and season there: {told['month']}{', ' + told['season'] if told['season'] else ', in the tropics'}"
             + (f", {round(told['temp_c'])} degrees C" if told["temp_c"] is not None else "")]
    if told["map"]:
        known.append("From the map: " + "; ".join(told["map"]))
    if told["sights"]:
        known.append("Real sights close by: " + ", ".join(told["sights"]))
    if notes["old"]:
        known.append("The film plays around 1900: no cars, no electric light, nothing modern")
    known.append(f"Who comes: {notes['travels']}" if notes["own_dress"] else f"Local clothes for Santa (checked): {notes['clothes']}; {notes['hat']}")
    if notes.get("known_for"):
        known.append(f"Known for: {notes['known_for']}")
    text = ["NOTES\n" + "\n".join("- " + row for row in known) + "\n" + music_notes.facts(notes["piece"])]
    if any(name.startswith("scene_") for name in fields):
        told_as = BEATS_ON_THE_GROUND if notes["ground"] else BEATS
        text.append("SCENES\n" + "\n".join(f"{n}. {told_as[b].format(who=notes['who'], mover=notes['mover'])}" for n, b in enumerate(notes["beats"], 1)))
    text.append("RULES\n- Use what is typical of this very place. If you do not know the place, use its landscape and the notes, and invent no names. Name a sight only if you know what it looks like.\n"
                "- Keep to tonight's sky: no other weather, no daylight.\n- For the whole family: no alcohol, tobacco or weapons.\n- Plain English. Never say left or right.")
    if wrong:
        text.append("Your last answer broke these rules, so write these again:\n" + "\n".join(f"- {why}" for why in wrong.values()))
    text.append("Answer with one flat JSON object with exactly these keys, and a text in quotes for each:\n" + "\n".join(f'"{name}": {what}' for name, what in fields.items()))
    return "\n\n".join(text)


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


def _words_wrong(text: str, told: dict | None, low: int, high: int) -> str | None:
    """What is wrong with a piece of picture text, or None. ``told`` is None for things that have
    no weather or hour, such as clothes and toys."""
    count = len(text.split())
    if not low <= count <= high:
        return f"has {count} words instead of {low} to {high}"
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
    missing = [c for c in ("red", "white") if not re.search(rf"\b{c}\b", text, re.I)]
    if missing:
        return f"must be in red and white: {' and '.join(missing)} is missing"
    nouns = [w for w in re.findall(r"[a-z]+", notes["hat"].lower()) if len(w) > 2 and w not in _COLOURS and w not in ("with", "and", "small", "wide", "round", "knitted", "tall")]
    if not any(w in text.lower() for w in nouns + ["hat", "cap"]):
        return f"must include the hat: {notes['hat']}"
    return None


def scene_wrong(part: str, text: str, told: dict) -> str | None:
    """What is wrong with one part of one scene, or None."""
    if part == "action" and (found := re.search(_AGAIN, text, re.I)):
        return f'only says how it moves: leave out "{found.group(0)}"'
    if part == "place" and (found := re.search(_NOT_THE_PLACE, text, re.I)):
        return f'only says what lies below: leave out "{found.group(0)}"'
    return _words_wrong(text, told, *{"place": (5, 45), "action": (3, 32), "motion": (5, 50)}[part])


def _wrong(name: str, text: str, notes: dict) -> str | None:
    told = notes["told"]
    if name.startswith("scene_"):
        return scene_wrong(name.rsplit("_", 1)[1], text, told)
    if name == "costume":
        return _costume_wrong(text, notes)
    if name == "music":
        return music_notes.problem(text, notes["piece"])
    return _words_wrong(text, None, *((4, 40) if name == "style" else (2, 14)))


def problems(answer: dict, notes: dict, fields: dict) -> dict[str, str]:
    """{name: what is wrong with it}. Tidies the answers in place."""
    wrong, seen = {}, set()
    for name in fields:
        text = _clean(answer.get(name)).rstrip(".")
        if name.startswith("present_"):
            text = text[:1].lower() + text[1:]
        answer[name] = text
        if name == "known_for":                             # only there to make the model think first; it is not shown
            continue
        why = _wrong(name, text, notes) or ("is there twice" if text in seen else None)
        seen.add(text)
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
             "give": {"place": f"Below lie {where}", "action": f"floating gently down towards {over}",
                      "motion": "The presents sway softly and golden sparks drift around them. The camera sinks slowly with them"},
             "leave": {"place": f"Below lie {where}", "action": f"climbing away into the night over {over}",
                       "motion": "A trail of golden sparks fades behind. The camera rises slowly"}}
    if notes["ground"]:
        scene["arrive"]["action"], scene["leave"]["action"] = "coming along on the ground, past lit lanterns", "going on along the ground, out into the night"
    words = {"known_for": "", "style": OLD_STYLE if notes["old"] else dice.choice(STYLES), "costume": f"{notes['clothes']}, and {notes['hat']}", "music": music_notes.plain(notes["piece"])}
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
    if not notes["own_dress"]:
        travels = re.sub(r"^.*?(?=, in an? (?:big |small )?(?:red )?sleigh|, riding|, paddling|, walking)", lambda _m: f"Santa Claus, a jolly man with a full white beard, wearing {plan['costume']}", travels, count=1)
    for n, beat in enumerate(notes["beats"], 1):
        place, action, motion_too = (plan[f"scene_{n}_{part}"] for part in ("place", "action", "motion"))
        told = notes["told"]
        above = f"{'On' if told['setting'] == geo.WATER else 'In' if notes['ground'] else 'Above'} {told['where']}, under {sky_of(told)}"
        if beat == "give":
            a, b, c = (plan[f"present_{i}"] for i in (1, 2, 3))
            still = (f"{above}, three big traditional presents in the air, close to the viewer: {a}, {b} and {c}, each tied with a red ribbon and with a trail of golden sparks above it. "
                     + _doing("The presents are", action))
            motion = "The three presents float slowly down. "
        else:
            who, motion = staged(travels, "left" if beat == "leave" else "right", notes["ground"])
            subject = notes["mover"][:1].upper() + notes["mover"][1:]
            still = f"{above}, {who}. " + _doing(f"{subject} is", action)
        out.append({"still": f"{_sentence(plan['style'])} {still} {_sentence(place)}", "motion": motion + _sentence(motion_too), "scene": n})
    return out


def direct(story: dict, generate=None, seed: int = 0) -> tuple[dict, str, str]:
    """Returns (the story with a still and a movement written for each AI scene, the music
    prompt, a report of who wrote what)."""
    notes = notes_for(story, seed)
    fields, plan, by = _asked(notes), built_in(notes, seed), set()
    todo, wrong = dict(fields), None
    for attempt in range(2 if generate else 0):
        try:
            answer = read_answer(generate(SYSTEM, question(notes, todo, wrong), int(seed) + attempt))
        except Exception as exc:  # noqa: BLE001 -- the film goes on with the built-in words
            if type(exc).__name__ == "InterruptProcessingException":      # Cancel in ComfyUI
                raise
            from .paths import redact

            log.warning("[Santa Flight] director: the language model stopped (%s: %s)", type(exc).__name__, redact(str(exc)))
            break
        wrong = problems(answer, notes, todo)
        notes["known_for"] = notes.get("known_for") or answer.get("known_for", "")
        for name in todo:
            if name not in wrong and name != "known_for":
                plan[name] = answer[name]
                by.add(name)
        if not wrong:
            break
        for why in wrong.values():
            log.info("[Santa Flight] director: %s", why)
        todo = {name: fields[name] for name in wrong}
    plan["music"] = music_notes.finish(plan["music"], notes["piece"])
    written = put_together(plan, notes)
    shots, turn = [], iter(written)
    everything = by == set(fields) - {"known_for"}
    for shot in story["shots"]:
        if shot.get("ai"):
            words = next(turn)
            shot = dict(shot, ai=dict(shot["ai"], written={"still": words["still"], "motion": words["motion"], "by": "ai" if everything else "ai and code" if by else "code"}))
        shots.append(shot)
    lines = []
    for what in ("style", "costume", "present", "scene", "music"):
        names = {name for name in fields if name.startswith(what)}
        if names:
            lines.append(f"{what}{'s' if what in ('present', 'scene') else ''}: " + ("language model" if names <= by else "partly the language model" if names & by else "built-in words"))
    if "style" in fields:
        lines += ["", f"STYLE  {plan['style']}", f"PRESENTS  {', '.join(plan[f'present_{n}'] for n in (1, 2, 3))}"]
        if not notes["own_dress"]:
            lines.append(f"COSTUME  {plan['costume']}")
        lines += [f"SCENE {w['scene']}  {w['still']}\n  MOVES  {w['motion']}" for w in written]
    lines.append(f"MUSIC  {plan['music']}")
    return dict(story, shots=shots, music=plan["music"]), plan["music"], "\n".join(lines)
