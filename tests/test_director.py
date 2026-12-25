"""The director: whatever a small language model answers, every scene gets words that keep to
the facts, and the way the sleigh flies is never left to it."""
from __future__ import annotations

import json
import re

import pytest

from flight_deck import contracts, director, geo, imagine, music_notes, santa
from tests.test_santa import EVE, _bundle, _everyone

FIRST = {"known_for": "Puno lies on the shore of Lake Titicaca, known for reed boats, red roofs and the wide water between brown hills.",
         "idea": "The sleigh races the reed boats across the dark lake and every boat lights a lamp"}
GOOD = {
    "style": "Aymara woven textile picture with bright wool threads, deep reds and blues and stepped patterns",
    "costume": "a red alpaca poncho with white woven patterns and a red and white knitted chullo cap with ear flaps",
    "present_1": "A carved wooden llama", "present_2": "a little zampona pan flute", "present_3": "a bag of puffed corn sweets.",
}
SCENE = {"place": "Reed boats rock on the dark lake beside the red tiled roofs and steep streets of district {n}",
         "action": "swooping down over the shore, just above the reed boats and jetty {n}", "motion": "Small waves roll to shore {n}. The camera glides slowly along"}


def _story(place: str = "Puno, PE", clips: int = 3, **weather) -> dict:
    bundle = _bundle(place, **{"condition": "clear sky", "cloud_pct": 5, **weather})
    shots = [{"shot_id": f"s{n:02d}", "ai": imagine.brief(bundle, None, EVE)} for n in range(1, clips + 1)]
    return {"bundle": bundle, "shots": [{"shot_id": "s00"}, *shots], "seconds": 60}


class _Model:
    """Answers from a list, and remembers what it was asked."""

    def __init__(self, *replies):
        self.replies, self.asked = list(replies), []

    def __call__(self, system, prompt, seed):
        self.asked.append(prompt)
        reply = self.replies.pop(0)
        return reply if isinstance(reply, str) else json.dumps(reply)


def _good(story: dict, seed: int = 1) -> dict:
    """An answer without mistakes for this story: the music names tonight's instruments."""
    piece = director.notes_for(story, seed)["piece"]
    count = sum(1 for s in story["shots"] if s.get("ai"))
    scenes = {f"scene_{n}_{part}": text.format(n=n) for n in range(1, count + 1) for part, text in SCENE.items()}
    return dict(GOOD, **scenes, music=f"{piece['called']} folk music with {', '.join(piece['played'])} over a soft modern beat")


def _stills(story: dict) -> list[str]:
    return [s["ai"]["written"]["still"] for s in story["shots"] if s.get("ai")]


# ---------------- with a model ----------------
def test_a_good_answer_is_used_and_asked_for_once():
    story = _story()
    model = _Model(FIRST, _good(story))
    told, music, notes = director.direct(story, model, 1)
    assert len(model.asked) == 2 and "The idea of this flight: The sleigh races the reed boats" in model.asked[1] and {s["ai"]["written"]["by"] for s in told["shots"] if s.get("ai")} == {"ai"}
    first, second, third = _stills(told)
    assert all("in this one style: Aymara woven textile picture" in s and "Reed boats rock" in s for s in (first, second, third))
    assert "facing right" in first and "facing left" in third and "red alpaca poncho" in first and "glowing red nose" in first
    assert "a carved wooden llama, a little zampona pan flute and a bag of puffed corn sweets" in second and "Santa" not in second
    assert music.endswith(" BPM.") and "Instrumental" in music and told["music"] == music and "built-in" not in notes
    assert "ai" not in told["shots"][0] and "written" not in story["shots"][1]["ai"], "the story that came in stays as it was"


def test_only_the_wrong_part_is_asked_for_again_and_told_why():
    story = _story()
    bad = _good(story)
    bad["costume"] = "a blue raincoat with silver buttons and rubber boots"
    model = _Model(FIRST, bad, {"costume": GOOD["costume"]})
    told, _music, _notes = director.direct(story, model, 1)
    assert "red and white is missing" in model.asked[2] and '"costume":' in model.asked[2] and '"present_1"' not in model.asked[2] and "Known for: Puno lies" in model.asked[2]
    assert "red alpaca poncho" in _stills(told)[0] and told["shots"][1]["ai"]["written"]["by"] == "ai"


def test_the_good_parts_of_a_bad_scene_are_kept():
    story = _story()
    bad = _good(story)
    bad["scene_2_action"] = "drifting down in heavy snowfall between the houses"
    model = _Model(FIRST, bad, {"scene_2_action": bad["scene_2_action"]})
    told, _music, notes = director.direct(story, model, 1)
    assert '"scene_2_action":' in model.asked[2] and '"scene_1_' not in model.asked[2]
    assert "snow" not in " ".join(_stills(told)) and all("Reed boats rock" in s for s in _stills(told))
    assert "scenes: partly the language model" in notes and told["shots"][1]["ai"]["written"]["by"] == "ai and code"


@pytest.mark.parametrize("answer", ["", "Sorry, I cannot do that.", "{", "[1, 2]", '{"scene_1_place": ["none"], "present_1": {"a": 1}, "style": 3}', '{"style": "", "music": "x"}'])
def test_an_answer_that_is_no_use_never_stops_the_film(answer):
    story = _story()
    told, music, notes = director.direct(story, _Model(*[answer] * 4), 1)
    assert len(_stills(told)) == 3 and music.endswith("BPM.") and "style: built-in words" in notes
    assert told == director.direct(story, None, 1)[0], "the same words as without a model"


def test_a_model_that_fails_costs_nothing_but_its_words():
    def broken(*_a):
        raise RuntimeError("out of memory")

    assert len(_stills(director.direct(_story(), broken, 1)[0])) == 3


def test_cancel_in_comfyui_is_not_swallowed():
    class InterruptProcessingException(Exception):
        pass

    def cancelled(*_a):
        raise InterruptProcessingException

    with pytest.raises(InterruptProcessingException):
        director.direct(_story(), cancelled, 1)


@pytest.mark.parametrize("wrapped", ["```json\n%s\n```", '<think>Hm, {"style": "photo"} lake.</think>%s', "Here it is:\n%s\nEnjoy!", "%s", "[%s", "{%s}}"])
def test_the_answer_is_found_in_whatever_it_is_wrapped(wrapped):
    assert director.read_answer(wrapped % '{"style": "a \\"bold\\" print", "Music": "folk\\nmusic", "style": "second",}') == {"style": 'a "bold" print', "music": "folk\nmusic"}


# ---------------- the rules ----------------
@pytest.mark.parametrize("part, text, why", [
    ("place", "Snowflakes fall on the roofs beside the lake and the boats", "snow"), ("place", "The lake glows in golden sunlight beside the reed boats", "night"),
    ("place", "A photo of the lake with reed boats and red roofs", "photo"), ("action", "flying to the left over the lake and the boats", "direction"),
    ("action", "swooping down while Santa waves at the boats", "Santa"), ("place", "The sleigh glides over the reed boats beside the lake", "sleigh"), ("place", "The town is famous for its reed boats and red roofs", "famous"), ("place", "The lake", "words"), ("place", "Men drink beer beside the lake and the reed boats at the jetty", "family"),
])
def test_a_scene_that_leaves_the_facts_is_refused(part, text, why):
    told = director.notes_for(_story(), 1)["told"]
    assert director.scene_wrong(part, SCENE[part].format(n=1), told) is None
    assert why.lower() in director.scene_wrong(part, text, told).lower()


def test_the_weather_of_tonight_may_be_shown_and_no_moon_behind_clouds():
    wet = director.notes_for(_story(condition="light rain", cloud_pct=100), 1)["told"]
    assert director.scene_wrong("place", "Rain drips from the red roofs into the dark lake beside the boats", wet) is None
    assert "clouds" in director.scene_wrong("place", "The full moon shines on the dark lake beside the reed boats", wet)


def test_santa_stays_in_red_and_white_with_the_local_hat():
    notes = director.notes_for(_story(), 1)
    assert director._costume_wrong(GOOD["costume"], notes) is None
    assert "white" in director._costume_wrong("a red alpaca poncho and a red knitted chullo cap with ear flaps", notes)
    assert "hat" in director._costume_wrong("a red and white alpaca poncho over warm woollen trousers", notes)


def test_dull_names_from_the_map_and_houses_of_worship_are_left_out():
    story = _story()
    story["shots"][1]["ai"]["sights"] = ["Estadio Torres Belon", "Masjid Raya", "Isla del Sol", "Public Library"]
    assert director.notes_for(story, 1)["told"]["sights"] == ["Isla del Sol"]


# ---------------- without a model ----------------
def test_everyone_who_comes_gets_scenes_that_keep_the_rules():
    bundle = _bundle("Oslo")
    for country, one in _everyone():
        plan = dict(santa.plan(bundle, contracts.SANTA_NOW, EVE, use_map=False), **{k: one[k] for k in ("who", "team", "way", "look")})
        told = dict(bundle, santa=plan)
        story = {"bundle": told, "shots": [{"shot_id": "s", "ai": imagine.brief(told, None, EVE)} for _ in range(3)], "seconds": 60}
        written = [s["ai"]["written"] for s in director.direct(story, None, 3)[0]["shots"]]
        for words in written:
            assert "{" not in words["still"] and ".." not in words["still"] and "  " not in words["still"] and "Oslo" in words["still"], (country, words)
            assert not re.search(imagine._NEVER, words["still"], re.I) and all(ord(c) < 128 for c in words["still"]), (country, words)
        if "pulled by" in imagine.traveller_in_words(plan):
            assert "facing right" in written[0]["still"] and "facing left" in written[2]["still"], (country, written[0]["still"])
            assert re.search(r"pulls? the sleigh steadily to the left", written[2]["motion"]), (country, written[2]["motion"])
        if plan["way"] == "street":
            assert not re.search(r"\bflying|\bsky towards|\bclimbing", written[0]["still"] + written[2]["still"]), (country, written[0]["still"])


@pytest.mark.parametrize("place", ["0, -160", "23.5, 11", "Tromso", "Zanzibar"])
@pytest.mark.parametrize("clips, beats", [(0, []), (1, ["arrive"]), (2, ["arrive", "give"]), (3, ["arrive", "give", "leave"])])
def test_every_place_and_number_of_clips_gets_words(place, clips, beats):
    story = _story(place, clips)
    assert director.notes_for(story, 1)["beats"] == beats
    told, music, notes = director.direct(story, None, 1)
    assert len(_stills(told)) == clips and music.endswith("BPM.") and "MUSIC" in notes


def test_a_new_seed_gives_new_words_and_the_same_seed_the_same():
    story = _story()
    assert director.direct(story, None, 4)[1:] == director.direct(story, None, 4)[1:]
    assert len({director.direct(story, None, n)[1] for n in range(12)}) > 8


def test_around_1900_there_is_nothing_modern():
    bundle = _bundle("Puno, PE", mode=contracts.SANTA_OLD)
    story = {"bundle": bundle, "shots": [{"shot_id": "s", "ai": imagine.brief(bundle, None, EVE)}], "seconds": 60}
    notes = director.notes_for(story, 1)
    asked = director.question(notes, director._asked(notes))
    assert "no electric light" in asked and "no modern style" in asked and '"costume"' not in asked
    assert "1900" in _stills(director.direct(story, None, 1)[0])[0]


# ---------------- the music ----------------
def test_every_area_has_music_and_every_entry_is_complete():
    for code, entry in music_notes.sounds().items():
        assert len(entry["played"]) >= 3 and entry["called"] and entry["modern"], code
        assert all(50 <= beat <= 180 for _style, beat in entry["modern"]), code
        assert not re.search(music_notes.HOLIDAY.replace(r"|\bbells?\b", ""), entry["called"], re.I), code
    known = {place.country for place in geo.places()}
    missing = {c for c in known if music_notes.of(c, 0.0, 0.0) is music_notes.ANYWHERE}
    assert len(missing) < 0.2 * len(known), sorted(missing)


def test_the_built_in_music_prompt_passes_its_own_check():
    for code in list(music_notes.sounds())[::7]:
        for seed in range(3):
            piece = music_notes.pick(code[:2], 0.0, 0.0, "town", seed)
            words = music_notes.plain(piece)
            assert music_notes.problem(words, piece) is None, (code, words)
            assert words.count("BPM") == 1 and words.endswith(f"Instrumental, {piece['tempo']} BPM.")


@pytest.mark.parametrize("words, why", [
    ("Christmas music with PLAYED over a soft modern beat and a round bass", "Christmas"), ("Folk music with PLAYED and warm singing over a soft modern beat", "voice"),
    ("Orchestral film music with strings and brass over a soft modern beat", "instruments"), ("Folk", "words"), (None, "words"),
])
def test_music_that_would_not_sound_local_is_refused(words, why):
    piece = music_notes.pick("BO", -16.2, -69.1, "water", 3)
    assert why in music_notes.problem(words and words.replace("PLAYED", ", ".join(piece["played"])), piece)


def test_the_rolled_tempo_wins_over_the_one_the_model_wrote():
    piece = music_notes.pick("IE", 53.3, -9.0, "water", 3)
    said = music_notes.finish("Irish folk with fiddle and tin whistle at 200 BPM, purely instrumental.", piece)
    assert said == f"Irish folk with fiddle and tin whistle. Instrumental, {piece['tempo']} BPM."


# ---------------- the node ----------------
class _Clip:
    """Stands in for the CLIP of ComfyUI's own loader."""

    def __init__(self, text):
        self.text, self.seen = text, {}

    def tokenize(self, prompt, **options):
        self.seen.update(options, prompt=prompt)
        return "tokens"

    def generate(self, tokens, **options):
        self.seen.update(options)
        return [1, 2, 3]

    def decode(self, ids):
        return self.text


def test_the_node_uses_the_text_model_that_comfyui_loaded(state_dir):
    from flight_deck.nodes.director import SantaFlightDirector

    story = _story()
    clip = _Clip(json.dumps({**FIRST, **_good(story, 5)}))
    out = SantaFlightDirector().run(story, 5, clip)
    told, music, seconds, notes = out["result"]
    assert told["shots"][1]["ai"]["written"]["by"] == "ai" and music == told["music"] and seconds == 74.0 and out["ui"]["text"] == [notes]
    assert clip.seen["thinking"] is False and clip.seen["system_prompt"] == director.SYSTEM and "Lake" not in clip.seen["prompt"].split("NOTES")[0]
    assert SantaFlightDirector().run(story, 5)["result"][0]["shots"][1]["ai"]["written"]["by"] == "code"
    SantaFlightDirector().run(story, 5, clip, "all in blue felt")
    assert "all in blue felt" in clip.seen["prompt"]


def test_the_ideas_box_comes_last_so_older_workflows_still_fit():
    from flight_deck.nodes.director import SantaFlightDirector

    inputs = SantaFlightDirector.INPUT_TYPES()
    assert list(inputs["required"]) == ["story", "seed"] and list(inputs["optional"]) == ["language_model", "your_ideas"]
    assert inputs["optional"]["your_ideas"][1]["multiline"] and inputs["optional"]["your_ideas"][1]["default"] == ""


def test_a_comfyui_that_cannot_write_text_says_what_to_do():
    from flight_deck.nodes.director import writer_from

    with pytest.raises(RuntimeError, match="update ComfyUI"):
        writer_from(object())
