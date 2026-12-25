"""The flight path: only real sights, no sad ones, and always one zigzag."""
from __future__ import annotations

import json
import math
import re
import sys
from types import SimpleNamespace

import pytest

from flight_deck import director, geo, imagine, maptiles, net, sights
from tests.test_santa import EVE, _bundle, _everyone

PARIS = {"name": "Paris", "lat": 48.8534, "lon": 2.3488, "country": "FR", "timezone": "Europe/Paris"}
SEA = {"name": "At sea", "lat": 0.0, "lon": -140.0, "country": "", "timezone": "UTC"}


def _page(rank: int, title: str, said: str = "", east: float = 0.0, north: float = 0.0) -> dict:
    page = {"index": rank, "title": title, "coordinates": [{"lat": PARIS["lat"] + north / 110540, "lon": PARIS["lon"] + east / 73250}]}
    return dict(page, description=said) if said else page


PAGES = [_page(2, "Eiffel Tower", "Tower in Paris, France", -4000, 500), _page(1, "Louvre", "Art museum in Paris, France", -900, 900),
         _page(3, "Paris Commune", "1871 revolutionary city council in France", 100, 100), _page(4, "Pont Neuf", "Bridge in Paris", -500, 300),
         _page(5, "Louvre Pyramid", "Glass-and-metal pyramid in Paris, France", -950, 930), _page(6, "Montmartre", "Large hill in Paris's northern 18th arrondissement", 0, 3800),
         _page(7, "Charlie Hebdo shooting", "2015 terrorist attack in Paris", 1000, 900), _page(8, "March\u00e9 d'Aligre Market", "", 2500, -500),
         _page(9, "Tuileries Palace", "Royal and imperial palace in Paris (1564\u20131883)", -1500, 1200), _page(10, "Place des Vosges", "Square in Paris, France", 1300, 200),
         _page(11, "Mus\u00e9e d'Orsay", "Art museum in Paris, France", -1700, 800), _page(12, "Sacr\u00e9-C\u0153ur, Paris", "Basilica in Paris, France", 200, 3700),
         _page(13, "Lyc\u00e9e Henri-IV", "School in Paris, France", 100, -900)]


@pytest.fixture
def wikipedia(monkeypatch, state_dir):
    """Answers every request with the PAGES near enough, and keeps the addresses that were asked."""
    asked = []

    def fetch(url, **_k):
        asked.append(url)
        reach = 1000 * int(re.search(r"nearcoord%3A(\d+)km", url).group(1))
        near = [p for p in PAGES if math.hypot((p["coordinates"][0]["lon"] - PARIS["lon"]) * 73250, (p["coordinates"][0]["lat"] - PARIS["lat"]) * 110540) <= reach]
        return SimpleNamespace(body=json.dumps({"query": {"pages": near}}).encode())

    monkeypatch.setattr(net, "fetch", fetch)
    return asked


# ---------------- what a sight is ----------------
@pytest.mark.parametrize("title, said, kind", [
    ("Eiffel Tower", "Tower in Paris, France", "tower"), ("Fjellheisen", "Aerial tramway in Tromso, Norway", "aerial tramway"),
    ("House of Wonders", "Landmark building in Stone Town, Zanzibar", "landmark building"), ("Khan el-Khalili", "Major souk in Cairo, Egypt", "major souk"),
    ("Warsaw Old Town", "Historic district of Warsaw", "historic district"), ("Little Red Lighthouse", "Lighthouse in New York City", "lighthouse"), ("Sussex Gardens", "Street in London", "street"),
    ("Darajani Market", "", "market"), ("Gion", "Geisha district in Kyoto, Japan", "geisha district"), ("Hallst\u00e4tter See", "Lake in Salzkammergut, Austria", "lake"),
])
def test_sights_are_told_by_their_description(title, said, kind):
    assert sights.kind_of(title, said) == kind


@pytest.mark.parametrize("title, said", [
    ("Paris Commune", "1871 revolutionary city council in France"), ("Nintendo", "Japanese video game company"), ("Battle of Zanzibar", "1914 Anglo-German naval battle"),
    ("Tromsdalen detention camp", "Nazi concentration camp in Norway"), ("P\u00e8re Lachaise Cemetery", "Cemetery in Paris, France"), ("Yasaka Shrine", "Shinto shrine in Kyoto"),
    ("Tuileries Palace", "Royal and imperial palace in Paris (1564\u20131883)"), ("Kyoto University", "National university in Kyoto, Japan"), ("Puno District", "District in Puno, Peru"),
    ("Icelandic Phallological Museum", "Museum in Reykjavik, Iceland"), ("Anne Frank House", "Writer's house and museum in Amsterdam"), ("Sexmuseum Amsterdam", "Museum in Amsterdam"),
    ("War Remnants Museum", "War museum in Ho Chi Minh City, Vietnam"), ("Topography of Terror", "Nazi history museum in Berlin, Germany"), ("Heineken Experience", "Brewery museum in Amsterdam"),
    ("Kyoto", "City in the Kansai region of Japan"), ("Estadio E. Torres Bel\u00f3n", ""), ("Imagined Tower", "Proposed skyscraper in Paris"), ("Memorial Bridge", "Bridge in Paris"),
])
def test_what_is_no_sight_or_a_sad_one_is_left_out(title, said):
    assert sights.kind_of(title, said) == ""


def test_the_best_known_come_first_in_plain_letters_and_each_once(wikipedia):
    found, credit, trouble = sights.around(PARIS, None)
    assert [s["name"] for s in found] == ["Louvre", "Eiffel Tower", "Pont Neuf", "Montmartre", "Marche d'Aligre Market", "Place des Vosges", "Musee d'Orsay", "Sacre-Coeur"]
    assert credit == sights.CREDIT and trouble == "" and found[1]["kind"] == "tower" and abs(found[1]["east"] + 4000) < 40
    assert sights.whereabouts(found[1]) == "tower, 4.0 km west"
    sights.around(PARIS, None)
    assert len(wikipedia) == 2 and all(url.startswith("https://en.wikipedia.org/w/api.php?") for url in wikipedia), "asked for near and far, then kept"


def test_the_map_fills_up_a_short_list_and_does_alone_offline(wikipedia, monkeypatch):
    place = SimpleNamespace(landmarks=[("Op\u00e9ra Bastille", 1500.0, -300.0), ("Biblioth\u00e8que", 50.0, 50.0), ("Louvre", 300.0, 1700.0)])
    assert "Opera Bastille" not in [s["name"] for s in sights.around(PARIS, place)[0]], "eight known ones are enough"
    monkeypatch.setattr(sights, "FEW", 10)
    assert [s["name"] for s in sights.around(PARIS, place)[0]][-1] == "Opera Bastille"
    alone, credit, trouble = sights.around(PARIS, place, online=False)
    assert [s["name"] for s in alone] == ["Opera Bastille", "Louvre"] and credit == trouble == "" and len(wikipedia) == 2


@pytest.mark.parametrize("answer", [b"", b"[]", b"null", b'{"error": {"code": "x"}}', b"<html>busy</html>", b'{"query": {"pages": [{"title": "Pont Neuf", "description": "Bridge in Paris"}]}}', b"{}"])
def test_an_answer_that_is_no_use_costs_only_the_sights(monkeypatch, state_dir, answer):
    monkeypatch.setattr(net, "fetch", lambda _url, **_k: SimpleNamespace(body=answer))
    found, credit, _trouble = sights.around(PARIS, None)
    assert found == [] and credit == ""


def test_wikipedia_is_named_when_only_the_first_answer_comes(wikipedia, monkeypatch):
    whole = net.fetch

    def tired(url, **k):
        if f"%3A{sights.FAR_KM}km" in url:
            raise net.FetchError("HTTP 429")
        return whole(url, **k)

    monkeypatch.setattr(net, "fetch", tired)
    found, credit, trouble = sights.around(PARIS, None)
    assert found[0]["name"] == "Louvre" and credit == sights.CREDIT and "429" in trouble


def test_nothing_is_asked_at_sea_and_no_network_is_told(monkeypatch, state_dir):
    def refuse(url, **_k):
        raise net.FetchError("no network in this test")

    monkeypatch.setattr(net, "fetch", refuse)
    assert sights.around(SEA, None) == ([], "", "")
    assert "no network" in sights.around(PARIS, None)[2]


def test_only_wikipedia_is_asked():
    assert sights.HOSTS == ("en.wikipedia.org",) and geo.TOWN in sights.REACH_KM and geo.WATER not in sights.REACH_KM and maptiles.MapUnavailable


# ---------------- the path ----------------
AROUND = [{"name": f"Sight {letter}", "kind": "tower", "east": east, "north": north} for letter, east, north in
          (("A", 0, 0), ("B", 1000, 900), ("C", 2000, 0), ("D", 3000, 900), ("E", 4000, 0), ("F", -1500, 200), ("G", 200, -2500), ("H", 2500, 2500), ("I", -3000, -900), ("J", 900, -3000))]


def test_each_seed_offers_other_sights_and_the_same_seed_the_same():
    offers = [tuple(s["name"] for s in sights.offer(AROUND, seed, 3)) for seed in range(20)]
    assert all(len(o) == 7 == len(set(o)) for o in offers) and len({frozenset(o) for o in offers}) > 8
    assert sights.offer(AROUND, 4, 3) == sights.offer(AROUND, 4, 3)
    first, last = (sum(name in o for o in offers) for name in ("Sight A", "Sight J"))
    assert first > last, "the well-known ones come more often"
    assert len(sights.offer(AROUND, 1, 6)) == 10 and sights.offer([], 1, 3) == []


def test_the_stops_make_one_zigzag_without_long_ways_back():
    mixed = [AROUND[k] for k in (4, 0, 3, 1, 2)]
    names = [s["name"][-1] for s in sights.zigzag(mixed)]
    assert "".join(names) in ("ABCDE", "EDCBA")
    kept = sights.zigzag(mixed, 1)
    assert kept[1] is mixed[1] and {s["name"] for s in kept} == {s["name"] for s in mixed}
    unknown = [mixed[0], {"name": "Wished for", "kind": ""}, *mixed[1:]]
    ordered = sights.zigzag(unknown, 3)
    assert ordered[1] is unknown[1] and ordered[3] is unknown[3], "a place without a position stays where it is"
    assert sights._way([s for s in ordered if "east" in s]) < sights._way(mixed), "and the others are still put in order"
    assert sights.zigzag(unknown[:2]) == unknown[:2] and sights.zigzag([unknown[1]] * 3) == [unknown[1]] * 3


@pytest.mark.parametrize("clips", range(7))
def test_every_number_of_clips_has_a_start_a_middle_and_an_end(clips):
    told = director.beats(clips)
    assert len(told) == clips and told.count("give") == (clips > 1) and told[:1] == ["arrive"][:clips] and ("leave" in told[-1:]) == (clips > 2)


def _story(clips: int = 5, place: str = "Puno, PE") -> dict:
    bundle = _bundle(place, condition="clear sky", cloud_pct=5)
    return {"bundle": bundle, "shots": [{"shot_id": f"s{n}", "ai": imagine.brief(bundle, None, EVE, AROUND)} for n in range(clips)], "seconds": 60}


def _stills(told: dict) -> list[str]:
    return [s["ai"]["written"]["still"] for s in told["shots"]]


def test_without_a_model_the_flight_still_passes_real_sights_and_turns_at_each():
    told, _music, notes = director.direct(_story(), None, 2)
    stills = _stills(told)
    passed = [re.search(r"with the landmark (Sight \w) \(tower\) in full view", s).group(1) for s in stills]
    assert len(set(passed)) == 5 and "FLIGHT PATH  " + " > ".join(f"{name} (tower)" for name in passed) in notes
    assert ["right" if "facing right" in s else "left" if "facing left" in s else "presents" for s in stills] == ["right", "left", "presents", "right", "left"]


def test_the_model_picks_the_stops_and_is_told_them_in_the_second_question():
    asked = []

    def model(_system, prompt, _seed):
        asked.append(prompt)
        offered = re.findall(r"^- (Sight \w) \(", prompt, re.M)
        return json.dumps({"known_for": "x", "idea": "The sleigh follows the last tram of the evening from sight to sight", **{f"stop_{n}": name for n, name in enumerate(offered[:4] + ["Atlantis Tower"], 1)}}) \
            if '"stop_1"' in prompt else "{}"

    _told, _music, notes = director.direct(_story(), model, 2)
    assert '"stop_5" must be a name from the list' in asked[1] and '"stop_1"' not in asked[1]
    assert "The idea of this flight: The sleigh follows the last tram" in asked[2] and asked[2].count(". At: Sight ") == 5
    assert "Atlantis" not in notes and "flight path: partly the language model" in notes and "IDEA  The sleigh follows" in notes


def test_far_sights_are_for_wishes_and_for_places_with_few_others(wikipedia, monkeypatch):
    far = _page(1, "Bel\u00e9m Tower", "Fortified tower in Lisbon, Portugal", -6000, -4000)
    monkeypatch.setattr(sys.modules[__name__], "PAGES", [*PAGES, far])
    found = sights.around(PARIS, None)[0]
    assert [s["name"] for s in found if s["far"]] == ["Belem Tower"] == [found[-1]["name"]] and len(found) == 9
    assert not any("Belem Tower" in [s["name"] for s in sights.offer(found, seed, 3)] for seed in range(20))
    assert all("Belem Tower" in [s["name"] for s in sights.offer(found, seed, 3, "past the Bel\u00e9m tower")] for seed in range(20))
    assert "Belem Tower" in [s["name"] for s in sights.offer(found[-3:], 1, 3)], "a small town is glad of it"


def test_the_same_sight_in_other_words_is_one_stop():
    def model(_system, prompt, _seed):
        one = re.search(r"^- (Sight \w) \(", prompt, re.M)
        return json.dumps({"stop_1": one.group(1), "stop_2": f"The {one.group(1)}", "stop_3": f"{one.group(1)} (tower)"}) if one else "{}"

    path = director.direct(_story(3), model, 2)[2].split("FLIGHT PATH  ")[1].splitlines()[0].split(" > ")
    assert len(set(path)) == 3


def test_around_1900_no_sights_of_today_are_named():
    from flight_deck import contracts

    bundle = _bundle("Oslo", mode=contracts.SANTA_OLD)
    assert imagine.brief(bundle, None, EVE, AROUND)["flight"] == []


# ---------------- somebody's own ideas ----------------
def test_wishes_reach_both_questions_and_win_over_red_and_local():
    asked, wish = [], "Santa in a blue suit,\n reggae music, and fly past Moulin Bleu"
    story = _story(3)
    costume = "a bright blue suit with silver buttons, a wide belt and tall boots"
    answer = {"idea": "The sleigh dances from roof to roof to the music of the street", "stop_1": "Moulin Bleu", "stop_2": "Atlantis", "costume": costume, "music": "Warm reggae with offbeat guitar, round bass and organ in the night"}

    def model(_system, prompt, _seed):
        asked.append(prompt)
        return json.dumps(answer)

    told, music, notes = director.direct(story, model, 1, wish)
    assert all("WISHES of the person" in q and "Santa in a blue suit, reggae music" in q for q in asked)
    assert "blue suit with silver buttons" in _stills(told)[0] and music.startswith("Warm reggae") and "Moulin Bleu" in notes and "Atlantis" not in notes and "YOUR IDEAS  Santa in a blue suit" in notes
    plain = director.notes_for(story, 1)
    assert "red and white is missing" in director._costume_wrong(costume, plain) and "WISHES" not in director.question(plain, director._asked(plain))


def test_the_costume_reads_well_however_it_is_put():
    notes = director.notes_for(_story(3), 1, "a green suit")
    for said in ("Santa wears a green felt suit with a wide belt and boots", "A green felt suit with a wide belt and boots", "wearing a green felt suit with a wide belt and boots", "a green felt suit with a wide belt and boots"):
        answer = {"costume": said}
        assert director.problems(answer, notes, {"costume": ""}) == {} and answer["costume"] == "a green felt suit with a wide belt and boots"


def test_wishes_do_not_switch_off_the_rules():
    notes = director.notes_for(_story(3), 1, "a photo of a snowstorm with a bottle of rum")
    assert "photo" in director._wrong("style", "a photo of the town in bright colours", notes) and "family" in director._wrong("present_1", "a bottle of rum", notes)
    assert "snow" in director._wrong("scene_1_place", "A heavy snowstorm hides the harbour and the old roofs", notes)


def test_wishes_without_a_model_are_answered():
    assert "YOUR IDEAS were not used: they need a language model" in director.direct(_story(3), None, 1, "a paper look")[2]
    assert "YOUR IDEAS" not in director.direct(_story(3), None, 1, "  \n ")[2]


def test_a_very_long_wish_is_cut():
    assert len(director.notes_for(_story(1), 1, "word " * 900)["wishes"]) == director.MOST_WISHES


def test_a_wish_comes_first_in_every_field_it_can_be_about():
    asked, plain = (director._asked(director.notes_for(_story(3), 1, wish)) for wish in ("Santa in green", ""))
    first = {name for name, what in asked.items() if what.startswith("what the WISHES say about")}
    assert first == {"style", "costume", "present_1", "present_2", "present_3", "scene_1_place", "scene_2_place", "scene_3_place", "music"} and set(asked) == set(plain)
    assert not any("WISHES" in what for what in plain.values())


@pytest.mark.parametrize("text", ["The leaves rustle, then the camera pans right slowly", "Snow sparkles while the camera slowly drifts left"])
def test_the_camera_never_moves_against_the_flight(text):
    told = director.notes_for(_story(3), 1)["told"]
    assert "direction" in director.scene_wrong("motion", text, told)


def test_a_sight_that_somebody_asks_for_is_always_on_the_path():
    known = [{"name": f"Known {n} Tower", "kind": "tower", "east": 300 * n, "north": 100 * (n % 3)} for n in range(30)]
    flatiron = {"name": "Flatiron Building", "kind": "office building", "east": 900, "north": 2500}
    everything = [*known, flatiron]
    assert flatiron not in sights.offer(everything, 1, 3), "it is not one of the best known"
    for wish in ("fly past the Flatiron Building please", "over the Flatiron, in blue"):
        assert sights.wished(everything, wish) == [flatiron] and flatiron in sights.offer(everything, 1, 3, wish)
        story = _story(3)
        for shot in story["shots"]:
            shot["ai"]["flight"] = everything
        for model in (None, lambda _s, q, _n: json.dumps({f"stop_{n}": name for n, name in enumerate(re.findall(r"^- (Known \d+ Tower) \(", q, re.M)[:3], 1)})):
            assert "Flatiron Building" in director.direct(story, model, 1, wish)[2].split("FLIGHT PATH")[1].splitlines()[0]
    assert sights.wished(everything, "a tower of light") == []


def _seen(*names: str) -> list[dict]:
    return [{"name": name, "kind": name.split()[-1].lower(), "east": 700 * n, "north": 500 * (n % 2)} for n, name in enumerate(names)]


@pytest.mark.parametrize("wish, meant", [
    ("make London look like old paper", []), ("MAKE LONDON GREEN", []), ("fly over London at night", []), ("a green suit for Santa", []), ("past the green roofs", []), ("the old town in blue", []),
    ("past the shard, then home", ["Shard Tower"]), ("FLY PAST THE SHARD", ["Shard Tower"]), ("around the Shard in the rain", ["Shard Tower"]), ("a stop at Green Park", ["Green Park"]),
    ("I want to see Hyde Park and london bridge", ["London Bridge", "Hyde Park"]),
])
def test_only_what_is_meant_as_a_place_is_a_wish_for_one(wish, meant):
    town = _seen("London Bridge", "London Museum", "Green Park", "Shard Tower", "Old Town Square", "Hyde Park")
    assert [s["name"] for s in sights.wished(town, wish, "London")] == meant


@pytest.mark.parametrize("name, wish, fine", [
    ("reggae music", "old blue and white tiles, reggae music", False), ("Santa", "Santa in a green suit", False), ("Reggae music", "Reggae music and gold", False), ("gold", "white tiles with gold", False),
    ("Moulin Bleu", "fly past moulin bleu", True), ("Moulin Bleu", "show the Moulin Bleu at night", True), ("Moul\u00edn Azul", "over the Moul\u00edn Azul", True), ("the crooked bridge", "the crooked bridge in the fog", True),
    ("Sex Museum", "fly past the Sex Museum", False), ("Moulin Bleu", "a blue mill", False),
])
def test_words_of_a_wish_are_a_stop_only_when_they_are_a_place(name, wish, fine):
    notes = director.notes_for(_story(3), 1, wish)
    assert bool(director._found(name, notes)) is fine
    assert director._found("The Rum Tower", director.notes_for(_story(3), 1, "past the Rum Tower")) is None


@pytest.mark.parametrize("told, words", [
    ({"light": "night", "condition": "clear sky", "covered": False, "setting": geo.TOWN}, "lamps, windows and the stars."), ({"light": "night", "condition": "overcast", "covered": True, "setting": geo.TOWN}, "from lamps and windows."),
    ({"light": "night", "condition": "clear sky", "covered": False, "setting": geo.WATER}, "a few lanterns and the stars."), ({"light": "night", "condition": "light rain", "covered": True, "setting": geo.WATER}, "from a few lanterns."),
    ({"light": "bright daylight", "condition": "clear sky", "covered": False, "setting": geo.TOWN}, ""),
])
def test_the_night_is_said_again_at_the_end_of_a_picture(told, words):
    said = director.night_of(dict(told, snow_cm=0))
    assert said.endswith(words) and bool(said) is bool(words) and ("stars" in said) is ("stars" in words)
    assert all("It is deep night" in still[-130:] for still in _stills(director.direct(_story(3), None, 1)[0]))


def test_the_exact_name_wins_over_a_longer_one():
    notes = dict(director.notes_for(_story(3), 1), sights=_seen("Place de l'Hotel de Ville", "Hotel de Ville"))
    assert director._found("Hotel de Ville", notes)["name"] == "Hotel de Ville"


@pytest.mark.parametrize("name, text", [
    ("Santa Croce", "The white marble front of Santa Croce shines under warm lamps beside the wide square"), ("Sunset Boulevard", "Neon signs glow along Sunset Boulevard between tall palms"),
    ("Basilica of Santa Croce", "The marble front of Santa Croce shines beside the wide square"), ("Museum of Photography", "The Museum of Photography has a plain grey front with lit windows"),
])
def test_the_name_of_a_sight_may_hold_any_word(name, text):
    notes = dict(director.notes_for(_story(3), 1), path=_seen(name))
    assert director._wrong("scene_1_place", text, notes) is None
    assert "Santa" in director._wrong("scene_1_place", f"{text}, where Santa waves", notes)
    assert "sunset" in director._wrong("scene_1_place", f"{text} at sunset", notes)


def _plain_story(place: str, **more) -> dict:
    return dict(_story(3, place), bundle=_bundle(place, condition="clear sky", cloud_pct=5, **more))


@pytest.mark.parametrize("place, wish, dressed", [
    ("Moscow, RU", "Ded Moroz in a long green velvet coat", True), ("Moscow, RU", "fly past the old harbour", False), ("Vienna, AT", "a green velvet coat", False), ("Athens, GR", "", False),
    ("Reykjavik, IS", "all of them in green coats", True),
])
def test_a_wish_for_clothes_reaches_those_with_clothes_of_their_own(place, wish, dressed):
    story, coat = _plain_story(place), "a long green velvet coat with brass buttons and a tall felt hat"
    asked = []

    def model(_system, prompt, _seed):
        asked.append(prompt)
        return json.dumps({"costume": coat})

    notes = director.notes_for(story, 1, wish)
    assert notes["own_dress"]
    told, _music, report = director.direct(story, model, 1, wish)
    assert any(coat in still for still in _stills(told)) is dressed and (f"COSTUME  {coat}" in report) is dressed
    assert any('"costume":' in q for q in asked) is dressed
    assert ("nobody is there to dress" in report) is (place == "Vienna, AT")
    silent = _stills(director.direct(story, lambda *_a: "{}", 1, wish)[0])
    assert notes["travels"].split(",")[0] in silent[0] and not any(word in silent[0] for word in ("<clothes>", "wearing ,", "red suit")), "without an answer the clothes stay as they are"


def test_everybody_who_can_be_seen_can_be_dressed():
    for _country, santa_plan in _everyone():
        words = imagine.traveller_in_words(santa_plan, "a green coat")
        assert "wearing a green coat" in words or santa_plan["team"] in ("bell", "camel"), santa_plan["who"]
        assert " robe" not in words and " cape" not in words
