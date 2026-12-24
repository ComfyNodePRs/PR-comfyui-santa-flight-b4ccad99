"""Santa's local clothes: every area has a complete entry, and only Santa himself changes."""
import re

import pytest
from flight_deck import area, costumes, imagine, santa, sleigh
from flight_deck.contracts import SANTA_NOW, SANTA_OLD

PLACES = {"PE": (-13.5, -72.0), "JP": (35.0, 135.8), "TZ": (-6.16, 39.2), "MX": (19.4, -99.1), "RU": (55.7, 37.6), "US": (41.9, -87.6), "FR": (48.9, 2.3)}


def _plan(country, mode=SANTA_NOW, now=1798160400.0):
    lat, lon = PLACES[country]
    return santa.plan({"location": {"name": "Here", "country": country, "admin1": "", "lat": lat, "lon": lon, "timezone": "UTC"}, "lanes": {}}, mode, now, use_map=False)


def test_every_entry_can_be_drawn_and_told():
    for key, look in costumes.wardrobe().items():
        assert {"clothes", "hat_words", "hat", "hat_colour"} <= set(look), key
        assert look["hat"] in {*sleigh.LOCAL_HATS, "pompom", "fur", "hood", "felt", "straw"}, key
        assert set(look) - {"clothes", "hat_words", "hat", "hat_colour"} <= set(costumes.OVER), key
        words = f"{look['clothes']} {look['hat_words']}"
        assert "red" in words and "white" in words + str(look), f"{key}: Santa has to stay in red and white"
        assert not re.search(r"\b(?:priest|holy|sacred|warrior|feather)\b", words) or "hat with a feather" in words, key


@pytest.mark.parametrize("kind", [*sleigh.LOCAL_HATS])
def test_every_local_hat_is_a_solid_shape(kind):
    mesh = sleigh.join(sleigh.LOCAL_HATS[kind]((190, 28, 34), 0.9, sleigh.WHITE, 10))
    assert len(mesh.faces) > 40 and abs(mesh.points).max() < 2.5


def test_the_most_local_area_wins():
    assert area.code("PE", -12.05, -77.05) == "PE:COAST" and area.code("PE", -13.5, -72.0) == "PE"
    assert costumes.of("TZ", -6.16, 39.2)["hat"] == "cap" and "kanzu" in costumes.of("TZ", -6.16, 39.2)["clothes"]
    assert costumes.of("XX", 0, 0) == {}


def test_santa_dresses_like_the_place():
    look = _plan("PE")["look"]
    assert look["poncho"] and look["hat"] == "chullo"
    words = imagine.traveller_in_words(_plan("PE"))
    assert "Santa Claus" in words and "alpaca poncho" in words and "white beard" in words and "reindeer" in words
    assert sleigh.build("nine reindeer", look, 0.2).points.shape[1] == 3


def test_others_keep_their_own_dress():
    assert "clothes" not in _plan("RU")["look"] and _plan("RU")["who"] == "Ded Moroz"
    assert "clothes" not in _plan("PE", SANTA_OLD)["look"], "around 1900 is told from what is known"
    assert "clothes" not in _plan("US")["look"], "the red suit is the local dress there"


def test_the_director_is_told_what_he_wears():
    from datetime import datetime, timezone

    from flight_deck import contracts, director, geo

    now = datetime(2026, 12, 24, 18, tzinfo=timezone.utc).timestamp()
    bundle = {"run_id": "", "location": geo.locate("Sydney, AU", allow_online=False), "credits": [], "created_at": now,
              "lanes": {"weather": {"status": "live", "data": {"temp_c": 28.0, "condition": "clear sky", "wind_kmh": 5, "wind_dir_deg": 90, "cloud_pct": 0}}}}
    bundle["santa"] = santa.plan(bundle, contracts.SANTA_NOW, now, use_map=False)
    assert bundle["santa"]["look"]["hat"] == "brim"
    told = director.notes_for({"bundle": bundle, "shots": []}, 1)
    assert "bush shirt" in told["clothes"] and "straw" not in told["hat"] and not told["own_dress"]
