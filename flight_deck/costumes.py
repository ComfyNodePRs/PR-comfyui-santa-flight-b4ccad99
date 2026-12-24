"""What Santa puts on in each part of the world: festive local clothes in red and white.

Only Santa Claus himself changes clothes. Gift-bringers with a dress of their own, such as
Ded Moroz or Sinterklaas, keep it (see flight_deck.santa).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from . import area

COLOURS = {"red": (190, 28, 34), "white": (244, 244, 240), "cream": (222, 206, 180), "straw": (224, 196, 128), "gold": (226, 180, 70), "yellow": (240, 204, 90),
           "black": (38, 36, 42), "brown": (122, 84, 56), "grey": (128, 126, 128), "green": (46, 104, 66), "pink": (226, 150, 150)}
#: What can be drawn over the coat.
OVER = ("poncho", "cape", "sash", "lei")


@lru_cache(maxsize=1)
def wardrobe() -> dict[str, dict]:
    """Area -> clothes and hat in words, and how the figure is drawn in them."""
    out = {}
    for row in (Path(__file__).parent / "costumes.txt").read_text(encoding="utf-8").splitlines():
        if not row.strip() or row.startswith("#"):
            continue
        areas, clothes, hat, drawn, over = (part.strip() for part in row.split("|"))
        kind, colour = drawn.split()
        look = {"clothes": clothes, "hat_words": hat, "hat": kind, "hat_colour": COLOURS[colour]}
        if over:
            what, colour = over.split()
            look[what] = COLOURS[colour]
        for one in areas.split():
            out[one] = look
    return out


def of(country: str, lat: float, lon: float) -> dict:
    """The local clothes for a spot, as an addition to a look, or {} where the red suit is the local one."""
    key = area.code(country, lat, lon)
    return wardrobe().get(key) or (wardrobe().get(country) or {})
