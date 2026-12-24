"""Draws the pack's icon with the pack's own sleigh: python scripts/build_icon.py"""
import math
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flight_deck import flight, santa, sleigh  # noqa: E402
from flight_deck.visitor import FlatLens  # noqa: E402

SIZE = 1200


def night() -> Image.Image:
    """Dark blue sky with a big moon, stars, and snowy roofs with lit windows."""
    rows = np.linspace(0, 1, SIZE)[:, None, None]
    sky = (1 - rows) * np.array([10, 16, 48.0]) + rows * np.array([44, 66, 128.0])
    img = Image.fromarray(np.broadcast_to(sky, (SIZE, SIZE, 3)).astype(np.uint8))
    dice = random.Random(24)  # noqa: S311 -- drawing
    d = ImageDraw.Draw(img)
    for _ in range(90):
        x, y, r = dice.uniform(0, SIZE), dice.uniform(0, SIZE * 0.7), dice.choice((2, 2, 3, 4))
        d.ellipse([x - r, y - r, x + r, y + r], fill=(226, 232, 250))
    flight.add_light(img, 600, 520, 700, (255, 226, 160), 0.55)
    d = ImageDraw.Draw(img)
    d.ellipse([210, 130, 990, 910], fill=(253, 238, 198))
    for x, y, r in ((420, 330, 70), (760, 300, 46), (820, 640, 84), (380, 690, 54), (600, 800, 40)):
        d.ellipse([x - r, y - r, x + r, y + r], fill=(243, 223, 176))
    return img


def roofs(img: Image.Image) -> None:
    d = ImageDraw.Draw(img)
    for x, wide, top, wall in ((-40, 330, 930, 1010), (270, 250, 985, 1050), (760, 270, 975, 1045), (980, 330, 915, 1000), (480, 330, 945, 1030)):
        d.rectangle([x + 18, wall, x + wide - 18, SIZE], fill=(30, 32, 58))
        d.polygon([(x, wall), (x + wide / 2, top), (x + wide, wall)], fill=(238, 244, 252))
        d.polygon([(x + 34, wall + 6), (x + wide / 2, top + 26), (x + wide - 34, wall + 6)], fill=(30, 32, 58))
        for k in (0.3, 0.7):
            at = x + wide * k
            d.rectangle([at - 24, wall + 40, at + 24, wall + 100], fill=(255, 205, 104))


def sleigh_team(img: Image.Image) -> None:
    look = santa._SANTA
    lens = FlatLens(SIZE, SIZE)
    mesh = sleigh.build("two reindeer", look, 0.12)
    long = float(np.ptp(mesh.points[:, 0]))
    away = lens.f * long / (SIZE * 0.86)
    mesh = sleigh.moved(mesh, (0.12, away, -0.45), turn=0.24, pitch=0.17)
    light = sleigh.Light((0.62, 0.62, 0.72), (0.62, 0.60, 0.58), (-0.35, -0.30, 0.82), 1.0)
    made = sleigh.paint(mesh, lens.eye, lens.basis, lens.f, (lens.cx, lens.cy), img.size, light, lamp=None, fine=1.5, ink=1.0)
    layer = Image.new("RGBA", img.size)
    layer.paste(made[0], made[1:], made[0])
    halo = Image.new("RGBA", img.size, (18, 20, 48, 0))
    halo.putalpha(layer.getchannel("A").filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(5)).point(lambda a: a * 6 // 10))
    img.paste(halo, (0, 0), halo)
    img.paste(layer, (0, 0), layer)
    dice = random.Random(7)  # noqa: S311 -- drawing
    for k in range(60):
        u = dice.random()
        x, y = 560 - 540 * u, 690 + 190 * u + dice.gauss(0, 34)
        flight.add_light(img, x, y, dice.uniform(8, 26), (255, 226, 150), (1 - u * 0.7) * (0.6 + 0.4 * math.sin(k)))


if __name__ == "__main__":
    picture = night()
    roofs(picture)
    sleigh_team(picture)
    (ROOT / "assets").mkdir(exist_ok=True)
    picture.resize((400, 400), Image.LANCZOS).save(ROOT / "assets" / "icon_400.png", optimize=True)
