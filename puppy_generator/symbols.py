"""Two-color symbol textures drawn with Pillow. One generator for the forehead badge and the tag face,
so both locations can show an identical symbol.

Symbol spec: complexity level (1 circle, 2 star, 3 emblem, 4 letter) or a name:
circle, star, emblem, diamond, triangle, hexagon, letter:<X>.
"""
import math
from PIL import Image, ImageDraw, ImageFont

LEVELS = {1: "circle", 2: "star", 3: "emblem"}


def resolve(spec, letter=None):
    """Normalize a spec (int level or name) to a symbol name."""
    if isinstance(spec, int):
        if spec == 4:
            return "letter:" + (letter or "A")
        return LEVELS[spec]
    if spec == "letter":
        return "letter:" + (letter or "A")
    return spec


def _poly(c, R, n, rot=-90.0, inner=None):
    pts = []
    for i in range(n * (2 if inner else 1)):
        r = R if (not inner or i % 2 == 0) else R * inner
        a = math.radians(rot + i * (360.0 / (n * (2 if inner else 1))))
        pts.append((c + r * math.cos(a), c + r * math.sin(a)))
    return pts


def make_symbol(spec, path, fg="#FFFFFF", bg="#243447", letter=None, size=256):
    name = resolve(spec, letter)
    S = 4
    W = size * S
    c = W / 2
    R = W * 0.36
    img = Image.new("RGB", (W, W), bg)
    d = ImageDraw.Draw(img)
    if name == "circle":
        d.ellipse([c - R, c - R, c + R, c + R], fill=fg)
    elif name == "star":
        d.polygon(_poly(c, R * 1.1, 5, inner=0.42), fill=fg)
    elif name == "diamond":
        d.polygon([(c, c - R), (c + R * 0.75, c), (c, c + R), (c - R * 0.75, c)], fill=fg)
    elif name == "triangle":
        d.polygon(_poly(c, R * 1.1, 3), fill=fg)
    elif name == "hexagon":
        d.polygon(_poly(c, R, 6, rot=0), fill=fg)
    elif name == "emblem":  # 3 elements: ring, triangle, center dot
        d.ellipse([c - R * 1.1, c - R * 1.1, c + R * 1.1, c + R * 1.1], outline=fg, width=int(W * 0.05))
        d.polygon(_poly(c, R * 0.75, 3), fill=fg)
        dot = R * 0.2
        d.ellipse([c - dot, c - dot * 0.5 + R * 0.05, c + dot, c + dot * 1.5 + R * 0.05], fill=bg)
    elif name.startswith("letter:"):
        font = ImageFont.load_default(size=int(W * 0.62))
        d.text((c, c), name.split(":", 1)[1], font=font, fill=fg, anchor="mm")
    else:
        raise ValueError(f"unknown symbol '{name}'")
    img.resize((size, size), Image.LANCZOS).save(path)
    return name
