"""The preset figures: 20 standard and 5 Christmas outlines.

Most figures are composed from simple pieces (ellipses, polygons, smooth curves and thick strokes)
painted on a mask; the mask's border is then taken as the outline. Separate pieces and holes are
joined into one closed path by short out-and-back bridges (see outline.join_contours). The star,
heart and infinity sign are exact curves. Denmark comes from Natural Earth (public domain).
Text figures are rendered with a handwriting font installed on the computer.

All design coordinates run 0..100, x to the right and y downwards (like an image).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from outline import mask_to_outline

SIZE = 1000
S = SIZE / 100.0
DATA = Path(__file__).parent / "data"


# --------------------------------------------------------------------------- drawing helpers
def spline(pts, closed: bool = True, per_seg: int = 24) -> np.ndarray:
    """Catmull-Rom spline through the points (a smooth curve that passes through every point)."""
    p = np.asarray(pts, dtype=float)
    if closed:
        ext = np.vstack([p[-1], p, p[0], p[1]])
        segs = len(p)
    else:
        ext = np.vstack([p[0], p, p[-1]])
        segs = len(p) - 1
    t = np.linspace(0, 1, per_seg, endpoint=False)[:, None]
    out = []
    for i in range(segs):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        out.append(
            0.5
            * (
                2 * p1
                + (-p0 + p2) * t
                + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2
                + (-p0 + 3 * p1 - 3 * p2 + p3) * t**3
            )
        )
    if not closed:
        out.append(p[-1:])
    return np.vstack(out)


def mirror(pts) -> list[tuple[float, float]]:
    """Right half (top to bottom) -> full symmetric outline about x = 50."""
    right = [tuple(p) for p in pts]
    left = [(100 - x, y) for x, y in reversed(right)]
    return right + left


class Canvas:
    def __init__(self):
        self.m = np.zeros((SIZE, SIZE), np.uint8)

    @staticmethod
    def _px(pts) -> np.ndarray:
        return (np.asarray(pts, float) * S).round().astype(np.int32).reshape(-1, 1, 2)

    def poly(self, pts, value: int = 255):
        cv2.fillPoly(self.m, [self._px(pts)], value, cv2.LINE_AA)
        return self

    def curve(self, pts, value: int = 255):
        return self.poly(spline(pts), value)

    def ellipse(self, cx, cy, rx, ry, angle: float = 0, value: int = 255):
        cv2.ellipse(self.m, (round(cx * S), round(cy * S)), (round(rx * S), round(ry * S)),
                    angle, 0, 360, value, -1, cv2.LINE_AA)
        return self

    def circle(self, cx, cy, r, value: int = 255):
        return self.ellipse(cx, cy, r, r, 0, value)

    def stroke(self, pts, width: float, smooth: bool = True, value: int = 255):
        p = spline(pts, closed=False) if smooth and len(pts) > 2 else np.asarray(pts, float)
        w = max(int(round(width * S)), 1)
        cv2.polylines(self.m, [self._px(p)], False, value, w, cv2.LINE_AA)
        for x, y in (p[0], p[-1]):  # round caps
            cv2.circle(self.m, (round(x * S), round(y * S)), w // 2, value, -1, cv2.LINE_AA)
        return self

    def ring(self, cx, cy, rx, ry, width: float, angle: float = 0, value: int = 255):
        cv2.ellipse(self.m, (round(cx * S), round(cy * S)), (round(rx * S), round(ry * S)),
                    angle, 0, 360, value, max(int(round(width * S)), 1), cv2.LINE_AA)
        return self

    def rect(self, x0, y0, x1, y1, value: int = 255):
        return self.poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], value)

    def outline(self, holes: bool = False, min_area_frac: float = 0.0005) -> np.ndarray:
        _, m = cv2.threshold(self.m, 127, 255, cv2.THRESH_BINARY)
        return mask_to_outline(m, holes=holes, min_area_frac=min_area_frac)


def star_polygon(cx, cy, r_out, r_in, points=5, rot=-90):
    a = np.radians(rot) + np.arange(2 * points) * np.pi / points
    r = np.where(np.arange(2 * points) % 2 == 0, r_out, r_in)
    return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])


def _flip(pts: np.ndarray) -> np.ndarray:
    """Design coordinates (y down) -> outline coordinates (y up)."""
    return np.column_stack([pts[:, 0], -pts[:, 1]])


# --------------------------------------------------------------------------- text
_FONTS = [
    "segoesc.ttf", "segoescb.ttf", "LHANDW.TTF", "BRUSHSCI.TTF", "Inkfree.ttf",
    "DejaVuSans-Bold.ttf", "arialbd.ttf", "arial.ttf",
]


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in _FONTS:
        for path in (name, str(Path("C:/Windows/Fonts") / name)):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default(size)


def text_outline(lines: list[str]) -> np.ndarray:
    font = _font(220)
    img = Image.new("L", (3000, 600 * len(lines)), 0)
    draw = ImageDraw.Draw(img)
    y = 40
    widths = [draw.textbbox((0, 0), t, font=font)[2] for t in lines]
    for t, w in zip(lines, widths):
        draw.text(((max(widths) - w) / 2 + 40, y), t, fill=255, font=font)
        y += 290
    mask = np.array(img)
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))  # thicken thin script strokes a little
    return mask_to_outline(mask, holes=True, min_area_frac=0.00002)


# --------------------------------------------------------------------------- standard figures
def star():
    return _flip(star_polygon(50, 52, 48, 19))


def heart():
    t = np.linspace(0, 2 * np.pi, 600, endpoint=False)
    x = 16 * np.sin(t) ** 3
    y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
    return np.column_stack([x, y])


def country(file: str) -> np.ndarray:
    """Islands of a country (lon/lat rings) drawn in a sinusoidal (equal-area) projection
    centred on the country, so far-north Greenland keeps its true proportions."""
    d = json.loads((DATA / file).read_text())
    rings = [np.asarray(r, float) for r in d["rings"].values()]
    allp = np.vstack(rings)
    lon_c = (allp[:, 0].min() + allp[:, 0].max()) / 2
    proj = [np.column_stack([(r[:, 0] - lon_c) * np.cos(np.radians(r[:, 1])), r[:, 1]]) for r in rings]
    allq = np.vstack(proj)
    lo, hi = allq.min(axis=0), allq.max(axis=0)
    span = (hi - lo).max()
    c = Canvas()
    for q in proj:
        x = 50 + 90 * (q[:, 0] - (lo[0] + hi[0]) / 2) / span
        y = 50 - 90 * (q[:, 1] - (lo[1] + hi[1]) / 2) / span
        c.poly(np.column_stack([x, y]))
    return c.outline()


def denmark():
    return country("denmark.json")


def greenland():
    return country("greenland.json")


def faroe_islands():
    return country("faroe_islands.json")


def kiwi():
    c = Canvas()
    c.ellipse(60, 50, 29, 21, -8)  # body
    c.ellipse(31, 40, 10, 9)  # head
    c.curve([(30, 31), (45, 30), (52, 36), (50, 56), (38, 50), (28, 48)])  # neck
    c.stroke([(23, 43), (16, 51), (10, 60), (6, 70)], 2.6)  # long beak
    for top, foot, toes in (
        ((52, 66), (50, 85), [(42, 88), (57, 89)]),
        ((66, 66), (68, 85), [(60, 89), (75, 88)]),
    ):
        c.stroke([top, foot], 3.0, smooth=False)
        for t in toes:
            c.stroke([foot, t], 1.8, smooth=False)
    return c.outline()


def treble_clef():
    c = Canvas()
    c.stroke(
        [(53, 64), (48, 66), (44, 61), (48, 55), (56, 55), (61, 62), (58, 71), (48, 74),
         (38, 68), (36, 57), (42, 46), (54, 36), (60, 26), (60, 15), (56, 8), (51, 12),
         (48, 22), (48, 40), (50, 60), (52, 78), (52, 87), (48, 93), (42, 92)],
        4.2,
    )
    c.circle(42, 88, 4.5)
    return c.outline(holes=True)


def cat():
    c = Canvas()
    c.ellipse(50, 68, 20, 22)  # body
    c.circle(46, 33, 13)  # head
    c.poly([(35, 28), (34, 10), (45, 22)])  # ears
    c.poly([(47, 21), (58, 10), (58, 28)])
    c.curve([(38, 42), (54, 42), (60, 52), (40, 54)])  # neck
    c.stroke([(66, 86), (80, 88), (88, 78), (86, 64), (90, 56)], 5)  # tail
    c.ellipse(43, 89, 7, 3.5).ellipse(57, 89, 7, 3.5)  # paws
    return c.outline()


def butterfly():
    c = Canvas()
    for sx in (1, -1):
        def X(x):
            return 50 + sx * (x - 50)
        c.ellipse(X(33), 36, 21, 16, -30 * sx)  # fore wing
        c.ellipse(X(39), 62, 14, 11, 35 * sx)  # hind wing
        c.curve([(X(48), 30), (X(40), 44), (X(42), 56), (X(48), 70)])  # wing roots
        c.stroke([(X(49), 26), (X(45), 16), (X(40), 9)], 1.2)  # antenna
        c.circle(X(40), 9, 2)
    c.ellipse(50, 50, 3.2, 22)  # body
    c.circle(50, 27, 4)
    return c.outline()


def dolphin():
    c = Canvas()
    c.curve([
        (94, 41), (87, 37), (82, 31), (73, 28), (62, 27), (55, 15), (50, 19), (48, 28),
        (37, 33), (27, 39), (18, 46), (10, 39), (4, 39), (10, 49), (3, 58), (9, 59),
        (19, 54), (32, 53), (48, 50), (52, 61), (58, 59), (63, 49), (75, 47), (86, 44),
    ])
    return c.outline()


def pi_symbol():
    c = Canvas()
    c.stroke([(18, 32), (40, 26), (66, 26), (84, 24)], 8)
    c.stroke([(38, 28), (37, 50), (33, 66), (26, 78)], 8)
    c.stroke([(64, 28), (63, 52), (65, 68), (71, 77), (79, 73)], 8)
    return c.outline()


def infinity():
    t = np.linspace(0, 2 * np.pi, 800, endpoint=False)
    d = 1 + np.sin(t) ** 2
    return np.column_stack([np.cos(t) / d, np.sin(t) * np.cos(t) / d])


def hello():
    return text_outline(["Hello"])


def eiffel_tower():
    right = [
        (50.0, 2), (51, 2), (51, 9), (53, 11), (53, 15), (54.5, 15), (56, 32), (59, 44),
        (62, 45), (62, 48), (60.5, 48), (64.5, 61), (69, 62), (69, 66), (67.5, 66),
        (73, 80), (80, 92), (87, 97), (87, 98), (72, 98), (68, 93), (63, 87), (57, 83.5),
        (50.0, 82.5),
    ]
    c = Canvas()
    c.poly(right + [(100 - x, y) for x, y in reversed(right)])
    return c.outline()


def little_mermaid():
    """The Copenhagen statue in profile: seated on a boulder, head bowed towards the water,
    legs folded to the side and ending in a fin, one arm propped on the rock behind her."""
    c = Canvas()
    c.curve([(6, 97), (8, 87), (16, 79), (30, 75), (48, 74), (64, 75), (80, 79), (91, 87),
             (94, 97)])  # boulder
    c.ellipse(51, 16, 5.2, 6.4, -30)  # head, bowed forward
    c.circle(46.5, 11.5, 2.6)  # hair knot
    c.curve([(52, 20), (55.5, 23.5), (54, 25), (51, 23)])  # chin and face, looking down
    c.stroke([(48.5, 20), (47.5, 27)], 4.4, smooth=False)  # neck
    c.curve([(40, 28.5), (47, 26.5), (53, 28.5), (55.5, 34), (55, 39), (51.5, 44),
             (50.5, 50), (53, 57), (55, 64), (46, 72), (39, 70), (37.5, 60), (39.5, 50),
             (38.5, 40)])  # torso, slim waist
    c.stroke([(52, 30), (55.5, 39), (59, 47), (63.5, 53)], 3.2)  # front arm to the knee
    c.ellipse(64.5, 54, 2.6, 1.8, 30)  # hand
    c.poly([(53, 30), (55.5, 36), (58.5, 45), (63, 52), (56, 57), (51.5, 48)])  # arm against chest
    c.curve([(44, 60), (56, 56), (68, 54.5), (74.5, 57.5), (74, 64), (64, 68), (52, 74),
             (42, 75.5)])  # thighs, knees forward
    c.stroke([(71, 60), (78, 66), (84, 71)], 5.2)  # shins down to the ankles
    c.poly([(62, 66), (73, 59), (85, 70), (80, 75.5), (64, 76)])  # lower legs resting on the rock
    c.poly([(83, 67.5), (93, 61), (90, 70.5), (96, 77), (84, 75)])  # tail fin
    c.rect(38, 70, 72, 77)  # seated on the rock (overlaps the boulder top)
    c.stroke([(40, 31), (33, 45), (29, 58), (27, 74)], 3.2)  # arm propped on the rock
    c.ellipse(27, 75.5, 3.6, 2)  # hand on the rock
    return c.outline(holes=True, min_area_frac=0.004)  # keep only the gap behind the arm


def maple_leaf():
    right = [
        (50, 4), (56, 17), (63, 13), (60, 33), (71, 22), (73, 29), (85, 26), (81, 39),
        (87, 42), (70, 55), (73, 61), (55, 59), (52, 75), (51, 93),
    ]
    c = Canvas()
    c.poly(mirror(right))
    return c.outline()


def rabbit():
    c = Canvas()
    c.ellipse(58, 68, 24, 19)  # body
    c.ellipse(33, 44, 12, 10, -15)  # head
    c.ellipse(40, 55, 10, 11)  # neck
    c.ellipse(42, 20, 4.5, 16, 18)  # ears
    c.ellipse(50, 23, 4.5, 15, 35)
    c.circle(83, 61, 6)  # tail
    c.ellipse(36, 84, 8, 4)  # front paw
    c.ellipse(62, 86, 17, 4.5)  # hind foot
    return c.outline()


def elephant():
    c = Canvas()
    c.ellipse(60, 48, 28, 20)  # body
    c.circle(29, 40, 14)  # head
    c.ellipse(40, 40, 11, 15)  # ear
    c.stroke([(19, 44), (13, 56), (12, 70), (15, 80), (21, 82)], 7)  # trunk
    c.stroke([(23, 53), (27, 60), (33, 62)], 3)  # tusk
    c.rect(34, 55, 44, 92).rect(46, 58, 54, 90)  # front legs
    c.rect(68, 58, 77, 92).rect(79, 55, 87, 90)  # hind legs
    c.stroke([(87, 44), (91, 52), (93, 60)], 1.6)  # tail
    c.ellipse(93, 62, 1.8, 3)
    return c.outline()


def anchor():
    c = Canvas()
    c.ring(50, 12, 6, 6, 3.5)
    c.stroke([(50, 18), (50, 86)], 6, smooth=False)  # shank
    c.stroke([(32, 29), (68, 29)], 5, smooth=False)  # stock
    c.circle(31, 29, 3.6).circle(69, 29, 3.6)
    a = np.radians(np.linspace(158, 22, 30))
    c.stroke(np.column_stack([50 + 38 * np.cos(a), 50 + 38 * np.sin(a)]), 6, smooth=False)
    c.poly([(8, 53), (22, 57), (13, 69)]).poly([(92, 53), (78, 57), (87, 69)])  # flukes
    return c.outline(holes=True)


def light_bulb():
    c = Canvas()
    c.circle(50, 34, 26)
    c.curve([(33, 50), (50, 46), (67, 50), (61, 70), (50, 72), (39, 70)])  # neck
    c.rect(39, 70, 61, 86)
    c.rect(37, 73, 63, 76).rect(37, 79, 63, 82)  # screw ridges
    c.poly([(42, 86), (58, 86), (54, 93), (46, 93)])
    return c.outline()


def apple():
    c = Canvas()
    c.circle(39, 58, 26).circle(61, 58, 26)
    c.circle(50, 31, 7, value=0)  # top dip
    c.circle(50, 86, 3.5, value=0)  # bottom dimple
    c.stroke([(50, 36), (51, 26), (55, 16)], 3)  # stem
    c.ellipse(64, 20, 10, 4.5, -30)  # leaf
    return c.outline()


def viking_ship():
    c = Canvas()
    c.curve([(16, 62), (50, 63), (84, 62), (80, 71), (66, 78), (50, 80), (34, 78), (20, 71)])
    c.stroke([(80, 66), (88, 54), (90, 42), (86, 34), (81, 37)], 4)  # prow
    c.circle(84, 33, 4)  # dragon head
    c.stroke([(20, 66), (12, 54), (10, 44), (14, 37), (18, 41)], 4)  # stern
    c.stroke([(50, 63), (50, 10)], 2.5, smooth=False)  # mast
    c.curve([(30, 17), (50, 15), (70, 17), (73, 37), (68, 55), (50, 57), (32, 55), (27, 37)])
    for x in range(26, 76, 8):  # shields
        c.circle(x, 63, 3.6)
    for top, bot in (((30, 74), (24, 90)), ((42, 78), (38, 93)), ((56, 78), (58, 93)),
                     ((68, 75), (74, 90))):
        c.stroke([top, bot], 1.6, smooth=False)  # oars
    return c.outline()


# --------------------------------------------------------------------------- Christmas figures
def christmas_tree():
    """Minimalist tree: a star, eight tiers of drooping branches with jagged tips, and a trunk
    that flares into the ground line."""
    c = Canvas()
    for i in range(8):
        y0 = 19 + i * 8.0
        w = 9 + i * 5.0  # half-width of the tier
        d = 6 + i * 1.0  # how far the branch tips droop
        right = [(50, y0), (50 + 0.45 * w, y0 + 0.28 * d), (50 + 0.8 * w, y0 + 0.62 * d),
                 (50 + w, y0 + d), (50 + 0.74 * w, y0 + 0.8 * d), (50 + 0.8 * w, y0 + 1.02 * d),
                 (50 + 0.5 * w, y0 + 0.78 * d), (50 + 0.52 * w, y0 + 0.98 * d),
                 (50, y0 + 0.75 * d + 2)]
        c.poly(right)
        c.poly([(100 - x, y) for x, y in right])
    c.rect(48.6, 18, 51.4, 86)  # trunk
    c.curve([(47.5, 82), (52.5, 82), (55, 88), (61, 91.5), (50, 92.5), (39, 91.5), (45, 88)])
    c.rect(12, 91.4, 88, 92.8)  # ground line
    c.poly(star_polygon(50, 11, 8.5, 3.6))
    c.rect(49.3, 17, 50.7, 20)  # the star sits on the top
    return c.outline()


def santa():
    c = Canvas()
    c.curve([(22, 34), (28, 16), (46, 7), (64, 9), (78, 18), (86, 32), (88, 42), (82, 40),
             (74, 30), (70, 34)])  # hat, drooping to the right
    c.circle(87, 45, 6)  # pom-pom
    c.ellipse(50, 35, 31, 7)  # fur band
    c.ellipse(50, 50, 21, 15)  # face
    c.curve([(27, 46), (26, 64), (35, 80), (50, 92), (65, 80), (74, 64), (73, 46)])  # beard
    c.stroke([(26, 42), (74, 42)], 1.0, smooth=False, value=0)  # gap below the fur band
    c.circle(43, 48, 2.3, value=0).circle(57, 48, 2.3, value=0)  # eyes
    c.stroke([(36, 60), (43, 57), (50, 60), (57, 57), (64, 60)], 1.2, value=0)  # moustache
    return c.outline(holes=True)


def stocking():
    c = Canvas()
    c.curve([(32, 20), (60, 20), (61, 44), (62, 60), (72, 68), (84, 76), (83, 89), (70, 95),
             (50, 93), (36, 84), (32, 68), (31, 44)])
    c.rect(27, 7, 65, 22)  # cuff
    c.ring(29, 6, 3.5, 4.5, 1.6)  # hanging loop
    c.stroke([(26, 23), (66, 23)], 1.0, smooth=False, value=0)  # line under the cuff
    return c.outline(holes=True)


def present():
    c = Canvas()
    c.rect(20, 44, 80, 92)  # box
    c.rect(16, 34, 84, 45)  # lid
    c.ring(38, 24, 11, 7, 3.5, -25).ring(62, 24, 11, 7, 3.5, 25)  # bow loops
    c.circle(50, 31, 4.5)
    c.stroke([(15, 45.5), (85, 45.5)], 1.0, smooth=False, value=0)  # lid edge
    for x in (45, 55):
        c.stroke([(x, 47), (x, 91)], 1.0, smooth=False, value=0)  # ribbon edges
    return c.outline(holes=True)


def merry_christmas():
    return text_outline(["Merry", "Christmas"])


def _saved(file: str) -> np.ndarray:
    """An outline simplified from a picture by tools/simplify_drawing.py."""
    return np.asarray(json.loads((DATA / file).read_text())["points"], dtype=float)


def lars_santa():
    return _saved("lars_santa.json")


def j_fourier():
    """Joseph Fourier (1768-1830), who showed that any curve is a sum of rotating circles."""
    return _saved("j_fourier.json")


STANDARD: dict[str, Callable[[], np.ndarray]] = {
    "Star": star,
    "Heart": heart,
    "Denmark": denmark,
    "Greenland": greenland,
    "Faroe Islands": faroe_islands,
    "Kiwi bird": kiwi,
    "Treble clef": treble_clef,
    "Cat": cat,
    "Butterfly": butterfly,
    "Dolphin": dolphin,
    "Pi (π)": pi_symbol,
    "Infinity": infinity,
    "Hello (handwritten)": hello,
    "Eiffel Tower": eiffel_tower,
    "The Little Mermaid": little_mermaid,
    "Maple leaf": maple_leaf,
    "Rabbit": rabbit,
    "Elephant": elephant,
    "Anchor": anchor,
    "Light bulb": light_bulb,
    "Apple": apple,
    "Viking ship": viking_ship,
    "J. Fourier": j_fourier,
}

CHRISTMAS: dict[str, Callable[[], np.ndarray]] = {
    "Christmas tree": christmas_tree,
    "Santa": santa,
    "Christmas stocking": stocking,
    "Present": present,
    "Merry Christmas": merry_christmas,
    "Lars Santa": lars_santa,
}

ALL = {**STANDARD, **CHRISTMAS}
