"""Read an SVG file and turn its shapes into one closed outline.

Understands <path> (all commands: M L H V C S Q T A Z, absolute and relative), <polygon>,
<polyline>, <line>, <rect>, <circle> and <ellipse>, with transform attributes on them and on
their groups. Curves and arcs are followed exactly at a fine step. Text, images, gradients,
<use> references and anything inside <defs>, <clipPath>, <mask> and the like are ignored.

Two ways to get the outline:
  fill:  every shape is filled and merged; the outer border of the result is traced
         (best for silhouettes, logos and maps made of regions)
  paths: the paths themselves, exactly as drawn (best for line drawings)
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from epicycles import outline

CURVE_STEPS = 32  # points per Bézier segment
ARC_STEPS = 64  # points per elliptical arc (a full circle)
MAX_POINTS = 2_000_000
FILL_SIZE = 2000  # pixels a side of the grid shapes are filled on in fill mode
PATH_SIZE = 1000  # pixel-sized frame for paths mode (the joining works at about 2-pixel spacing)
SKIP = {"defs", "clipPath", "mask", "symbol", "marker", "pattern", "linearGradient", "radialGradient",
        "filter", "style", "script", "title", "desc", "metadata", "text", "image", "use", "foreignObject"}

_NUM = re.compile(r"[\s,]*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)")
_FLAG = re.compile(r"[\s,]*([01])")
_CMD = re.compile(r"[\s,]*([MmZzLlHhVvCcSsQqTtAa])")


# --------------------------------------------------------------------------- path data
class _Reader:
    def __init__(self, d: str):
        self.d, self.pos = d, 0

    def _take(self, pattern):
        m = pattern.match(self.d, self.pos)
        if not m:
            return None
        self.pos = m.end()
        return m.group(1)

    def cmd(self):
        return self._take(_CMD)

    def num(self) -> float:
        v = self._take(_NUM)
        if v is None:
            raise ValueError("Bad path data in the SVG.")
        return float(v)

    def flag(self) -> bool:
        v = self._take(_FLAG)
        if v is None:
            raise ValueError("Bad arc in the SVG path data.")
        return v == "1"

    def more_numbers(self) -> bool:
        return _NUM.match(self.d, self.pos) is not None

    def done(self) -> bool:
        return not self.d[self.pos:].strip(" \t\r\n,")


def _bezier(p: np.ndarray, steps: int = CURVE_STEPS) -> np.ndarray:
    """Points of a quadratic (3 points) or cubic (4) Bézier curve, start point left out."""
    t = np.linspace(0, 1, steps + 1)[1:, None]
    if len(p) == 3:
        return (1 - t) ** 2 * p[0] + 2 * (1 - t) * t * p[1] + t**2 * p[2]
    return (1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t**2 * p[2] + t**3 * p[3]


def _arc(x1, y1, rx, ry, phi, large, sweep, x2, y2) -> np.ndarray:
    """Points of an SVG elliptical arc (SVG spec, appendix B.2.4), start point left out."""
    if (x1, y1) == (x2, y2):
        return np.empty((0, 2))
    rx, ry = abs(rx), abs(ry)
    if rx == 0 or ry == 0:
        return np.array([[x2, y2]])
    c, s = math.cos(math.radians(phi)), math.sin(math.radians(phi))
    dx, dy = (x1 - x2) / 2, (y1 - y2) / 2
    x1p, y1p = c * dx + s * dy, -s * dx + c * dy
    lam = x1p**2 / rx**2 + y1p**2 / ry**2
    if lam > 1:  # radii too small to reach: scale them up
        rx, ry = rx * math.sqrt(lam), ry * math.sqrt(lam)
    num = rx**2 * ry**2 - rx**2 * y1p**2 - ry**2 * x1p**2
    den = rx**2 * y1p**2 + ry**2 * x1p**2
    coef = math.sqrt(max(0.0, num / den)) * (-1 if large == sweep else 1)
    cxp, cyp = coef * rx * y1p / ry, -coef * ry * x1p / rx
    cx, cy = c * cxp - s * cyp + (x1 + x2) / 2, s * cxp + c * cyp + (y1 + y2) / 2

    def angle(ux, uy, vx, vy):
        return math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)

    ux, uy = (x1p - cxp) / rx, (y1p - cyp) / ry
    th1 = angle(1, 0, ux, uy)
    dth = angle(ux, uy, (-x1p - cxp) / rx, (-y1p - cyp) / ry)
    if not sweep and dth > 0:
        dth -= 2 * math.pi
    elif sweep and dth < 0:
        dth += 2 * math.pi
    n = max(4, int(math.ceil(ARC_STEPS * abs(dth) / (2 * math.pi))))
    t = th1 + dth * np.linspace(0, 1, n + 1)[1:]
    x = cx + rx * c * np.cos(t) - ry * s * np.sin(t)
    y = cy + rx * s * np.cos(t) + ry * c * np.sin(t)
    pts = np.column_stack([x, y])
    pts[-1] = [x2, y2]  # land exactly on the end point
    return pts


def parse_path(d: str) -> list[tuple[np.ndarray, bool]]:
    """SVG path data -> subpaths as (points, closed)."""
    r = _Reader(d)
    subpaths: list[tuple[np.ndarray, bool]] = []
    pts: list[np.ndarray] = []
    cur = np.zeros(2)
    start = np.zeros(2)
    ctrl = None  # last control point, for S and T
    prev = ""

    def finish(closed: bool):
        nonlocal pts
        if pts:
            p = np.vstack(pts)
            if len(p) >= 2:
                subpaths.append((p, closed))
        pts = []

    cmd = None
    while not r.done():
        c = r.cmd()
        if c is None:
            if cmd is None or not r.more_numbers():
                raise ValueError("Bad path data in the SVG.")
            c = {"M": "L", "m": "l"}.get(cmd, cmd)  # numbers after M/m are line-tos
        cmd = c
        C, rel = c.upper(), c.islower()
        base = cur if rel else np.zeros(2)
        if C == "Z":
            finish(True)
            cur = start.copy()
            ctrl, prev = None, "Z"
            continue
        if C == "M":
            finish(False)
            cur = base + [r.num(), r.num()]
            start = cur.copy()
            pts = [cur[None, :]]
        elif not pts:  # drawing straight after Z: start from the current point
            pts = [cur[None, :]]
        if C == "M":
            pass
        elif C in "LHV":
            if C == "L":
                nxt = base + [r.num(), r.num()]
            elif C == "H":
                nxt = np.array([(cur[0] if rel else 0) + r.num(), cur[1]])
            else:
                nxt = np.array([cur[0], (cur[1] if rel else 0) + r.num()])
            pts.append(nxt[None, :])
            cur = nxt
        elif C in "CS":
            if C == "C":
                c1 = base + [r.num(), r.num()]
            else:  # reflect the previous cubic control point
                c1 = 2 * cur - ctrl if ctrl is not None and prev in "CS" else cur.copy()
            c2 = base + [r.num(), r.num()]
            end = base + [r.num(), r.num()]
            pts.append(_bezier(np.array([cur, c1, c2, end])))
            cur, ctrl = end, c2
        elif C in "QT":
            if C == "Q":
                q = base + [r.num(), r.num()]
            else:  # reflect the previous quadratic control point
                q = 2 * cur - ctrl if ctrl is not None and prev in "QT" else cur.copy()
            end = base + [r.num(), r.num()]
            pts.append(_bezier(np.array([cur, q, end])))
            cur, ctrl = end, q
        elif C == "A":
            rx, ry, phi = r.num(), r.num(), r.num()
            large, sweep = r.flag(), r.flag()
            end = base + [r.num(), r.num()]
            pts.append(_arc(cur[0], cur[1], rx, ry, phi, large, sweep, end[0], end[1]))
            cur = end
        if C not in "CSQT":
            ctrl = None
        prev = C
    finish(False)
    return subpaths


# --------------------------------------------------------------------------- transforms
def parse_transform(text: str | None) -> np.ndarray:
    m = np.eye(3)
    for name, args in re.findall(r"(matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\)", text or ""):
        v = [float(x) for x in _NUM.findall(args)]
        if name == "matrix" and len(v) == 6:
            t = np.array([[v[0], v[2], v[4]], [v[1], v[3], v[5]], [0, 0, 1]])
        elif name == "translate" and v:
            t = np.array([[1, 0, v[0]], [0, 1, v[1] if len(v) > 1 else 0], [0, 0, 1]])
        elif name == "scale" and v:
            t = np.diag([v[0], v[1] if len(v) > 1 else v[0], 1])
        elif name == "rotate" and v:
            a = math.radians(v[0])
            t = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
            if len(v) == 3:  # about a point
                to = np.array([[1, 0, v[1]], [0, 1, v[2]], [0, 0, 1]])
                back = np.array([[1, 0, -v[1]], [0, 1, -v[2]], [0, 0, 1]])
                t = to @ t @ back
        elif name == "skewX" and v:
            t = np.array([[1, math.tan(math.radians(v[0])), 0], [0, 1, 0], [0, 0, 1]])
        elif name == "skewY" and v:
            t = np.array([[1, 0, 0], [math.tan(math.radians(v[0])), 1, 0], [0, 0, 1]])
        else:
            continue
        m = m @ t
    return m


def _apply(m: np.ndarray, p: np.ndarray) -> np.ndarray:
    return p @ m[:2, :2].T + m[:2, 2]


# --------------------------------------------------------------------------- elements
def _len(el, name: str, default: float = 0.0) -> float:
    m = _NUM.match(el.get(name) or "")
    return float(m.group(1)) if m else default


def _points_attr(text: str) -> np.ndarray:
    v = [float(x) for x in _NUM.findall(text or "")]
    return np.array(v[: len(v) // 2 * 2], float).reshape(-1, 2)


def _ellipse(cx, cy, rx, ry) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, ARC_STEPS * 2, endpoint=False)
    return np.column_stack([cx + rx * np.cos(t), cy + ry * np.sin(t)])


def _element(tag: str, el) -> list[tuple[np.ndarray, bool]]:
    if tag == "path":
        return parse_path(el.get("d") or "")
    if tag in ("polygon", "polyline"):
        p = _points_attr(el.get("points"))
        return [(p, tag == "polygon")] if len(p) >= 2 else []
    if tag == "line":
        return [(np.array([[_len(el, "x1"), _len(el, "y1")], [_len(el, "x2"), _len(el, "y2")]]), False)]
    if tag == "rect":
        x, y, w, h = _len(el, "x"), _len(el, "y"), _len(el, "width"), _len(el, "height")
        if w <= 0 or h <= 0:
            return []
        rx = _len(el, "rx", -1)
        ry = _len(el, "ry", -1)
        rx, ry = (ry if rx < 0 else rx), (rx if ry < 0 else ry)
        rx, ry = min(max(rx, 0), w / 2), min(max(ry, 0), h / 2)
        if rx == 0 or ry == 0:
            return [(np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]), True)]
        d = (f"M{x + rx},{y} H{x + w - rx} A{rx},{ry} 0 0 1 {x + w},{y + ry} V{y + h - ry} "
             f"A{rx},{ry} 0 0 1 {x + w - rx},{y + h} H{x + rx} A{rx},{ry} 0 0 1 {x},{y + h - ry} "
             f"V{y + ry} A{rx},{ry} 0 0 1 {x + rx},{y} Z")
        return parse_path(d)
    if tag == "circle":
        r = _len(el, "r")
        return [(_ellipse(_len(el, "cx"), _len(el, "cy"), r, r), True)] if r > 0 else []
    if tag == "ellipse":
        rx, ry = _len(el, "rx"), _len(el, "ry")
        return [(_ellipse(_len(el, "cx"), _len(el, "cy"), rx, ry), True)] if rx > 0 and ry > 0 else []
    return []


PAINT = ("fill", "stroke", "fill-opacity", "stroke-opacity", "opacity", "display", "visibility")


def _paint(el, inherited: dict) -> dict:
    """The element's paint settings: attributes and style="" over what its parents set."""
    out = {k: v for k, v in inherited.items() if k not in ("opacity", "display")}
    out["opacity"] = inherited.get("opacity", "1")
    for k in PAINT:
        if el.get(k) is not None:
            out[k] = el.get(k).strip()
    for item in (el.get("style") or "").split(";"):
        if ":" in item:
            k, v = (x.strip() for x in item.split(":", 1))
            if k in PAINT:
                out[k] = v
    if el.get("opacity") is not None or "opacity" in (el.get("style") or ""):  # opacity multiplies
        out["opacity"] = str(_number(inherited.get("opacity", "1")) * _number(out["opacity"]))
    return out


def _number(v, default: float = 1.0) -> float:
    m = _NUM.match(v or "")
    return float(m.group(1)) if m else default


def _visible(colour: str | None, opacity: str | None) -> bool:
    """False for none, transparent, an alpha of 0 (#rrggbb00, #rgb0, rgba(..., 0)) or opacity 0."""
    c = (colour or "").strip().lower()
    if c in ("none", "transparent") or _number(opacity) <= 0:
        return False
    if re.fullmatch(r"#[0-9a-f]{8}", c) and c[7:] == "00" or re.fullmatch(r"#[0-9a-f]{4}", c) and c[4] == "0":
        return False
    m = re.fullmatch(r"(?:rgba|hsla)\((.*)\)", c)
    if m and len(m.group(1).split(",")) == 4 and _number(m.group(1).split(",")[3]) <= 0:
        return False
    return True


def _white(colour: str | None) -> bool:
    c = (colour or "").strip().lower().replace(" ", "")
    return c in ("white", "#fff", "#ffffff", "#ffff", "#ffffffff", "rgb(255,255,255)")


def read_svg(data: bytes) -> list[tuple[list[tuple[np.ndarray, bool]], bool, bool]]:
    """Every visible shape of the SVG as (subpaths, filled, stroked), subpaths being (points, closed)
    in SVG units (y down). White fills count as background (not filled)."""
    outline.check_file_size(data)
    text = data.decode("utf-8", errors="replace")
    if "<!ENTITY" in text:  # entity tricks can blow up the parser; real drawings never need them
        raise ValueError("SVG files with entity definitions are not supported.")
    try:
        root = ET.fromstring(text.encode("utf-8"))
    except ET.ParseError as err:
        raise ValueError(f"Could not read the SVG ({err}).") from None
    shapes = []
    total = 0

    def walk(el, m, inherited):
        nonlocal total
        tag = el.tag.rsplit("}", 1)[-1] if isinstance(el.tag, str) else ""
        paint = _paint(el, inherited)
        if tag in SKIP or paint.get("display") == "none" or paint.get("visibility") == "hidden":
            return
        m = m @ parse_transform(el.get("transform"))
        subs = [(_apply(m, p), closed) for p, closed in _element(tag, el)]
        subs = [(p, c) for p, c in subs if np.isfinite(p).all()]
        if subs:
            opacity = str(_number(paint.get("opacity")) * _number(paint.get("fill-opacity")))
            filled = _visible(paint.get("fill", "black"), opacity) and not _white(paint.get("fill", "black"))
            stroke_op = str(_number(paint.get("opacity")) * _number(paint.get("stroke-opacity")))
            stroked = _visible(paint.get("stroke", "none"), stroke_op)
            if filled or stroked:
                total += sum(len(p) for p, _ in subs)
                if total > MAX_POINTS:
                    raise ValueError("The SVG is too complex (more than 2 million points).")
                shapes.append((subs, filled, stroked))
        for child in el:
            walk(child, m, paint)

    walk(root, np.eye(3), {})
    if not shapes:
        raise ValueError("No shapes found in the SVG (text, images and <use> copies are not read).")
    return shapes


# --------------------------------------------------------------------------- outline
def _frame(shapes, size: int, margin: float = 0.03):
    """Function mapping SVG units to a size × size pixel grid (aspect kept, centred)."""
    allp = np.vstack([p for s, _, _ in shapes for p, _ in s])
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    ext = float((hi - lo).max())
    if ext <= 0:
        raise ValueError("The SVG shapes have no size.")
    scale = size * (1 - 2 * margin) / ext
    offset = (size - (hi - lo) * scale) / 2
    return lambda p: (p - lo) * scale + offset


def svg_outline(data: bytes, mode: str = "fill") -> tuple[np.ndarray, np.ndarray]:
    """(outline k x 2, y up; RGB preview) from SVG bytes. mode: "fill" or "paths"."""
    return shapes_outline(read_svg(data), mode)


def shapes_outline(shapes, mode: str = "fill") -> tuple[np.ndarray, np.ndarray]:
    """(outline k x 2, y up; RGB preview) from shapes as read_svg returns them (y down)."""
    if mode == "fill":
        shapes = [sh for sh in shapes if sh[1]]
        if not shapes:
            raise ValueError("Nothing to fill: the SVG has only lines. Try 'Paths as drawn'.")
    frame = FILL_SIZE if mode == "fill" else PATH_SIZE
    to_px = _frame(shapes, frame)
    if mode == "fill":
        mask = np.zeros((FILL_SIZE, FILL_SIZE), np.uint8)
        for s, _, _ in shapes:  # each shape filled on its own, so overlapping shapes merge
            polys = [np.round(to_px(p) * 16).astype(np.int32).reshape(-1, 1, 2) for p, _ in s if len(p) >= 3]
            if polys:
                cv2.fillPoly(mask, polys, 255, cv2.LINE_8, shift=4)
        if not mask.any():
            raise ValueError("The filled shapes are too thin to trace. Try 'Paths as drawn'.")
        raw = outline.mask_to_outline(mask)
    else:
        raw = outline.paths_to_outline([(to_px(p), closed) for s, _, _ in shapes for p, closed in s])
    return raw, _preview(shapes, raw, mode, frame)


def _preview(shapes, raw: np.ndarray, mode: str, frame: int, size: int = 600) -> np.ndarray:
    """The shapes in grey with the outline the circles will draw in gold."""
    img = np.zeros((size, size, 3), np.uint8)
    to_px = _frame(shapes, size)
    for s, _, _ in shapes:
        polys = [np.round(to_px(p)).astype(np.int32).reshape(-1, 1, 2) for p, _ in s]
        if mode == "fill":
            cv2.fillPoly(img, [q for q in polys if len(q) >= 3], (70, 70, 78))
        for q, (_, closed) in zip(polys, s):
            cv2.polylines(img, [q], closed, (120, 120, 130), 1, cv2.LINE_AA)
    k = size / frame
    pts = np.column_stack([raw[:, 0] * k, -raw[:, 1] * k]).round().astype(np.int32)
    cv2.polylines(img, [pts.reshape(-1, 1, 2)], True, (255, 209, 102), 2, cv2.LINE_AA)
    return img
