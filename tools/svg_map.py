"""Build a country outline (data/countries/<name>.json) from an SVG map made of straight-line paths.

All regions (counties, islands) are filled on a mask and merged; the largest land mass and every
separate island of at least --min-island pixels are kept and joined into one closed outline.
Supports the path commands M L H V Z, absolute and relative (curves are not needed for these maps).

Maps used:
  Norway         source_images/norway_counties_ultimaps.svg (credit: ultimaps.com)
                   .venv\\Scripts\\python tools\\svg_map.py source_images\\norway_counties_ultimaps.svg norway
                       --min-island 1000 --credit "Norway county map by ultimaps.com, attribution: ultimaps.com"
  Denmark with Bornholm  source_images/denmark.svg (MapSVG, mapsvg.com)
                   .venv\\Scripts\\python tools\\svg_map.py source_images\\denmark.svg denmark_bornholm
                       --credit "MapSVG, mapsvg.com"
  Faroe Islands  source_images/faroeIslands.svg (MapSVG, mapsvg.com)
                   .venv\\Scripts\\python tools\\svg_map.py source_images\\faroeIslands.svg faroe_islands
                       --credit "MapSVG, mapsvg.com"
"""

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from epicycles.outline import mask_to_outline  # noqa: E402

TOKEN = re.compile(r"[MmLlHhVvZz]|-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def parse_path(d: str) -> list[np.ndarray]:
    """Polygons (one per subpath) from an SVG path of straight lines."""
    polys, cur = [], []
    x = y = sx = sy = 0.0
    cmd = None
    toks = TOKEN.findall(d)
    i = 0
    while i < len(toks):
        t = toks[i]
        if t.isalpha():
            cmd = t
            i += 1
            if cmd in "Zz":
                if len(cur) >= 3:
                    polys.append(np.array(cur))
                cur = []
                x, y = sx, sy
            continue
        if cmd in "Mm":
            dx, dy = float(toks[i]), float(toks[i + 1])
            i += 2
            if len(cur) >= 3:
                polys.append(np.array(cur))
            x, y = (x + dx, y + dy) if cmd == "m" else (dx, dy)
            sx, sy = x, y
            cur = [(x, y)]
            cmd = "l" if cmd == "m" else "L"  # further pairs are line-tos
        elif cmd in "Ll":
            dx, dy = float(toks[i]), float(toks[i + 1])
            i += 2
            x, y = (x + dx, y + dy) if cmd == "l" else (dx, dy)
            cur.append((x, y))
        elif cmd in "Hh":
            v = float(toks[i])
            i += 1
            x = x + v if cmd == "h" else v
            cur.append((x, y))
        elif cmd in "Vv":
            v = float(toks[i])
            i += 1
            y = y + v if cmd == "v" else v
            cur.append((x, y))
        else:
            raise ValueError(f"Unsupported path command {cmd!r}")
    if len(cur) >= 3:
        polys.append(np.array(cur))
    return polys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("svg")
    ap.add_argument("name", help="output file data/countries/<name>.json")
    ap.add_argument("--min-island", type=int, default=150, help="smallest island kept, in mask pixels")
    ap.add_argument("--size", type=int, default=2400, help="mask size for the longer side, pixels")
    ap.add_argument("--credit", default="")
    a = ap.parse_args()

    svg = Path(a.svg).read_text(encoding="utf-8")
    polys = [p for d in re.findall(r'<path[^>]*?\sd="([^"]+)"', svg, flags=re.S) for p in parse_path(d)]
    allp = np.vstack(polys)
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    scale = (a.size - 20) / (hi - lo).max()
    shape = np.ceil((hi - lo) * scale).astype(int)[::-1] + 20
    mask = np.zeros(shape, np.uint8)
    for p in polys:
        q = ((p - lo) * scale + 10).round().astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(mask, [q], 255)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))  # region seams

    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    kept = 1 + np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= a.min_island)
    keep = np.isin(lab, kept)
    pts = mask_to_outline(keep.astype(np.uint8) * 255, holes=False, min_area_frac=0)
    out = {
        "source": f"{Path(a.svg).name}{' (' + a.credit + ')' if a.credit else ''}; regions merged, "
        f"islands of at least {a.min_island} px at {a.size} px kept",
        "points": np.round(pts / scale, 3).tolist(),
    }
    (ROOT / "data" / "countries" / f"{a.name}.json").write_text(json.dumps(out, separators=(",", ":")))
    print(f"{len(polys)} polygons, {n - 1} land masses, {len(kept)} kept; "
          f"{len(pts)} points written to data/countries/{a.name}.json")


if __name__ == "__main__":
    main()
