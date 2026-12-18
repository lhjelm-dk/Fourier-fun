"""Build data/norway.json from the ultimaps.com Norway county map (SVG).

The counties (straight-line SVG paths) are filled on a mask at double size and merged; the
mainland and the 8 largest separate islands are kept and joined into one closed outline.
Map credit: ultimaps.com.

Run:  .venv\\Scripts\\python tools\\norway_from_svg.py <path-to-svg>
"""

import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from outline import mask_to_outline  # noqa: E402

SCALE = 2.0
MIN_ISLAND_PX = 1000  # at double size; keeps the mainland and the 8 largest islands

svg = Path(sys.argv[1]).read_text(encoding="utf-8")
mask = np.zeros((int(1200 * SCALE), int(1200 * SCALE)), np.uint8)
for d in re.findall(r'<path[^>]*\sd="([^"]+)"', svg):
    for sub in re.findall(r"M[^M]+", d):
        pts = np.array(re.findall(r"(-?[\d.]+),(-?[\d.]+)", sub), float)
        if len(pts) >= 3:
            cv2.fillPoly(mask, [(pts * SCALE).round().astype(np.int32).reshape(-1, 1, 2)], 255)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))  # county seams

n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
keep = np.isin(lab, 1 + np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= MIN_ISLAND_PX))
pts = mask_to_outline(keep.astype(np.uint8) * 255, holes=False, min_area_frac=0) / SCALE

out = {
    "source": "Norway county map by ultimaps.com (free vector map, attribution: ultimaps.com); "
    "counties merged, mainland and the 8 largest separate islands",
    "points": np.round(pts, 2).tolist(),
}
(ROOT / "data" / "norway.json").write_text(json.dumps(out, separators=(",", ":")))
print(f"{len(pts)} points written to data/norway.json")
