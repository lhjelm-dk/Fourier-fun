"""Build data/countries/denmark.json and greenland.json from Natural Earth (public domain).

Download ne_10m_admin_0_countries.geojson first (about 13 MB), for example from
https://github.com/nvkelso/natural-earth-vector/tree/master/geojson , then run:

    .venv\\Scripts\\python tools\\natural_earth.py <path-to>\\ne_10m_admin_0_countries.geojson

Each country keeps its largest islands (rings of lon/lat); shapes.country() projects and joins them.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "Natural Earth 1:10m admin 0 countries (public domain), naturalearthdata.com"
COUNTRIES = {
    # file name: (ISO code, names of the largest rings in order of size)
    "denmark.json": ("DNK", ["Jutland", "Zealand", "Funen", "Lolland"]),
    "greenland.json": ("GRL", ["ring0", "ring1"]),  # the main island and Disko Island
}


def area(r):
    return abs(sum(r[i][0] * r[i + 1][1] - r[i + 1][0] * r[i][1] for i in range(len(r) - 1))) / 2


geo = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
for fname, (code, names) in COUNTRIES.items():
    feat = next(f for f in geo["features"] if f["properties"].get("ADM0_A3") == code)
    rings = sorted((p[0] for p in feat["geometry"]["coordinates"]), key=area, reverse=True)
    out = {"source": SOURCE,
           "rings": {n: [[round(x, 4), round(y, 4)] for x, y in r] for n, r in zip(names, rings)}}
    (ROOT / "data" / "countries" / fname).write_text(json.dumps(out, separators=(",", ":")))
    print(f"data/countries/{fname}: {len(names)} islands")
