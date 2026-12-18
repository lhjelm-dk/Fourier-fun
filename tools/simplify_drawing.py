"""Simplify a line drawing (portrait or scene) into one outline for the epicycles.

Recipe, per figure (see FIGURES below):
  1. silhouette of the whole figure, smoothed
       "flood": everything not reachable from the background above the figure
                (for drawings whose outer line is closed)
       "skyline": every column filled from its topmost line down to the bottom
                (for a bust whose coat lines are open and run off the page)
  2. chosen areas (the bare face, a mouth ...) cut out as inner loops, found by flood fill
     from a seed point inside each
  3. what is left inside those areas: solid shapes (eyes) are kept; thin strokes are kept only
     when long enough (keep_lines), otherwise dropped
Fine detail (hatching, curls, wrinkles) disappears; the result is saved as JSON points.

A second recipe, "lines", traces the lines themselves: each enclosed area (a rock, a cheek)
becomes its own loop. Loose strokes (waves) and specks are dropped, and areas smaller than
min_hole are filled in so tiny loops (hair curls) don't clutter the path.

Run:  .venv\\Scripts\\python tools\\simplify_drawing.py <figure> [--debug]
      figures: j_fourier, little_mermaid, geologist, sleigh, snowman_and_tree, santa_face
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from epicycles.outline import mask_to_outline  # noqa: E402

FIGURES = {
    "little_mermaid": dict(
        recipe="lines", src="source_images/little_mermaid_coloring.jpg", out="little_mermaid.json",
        crop_bottom=880,  # the caption below the drawing
    ),
    "j_fourier": dict(
        recipe="lines", src="source_images/j_fourier.jpeg", out="j_fourier.json",
        crop_bottom=620,  # head, collar and shoulders; the embroidered coat is left out
        keep_frac=0, min_speck=60, min_hole=2500,  # fill small loops (curls) so they don't clutter
        seal_bottom=True,
    ),
    "geologist": dict(
        recipe="lines", src="source_images/geology.jpeg", out="geologist.json",
        threshold=140, keep_frac=0, min_speck=100, min_hole=300,
    ),
    # one-line Christmas drawings (screen captures); a dark threshold drops the grey watermark
    "sleigh": dict(
        recipe="lines", src="source_images/xmas_a.png", out="sleigh.json",
        crop_right=462,  # the window border at the right of the screen capture
        threshold=120, scale=3, keep_frac=0, min_speck=150, min_hole=600, thicken=3,
    ),
    "snowman_and_tree": dict(
        recipe="lines", src="source_images/xmas_b.png", out="snowman_and_tree.json",
        threshold=110, keep_frac=0, min_speck=150, min_hole=300,
    ),
    "santa_face": dict(
        recipe="lines", src="source_images/xmas_c.png", out="santa_face.json",
        threshold=110, keep_frac=0, min_speck=150, min_hole=300,
    ),
}


def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def trace_lines(cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    g = cv2.imread(str(ROOT / cfg["src"]), cv2.IMREAD_GRAYSCALE)
    if g is None:
        sys.exit(f"Cannot read {cfg['src']}")
    g = g[: cfg.get("crop_bottom", g.shape[0]), : cfg.get("crop_right", g.shape[1])]
    if cfg.get("scale", 1) != 1:  # small screen captures: enlarge so thin lines stay connected
        g = cv2.resize(g, None, fx=cfg["scale"], fy=cfg["scale"], interpolation=cv2.INTER_CUBIC)
    h, w = g.shape
    _, ink = cv2.threshold(g, cfg.get("threshold", 150), 255, cv2.THRESH_BINARY_INV)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink)
    biggest = stats[1:, cv2.CC_STAT_AREA].max()
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > cfg.get("keep_frac", 0.15) * biggest
            and stats[i, cv2.CC_STAT_AREA] >= cfg.get("min_speck", 0)]
    line = cv2.dilate(np.isin(lab, keep).astype(np.uint8) * 255, disk(cfg.get("thicken", 2)))
    if cfg.get("seal_bottom"):
        line[h - 3 :, :] = 255  # close the figure along the crop line
    ff = line.copy()
    cv2.floodFill(ff, np.zeros((h + 2, w + 2), np.uint8), (5, 5), 128)
    fig = np.where(ff == 128, 0, 255).astype(np.uint8)
    # every enclosed area becomes a hole, so the lines stay as walls around it
    inner = ((fig > 0) & (line == 0)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(inner)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= cfg.get("min_hole", 150):
            fig[lab == i] = 0
    if cfg.get("seal_bottom"):
        fig[h - 3 :, :] = 0
    return mask_to_outline(fig, holes=True, min_area_frac=0.0001), fig


def simplify(cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    if cfg.get("recipe") == "lines":
        return trace_lines(cfg)
    g = cv2.imread(str(ROOT / cfg["src"]), cv2.IMREAD_GRAYSCALE)
    if g is None:
        sys.exit(f"Cannot read {cfg['src']}")
    h, w = g.shape
    _, ink = cv2.threshold(g, cfg.get("threshold", 150), 255, cv2.THRESH_BINARY_INV)
    closed = cv2.dilate(ink, disk(cfg["gap"]))

    def region(img, seed):
        ff = img.copy()
        cv2.floodFill(ff, np.zeros((h + 2, w + 2), np.uint8), seed, 128)
        return (ff == 128).astype(np.uint8) * 255

    # 1. silhouette
    if cfg["silhouette"] == "flood":
        fig = 255 - region(closed, (w // 2, 2))
    else:
        n, lab, stats, _ = cv2.connectedComponentsWithStats(ink)
        solid = np.isin(lab, 1 + np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= 80))  # ignore specks
        has = solid.any(axis=0)
        top = np.where(has, solid.argmax(axis=0), h)
        fig = (np.arange(h)[:, None] >= top[None, :]).astype(np.uint8) * 255
    fig = cv2.GaussianBlur(fig, (0, 0), cfg["blur"])
    _, fig = cv2.threshold(fig, 127, 255, cv2.THRESH_BINARY)
    fig = cv2.morphologyEx(fig, cv2.MORPH_OPEN, disk(4))
    fig[h - 4 :, :] = 0  # flat bottom just inside the picture

    # 2. cut out the chosen areas
    for seed in cfg["holes"]:
        if closed[seed[1], seed[0]]:
            print(f"  seed {seed} is on a line; skipped")
            continue
        hole = cv2.dilate(region(closed, seed), disk(2))
        hole = cv2.morphologyEx(hole, cv2.MORPH_CLOSE, disk(4))
        fig[hole > 0] = 0

    # 3. inside them: keep solid shapes (eyes) and, optionally, long strokes
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fig)
    main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    islands = np.where((lab > 0) & (lab != main), 255, 0).astype(np.uint8)
    fig[islands > 0] = 0
    solid = cv2.morphologyEx(islands, cv2.MORPH_OPEN, disk(cfg["eye_open"]))
    solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, disk(5))
    keep = np.zeros_like(fig)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(solid)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= cfg["min_island"]:
            keep[lab == i] = 255
    if cfg["keep_lines"]:
        n, lab, stats, _ = cv2.connectedComponentsWithStats(islands)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= cfg["keep_lines"]:
                keep[lab == i] = 255
    fig[keep > 0] = 255

    pts = mask_to_outline(fig, holes=True, min_area_frac=0.0003)
    return pts, fig


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or list(FIGURES)
    for name in names:
        cfg = FIGURES[name]
        pts, fig = simplify(cfg)
        out = {"source": f"Simplified from {cfg['src']} by tools/simplify_drawing.py",
               "points": np.round(pts, 1).tolist()}
        (ROOT / "data" / "drawings" / cfg["out"]).write_text(json.dumps(out, separators=(",", ":")))
        if "--debug" in sys.argv:
            cv2.imwrite(str(ROOT / f"{name}_mask_debug.png"), fig)
        print(f"{name}: {len(pts)} points written to data/drawings/{cfg['out']}")
