"""One continuous line: a picture's main edges drawn as a single unbroken stroke.

Like a one-line drawing, the pen never lifts. The edges are traced into separate strokes; the
strokes are put in an order (and direction) that keeps the pen's travel between them short, and
the pen crosses from one stroke to the next with a short straight line.

    gray picture -> lines: the centre of each dark line for line art, or the edges (Canny,
    thresholds from the picture's gradients) for photos -> strokes (pixel chains)
    -> keep the longest, smooth them -> order them (nearest first, then 2-opt) -> one path

The Detail setting (1-10) sets how much blur goes before edge finding, the shortest stroke kept
and the most strokes kept: low detail gives a few long, clean strokes; high detail many small ones.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

_NEIGHBOURS = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]  # 4-neighbours first


@dataclass(frozen=True)
class Settings:
    blur: float  # Gaussian sigma before edge finding, pixels
    min_length: int  # shortest stroke kept, pixels
    max_strokes: int
    strength: float  # edges (photos): fraction of the strongest edges' strength needed


def settings(detail: int) -> Settings:
    d = min(max(int(detail), 1), 10)
    return Settings(blur=3.2 - 0.27 * (d - 1), min_length=int(round(45 - 4 * (d - 1))), max_strokes=25 * d + 15,
                    strength=0.5 - 0.035 * (d - 1))


# --------------------------------------------------------------------------- edges -> strokes
def find_edges(gray: np.ndarray, blur: float, strength: float = 0.36) -> np.ndarray:
    """Canny edges (bool). Thresholds come from the picture itself: an edge counts when it is at
    least `strength` times as strong as the strongest edges (99th percentile of the gradient),
    and weaker edge pixels join where they connect to one."""
    g = cv2.GaussianBlur(gray, (0, 0), blur)
    mag = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1))  # as Canny
    high = max(strength * float(np.percentile(mag, 99)), 16.0)
    return cv2.Canny(g, 0.4 * high, high) > 0


def thin(mask: np.ndarray, max_iter: int = 60) -> np.ndarray:
    """Zhang-Suen thinning: shrink every dark line to its one-pixel-wide centre line."""
    img = np.pad(mask.astype(np.uint8), 1)
    for _ in range(max_iter):
        changed = False
        for step in (0, 1):
            p = img
            n = [p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:], p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2]]
            c = p[1:-1, 1:-1]
            b = sum(n)
            a = sum(((n[i] == 0) & (n[(i + 1) % 8] == 1)).astype(np.uint8) for i in range(8))
            if step == 0:
                cond = (n[0] * n[2] * n[4] == 0) & (n[2] * n[4] * n[6] == 0)
            else:
                cond = (n[0] * n[2] * n[6] == 0) & (n[0] * n[4] * n[6] == 0)
            remove = (c == 1) & (b >= 2) & (b <= 6) & (a == 1) & cond
            if remove.any():
                img[1:-1, 1:-1][remove] = 0
                changed = True
        if not changed:
            break
    return img[1:-1, 1:-1] > 0


def line_art(gray: np.ndarray, blur: float) -> np.ndarray | None:
    """Centre lines of a line drawing (bool), or None if the picture is not line art: line art is
    mostly light, with thin dark lines (on average at most 8 pixels thick)."""
    g = cv2.GaussianBlur(gray, (0, 0), max(blur * 0.4, 0.6))
    t, dark = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    dark = dark.astype(bool)
    frac = dark.mean()
    if not 0.002 < frac < 0.3:
        return None
    centre = thin(dark)
    thickness = dark.sum() / max(centre.sum(), 1)
    return centre if thickness <= 8 else None


def trace_strokes(edges: np.ndarray) -> list[np.ndarray]:
    """Chains of edge pixels as (x, y) polylines. A walk keeps going as straight as it can; at a
    fork it follows one branch, and the other branches become strokes of their own."""
    h, w = edges.shape
    left = edges.copy()
    nb = cv2.filter2D(edges.astype(np.uint8), -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT)
    ends = np.argwhere(edges & (nb == 2))  # one neighbour (the pixel itself counts once)
    starts = [tuple(p) for p in ends] + [tuple(p) for p in np.argwhere(edges)]

    def walk(y: int, x: int, dy: int = 0, dx: int = 0) -> list[tuple[int, int]]:
        out = []
        while True:
            best, best_score = None, -9.0
            for oy, ox in _NEIGHBOURS:
                ny, nx = y + oy, x + ox
                if 0 <= ny < h and 0 <= nx < w and left[ny, nx]:
                    score = (oy * dy + ox * dx) / np.hypot(oy, ox)  # keep going straight
                    if score > best_score + 1e-9:
                        best, best_score = (ny, nx, oy, ox), score
            if best is None:
                return out
            y, x, dy, dx = best
            left[y, x] = False
            out.append((y, x))

    strokes = []
    for y, x in starts:
        if not left[y, x]:
            continue
        left[y, x] = False
        fwd = walk(y, x)
        back = walk(y, x)  # a start in the middle of a chain: walk the other way too
        chain = back[::-1] + [(y, x)] + fwd
        if len(chain) >= 2:
            strokes.append(np.array(chain, float)[:, ::-1])  # (row, col) -> (x, y)
    return strokes


def _smooth(p: np.ndarray, window: int = 5) -> np.ndarray:
    """Moving average along an open stroke; the ends stay put. Removes the pixel staircase."""
    if len(p) <= window:
        return p
    k = np.ones(window) / window
    pad = window // 2
    q = np.vstack([np.repeat(p[:1], pad, 0), p, np.repeat(p[-1:], pad, 0)])
    out = np.column_stack([np.convolve(q[:, 0], k, "valid"), np.convolve(q[:, 1], k, "valid")])
    out[0], out[-1] = p[0], p[-1]
    return out


def _length(p: np.ndarray) -> float:
    return float(np.hypot(*np.diff(p, axis=0).T).sum())


# --------------------------------------------------------------------------- ordering
def order_strokes(strokes: list[np.ndarray], time_budget: float = 1.5) -> list[np.ndarray]:
    """Order and direction of the strokes for short pen travel between them, back to the start.

    Nearest-first from the longest stroke, then 2-opt: reversing a run of strokes (each turned
    round) wherever that shortens the travel, including the jump that closes the loop.
    """
    n = len(strokes)
    if n <= 1:
        return list(strokes)
    S = np.array([s[0] for s in strokes])
    E = np.array([s[-1] for s in strokes])
    # nearest first
    first = int(np.argmax([_length(s) for s in strokes]))
    used = np.zeros(n, bool)
    used[first] = True
    order, flip = [first], [False]
    cur = E[first]
    for _ in range(n - 1):
        ds = np.where(used, np.inf, np.hypot(*(S - cur).T))
        de = np.where(used, np.inf, np.hypot(*(E - cur).T))
        i, j = int(np.argmin(ds)), int(np.argmin(de))
        if ds[i] <= de[j]:
            order.append(i), flip.append(False)
            cur = E[i]
        else:
            order.append(j), flip.append(True)
            cur = S[j]
        used[order[-1]] = True
    order, flip = np.array(order), np.array(flip)

    # 2-opt on the tour of strokes: A = where each stroke is entered, B = where it is left
    A = np.where(flip[:, None], E[order], S[order])
    B = np.where(flip[:, None], S[order], E[order])
    deadline = time.perf_counter() + time_budget
    improved = True
    while improved and time.perf_counter() < deadline:
        improved = False
        for i in range(n - 1):
            j = np.arange(i + 1, n)
            nxt = (j + 1) % n
            delta = (np.hypot(*(B[i] - B[j]).T) + np.hypot(*(A[i + 1] - A[nxt]).T)
                     - np.hypot(*(B[i] - A[i + 1])) - np.hypot(*(B[j] - A[nxt]).T))
            k = int(np.argmin(delta))
            if delta[k] < -1e-6:
                a, b = i + 1, int(j[k]) + 1  # reverse tour[a:b], turning each stroke round
                order[a:b], flip[a:b] = order[a:b][::-1], ~flip[a:b][::-1]
                A[a:b], B[a:b] = B[a:b][::-1].copy(), A[a:b][::-1].copy()
                improved = True
    return [strokes[o][::-1] if f else strokes[o] for o, f in zip(order, flip)]


# --------------------------------------------------------------------------- the whole method
@dataclass
class OneLine:
    path: np.ndarray  # k x 2, picture pixels, y down
    strokes: list[np.ndarray]  # in drawing order
    drawn: float  # length along edges, pixels
    travel: float  # length of the jumps between strokes, including the closing one
    kind: str  # "line art" (centre lines traced) or "photo" (edges traced)


def one_line(gray: np.ndarray, detail: int = 5) -> OneLine:
    cfg = settings(detail)
    lines = line_art(gray, cfg.blur)
    kind = "line art" if lines is not None else "photo"
    raw = trace_strokes(lines if lines is not None else find_edges(gray, cfg.blur, cfg.strength))
    strokes = [s for s in raw if _length(s) >= cfg.min_length]
    if not strokes:
        raise ValueError("No clear edges found: try a higher Detail or a sharper picture.")
    strokes.sort(key=_length, reverse=True)
    strokes = [_smooth(s) for s in strokes[: cfg.max_strokes]]
    strokes = order_strokes(strokes)
    path = np.vstack(strokes)
    drawn = sum(_length(s) for s in strokes)
    travel = float(sum(np.hypot(*(b[0] - a[-1])) for a, b in zip(strokes, strokes[1:] + strokes[:1])))
    return OneLine(path=path, strokes=strokes, drawn=drawn, travel=travel, kind=kind)


def outline(gray: np.ndarray, detail: int = 5) -> tuple[np.ndarray, OneLine]:
    """The one-line path as an outline (x right, y up) for the Fourier code, plus the details."""
    res = one_line(gray, detail)
    return np.column_stack([res.path[:, 0], -res.path[:, 1]]), res


def preview(gray: np.ndarray, res: OneLine) -> np.ndarray:
    """RGB preview: the picture dimmed, the strokes in gold and the pen's jumps in thin red."""
    img = cv2.cvtColor((gray * 0.3).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    for a, b in zip(res.strokes, res.strokes[1:] + res.strokes[:1]):
        p, q = a[-1].round().astype(int), b[0].round().astype(int)
        cv2.line(img, tuple(int(v) for v in p), tuple(int(v) for v in q), (255, 77, 94), 1, cv2.LINE_AA)
    for s in res.strokes:
        cv2.polylines(img, [s.round().astype(np.int32).reshape(-1, 1, 2)], False, (255, 209, 102), 2, cv2.LINE_AA)
    return img
