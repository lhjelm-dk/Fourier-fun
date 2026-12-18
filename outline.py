"""Turn images and masks into one closed outline.

Used for uploaded pictures (silhouette and edge modes) and for the hand-built preset figures,
which are drawn as filled shapes on a mask first.
"""

from __future__ import annotations

import cv2
import numpy as np


def _resample_open(c: np.ndarray, spacing: float) -> np.ndarray:
    """Points along a closed contour, about `spacing` pixels apart."""
    closed = np.vstack([c, c[:1]]).astype(float)
    seg = np.hypot(*np.diff(closed, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(int(s[-1] / spacing), 8)
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.column_stack([np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])])


def join_contours(contours: list[np.ndarray], spacing: float = 2.0) -> np.ndarray:
    """Join several closed contours into one closed path.

    The largest contour is the trunk. Each other contour is spliced in at its nearest point:
    the path walks across a short bridge, goes round the contour and walks back. The bridges are
    drawn twice (out and back), so the result is a single closed curve with no long jumps.
    """
    parts = [_resample_open(c.reshape(-1, 2), spacing) for c in contours if len(c) >= 3]
    if not parts:
        raise ValueError("No outline found.")
    parts.sort(key=len, reverse=True)
    path = parts[0]
    rest = parts[1:]
    while rest:
        best = None
        for idx, part in enumerate(rest):
            zp = path[:, 0] + 1j * path[:, 1]
            zc = part[:, 0] + 1j * part[:, 1]
            d = np.abs(zp[:, None] - zc[None, :])
            i, j = np.unravel_index(np.argmin(d), d.shape)
            if best is None or d[i, j] < best[0]:
                best = (d[i, j], idx, i, j)
        _, idx, i, j = best
        part = np.roll(rest.pop(idx), -j, axis=0)
        loop = np.vstack([part, part[:1]])  # round the contour and back to its entry point
        path = np.vstack([path[: i + 1], loop, path[i:]])
    return path


def mask_to_outline(mask: np.ndarray, holes: bool = False, min_area_frac: float = 0.0005) -> np.ndarray:
    """Outline of a binary mask (uint8, nonzero = shape) as k x 2 points, x right / y up.

    holes=False keeps only outer borders; all separate blobs above min_area_frac are joined.
    """
    m = (mask > 0).astype(np.uint8) * 255
    mode = cv2.RETR_CCOMP if holes else cv2.RETR_EXTERNAL
    contours, _ = cv2.findContours(m, mode, cv2.CHAIN_APPROX_NONE)
    min_area = min_area_frac * m.shape[0] * m.shape[1]
    keep = [c for c in contours if cv2.contourArea(c) >= min_area or len(c) > 200]
    if not keep:
        raise ValueError("No shape found in the image.")
    path = join_contours(keep)
    return np.column_stack([path[:, 0], -path[:, 1]])  # flip so y points up


def largest_outline(mask: np.ndarray) -> np.ndarray:
    m = (mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("No shape found in the image.")
    c = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(float)
    return np.column_stack([c[:, 0], -c[:, 1]])


# --------------------------------------------------------------------------- uploaded images
def load_gray(image_bytes: bytes, max_side: int = 700) -> np.ndarray:
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Could not read the image.")
    if img.ndim == 3 and img.shape[2] == 4:  # transparent background counts as white
        alpha = img[:, :, 3:4].astype(float) / 255.0
        img = (img[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    scale = max_side / max(gray.shape)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return gray


def silhouette_mask(gray: np.ndarray, threshold: int | None, invert: bool) -> tuple[np.ndarray, int]:
    """Dark object on light background -> mask. threshold None = automatic (Otsu)."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    if threshold is None:
        used, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        used, mask = cv2.threshold(blur, threshold, 255, cv2.THRESH_BINARY_INV)
    if invert:
        mask = 255 - mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask, int(used)


def edge_mask(gray: np.ndarray, low: int, high: int) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, low, high)
    return cv2.dilate(edges, np.ones((2, 2), np.uint8))


def edges_to_outline(edges: np.ndarray, min_length: int = 40) -> np.ndarray:
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    keep = [c for c in contours if cv2.arcLength(c, True) >= min_length]
    if not keep:
        raise ValueError("No edges found: lower the edge thresholds.")
    keep.sort(key=lambda c: cv2.arcLength(c, True), reverse=True)
    keep = keep[:60]  # beyond this the joined path is mostly bridges
    path = join_contours(keep, spacing=2.5)
    return np.column_stack([path[:, 0], -path[:, 1]])


def outline_preview(gray: np.ndarray, outline: np.ndarray) -> np.ndarray:
    """RGB preview: the picture dimmed, the extracted outline in yellow."""
    base = cv2.cvtColor((gray * 0.35).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    pts = np.column_stack([outline[:, 0], -outline[:, 1]]).round().astype(np.int32)
    cv2.polylines(base, [pts.reshape(-1, 1, 2)], True, (255, 209, 102), 2, cv2.LINE_AA)
    return base
