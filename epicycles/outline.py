"""Turn images and masks into one closed outline.

Used for uploaded pictures (silhouette and edge modes) and for the hand-built preset figures,
which are drawn as filled shapes on a mask first.
"""

from __future__ import annotations

import io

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


def _nearest_pair(a: np.ndarray, b: np.ndarray, stride: int = 1) -> tuple[float, int, int]:
    """Closest pair between point sets a and b: (distance, index in a, index in b).
    With stride > 1 only every stride-th point is compared (fast and close enough)."""
    za = a[::stride, 0] + 1j * a[::stride, 1]
    zb = b[::stride, 0] + 1j * b[::stride, 1]
    best = (np.inf, 0, 0)
    for s in range(0, len(za), 1024):
        d = np.abs(za[s : s + 1024, None] - zb[None, :])
        i, j = np.unravel_index(np.argmin(d), d.shape)
        if d[i, j] < best[0]:
            best = (float(d[i, j]), (s + i) * stride, j * stride)
    return best


def join_contours(contours: list[np.ndarray], spacing: float = 2.0) -> np.ndarray:
    """Join several closed contours into one closed path.

    The largest contour is the trunk. Each other contour is spliced in at its nearest point:
    the path walks across a short bridge, goes round the contour and walks back. The bridges are
    drawn twice (out and back), so the result is a single closed curve with no long jumps.
    The nearest contour is joined first; each contour's nearest point on the path so far is
    kept up to date as contours are added, instead of measured again from scratch.
    """
    parts = [_resample_open(c.reshape(-1, 2), spacing) for c in contours if len(c) >= 3]
    if not parts:
        raise ValueError("No outline found.")
    parts.sort(key=len, reverse=True)
    stride = max(1, int(np.ceil(sum(len(p) for p in parts) / 8000)))  # thin out very large inputs
    path = parts[0]
    rest = parts[1:]
    # for each remaining contour: (distance, nearest point on the path, index in the contour)
    near = []
    for part in rest:
        d, i, j = _nearest_pair(path, part, stride)
        near.append((d, path[i], j))
    while rest:
        idx = min(range(len(rest)), key=lambda n: near[n][0])
        _, anchor, j = near.pop(idx)
        part = np.roll(rest.pop(idx), -j, axis=0)
        i = int(np.argmin(np.hypot(*(path - anchor).T)))
        loop = np.vstack([part, part[:1]])  # round the contour and back to its entry point
        path = np.vstack([path[: i + 1], loop, path[i:]])
        for n, other in enumerate(rest):  # the new contour may now be the nearest point
            d, i, jj = _nearest_pair(part, other, stride)
            if d < near[n][0]:
                near[n] = (d, part[i], jj)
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


# --------------------------------------------------------------------------- hand-drawn strokes
def _resample_polyline(p: np.ndarray, spacing: float) -> np.ndarray:
    """Points along an open polyline, about `spacing` apart, keeping both ends."""
    seg = np.hypot(*np.diff(p, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    keep = np.concatenate([[True], seg > 1e-9])  # drop repeated points
    p, s = p[keep], s[keep]
    n = max(int(s[-1] / spacing), 1) + 1
    t = np.linspace(0, s[-1], n)
    return np.column_stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])])


def paths_to_outline(paths: list, close_gap: float = 0.2, max_parts: int = 150) -> np.ndarray:
    """Join open or closed paths (k x 2 points in pixel-sized units, y down) into one closed path, y up.

    paths holds point arrays, or (points, closed) pairs. A path marked closed, or whose ends nearly
    meet (gap below close_gap of its own size), is a loop. Any other path is walked there and
    back, so no straight line is drawn from its end to its start. Separate paths are then joined
    like image contours: by short bridges walked out and back, never end to start.
    """
    parts = []
    for item in paths:
        pts, closed = item if isinstance(item, tuple) else (item, False)
        p = np.asarray(pts, float).reshape(-1, 2)
        if len(p) < 2 or np.ptp(p, axis=0).max() < 1.0:
            continue  # a dot, not a path
        p = _resample_polyline(p, 2.0)
        if len(p) < 3:
            continue
        diag = float(np.hypot(*np.ptp(p, axis=0)))
        gap = float(np.hypot(*(p[-1] - p[0])))
        parts.append(p if closed or gap <= close_gap * diag else np.vstack([p, p[-2:0:-1]]))
    if not parts:
        raise ValueError("The shape is too small or empty.")
    parts.sort(key=len, reverse=True)
    path = join_contours(parts[:max_parts])  # beyond this the joined path is mostly bridges
    return np.column_stack([path[:, 0], -path[:, 1]])


def strokes_to_outline(strokes: list, aspect: float = 1.0) -> np.ndarray:
    """Join hand-drawn strokes (points in 0..1 pad coordinates, y down) into one closed path, y up."""
    size = 1000.0  # work in pad pixels so join_contours' spacing applies
    try:
        return paths_to_outline([np.asarray(st, float).reshape(-1, 2) * [aspect * size, size] for st in strokes])
    except ValueError:
        raise ValueError("The drawing is too small: draw a larger shape.") from None


# --------------------------------------------------------------------------- uploaded images
MAX_UPLOAD_MB = 15  # file size
MAX_PIXELS = 40_000_000  # width × height, checked before the image is decoded
MAX_SIDE = 12_000


def _to_8bit(img: np.ndarray) -> np.ndarray:
    """Scale 16-bit or floating-point pixels to 0..255, keeping the full range of the format."""
    if img.dtype == np.uint8:
        return img
    if img.dtype == np.uint16:
        return (img.astype(np.float32) / 257.0).round().astype(np.uint8)
    f = img.astype(np.float32)
    top = 1.0 if f.max() <= 1.0 else float(f.max())  # float images are 0..1, or else use their max
    return np.clip(f / top * 255.0, 0, 255).round().astype(np.uint8)


def check_file_size(data: bytes) -> None:
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"The file is larger than {MAX_UPLOAD_MB} MB: please use a smaller one.")


def check_image_size(image_bytes: bytes) -> tuple[int, int]:
    """Refuse files and images that are too large, reading only the header. Returns (width, height)."""
    from PIL import Image, UnidentifiedImageError

    check_file_size(image_bytes)
    try:
        with Image.open(io.BytesIO(image_bytes)) as im:
            w, h = im.size
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise ValueError("Could not read the image (or it is far too large).") from None
    if w * h > MAX_PIXELS or max(w, h) > MAX_SIDE:
        raise ValueError(f"The image is {w} × {h} pixels; the limit is {MAX_SIDE} pixels a side and "
                         f"{MAX_PIXELS // 1_000_000} megapixels. Please scale it down.")
    return w, h


def load_gray(image_bytes: bytes, max_side: int = 700) -> np.ndarray:
    """8-bit grayscale picture, at most max_side pixels a side. Handles 8- and 16-bit images,
    grayscale or colour, with or without transparency (transparent counts as white)."""
    check_image_size(image_bytes)
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Could not read the image.")
    img = _to_8bit(img)
    if img.ndim == 3 and img.shape[2] == 2:  # grayscale + alpha
        g, a = img[:, :, 0], img[:, :, 1]
        img = np.dstack([g, g, g, a])
    if img.ndim == 3 and img.shape[2] == 4:  # transparent background counts as white
        alpha = img[:, :, 3:4].astype(float) / 255.0
        img = (img[:, :, :3] * alpha + 255 * (1 - alpha)).round().astype(np.uint8)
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
