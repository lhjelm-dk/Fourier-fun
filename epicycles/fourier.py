"""Fourier core: resampling, the discrete Fourier transform, reconstruction and accuracy measures.

A closed outline is a sequence of complex numbers z_n = x_n + i*y_n (n = 0..N-1). Its discrete
Fourier transform gives N rotating vectors (epicycles); added tip-to-tail they trace the outline.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

N_SAMPLES = 4096  # points per outline = number of available epicycles
MAX_EPICYCLES = 2000


# --------------------------------------------------------------------------- outline handling
def resample_closed(points: np.ndarray, n: int = N_SAMPLES) -> np.ndarray:
    """Resample a closed polyline (k x 2, x right / y up) to n points evenly spaced by arc length."""
    pts = np.asarray(points, dtype=float)
    if len(pts) < 3:
        raise ValueError("An outline needs at least 3 points.")
    closed = np.vstack([pts, pts[:1]])
    seg = np.hypot(*np.diff(closed, axis=0).T)
    keep = np.concatenate([[True], seg > 1e-12])  # drop repeated points
    closed = closed[keep]
    seg = np.hypot(*np.diff(closed, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= 0:
        raise ValueError("The outline has no length.")
    targets = np.linspace(0.0, s[-1], n, endpoint=False)
    x = np.interp(targets, s, closed[:, 0])
    y = np.interp(targets, s, closed[:, 1])
    return np.column_stack([x, y])


def smooth_closed(points: np.ndarray, strength: float) -> np.ndarray:
    """Circular Gaussian smoothing; strength is the kernel sigma as a % of the point count."""
    if strength <= 0:
        return points
    n = len(points)
    sigma = max(strength / 100.0 * n, 0.5)
    k = np.fft.fftfreq(n)
    kernel = np.exp(-2.0 * (np.pi * k * sigma) ** 2)  # Fourier transform of a Gaussian
    z = points[:, 0] + 1j * points[:, 1]
    zs = np.fft.ifft(np.fft.fft(z) * kernel)
    return np.column_stack([zs.real, zs.imag])


def normalise(points: np.ndarray) -> np.ndarray:
    """Centre on the mean and scale so the larger half-extent is 1."""
    pts = points - points.mean(axis=0)
    half = np.abs(pts).max()
    return pts / half if half > 0 else pts


def prepare(points: np.ndarray, smoothing: float = 0.0) -> np.ndarray:
    pts = resample_closed(points)
    pts = smooth_closed(pts, smoothing)
    pts = resample_closed(pts)  # smoothing shortens the path unevenly; even it out again
    return normalise(pts)


# --------------------------------------------------------------------------- transform
@dataclass(frozen=True)
class Spectrum:
    coeffs: np.ndarray  # complex, sorted by amplitude (largest first)
    freqs: np.ndarray  # integer frequencies matching coeffs
    target: np.ndarray  # n x 2 outline the coefficients reproduce


def transform(points: np.ndarray) -> Spectrum:
    z = points[:, 0] + 1j * points[:, 1]
    n = len(z)
    c = np.fft.fft(z) / n
    f = np.fft.fftfreq(n, d=1.0 / n).astype(int)
    order = np.argsort(-np.abs(c), kind="stable")
    return Spectrum(coeffs=c[order], freqs=f[order], target=points)


def switch_off(spec: Spectrum, off) -> Spectrum:
    """The same spectrum with the circles of the given frequencies switched off (radius 0).
    They keep their place in the chain, so the other circles stay as they were."""
    off = np.isin(spec.freqs, np.asarray(list(off), dtype=int))
    if not off.any():
        return spec
    return Spectrum(coeffs=np.where(off, 0, spec.coeffs), freqs=spec.freqs, target=spec.target)


def reconstruct(spec: Spectrum, k: int, n: int | None = None) -> np.ndarray:
    """The curve drawn by the k largest epicycles, sampled at n evenly spaced times."""
    n = n or len(spec.target)
    full = np.zeros(n, dtype=complex)
    c, f = spec.coeffs[:k], spec.freqs[:k]
    if n == len(spec.target):
        full[f % n] = c
        z = np.fft.ifft(full) * n
    else:
        t = np.arange(n) / n
        z = np.exp(2j * np.pi * np.outer(t, f)) @ c
    return np.column_stack([z.real, z.imag])


# --------------------------------------------------------------------------- accuracy
def _nearest(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """For each point of a, distance to the nearest point of b."""
    za = a[:, 0] + 1j * a[:, 1]
    zb = b[:, 0] + 1j * b[:, 1]
    out = np.empty(len(za))
    for i in range(0, len(za), 256):
        out[i : i + 256] = np.abs(za[i : i + 256, None] - zb[None, :]).min(axis=1)
    return out


IOU_RASTER = 400  # pixels per side of the grid the filled shapes are drawn on for IoU


def _filled_mask(points: np.ndarray, size: int = IOU_RASTER) -> np.ndarray:
    pix = ((points + 1.15) / 2.3 * size).round().astype(np.int32)
    mask = np.zeros((size, size), np.uint8)
    cv2.fillPoly(mask, [pix.reshape(-1, 1, 2)], 1)
    return mask.astype(bool)


def curve_measures(target: np.ndarray, recon: np.ndarray, iou_raster: int = IOU_RASTER) -> dict[str, float]:
    """How far a drawn curve is from the target: the distances and the area overlap, in %."""
    diag = float(np.hypot(*np.ptp(target, axis=0)))
    # thinned point sets keep this fast at 4096 samples (about 2 million distances each way);
    # distances are to the nearest sample, not the curve between samples, hence "approximate"
    d_tr = _nearest(target[::4], recon[::2])
    d_rt = _nearest(recon[::4], target[::2])
    m_t, m_r = _filled_mask(target, iou_raster), _filled_mask(recon, iou_raster)
    union = np.logical_or(m_t, m_r).sum()
    return {
        "mean_dev": 100.0 * 0.5 * (d_tr.mean() + d_rt.mean()) / diag,
        "hausdorff": 100.0 * max(d_tr.max(), d_rt.max()) / diag,
        "iou": 100.0 * np.logical_and(m_t, m_r).sum() / union if union else 100.0,
    }


def accuracy(spec: Spectrum, k: int, iou_raster: int = IOU_RASTER, off=()) -> dict[str, float]:
    """Four ways to say how well k epicycles replicate the outline, with the frequencies in
    `off` switched off."""
    recon = reconstruct(switch_off(spec, off), k)
    power = np.abs(spec.coeffs) ** 2
    nonzero = spec.freqs != 0
    total = power[nonzero].sum()
    on = nonzero & ~np.isin(spec.freqs, np.asarray(list(off), dtype=int))
    used = power[:k][on[:k]].sum()
    return {
        **curve_measures(spec.target, recon, iou_raster),
        "energy": 100.0 * used / total if total > 0 else 100.0,
    }


METRIC_LABELS = {
    "mean_dev": "Symmetric mean distance",
    "hausdorff": "Approximate Hausdorff distance",
    "energy": "Energy captured",
    "iou": "Area overlap (IoU)",
}

METRIC_HELP = {
    "mean_dev": "Average distance from the drawn curve to the target and from the target to the drawn "
    "curve (the mean of both directions), as a % of the outline's size (bounding-box diagonal). "
    "Lower is better.",
    "hausdorff": "The largest gap between the drawn curve and the target, as a % of the outline's size. "
    "Lower is better; it catches spikes that the average hides. Approximate: measured between "
    "sampled points (about 1000 against 2000), not the continuous curves.",
    "energy": "Share of the outline's total Fourier power (sum of squared circle radii) held by "
    "the circles in use. Higher is better.",
    "iou": f"Filled area shared by drawn curve and target divided by the area of either "
    f"(intersection over union). Higher is better. Both shapes are rasterised on a "
    f"{IOU_RASTER} × {IOU_RASTER} pixel grid, so the value depends on that resolution: "
    f"thin details and small errors count for less than a pixel.",
}
