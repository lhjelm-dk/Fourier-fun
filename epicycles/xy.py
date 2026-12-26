"""Separate Fourier series for x and y: two chains of circles that share one pen.

    x(t) = a_0 + sum a_k cos(2 pi k t) + b_k sin(2 pi k t)
    y(t) = c_0 + sum c_k cos(2 pi k t) + d_k sin(2 pi k t),    k = 1 ... N

Each pair of numbers is one circle: a cos + b sin is the real part of (a - ib) e^{i 2 pi k t}, so
the radius is sqrt(a^2 + b^2). With the same N the curve is the one drawn by the single chain
using every frequency from -N to N; only the machine that draws it is different.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from . import fourier

GAP = 0.18  # space between the figure and each chain (the figure's half-size is 1)


@dataclass(frozen=True)
class XYSpectrum:
    x: np.ndarray  # a_k - i b_k for k = 1, 2, ...
    y: np.ndarray  # c_k - i d_k
    centre: tuple[float, float]  # a_0, c_0
    target: np.ndarray  # n x 2 outline the coefficients reproduce


def transform(points: np.ndarray) -> XYSpectrum:
    n = len(points)
    full = np.fft.rfft(points, axis=0) / n
    series = 2 * full[1 : (n + 1) // 2]  # k and -k together; leaves out the Nyquist term
    return XYSpectrum(series[:, 0], series[:, 1], (float(full[0, 0].real), float(full[0, 1].real)), points)


def switch_off(spec: XYSpectrum, off) -> XYSpectrum:
    """Set the radius of the circles in `off` to 0; each is ("x" or "y", step k)."""
    if not off:
        return spec
    axes = {"x": spec.x.copy(), "y": spec.y.copy()}
    for axis, k in off:
        axes[axis][k - 1] = 0
    return replace(spec, x=axes["x"], y=axes["y"])


def curve(spec: XYSpectrum, steps: int, n: int) -> np.ndarray:
    """The curve drawn by steps 1 ... `steps` of both chains, at n evenly spaced times."""
    half = np.zeros((n // 2 + 1, 2), dtype=complex)
    half[0] = spec.centre
    half[1 : steps + 1, 0] = spec.x[:steps] / 2
    half[1 : steps + 1, 1] = spec.y[:steps] / 2
    return np.fft.irfft(half * n, n, axis=0)


def accuracy(spec: XYSpectrum, steps: int, off=()) -> dict[str, float]:
    """The same four measures as fourier.accuracy."""
    on = switch_off(spec, off)

    def power(s, m=None):
        return float((np.abs(s.x[:m]) ** 2).sum() + (np.abs(s.y[:m]) ** 2).sum())

    total = power(spec)
    return {
        **fourier.curve_measures(spec.target, curve(on, steps, len(spec.target))),
        "energy": 100.0 * power(on, steps) / total if total > 0 else 100.0,
    }


def chains(spec: XYSpectrum, steps: int, t: float, layout: dict) -> tuple[np.ndarray, np.ndarray]:
    """Joints of both chains at time t as complex positions (first the fixed centre, last the tip).
    The x chain sits above the figure and its tip has the pen's x; the y chain sits to the left,
    turned a quarter so that its tip has the pen's y."""
    turn = np.exp(2j * np.pi * np.arange(1, steps + 1) * t)
    top = np.concatenate([[0], np.cumsum(spec.x[:steps] * turn)])
    left = np.concatenate([[0], np.cumsum(1j * spec.y[:steps] * turn)])
    return complex(*layout["x"]) + top, complex(*layout["y"]) + left


def layout(spec: XYSpectrum) -> dict:
    """Where the chains' fixed centres go, and the box (left, right, bottom, top) holding the
    figure and both chains for every number of steps."""
    k = min(len(spec.x), fourier.MAX_EPICYCLES)
    turn = np.exp(2j * np.pi * np.outer(np.linspace(0, 1, 180, endpoint=False), np.arange(1, k + 1)))

    def reach(coeffs):
        """Along the axis: furthest the chain's joints go; across it: the same with the circles."""
        joints = np.cumsum(coeffs[:k] * turn, axis=1)
        before = np.concatenate([np.zeros((len(turn), 1)), joints[:, :-1]], axis=1)
        r = np.abs(coeffs[:k])
        return (joints.real.min(), joints.real.max(), (before.real - r).min(), (before.real + r).max(),
                (before.imag - r).min(), (before.imag + r).max())

    x0, y0 = spec.centre
    x_lo, x_hi, x_left, x_right, x_down, x_up = reach(spec.x)
    y_lo, y_hi, y_down, y_up, y_in, y_out = reach(spec.y)  # turned a quarter: across = to the left
    fig_top = max(float(spec.target[:, 1].max()), y0 + y_hi)
    fig_left = min(float(spec.target[:, 0].min()), x0 + x_lo)
    cy = fig_top + GAP - x_down
    cx = fig_left - GAP + y_in
    box = (min(cx - y_out, x0 + x_left),
           max(float(spec.target[:, 0].max()), x0 + x_hi, x0 + x_right),
           min(float(spec.target[:, 1].min()), y0 + y_lo, y0 + y_down),
           max(cy + x_up, y0 + y_up))
    return {"x": [float(x0), float(cy)], "y": [float(cx), float(y0)], "box": [float(v) for v in box]}
