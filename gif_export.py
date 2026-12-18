"""Render one full drawing cycle as an animated GIF (same look as the on-screen animation)."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageDraw

GOLD = (255, 209, 102)
XMAS = [(255, 77, 94), (61, 220, 132), (255, 209, 102)]


def render_gif(
    coeffs: np.ndarray,
    freqs: np.ndarray,
    target: np.ndarray,
    k: int,
    order: str = "size",
    show_outline: bool = True,
    outline_alpha: float = 0.5,
    show_circles: bool = True,
    show_arrows: bool = True,
    christmas: bool = False,
    size: int = 600,
    frames: int = 96,
    seconds: float = 8.0,
) -> bytes:
    ss = 2  # draw at double size and scale down for smooth lines
    W = size * ss
    scale = W / 2 * 0.86
    c, f = coeffs[:k], freqs[:k]
    if order == "frequency":
        idx = np.lexsort((-f, np.abs(f)))
        c, f = c[idx], f[idx]

    def px(z: np.ndarray) -> list[tuple[float, float]]:
        return list(zip(W / 2 + z.real * scale, W / 2 - z.imag * scale))

    # the full curve these circles draw, densely sampled
    n_curve = 8192  # more samples than the highest frequency (at most 2048 turns)
    spectrum = np.zeros(n_curve, dtype=complex)
    spectrum[f % n_curve] = c
    curve = np.fft.ifft(spectrum) * n_curve
    curve = np.append(curve, curve[0])

    base = Image.new("RGB", (W, W), (0, 0, 0))
    if show_outline:
        g = int(255 * outline_alpha)
        zt = target[:, 0] + 1j * target[:, 1]
        ImageDraw.Draw(base).line(px(np.append(zt, zt[0])), fill=(g, g, g), width=3)

    images = []
    for i in range(frames + 1):
        t = i / frames
        im = base.copy()
        d = ImageDraw.Draw(im)
        upto = int(round(t * n_curve)) + 1
        trail = px(curve[:upto])
        if len(trail) > 1:
            if christmas:
                band = 56
                for j in range(0, len(trail) - 1, band):
                    d.line(trail[j : j + band + 1], fill=XMAS[(j // band) % 3], width=3 * ss, joint="curve")
            else:
                d.line(trail, fill=GOLD, width=3 * ss, joint="curve")
        vec = c * np.exp(2j * np.pi * f * t)
        chain = np.concatenate([[0], np.cumsum(vec)])
        pts = px(chain)
        if show_circles:
            for (x, y), r in zip(pts[:-1], np.abs(c) * scale):
                if r >= 0.8:
                    d.ellipse([x - r, y - r, x + r, y + r], outline=(70, 82, 110), width=ss)
        if show_arrows:
            d.line(pts, fill=(185, 185, 185), width=ss)
        x, y = pts[-1]
        d.ellipse([x - 4 * ss, y - 4 * ss, x + 4 * ss, y + 4 * ss], fill=XMAS[0] if christmas else GOLD)
        images.append(im.resize((size, size), Image.LANCZOS).quantize(colors=64, dither=Image.Dither.NONE))

    durations = [int(1000 * seconds / frames)] * frames + [1500]
    buf = io.BytesIO()
    images[0].save(buf, format="GIF", save_all=True, append_images=images[1:], duration=durations,
                   loop=0, disposal=1)
    return buf.getvalue()
