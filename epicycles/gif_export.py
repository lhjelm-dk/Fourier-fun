"""Render the drawing as an animated GIF or an MP4 video (same look as the on-screen animation).

Plain: one full drawing cycle with k circles.
Progressive: one cycle per stage (for example 1, 3, 5, 10 ... circles), ending with k circles;
the number of circles is shown in the corner.
"""

from __future__ import annotations

import io
from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

GOLD = (255, 209, 102)
XMAS = [(255, 77, 94), (61, 220, 132), (255, 209, 102)]
FPS = 15  # frames per second of drawing
MAX_FRAMES = 480  # keeps long GIFs to a sensible file size and render time
VIDEO_FPS = 24
VIDEO_MAX_FRAMES = 1440  # 60 s at 24 frames a second
N_CURVE = 8192  # curve samples: more than the highest frequency (at most 2048 turns)


def gif_stages(k: int, stages: Sequence[int] | None) -> list[int]:
    """The circle counts drawn, one cycle each: the chosen stages below k, then k itself."""
    return sorted({int(s) for s in (stages or []) if 1 <= s < k}) + [int(k)]


def _frames(
    coeffs, freqs, target, k, order, show_outline, outline_alpha, show_circles, show_arrows, christmas,
    size, frames, stages,
):
    """Yield every frame as an RGB image: frames + 1 per stage (the last one is the finished drawing)."""
    ks = gif_stages(k, stages)
    ss = 2  # draw at double size and scale down for smooth lines
    W = size * ss
    scale = W / 2 * 0.86

    def px(z: np.ndarray) -> list[tuple[float, float]]:
        return list(zip(W / 2 + z.real * scale, W / 2 - z.imag * scale))

    base = Image.new("RGB", (W, W), (0, 0, 0))
    if show_outline:
        g = int(255 * outline_alpha)
        zt = target[:, 0] + 1j * target[:, 1]
        ImageDraw.Draw(base).line(px(np.append(zt, zt[0])), fill=(g, g, g), width=3)
    font = ImageFont.load_default(size=15 * ss)

    for m in ks:
        c, f = coeffs[:m], freqs[:m]  # the m largest circles
        if order == "frequency":
            idx = np.lexsort((-f, np.abs(f)))
            c, f = c[idx], f[idx]
        # the full curve these circles draw, densely sampled
        spectrum = np.zeros(N_CURVE, dtype=complex)
        spectrum[f % N_CURVE] = c
        curve = np.fft.ifft(spectrum) * N_CURVE
        curve = np.append(curve, curve[0])
        for i in range(frames + 1):
            t = i / frames
            im = base.copy()
            d = ImageDraw.Draw(im)
            trail = px(curve[: int(round(t * N_CURVE)) + 1])
            if len(trail) > 1:
                if christmas:
                    band = 56
                    for j in range(0, len(trail) - 1, band):
                        d.line(trail[j : j + band + 1], fill=XMAS[(j // band) % 3], width=3 * ss, joint="curve")
                else:
                    d.line(trail, fill=GOLD, width=3 * ss, joint="curve")
            vec = c * np.exp(2j * np.pi * f * t)
            pts = px(np.concatenate([[0], np.cumsum(vec)]))
            if show_circles:
                for (x, y), r in zip(pts[:-1], np.abs(c) * scale):
                    if r >= 0.8:
                        d.ellipse([x - r, y - r, x + r, y + r], outline=(70, 82, 110), width=ss)
            if show_arrows:
                d.line(pts, fill=(185, 185, 185), width=ss)
            x, y = pts[-1]
            d.ellipse([x - 4 * ss, y - 4 * ss, x + 4 * ss, y + 4 * ss], fill=XMAS[0] if christmas else GOLD)
            if len(ks) > 1:
                d.text((14 * ss, 12 * ss), f"{m} circle{'s' if m > 1 else ''}", fill=(220, 220, 220), font=font)
            yield im.resize((size, size), Image.LANCZOS)


def _frame_count(seconds: float, n_stages: int, fps: float, cap: int) -> int:
    """Frames per stage for the requested drawing time."""
    total = int(min(cap, max(24, round(fps * seconds))))
    return max(12, total // n_stages)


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
    frames: int | None = None,
    seconds: float = 8.0,
    stages: Sequence[int] | None = None,
) -> bytes:
    """frames: frames per cycle (default: from seconds, at about 15 per second).
    stages: circle counts for progressive mode; None or empty draws one cycle with k circles."""
    n = len(gif_stages(k, stages))
    frames = frames or _frame_count(seconds, n, FPS, MAX_FRAMES)
    images = [im.quantize(colors=64, dither=Image.Dither.NONE) for im in _frames(
        coeffs, freqs, target, k, order, show_outline, outline_alpha, show_circles, show_arrows, christmas,
        size, frames, stages)]
    per_frame = int(1000 * seconds / (n * frames))
    durations = []
    for s in range(n):
        # pause on each finished stage; a longer one on the final drawing
        durations += [per_frame] * frames + [1500 if s == n - 1 else 600]
    buf = io.BytesIO()
    images[0].save(buf, format="GIF", save_all=True, append_images=images[1:], duration=durations,
                   loop=0, disposal=1)
    return buf.getvalue()


def render_mp4(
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
    size: int = 720,
    seconds: float = 8.0,
    stages: Sequence[int] | None = None,
) -> bytes:
    """The same animation as an H.264 MP4 (plays in browsers and on LinkedIn), 24 frames a second."""
    import os
    import tempfile

    import imageio_ffmpeg

    size -= size % 2  # H.264 needs even sides
    n = len(gif_stages(k, stages))
    frames = _frame_count(seconds, n, VIDEO_FPS, VIDEO_MAX_FRAMES)
    hold = [round(0.6 * VIDEO_FPS)] * (n - 1) + [round(1.5 * VIDEO_FPS)]  # pause after each stage
    fd, path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    try:
        writer = imageio_ffmpeg.write_frames(
            path, (size, size), fps=VIDEO_FPS, codec="libx264", pix_fmt_out="yuv420p", quality=7,
            macro_block_size=1, output_params=["-movflags", "+faststart"])
        writer.send(None)
        for i, im in enumerate(_frames(
                coeffs, freqs, target, k, order, show_outline, outline_alpha, show_circles, show_arrows,
                christmas, size, frames, stages)):
            data = np.asarray(im, dtype=np.uint8).tobytes()
            writer.send(data)
            stage, pos = divmod(i, frames + 1)
            if pos == frames:  # the finished drawing of this stage
                for _ in range(hold[stage]):
                    writer.send(data)
        writer.close()
        with open(path, "rb") as f:
            return f.read()
    finally:
        os.remove(path)
