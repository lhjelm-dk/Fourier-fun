"""Render the drawing as an animated GIF or an MP4 video (same look as the on-screen animation).

Plain: one full drawing cycle with k circles.
Progressive: one cycle per stage (for example 1, 3, 5, 10 ... circles), ending with k circles;
the number of circles is shown in the corner.

Timing: the requested seconds are the drawing time, shared between the stages. After each stage
the finished drawing is held for STAGE_PAUSE seconds (FINAL_PAUSE after the last), so the
playback length is drawing time + pauses. `gif_timing` and `video_timing` give the exact figures.
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import xy as xy_series

GOLD = (255, 209, 102)
BLUE = (110, 200, 255)
XMAS = [(255, 77, 94), (61, 220, 132), (255, 209, 102)]
FPS = 15  # frames per second of drawing
MAX_FRAMES = 480  # keeps long GIFs to a sensible file size and render time
VIDEO_FPS = 24
VIDEO_MAX_FRAMES = 1440  # 60 s at 24 frames a second
MIN_STAGE_FRAMES = 8  # fewer frames than this and a cycle is no longer an animation
STAGE_PAUSE = 0.5  # seconds the finished drawing is held after each stage but the last
FINAL_PAUSE = 1.5  # ... and after the last stage (both whole centiseconds and whole video frames)
N_CURVE = 8192  # curve samples: more than the highest frequency (at most 2048 turns)


def gif_stages(k: int, stages: Sequence[int] | None) -> list[int]:
    """The circle counts drawn, one cycle each: the chosen stages below k, then k itself."""
    return sorted({int(s) for s in (stages or []) if 1 <= s < k}) + [int(k)]


@dataclass(frozen=True)
class Timing:
    """Exact timing of an export."""

    stage_frames: tuple[int, ...]  # drawing frames in each stage
    frame_seconds: tuple[float, ...]  # how long each drawing frame is shown, all stages in order
    holds: tuple[float, ...]  # how long the finished drawing is shown after each stage

    @property
    def drawing(self) -> float:
        return float(sum(self.frame_seconds))

    @property
    def pauses(self) -> float:
        return float(sum(self.holds))

    @property
    def total(self) -> float:
        return self.drawing + self.pauses


def _split(total: int, parts: int) -> list[int]:
    """total split into parts whole numbers that differ by at most one."""
    return np.diff(np.round(np.linspace(0, total, parts + 1)).astype(int)).tolist()


def _holds(n_stages: int) -> tuple[float, ...]:
    return (STAGE_PAUSE,) * (n_stages - 1) + (FINAL_PAUSE,)


def gif_timing(seconds: float, n_stages: int, frames: int | None = None) -> Timing:
    """About FPS frames a second (fewer if MAX_FRAMES caps it). GIF delays are whole centiseconds
    (at least 2, or browsers slow the frame down); they are spread so the drawing time is exact."""
    if frames is None:
        frames = min(round(seconds * FPS / n_stages), MAX_FRAMES // n_stages)
        frames = max(MIN_STAGE_FRAMES, frames)
    count = frames * n_stages
    total_cs = max(round(seconds * 100), 2 * count)
    return Timing((frames,) * n_stages, tuple(c / 100 for c in _split(total_cs, count)), _holds(n_stages))


def video_timing(seconds: float, n_stages: int) -> Timing:
    """VIDEO_FPS frames a second; the drawing frames are shared out so the drawing time is exact
    to one frame (unless each stage would get fewer than MIN_STAGE_FRAMES)."""
    count = min(round(seconds * VIDEO_FPS), VIDEO_MAX_FRAMES)
    count = max(count, MIN_STAGE_FRAMES * n_stages)
    return Timing(tuple(_split(count, n_stages)), (1 / VIDEO_FPS,) * count, _holds(n_stages))


def _dashed(d: ImageDraw.ImageDraw, a, b, dash: float, width: int) -> None:
    """A dashed line from a to b."""
    a, b = np.asarray(a), np.asarray(b)
    n = int(np.hypot(*(b - a)) // (2 * dash)) + 1
    for i in range(n):
        p, q = a + (b - a) * i / n, a + (b - a) * (i + 0.5) / n
        d.line([tuple(p), tuple(q)], fill=(150, 150, 150), width=width)


def _frames(
    coeffs, freqs, target, k, order, show_outline, outline_alpha, show_circles, show_arrows, christmas,
    size, stage_frames, stages, xy=None,
):
    """Yield (stage index, finished, RGB image) for every frame: stage_frames[s] drawing frames per
    stage, then the finished drawing of that stage.
    xy: an XYSpectrum draws separate chains for x and y instead; k and stages then count steps."""
    ks = gif_stages(k, stages)
    ss = 2  # draw at double size and scale down for smooth lines
    W = size * ss
    scale, middle = W / 2 * 0.86, 0j
    if xy is not None:
        place = xy_series.layout(xy)
        left, right, bottom, top = place["box"]
        scale = W * 0.94 / max(right - left, top - bottom)
        middle = complex((left + right) / 2, (bottom + top) / 2)

    def px(z: np.ndarray) -> list[tuple[float, float]]:
        z = z - middle
        return list(zip(W / 2 + z.real * scale, W / 2 - z.imag * scale))

    def draw_chain(d, pts, radii, colour):
        if show_circles:
            for (x, y), r in zip(pts[:-1], radii * scale):
                if r >= 0.8:
                    d.ellipse([x - r, y - r, x + r, y + r], outline=colour, width=ss)
        if show_arrows:
            d.line(pts, fill=(185, 185, 185), width=ss)

    def dot(d, at, colour):
        x, y = at
        d.ellipse([x - 4 * ss, y - 4 * ss, x + 4 * ss, y + 4 * ss], fill=colour)

    base = Image.new("RGB", (W, W), (0, 0, 0))
    if show_outline:
        g = int(255 * outline_alpha)
        zt = target[:, 0] + 1j * target[:, 1]
        ImageDraw.Draw(base).line(px(np.append(zt, zt[0])), fill=(g, g, g), width=3)
    font = ImageFont.load_default(size=15 * ss)

    for s, (m, frames) in enumerate(zip(ks, stage_frames)):
        # the full curve these circles draw, densely sampled
        if xy is not None:
            curve = xy_series.curve(xy, m, N_CURVE) @ [1, 1j]
        else:
            c, f = coeffs[:m], freqs[:m]  # the m largest circles
            if order == "frequency":
                idx = np.lexsort((-f, np.abs(f)))
                c, f = c[idx], f[idx]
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
            pen = XMAS[0] if christmas else GOLD
            if xy is not None:
                tops, lefts = xy_series.chains(xy, m, t, place)
                at = px(np.array([complex(tops[-1].real, lefts[-1].imag)]))[0]
                tops, lefts = px(tops), px(lefts)
                draw_chain(d, tops, np.abs(xy.x[:m]), (66, 120, 153))
                draw_chain(d, lefts, np.abs(xy.y[:m]), (153, 125, 61))
                _dashed(d, tops[-1], at, 6 * ss, ss)
                _dashed(d, lefts[-1], at, 6 * ss, ss)
                dot(d, tops[-1], BLUE)
                dot(d, lefts[-1], GOLD)
                dot(d, at, pen if christmas else (255, 255, 255))
                d.text((14 * ss, 12 * ss), f"N = {m}", fill=(220, 220, 220), font=font)
            else:
                pts = px(np.concatenate([[0], np.cumsum(c * np.exp(2j * np.pi * f * t))]))
                draw_chain(d, pts, np.abs(c), (70, 82, 110))
                dot(d, pts[-1], pen)
                if len(ks) > 1:
                    d.text((14 * ss, 12 * ss), f"{m} circle{'s' if m > 1 else ''}", fill=(220, 220, 220),
                           font=font)
            yield s, i == frames, im.resize((size, size), Image.LANCZOS)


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
    xy: xy_series.XYSpectrum | None = None,
) -> bytes:
    """seconds: drawing time (pauses come on top, see gif_timing).
    frames: frames per cycle (default: from seconds, at about 15 per second).
    stages: circle counts for progressive mode; None or empty draws one cycle with k circles.
    xy: separate chains for x and y (coeffs and freqs are then not used; k and stages count steps)."""
    n = len(gif_stages(k, stages))
    timing = gif_timing(seconds, n, frames)
    # max coverage keeps the small blue and white dots of the X/Y view, which median cut turns grey
    method = Image.Quantize.MEDIANCUT if xy is None else Image.Quantize.MAXCOVERAGE
    images, durations = [], []
    delays = iter(timing.frame_seconds)
    for s, finished, im in _frames(
            coeffs, freqs, target, k, order, show_outline, outline_alpha, show_circles, show_arrows,
            christmas, size, timing.stage_frames, stages, xy):
        images.append(im.quantize(colors=64, method=method, dither=Image.Dither.NONE))
        durations.append(round(1000 * (timing.holds[s] if finished else next(delays))))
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
    xy: xy_series.XYSpectrum | None = None,
) -> bytes:
    """The same animation as an H.264 MP4 (plays in browsers and on LinkedIn), 24 frames a second.
    seconds: drawing time (pauses come on top, see video_timing)."""
    import os
    import tempfile

    import imageio_ffmpeg

    size -= size % 2  # H.264 needs even sides
    n = len(gif_stages(k, stages))
    timing = video_timing(seconds, n)
    fd, path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    try:
        writer = imageio_ffmpeg.write_frames(
            path, (size, size), fps=VIDEO_FPS, codec="libx264", pix_fmt_out="yuv420p", quality=7,
            macro_block_size=1, output_params=["-movflags", "+faststart"])
        writer.send(None)
        for s, finished, im in _frames(
                coeffs, freqs, target, k, order, show_outline, outline_alpha, show_circles, show_arrows,
                christmas, size, timing.stage_frames, stages, xy):
            data = np.asarray(im, dtype=np.uint8).tobytes()
            # a drawing frame shows for one video frame; the finished drawing for the whole pause
            for _ in range(round(timing.holds[s] * VIDEO_FPS) if finished else 1):
                writer.send(data)
        writer.close()
        with open(path, "rb") as f:
            return f.read()
    finally:
        os.remove(path)
