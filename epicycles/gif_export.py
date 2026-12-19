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

GOLD = (255, 209, 102)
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


def _frames(
    coeffs, freqs, target, k, order, show_outline, outline_alpha, show_circles, show_arrows, christmas,
    size, stage_frames, stages,
):
    """Yield (stage index, finished, RGB image) for every frame: stage_frames[s] drawing frames per
    stage, then the finished drawing of that stage."""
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

    for s, (m, frames) in enumerate(zip(ks, stage_frames)):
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
) -> bytes:
    """seconds: drawing time (pauses come on top, see gif_timing).
    frames: frames per cycle (default: from seconds, at about 15 per second).
    stages: circle counts for progressive mode; None or empty draws one cycle with k circles."""
    n = len(gif_stages(k, stages))
    timing = gif_timing(seconds, n, frames)
    images, durations = [], []
    delays = iter(timing.frame_seconds)
    for s, finished, im in _frames(
            coeffs, freqs, target, k, order, show_outline, outline_alpha, show_circles, show_arrows,
            christmas, size, timing.stage_frames, stages):
        images.append(im.quantize(colors=64, dither=Image.Dither.NONE))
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
                christmas, size, timing.stage_frames, stages):
            data = np.asarray(im, dtype=np.uint8).tobytes()
            # a drawing frame shows for one video frame; the finished drawing for the whole pause
            for _ in range(round(timing.holds[s] * VIDEO_FPS) if finished else 1):
                writer.send(data)
        writer.close()
        with open(path, "rb") as f:
            return f.read()
    finally:
        os.remove(path)
