"""Render every preset (target outline in grey, 50-epicycle reconstruction in yellow) to one PNG."""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fourier  # noqa: E402
import shapes  # noqa: E402

K = int(sys.argv[2]) if len(sys.argv) > 2 else 50
cell = 260
names = list(shapes.ALL)
cols = 5
rows = -(-len(names) // cols)
sheet = np.zeros((rows * cell, cols * cell, 3), np.uint8)
for i, name in enumerate(names):
    t0 = time.time()
    pts = fourier.prepare(shapes.ALL[name]())
    spec = fourier.transform(pts)
    rec = fourier.reconstruct(spec, K)
    acc = fourier.accuracy(spec, K)
    r, c = divmod(i, cols)
    def px(p):
        return np.column_stack([c * cell + cell / 2 + p[:, 0] * cell * 0.42,
                                r * cell + cell / 2 - p[:, 1] * cell * 0.42 + 8]).round().astype(np.int32)
    cv2.polylines(sheet, [px(pts).reshape(-1, 1, 2)], True, (120, 120, 120), 1, cv2.LINE_AA)
    cv2.polylines(sheet, [px(rec).reshape(-1, 1, 2)], True, (102, 209, 255), 1, cv2.LINE_AA)
    cv2.putText(sheet, f"{name[:18]} {acc['iou']:.0f}%", (c * cell + 6, r * cell + 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    print(f"{name:22s} {time.time()-t0:5.2f}s  " + "  ".join(f"{k}={v:.1f}" for k, v in acc.items()))
cv2.imwrite(sys.argv[1], sheet)
