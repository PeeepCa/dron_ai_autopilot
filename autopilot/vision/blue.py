"""Whether the blue track line goes on behind a gate."""

import numpy as np

from autopilot.camera import HEIGHT, WIDTH, project

SLOPES = np.arange(-0.3, 0.31, 0.1)  # down is positive
_DISTANCES = np.repeat((1.5, 2.0, 2.5, 3.0, 3.5), 9)  # m behind the gate
_SIDEWAYS = _DISTANCES * np.tile(np.tan(np.radians(range(-60, 61, 15))), 5)


def blue_beyond(frame, attitude, offset, yaw):
    """For each slope the share of blue among points behind a gate; nan if fewer than 8 are seen.

    `offset` is from the camera to the gate's centre in NED; `yaw` may point either way.
    """
    n = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    if n @ offset < 0:
        n = -n
    right = np.array([-n[1], n[0], 0.0])
    points = np.tile(offset + np.outer(_DISTANCES, n) + np.outer(_SIDEWAYS, right),
                     (len(SLOPES), 1, 1))
    points[..., 2] += 0.6 + np.outer(SLOPES, _DISTANCES)
    # Where the ray to the point crosses the gate's plane: through the opening or past the frame.
    cross = points * ((offset @ n) / (points @ n))[..., None] - offset
    side, high = np.abs(cross @ right), np.abs(cross[..., 2])
    clear = ((side < 0.6) & (high < 0.6)) | (side > 1.5) | (high > 1.5)
    pixels, depth = project(points.reshape(-1, 3), np.zeros(3), attitude)
    pixels = pixels.reshape(*clear.shape, 2)
    clear &= depth.reshape(clear.shape) > 0.1
    clear &= (pixels >= 0).all(-1) & (pixels < (WIDTH - 1, HEIGHT - 1)).all(-1)
    shares = []
    for at, seen in zip(pixels, clear):
        x, y = at[seen].round().astype(int).T
        b, g, r = frame[y, x].astype(int).T
        shares.append(float(((b - r > 25) & (g - r > 15)).mean()) if len(x) >= 8 else np.nan)
    return shares
