"""D5W Gym heightfield rules, independent of the Isaac Gym runtime.

Matches D5W_Train's six terrain families, integer quantization, column order,
row/num_rows difficulty and stair border. The caller chooses grid resolution.
"""
import numpy as np
from scipy.interpolate import RectBivariateSpline


def tile(kind, difficulty, size=(8.0, 8.0), horizontal_scale=0.05, vertical_scale=0.005):
    nx, ny = (int(s / horizontal_scale) for s in size)
    h = np.zeros((nx, ny), dtype=np.int16)
    if kind == 0:
        amplitude = 0.01 + 0.08 * difficulty
        levels = np.arange(int(-amplitude / vertical_scale), int(amplitude / vertical_scale) + 1)
        coarse = np.random.choice(levels, (int(size[0] / 0.2), int(size[1] / 0.2)))
        # interp2d(linear)'s regular-grid replacement, with the same axis order.
        interp = RectBivariateSpline(np.linspace(0, size[0], coarse.shape[0]),
                                     np.linspace(0, size[1], coarse.shape[1]), coarse, kx=1, ky=1)
        h[:] = np.rint(interp(np.linspace(0, size[0], nx), np.linspace(0, size[1], ny)))
    elif kind == 1:
        slope = difficulty * 0.7
        x = (nx // 2 - np.abs(nx // 2 - np.arange(nx))) / (nx // 2)
        y = (ny // 2 - np.abs(ny // 2 - np.arange(ny))) / (ny // 2)
        peak = int(slope * (horizontal_scale / vertical_scale) * (nx / 2))
        h[:] = peak * x[:, None] * y[None, :]
        p = int(3.0 / horizontal_scale / 2)
        edge = h[nx // 2 - p, ny // 2 - p]
        h[:] = np.clip(h, min(edge, 0), max(edge, 0))
    elif kind == 2:
        a = int(0.5 * (0.1 + 0.3 * difficulty) / vertical_scale)
        divisor = ny / (3 * np.pi * 2)
        h[:] = a * (np.sin(np.arange(nx)[:, None] / divisor) + np.cos(np.arange(ny)[None, :] / divisor))
    elif kind in (3, 4):
        step = int(0.31 / horizontal_scale)
        height = int((0.05 + 0.2 * difficulty) * (-1 if kind == 3 else 1) / vertical_scale)
        border = int(0.31 / horizontal_scale)
        x0, x1, y0, y1, z = border, nx - border, border, ny - border, 0
        while x1 - x0 > int(3.0 / horizontal_scale) and y1 - y0 > int(3.0 / horizontal_scale):
            x0, x1, y0, y1 = x0 + step, x1 - step, y0 + step, y1 - step
            z += height
            h[x0:x1, y0:y1] = z
    elif kind == 5:
        height = int((0.05 + 0.2 * difficulty) / vertical_scale)
        widths = range(int(1.0 / horizontal_scale), int(2.0 / horizontal_scale), 4)
        for _ in range(20):
            w, length = np.random.choice(widths), np.random.choice(widths)
            x, y = np.random.choice(range(0, nx - w, 4)), np.random.choice(range(0, ny - length, 4))
            h[x:x + w, y:y + length] = np.random.choice([-height, -height // 2, height // 2, height])
        p = int(3.0 / horizontal_scale)
        h[(nx - p) // 2:(nx + p) // 2, (ny - p) // 2:(ny + p) // 2] = 0
    else:
        raise ValueError(f"Unknown D5W terrain type {kind}")
    return h


def build_grid(rows=10, cols=20, size=(8.0, 8.0), border_width=25.0,
               horizontal_scale=0.05, vertical_scale=0.005):
    nx, ny = (int(s / horizontal_scale) for s in size)
    border = int(border_width / horizontal_scale)
    heights = np.zeros((rows * nx + 2 * border, cols * ny + 2 * border), dtype=np.int16)
    origins = np.zeros((rows, cols, 3))
    bounds = np.cumsum([0.2, 0.2, 0.1, 0.2, 0.1, 0.2])
    for col in range(cols):
        choice = col / cols + 0.001
        kind = int(np.searchsorted(bounds, choice, side="right"))
        for row in range(rows):
            h = tile(kind, row / rows, size, horizontal_scale, vertical_scale)
            if kind == 1 and choice < (bounds[0] + bounds[1]) / 2:
                # Gym computes the signed slope before truncating its heights.
                h = -h
            x, y = border + row * nx, border + col * ny
            heights[x:x + nx, y:y + ny] = h
            x0, x1 = int((size[0] / 2 - 1) / horizontal_scale), int((size[0] / 2 + 1) / horizontal_scale)
            y0, y1 = int((size[1] / 2 - 1) / horizontal_scale), int((size[1] / 2 + 1) / horizontal_scale)
            origins[row, col] = [(row + 0.5) * size[0], (col + 0.5) * size[1],
                                 h[x0:x1, y0:y1].max() * vertical_scale]
    return heights, origins
