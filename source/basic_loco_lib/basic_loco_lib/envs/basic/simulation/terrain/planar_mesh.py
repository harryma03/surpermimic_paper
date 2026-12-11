"""Merge grid faces that describe the same quantized terrain surface."""
import numpy as np


def merge_level_cells(vertices, faces, shape, horizontal_scale):
    rows, cols = shape
    points = vertices.reshape(rows, cols, 3)
    height = points[..., 2]
    level = (height[:-1, :-1] == height[1:, :-1]) & (height[:-1, :-1] == height[:-1, 1:])
    level &= height[:-1, :-1] == height[1:, 1:]
    # Keep all slope-corrected cells, including vertical stair risers, intact.
    x = np.linspace(0, (rows - 1) * horizontal_scale, rows).astype(np.float32)
    y = np.linspace(0, (cols - 1) * horizontal_scale, cols).astype(np.float32)
    regular = (points[..., 0] == x[:, None]) & (points[..., 1] == y[None, :])
    level &= regular[:-1, :-1] & regular[1:, :-1] & regular[:-1, 1:] & regular[1:, 1:]
    # Derive each face's original grid cell from its vertex indices rather than
    # depending on the converter's ordering of the two triangles per cell.
    face_grid = faces // cols
    face_col = faces % cols
    cell_row = face_grid.min(axis=1)
    cell_col = face_col.min(axis=1)
    remove = level[cell_row, cell_col]
    retained = faces[~remove]
    rectangles = []
    active = {}
    for row in range(rows - 1):
        mask = level[row]
        z = height[row, :-1]
        split = np.r_[True, (mask[1:] != mask[:-1]) | (z[1:] != z[:-1]), True]
        bounds = np.flatnonzero(split)
        next_active = {}
        for start, end in zip(bounds[:-1], bounds[1:]):
            if not mask[start]:
                continue
            key = (int(start), int(end), float(z[start]))
            first_row = active.pop(key, row)
            next_active[key] = first_row
        for (start, end, _), first_row in active.items():
            rectangles.append((first_row, row, start, end))
        active = next_active
    for (start, end, _), first_row in active.items():
        rectangles.append((first_row, rows - 1, start, end))
    rectangle_faces = []
    for r0, r1, c0, c1 in rectangles:
        a, b, c, d = r0 * cols + c0, r1 * cols + c0, r0 * cols + c1, r1 * cols + c1
        rectangle_faces.extend(((a, d, c), (a, b, d)))
    result = np.concatenate((retained, np.asarray(rectangle_faces, dtype=faces.dtype).reshape(-1, 3)))
    return result, {"before": len(faces), "after": len(result), "rectangles": len(rectangles)}


def merge_affine_cells(vertices, faces, shape, horizontal_scale, vertical_scale):
    """Also merge constant-slope patches and straight, slope-corrected risers.

    Work in the converter's integer coordinate lattice. A cell is eligible only
    when its four corners form a parallelogram; adjacent cells must have identical
    row AND column edge vectors. Their union is then exactly the replacement
    parallelogram in lattice coordinates, including its orientation and boundary.
    Curved patches, non-affine corners and their original triangles are retained.
    Vertices are never moved. As with level merging, re-triangulation can change
    floating-point interpolation and the contact manifold.
    """
    rows, cols = shape
    scale = np.asarray((horizontal_scale, horizontal_scale, vertical_scale))
    if np.any(scale <= 0) or vertices.shape != (rows * cols, 3):
        raise ValueError("Affine merging requires a valid heightfield grid and positive scales")
    lattice = np.rint(vertices / scale)
    # Reject non-grid input rather than silently snapping geometry to a grid.
    if not np.array_equal((lattice * scale).astype(vertices.dtype), vertices):
        raise ValueError("Terrain vertices do not match the converter's coordinate lattice")
    if np.max(np.abs(lattice)) > np.iinfo(np.int32).max // 4:
        raise ValueError("Terrain coordinate lattice exceeds the supported integer range")
    points = lattice.astype(np.int32).reshape(rows, cols, 3)
    del lattice
    edge_row = points[1:, :-1] - points[:-1, :-1]
    edge_col = points[:-1, 1:] - points[:-1, :-1]
    affine = np.all(points[1:, 1:] == points[:-1, :-1] + edge_row + edge_col, axis=2)
    vectors = np.concatenate((edge_row.reshape(-1, 3), edge_col.reshape(-1, 3)), axis=1)
    _, labels = np.unique(vectors, axis=0, return_inverse=True)
    del points, edge_row, edge_col, vectors
    labels = labels.reshape(rows - 1, cols - 1)
    labels[~affine] = -1

    active = {}
    rectangles = []
    for row in range(rows - 1):
        keys = labels[row]
        bounds = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1], True])
        next_active = {}
        for start, end in zip(bounds[:-1], bounds[1:]):
            if keys[start] < 0:
                continue
            key = (int(start), int(end), int(keys[start]))
            next_active[key] = active.pop(key, row)
        for (start, end, _), first_row in active.items():
            rectangles.append((first_row, row, start, end))
        active = next_active
    for (start, end, _), first_row in active.items():
        rectangles.append((first_row, rows - 1, start, end))

    cell_row = (faces // cols).min(axis=1)
    cell_col = (faces % cols).min(axis=1)
    retained = faces[~affine[cell_row, cell_col]]
    rect = np.asarray(rectangles, dtype=np.int64).reshape(-1, 4)
    a = rect[:, 0] * cols + rect[:, 2]
    b = rect[:, 1] * cols + rect[:, 2]
    c = rect[:, 0] * cols + rect[:, 3]
    d = rect[:, 1] * cols + rect[:, 3]
    merged = np.stack((a, d, c, a, b, d), axis=1).reshape(-1, 3).astype(faces.dtype)
    result = np.concatenate((retained, merged))
    return result, {"before": len(faces), "after": len(result), "rectangles": len(rectangles)}
