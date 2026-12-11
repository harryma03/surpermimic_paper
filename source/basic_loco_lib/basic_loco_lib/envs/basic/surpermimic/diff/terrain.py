"""Global height queries (v5) and legacy replay-local patches (v3/v4).

Legacy context suffix: anchor xy (2), yaw cosine/sine (2), ray heights (187).
Patches stay fixed during imagination; queries use bilinear interpolation.
Outside the observed patch, heights clamp and survival decays to prevent the
actor from exploiting unobserved terrain. Vertical stair faces remain an
approximation of the actual collision mesh.
"""
from basic_loco_lib.algo.surpermimic.constants import constant_like
import torch
import hashlib

HEIGHT_COUNT = 187
TERRAIN_CONTEXT_DIM = 4 + HEIGHT_COUNT


def wm_grid_shape(spacing):
    """Static shapes keep all three grids compatible with fullgraph compilation."""
    if spacing == 0.1:
        return 17, 11
    if spacing == 0.05:
        return 33, 21
    if spacing == 0.04:
        return 41, 26
    raise ValueError('WM terrain spacing must be 0.1, 0.05 or 0.04 metres')


class GlobalHeightField:
    """Shared x-major Gym map; replay supplies each transition's world origin.

    The v5 context suffix stores origin xyz, one reserved value, then the real
    scan. The origin belongs to the transition, not the current curriculum tile.
    """
    def __init__(self, heights, minimum, resolution):
        if heights.ndim != 2 or min(heights.shape) < 2 or resolution <= 0:
            raise ValueError('Global terrain needs a 2D map and positive resolution')
        self.heights = heights.detach().float().contiguous()
        if not torch.isfinite(self.heights).all():
            raise ValueError('Global terrain contains non-finite heights')
        self.minimum = tuple(float(x) for x in minimum)
        self.resolution = float(resolution)
        self.digest = hashlib.sha256(self.heights.cpu().numpy().tobytes()).hexdigest()

    def to(self, device):
        import copy
        result = copy.copy(self)
        result.heights = self.heights.to(device)
        return result

    def metadata(self):
        return dict(shape=list(self.heights.shape), minimum=list(self.minimum),
                    resolution=self.resolution, sha256=self.digest)

    def sample(self, points, origins, *, interpolate=True):
        while origins.ndim < points.ndim:
            origins = origins.unsqueeze(-2)
        uv = (points[..., :2] + origins[..., :2] - constant_like(points, self.minimum)) / self.resolution
        uv = torch.minimum(uv.clamp(min=0), constant_like(uv, self.heights.shape)-1)
        if not interpolate:
            index = uv.long()
            return self.heights[index[..., 0], index[..., 1]] - origins[..., 2]
        lower = torch.minimum(uv.floor().long(), constant_like(uv, self.heights.shape, dtype=torch.long)-2)
        fx, fy = (uv-lower).unbind(-1)
        x, y = lower.unbind(-1)
        h = self.heights
        return ((h[x,y]*(1-fx)+h[x+1,y]*fx)*(1-fy)
                +(h[x,y+1]*(1-fx)+h[x+1,y+1]*fx)*fy) - origins[..., 2]

    def scan(self, state, origins, *, interpolate=True, spacing=0.1):
        p, R = state[:2]
        c, s = R[..., 0, 0], R[..., 1, 0]
        norm = (c.square()+s.square()).clamp(min=1e-8).sqrt()
        c, s = c/norm, s/norm
        offsets = grid_offsets(p, spacing)
        points = torch.stack((c[..., None]*offsets[:,0]-s[..., None]*offsets[:,1],
                              s[..., None]*offsets[:,0]+c[..., None]*offsets[:,1]), -1)
        return self.sample(points+p[...,None,:2], origins, interpolate=interpolate)

    def model_patch(self, state, context_suffix, *, spacing=0.1):
        heights = self.scan(state, context_suffix[..., :3], spacing=spacing)
        anchor = torch.zeros_like(context_suffix[..., :4])
        anchor[..., 2] = 1.
        return torch.cat((anchor, heights-state[0][...,2:3]), -1)

    def coverage(self, state, origins):
        xy = state[0][...,:2]+origins[...,:2]
        low = xy-constant_like(xy, self.minimum)
        high = constant_like(xy, self.minimum)+constant_like(xy, self.heights.shape).sub(1)*self.resolution-xy
        return torch.sigmoid(torch.minimum(low, high).amin(-1)/.02)


def grid_offsets(like, spacing=0.1):
    nx, ny = wm_grid_shape(spacing)
    y, x = torch.meshgrid(torch.arange(ny, device=like.device, dtype=like.dtype),
                          torch.arange(nx, device=like.device, dtype=like.dtype), indexing='ij')
    return torch.stack((x.flatten() * spacing - .8, y.flatten() * spacing - .5), -1)


def local_xy(points, patch):
    delta = points[..., :2] - patch[..., None, :2]
    c, s = patch[..., 2:3], patch[..., 3:4]
    return torch.stack((c * delta[..., 0] + s * delta[..., 1],
                        -s * delta[..., 0] + c * delta[..., 1]), -1)


def sample_heights(points, patch):
    xy = local_xy(points, patch)
    uv = (xy + constant_like(xy, [0.8, 0.5])) * 10
    uv = torch.minimum(uv.clamp(min=0), constant_like(uv, [16.0, 10.0]))
    lower = torch.minimum(uv.floor().long(), constant_like(uv, [15, 9], dtype=torch.long))
    frac = uv - lower
    x, y = lower.unbind(-1)
    fx, fy = frac.unbind(-1)
    heights = patch[..., 4:]
    h00 = heights.gather(-1, y * 17 + x)
    h10 = heights.gather(-1, y * 17 + x + 1)
    h01 = heights.gather(-1, (y + 1) * 17 + x)
    h11 = heights.gather(-1, (y + 1) * 17 + x + 1)
    return (h00 * (1-fx) + h10 * fx) * (1-fy) + (h01 * (1-fx) + h11 * fx) * fy


def scanned_heights(state, patch):
    """Resample the replay patch at the current imagined scanner pose."""
    p, R = state[:2]
    c, s = R[..., 0, 0], R[..., 1, 0]
    norm = (c.square() + s.square()).clamp(min=1e-8).sqrt()
    c, s = c / norm, s / norm
    offsets = grid_offsets(p)
    x = c[..., None] * offsets[:, 0] - s[..., None] * offsets[:, 1]
    y = s[..., None] * offsets[:, 0] + c[..., None] * offsets[:, 1]
    points = torch.stack((x, y), -1) + p[..., None, :2]
    return sample_heights(points, patch)


def model_patch(state, patch):
    """Express the anchor/height data relative to current pose for dynamics."""
    p, R = state[:2]
    c, s = R[..., 0, 0], R[..., 1, 0]
    norm = (c.square() + s.square()).clamp(min=1e-8).sqrt()
    c, s = c / norm, s / norm
    delta = patch[..., :2] - p[..., :2]
    return torch.cat((torch.stack((c*delta[..., 0]+s*delta[..., 1],
                                   -s*delta[..., 0]+c*delta[..., 1],
                                   c*patch[..., 2]+s*patch[..., 3],
                                   c*patch[..., 3]-s*patch[..., 2]), -1),
                      patch[..., 4:] - p[..., 2:3]), -1)


def patch_from_hits(hits, root_pos, rotation, origins):
    """Encode finite ray heights; fill isolated misses from the valid scan mean.

    The origin height is only a last resort for a fully missed scan. The real
    termination manager truncates scans with an invalid center/all rays, so
    missing terrain cannot keep an episode alive indefinitely.
    """
    valid = torch.isfinite(hits).all(-1)
    heights = torch.where(valid, hits[..., 2], torch.zeros_like(hits[..., 2]))
    count = valid.sum(-1, keepdim=True)
    mean = heights.sum(-1, keepdim=True) / count.clamp(min=1)
    fallback = torch.where(count > 0, mean, origins[..., 2:3])
    heights = torch.where(valid, heights, fallback)
    c, s = rotation[..., 0, 0], rotation[..., 1, 0]
    norm = (c.square() + s.square()).clamp(min=1e-8).sqrt()
    patch = torch.cat((root_pos[..., :2] - origins[..., :2],
                       (c/norm).unsqueeze(-1), (s/norm).unsqueeze(-1),
                       heights - origins[..., 2:3]), -1)
    return patch, valid


def patch_from_gym_heights(heights, root_pos, rotation, origins):
    """Encode PPO's retained-array lookup, without a ray caster.

    Gym observations enumerate x first (17x11); interpolation uses y rows
    (11x17). Heights are world z; states and patches use env-local coordinates.
    """
    heights = heights.reshape(*heights.shape[:-1],17,11).transpose(-1,-2).flatten(-2)
    valid = torch.isfinite(heights)
    c, s = rotation[...,0,0], rotation[...,1,0]
    norm = (c.square()+s.square()).clamp(min=1e-8).sqrt()
    patch = torch.cat((root_pos[...,:2]-origins[...,:2],
                       (c/norm).unsqueeze(-1),(s/norm).unsqueeze(-1),
                       heights-origins[...,2:3]),-1)
    return patch,valid
