"""Standalone MuJoCo heightfields from D5W's NumPy training terrain rules.

No Isaac Lab startup/import. Mixed and standalone stairs use box treads, while
playground stairs remain part of its heightfield.
"""
import importlib.util
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

TERRAINS = ('flat', 'mixed', 'playground', 'rough_flat', 'slope_up', 'slope_down', 'wave',
            'stairs_up', 'stairs_down', 'discrete')
KINDS = {'rough_flat': 0, 'slope_up': 1, 'slope_down': 1, 'wave': 2,
         'stairs_down': 3, 'stairs_up': 4, 'discrete': 5}
RESOLUTION = .05
VERTICAL_SCALE = .005


MIXED_EXTRA_STAIRS_CM = (12, 16, 20)

def height_grid(kind, difficulty, seed, *, map_tiles=5, stair_heights_cm=(5,10,12,15)):
    """Use shared NumPy generation code, not the PPO/WM environment packages."""
    if kind not in TERRAINS or kind == 'flat':
        raise ValueError('Expected a non-flat terrain type')
    if not np.isfinite(difficulty) or not 0 <= difficulty <= 1:
        raise ValueError('Terrain difficulty must be between 0 and 1')
    repo = Path(__file__).resolve().parents[3]
    source = repo / 'source/basic_loco_lib/basic_loco_lib/envs/basic/simulation/terrain/gym_grid.py'
    spec = importlib.util.spec_from_file_location('_d5w_numpy_terrain', source)
    rules = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rules)
    # The training generator uses legacy NumPy RNG; do not perturb policy RNG.
    saved_rng = np.random.get_state()
    np.random.seed(seed)
    try:
        def tile(name):
            h = rules.tile(KINDS[name], difficulty, horizontal_scale=RESOLUTION,
                           vertical_scale=VERTICAL_SCALE)
            return -h if name == 'slope_down' else h
        if kind == 'playground':
            count,steps=playground_options(map_tiles,stair_heights_cm)
            middle=count//2
            layout=[];blocks=[]
            others=('rough_flat','slope_up','slope_down','wave','discrete')
            for i in range(count):
                names=[];row=[]
                for j in range(count):
                    x,y=i-middle,j-middle
                    if x==0 and y==0:
                        name='flat';h=np.zeros((160,160),dtype=np.int16)
                    elif x==0 or y==0:
                        distance=abs(x) if x else abs(y)
                        index=min(distance-1,1)+(0 if x else 2)
                        cm=steps[index]
                        family='stairs_up' if (x or y)>0 else 'stairs_down'
                        # Quantize before int() to avoid12cm becoming11.5cm.
                        level=(cm/100.-.05)/.2+1.e-9
                        h=rules.tile(KINDS[family],level,horizontal_scale=RESOLUTION,vertical_scale=VERTICAL_SCALE)
                        name=f'{family}_{cm:g}cm'
                    else:
                        name=others[(i*count+j)%len(others)];h=tile(name)
                    names.append(name);row.append(h)
                layout.append(tuple(names));blocks.append(np.concatenate(row,axis=1))
            layout=tuple(layout);h=np.concatenate(blocks,axis=0)
        elif kind == 'mixed':
            layout = (('rough_flat', 'slope_up', 'wave'),
                      ('stairs_down', 'rough_flat', 'stairs_up'),
                      ('slope_down', 'discrete', 'wave'))
            # Generate the original tiles first to preserve their seeded geometry.
            rows = [[tile(name) for name in row] for row in layout]
            for row, cm in zip(rows, MIXED_EXTRA_STAIRS_CM):
                level = (cm / 100 - .05) / .2 + 1.e-9
                row.append(rules.tile(KINDS['stairs_up'], level,
                                      horizontal_scale=RESOLUTION, vertical_scale=VERTICAL_SCALE))
            # Flatten the centre of the original 3x3 course after consuming the
            # same random draws, so the surrounding tiles keep their geometry.
            rows[1][1].fill(0)
            layout = (layout[0], (layout[1][0], 'flat', layout[1][2]), layout[2])
            h = np.concatenate([np.concatenate(row, axis=1) for row in rows], axis=0)
            layout = tuple(row + (f'stairs_up_{cm}cm',)
                           for row, cm in zip(layout, MIXED_EXTRA_STAIRS_CM))
        else:
            layout = ((kind,),)
            h = tile(kind)
    finally:
        np.random.set_state(saved_rng)
    return h.astype(np.float64) * VERTICAL_SCALE, layout


def playground_options(map_tiles, stair_heights_cm):
    if isinstance(map_tiles,bool) or not isinstance(map_tiles,(int,np.integer)) or map_tiles<5 or map_tiles>9 or map_tiles%2!=1:
        raise ValueError('playground --map-tiles must be an odd integer5,7 or9')
    steps=tuple(float(x) for x in stair_heights_cm)
    if len(steps)!=4 or any(not np.isfinite(x) or x<5 or x>25 or abs(x*2-round(x*2))>1.e-6 for x in steps):
        raise ValueError('--stair-heights-cm needs4 heights in[5,25]cm, in0.5cm increments')
    return int(map_tiles),steps


def _stair_treads(samples, x0, x1, y0, y1, start_x, start_y):
    """Yield disjoint rectangular treads for the generator's concentric stairs."""
    profile = samples[:, samples.shape[1] // 2]
    left, right = x0, x1
    bottom, top = y0, y1
    for inset in np.flatnonzero(np.diff(profile[:(len(profile) + 1) // 2])) + 1:
        inner_left = start_x + inset - .5
        inner_right = start_x + samples.shape[0] - inset - .5
        inner_bottom = start_y + inset - .5
        inner_top = start_y + samples.shape[1] - inset - .5
        height = float(profile[inset - 1])
        yield left, inner_left, bottom, top, height
        yield inner_right, right, bottom, top, height
        yield inner_left, inner_right, bottom, inner_bottom, height
        yield inner_left, inner_right, inner_top, top, height
        left, right, bottom, top = inner_left, inner_right, inner_bottom, inner_top
    yield left, right, bottom, top, float(profile[len(profile) // 2])



def build_rough_model(scene, kind='mixed', difficulty=.3, seed=42, *, map_tiles=5, stair_heights_cm=(5,10,12,15)):
    """Return a MuJoCo model and sampled heights in x-major order."""
    scene = Path(scene).resolve()
    tree = ET.parse(scene)
    root = tree.getroot()
    compiler = root.find('compiler')
    for name in ('meshdir', 'texturedir'):
        if compiler is not None and compiler.get(name):
            compiler.set(name, str((scene.parent / compiler.get(name)).resolve()))
    asset = root.find('asset')
    if asset is None:
        asset = ET.SubElement(root, 'asset')
    world = root.find('worldbody')
    for geom in list(world.findall('geom')):
        if geom.get('type') == 'plane':
            world.remove(geom)
    heights, layout = (height_grid(kind,difficulty,seed,map_tiles=map_tiles,stair_heights_cm=stair_heights_cm)
                       if kind=='playground' else height_grid(kind,difficulty,seed))
    nx, ny = heights.shape
    low = float(heights.min())
    span = max(float(np.ptp(heights)), VERTICAL_SCALE)
    sx, sy = (nx - 1) * RESOLUTION / 2, (ny - 1) * RESOLUTION / 2
    contact = dict(friction='1 0.005 0.0001', condim='3',
                   rgba='0.42 0.46 0.38 1', group='0')
    def add_box(name, x0, x1, y0, y1, height):
        base = low - .2
        ET.SubElement(world, 'geom', name=name, type='box',
                      pos=f'{(x0 + x1) * RESOLUTION / 2 - sx} {(y0 + y1) * RESOLUTION / 2 - sy} {(base + height) / 2}',
                      size=f'{(x1 - x0) * RESOLUTION / 2} {(y1 - y0) * RESOLUTION / 2} {(height - base) / 2}',
                      **contact)

    regions = {}
    if kind == 'mixed' or kind.startswith('stairs_'):
        tile_nx, tile_ny = nx // len(layout), ny // len(layout[0])
        x_edges = [*range(0, nx, tile_nx), nx - 1]
        y_edges = [*range(0, ny, tile_ny), ny - 1]
        if kind == 'mixed':
            # Keep the existing central platform bounds and share each edge
            # with the adjoining collision region.
            x_edges[2] -= 1
            y_edges[2] -= 1
        for i, row in enumerate(layout):
            for j, name in enumerate(row):
                bounds = x_edges[i], x_edges[i + 1], y_edges[j], y_edges[j + 1]
                geom_name = f'wm_terrain_{i}_{j}'
                if name == 'flat':
                    add_box('wm_central_flat', *bounds, 0.)
                elif name.startswith('stairs_'):
                    start_x, start_y = i * tile_nx, j * tile_ny
                    samples = heights[start_x:start_x + tile_nx, start_y:start_y + tile_ny]
                    # Stair rises sit halfway between the original sample
                    # centres. Tile bounds can differ from the sample origin.
                    x0, x1, y0, y1 = bounds
                    for n, tread in enumerate(_stair_treads(
                            samples, x0, x1, y0, y1, start_x, start_y)):
                        add_box(f'{geom_name}_tread_{n}', *tread)
                else:
                    regions[geom_name] = bounds
    else:
        regions['wm_terrain'] = (0, nx - 1, 0, ny - 1)
    for name, (x0, x1, y0, y1) in regions.items():
        half_x, half_y = (x1 - x0) * RESOLUTION / 2, (y1 - y0) * RESOLUTION / 2
        cx, cy = x0 * RESOLUTION - sx + half_x, y0 * RESOLUTION - sy + half_y
        ET.SubElement(asset, 'hfield', name=name, nrow=str(y1 - y0 + 1), ncol=str(x1 - x0 + 1),
                      size=f'{half_x} {half_y} {span} 0.2')
        ET.SubElement(world, 'geom', name=name, type='hfield', hfield=name,
                      pos=f'{cx} {cy} {low}', **contact)
    # A lower catch plane prevents a numerical free fall outside the finite map.
    ET.SubElement(world, 'geom', name='outside_floor', type='plane',
                  pos=f'0 0 {low - .25}', size='0 0 0.1', rgba='0.2 0.2 0.2 1')
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    for name, (x0, x1, y0, y1) in regions.items():
        field = model.hfield(name)
        samples = heights[x0:x1 + 1, y0:y1 + 1]
        adr = int(model.hfield_adr[field.id])
        # MuJoCo stores rows along y, columns along x.
        model.hfield_data[adr:adr + samples.size] = ((samples.T - low) / span).ravel()
    metadata = dict(type=kind, difficulty=difficulty, seed=seed,
                    horizontal_scale=RESOLUTION, vertical_scale=VERTICAL_SCALE,
                    extent=[-sx, sx, -sy, sy], layout=layout,
                    height_range=[low, float(heights.max())])
    if kind == 'mixed':
        metadata.update(extra_stair_heights_cm=MIXED_EXTRA_STAIRS_CM,
                        default_spawn_y_offset=-4.)
    if kind=='playground':
        count,steps=playground_options(map_tiles,stair_heights_cm)
        metadata.update(map_tiles=count,stair_heights_cm=steps,tile_size_m=8.,
            tile_centres=[dict(x=(i-count//2)*8.,y=(j-count//2)*8.,terrain=layout[i][j])
                          for i in range(count) for j in range(count)])
    return model, heights, metadata


def height_at(heights, x, y):
    """Bilinear height for reset/spawn, using the same centered grid."""
    nx, ny = heights.shape
    uv = np.array([x, y]) / RESOLUTION + (np.array([nx, ny]) - 1) / 2
    uv = np.clip(uv, 0, np.array([nx, ny]) - 1)
    lo = np.floor(uv).astype(int)
    hi = np.minimum(lo + 1, np.array([nx, ny]) - 1)
    t = uv - lo
    return float((1-t[0])*(1-t[1])*heights[lo[0], lo[1]] +
                 t[0]*(1-t[1])*heights[hi[0], lo[1]] +
                 (1-t[0])*t[1]*heights[lo[0], hi[1]] +
                 t[0]*t[1]*heights[hi[0], hi[1]])
