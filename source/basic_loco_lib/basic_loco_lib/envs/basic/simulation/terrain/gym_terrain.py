"""Import a Gym-style global heightfield and retain its GPU lookup table."""
import numpy as np
import torch
import trimesh
import isaaclab.sim as sim_utils
from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporter
from isaaclab.terrains.height_field.utils import convert_height_field_to_mesh
from isaaclab.utils import configclass
from basic_loco_lib.robots.d5w.collision import apply_gym_contact_offsets

from .gym_grid import build_grid


@configclass
class D5wGymTerrainGeneratorCfg(TerrainGeneratorCfg):
    # PhysX keeps its existing mesh. This switch controls only the D5W Newton importer.
    # affine_mesh is opt-in until its contact behavior and throughput are measured.
    newton_collision: str = "planar_mesh"


def _use_merged_mesh(cfg):
    mode = getattr(cfg, "newton_collision", "heightfield")
    if mode not in ("planar_mesh", "affine_mesh", "heightfield"):
        raise ValueError(f"Unknown D5W Newton terrain collision mode: {mode}")
    manager = sim_utils.SimulationContext.instance().physics_manager
    return mode != "heightfield" and "newton" in manager.__name__.lower()


class D5wGymTerrainGenerator:
    def __init__(self, cfg, device="cpu"):
        self.cfg = cfg
        heights, origins = build_grid(cfg.num_rows, cfg.num_cols, cfg.size, cfg.border_width,
                                      cfg.horizontal_scale, cfg.vertical_scale)
        # Keep a two-cell zero rim for the exact edge transitions, but triangulate
        # the remaining planar border with eight faces. Subdividing the full 25 m
        # border at 5 cm exceeds PhysX's BV4 mesh-cooking capacity.
        border = int(cfg.border_width / cfg.horizontal_scale)
        if border < 1:
            raise ValueError("Gym terrain requires at least one cell of border")
        # The extra zero cell prevents slope correction moving the outer rim.
        trim = max(border - 2, 0)
        end_x, end_y = heights.shape[0] - trim, heights.shape[1] - trim
        core = heights[trim:end_x, trim:end_y]
        vertices, faces = convert_height_field_to_mesh(core, cfg.horizontal_scale,
                                                       cfg.vertical_scale, cfg.slope_threshold)
        if _use_merged_mesh(cfg):
            from .planar_mesh import merge_affine_cells, merge_level_cells

            if cfg.newton_collision == "affine_mesh":
                faces, counts = merge_affine_cells(
                    vertices, faces, core.shape, cfg.horizontal_scale, cfg.vertical_scale
                )
            else:
                faces, counts = merge_level_cells(vertices, faces, core.shape, cfg.horizontal_scale)
            print(f"[D5W] {cfg.newton_collision} face merge: {counts}", flush=True)
        vertices[:, :2] += trim * cfg.horizontal_scale
        meshes = [trimesh.Trimesh(vertices=vertices, faces=faces, process=False)]
        x0 = y0 = trim * cfg.horizontal_scale
        x1, y1 = (end_x - 1) * cfg.horizontal_scale, (end_y - 1) * cfg.horizontal_scale
        xmax, ymax = (heights.shape[0] - 1) * cfg.horizontal_scale, (heights.shape[1] - 1) * cfg.horizontal_scale
        for left, right, bottom, top in ((0., x0, 0., ymax), (x1, xmax, 0., ymax),
                                         (x0, x1, 0., y0), (x0, x1, y1, ymax)):
            if right > left and top > bottom:
                meshes.append(trimesh.Trimesh(vertices=[[left, bottom, 0.], [right, bottom, 0.],
                                                        [right, top, 0.], [left, top, 0.]],
                                              faces=[[0, 1, 2], [0, 2, 3]], process=False))
        mesh = trimesh.util.concatenate(meshes)
        # Translate Gym's positive-coordinate grid into Isaac Lab's centered grid.
        offset = np.array([cfg.num_rows * cfg.size[0] / 2,
                           cfg.num_cols * cfg.size[1] / 2, 0.0])
        mesh.apply_translation(np.r_[-offset[:2] - cfg.border_width, 0.])
        self.terrain_mesh = mesh
        self.terrain_mesh.metadata["d5w_heights"] = heights
        self.terrain_origins = origins - offset
        self.flat_patches = {}


class D5wGymTerrainImporter(TerrainImporter):
    def _is_heightfield_collider_requested(self, cfg):
        if _use_merged_mesh(cfg):
            return False
        return super()._is_heightfield_collider_requested(cfg)

    def import_mesh(self, name, mesh):
        heights = mesh.metadata.pop("d5w_heights", None)
        if heights is not None:
            self.gym_height_samples = torch.as_tensor(heights.astype(np.float32), device=self.device)
            cfg = self.cfg.terrain_generator
            self.gym_grid_min = (-cfg.num_rows * cfg.size[0] / 2 - cfg.border_width,
                                 -cfg.num_cols * cfg.size[1] / 2 - cfg.border_width)
        result = super().import_mesh(name, mesh)
        if heights is not None:
            manager = sim_utils.SimulationContext.instance().physics_manager
            # Author both sides of contact explicitly: PhysX contact/rest offsets
            # and Newton gap/margin, including the Warp frontend's Newton model.
            apply_gym_contact_offsets(f"{self.cfg.prim_path}/{name}/.*", manager)
        return result
