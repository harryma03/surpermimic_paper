"""Gym's 20-sided cylinder collision geometry for D5W on PhysX.

Author only the spawned prototype, before cloning. The source URDF/USD and
the native cylinders used by Newton remain intact.
"""
import numpy as np

import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationContext
from isaaclab.sim.spawners.from_files.from_files import spawn_from_urdf
from isaaclab.sim.utils import clone


GYM_CYLINDER_SLICES = 20
GYM_CONTACT_OFFSET = 0.01
GYM_REST_OFFSET = 0.0


def apply_gym_contact_offsets(prim_path, manager):
    """Author Gym's contact distances on colliders using the active backend's schema."""
    backend = manager.__name__.lower()
    if "physx" in backend:
        from isaaclab_physx.sim.schemas import PhysxCollisionCfg

        fragment = PhysxCollisionCfg(contact_offset=GYM_CONTACT_OFFSET, rest_offset=GYM_REST_OFFSET)
    elif "newton" in backend:
        from isaaclab_newton.sim.schemas import NewtonCollisionCfg

        fragment = NewtonCollisionCfg(
            contact_gap=GYM_CONTACT_OFFSET - GYM_REST_OFFSET, contact_margin=GYM_REST_OFFSET,
        )
    else:
        raise ValueError(f"Unsupported D5W contact backend: {manager.__name__}")
    if not sim_utils.apply_collision_properties(prim_path, [fragment]):
        raise RuntimeError(f"Could not set Gym contact distances on {prim_path}")


def convert_cylinder_colliders(root):
    """Replace collision cylinders by inscribed convex meshes, preserving transforms."""
    from pxr import Usd, UsdGeom, UsdPhysics, Vt

    converted = 0
    for prim in list(Usd.PrimRange(root)):
        if not prim.IsA(UsdGeom.Cylinder) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            continue
        cylinder = UsdGeom.Cylinder(prim)
        if cylinder.GetAxisAttr().Get() != "Z":
            raise ValueError(f"D5W cylinder must use local Z axis: {prim.GetPath()}")
        radius = float(cylinder.GetRadiusAttr().Get())
        height = float(cylinder.GetHeightAttr().Get())
        n = GYM_CYLINDER_SLICES
        angles = np.arange(n) * (2.0 * np.pi / n)
        ring = np.stack((radius * np.cos(angles), radius * np.sin(angles)), axis=-1)
        points = np.vstack((np.column_stack((ring, np.full(n, -height / 2))),
                            np.column_stack((ring, np.full(n, height / 2))))).astype(np.float32)
        faces = [list(reversed(range(n))), list(range(n, 2 * n))]
        faces += [[i, (i + 1) % n, (i + 1) % n + n, i + n] for i in range(n)]

        # Keep authored collision properties, material bindings, local transform,
        # extent, and link mass/inertia. Only the collider representation changes.
        prim.SetTypeName("Mesh")
        mesh = UsdGeom.Mesh(prim)
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
        mesh.CreateFaceVertexCountsAttr([len(face) for face in faces])
        mesh.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
        mesh.CreateSubdivisionSchemeAttr("none")
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
        converted += 1
    return converted


@clone
def spawn_d5w_with_gym_collisions(prim_path, cfg, translation=None, orientation=None, **kwargs):
    # The outer clone decorator must copy the converted prototype, rather than
    # converting only env_0 after the standard spawner has already cloned it.
    root = spawn_from_urdf.__wrapped__(prim_path, cfg, translation, orientation, **kwargs)
    manager = SimulationContext.instance().physics_manager
    if "physx" in manager.__name__.lower():
        convert_cylinder_colliders(root)
    apply_gym_contact_offsets(f"{root.GetPath()}/.*", manager)
    return root
