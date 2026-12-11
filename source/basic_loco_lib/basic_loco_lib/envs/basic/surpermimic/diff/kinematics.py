"""Differentiable D5W geometry, read from the existing robot URDF (terrain-independent poses and support extents)."""
from basic_loco_lib.algo.surpermimic.constants import constant_like
import hashlib
import math
import xml.etree.ElementTree as ET
import torch
from functools import lru_cache
from pathlib import Path
from basic_loco_lib import ASSETS_DIR
from basic_loco_lib.algo.surpermimic.geometry import matvec, yaw_mat

URDF = ASSETS_DIR / "d5w_evt3/urdf/d5w.urdf"


def _xyz(node, name='xyz'):
    return tuple(float(x) for x in node.get(name, '0 0 0').split())


class D5wKinematics:
    def __init__(self, urdf=URDF):
        urdf = Path(urdf)
        root = ET.parse(urdf).getroot()
        joints = {j.get('name'): j for j in root.findall('joint')}
        links = {j.get('name'): j for j in root.findall('link')}
        self.asset_hash = hashlib.sha256(urdf.read_bytes()).hexdigest()
        legs = ('FL', 'FR', 'RL', 'RR')
        self.mounts = []
        self.lateral = []
        for leg in legs:
            for joint, axis in (('hip',(1.,0.,0.)),('thigh',(0.,1.,0.)),('calf',(0.,1.,0.)),('foot',(0.,1.,0.))):
                j = joints[f'{leg}_{joint}_joint']
                if _xyz(j.find('axis')) != axis or _xyz(j.find('origin'),'rpy') != (0.,0.,0.):
                    raise ValueError('D5W joint axes changed; update the analytic kinematics')
            self.mounts.append(_xyz(joints[f'{leg}_hip_joint'].find('origin')))
            self.lateral.append(_xyz(joints[f'{leg}_thigh_joint'].find('origin')))
        # All legs share lengths and collision primitives; verify before sharing constants.
        for part in ('calf','foot'):
            values = [_xyz(joints[f'{leg}_{part}_joint'].find('origin')) for leg in legs]
            if any(v != values[0] for v in values):
                raise ValueError('Asymmetric D5W leg lengths require a kinematics update')
            setattr(self, part+'_offset', values[0])
        base = links['base_link'].find('collision')
        self.base_com = _xyz(links['base_link'].find('inertial/origin'))
        self.base_center = _xyz(base.find('origin'))
        self.base_half = tuple(x/2 for x in _xyz(base.find('geometry/box'),'size'))
        # Include the perimeter and the interior so a narrow raised surface
        # can be detected even when the four corners lie on lower ground.
        self.base_bottom_points = tuple(
            (self.base_center[0] + self.base_half[0] * (i/5 - 1),
             self.base_center[1] + self.base_half[1] * (j/2 - 1),
             self.base_center[2] - self.base_half[2])
            for i in range(11) for j in range(5)
        )
        self.collisions = {}
        for part in ('thigh','calf','foot'):
            cs = [links[f'{leg}_{part}_link'].find('collision') for leg in legs]
            origins = [_xyz(c.find('origin')) for c in cs]
            rpys = [_xyz(c.find('origin'),'rpy') for c in cs]
            shapes = [tuple(c.find('geometry'))[0] for c in cs]
            shape = shapes[0]
            if any(x.tag != shape.tag or x.attrib != shape.attrib for x in shapes) or any(x != rpys[0] for x in rpys):
                raise ValueError('Asymmetric collision shapes require a kinematics update')
            r,p,y = rpys[0]
            cr,sr,cp,sp,cy,sy = math.cos(r),math.sin(r),math.cos(p),math.sin(p),math.cos(y),math.sin(y)
            # Collision-local axes are the columns of Rz(y) Ry(p) Rx(r).
            axes = ((cy*cp, sy*cp, -sp),
                    (cy*sp*sr-sy*cr, sy*sp*sr+cy*cr, cp*sr),
                    (cy*sp*cr+sy*sr, sy*sp*cr-cy*sr, cp*cr))
            if shape.tag == 'cylinder':
                dimensions = (float(shape.get('length')), float(shape.get('radius')))
            elif shape.tag == 'box':
                dimensions = tuple(x/2 for x in _xyz(shape, 'size'))
            else:
                raise ValueError(f'Unsupported collision geometry: {shape.tag}')
            self.collisions[part] = (origins, axes, shape.tag, dimensions)

    def base_clearance(self, state):
        p,R = state[:2]
        row = R[...,2,:]
        return p[...,2] + (row*constant_like(row, self.base_center)).sum(-1) - (
            row.abs()*constant_like(row, self.base_half)).sum(-1)

    @staticmethod
    def rotations(q, axis):
        c,s = q.cos(),q.sin()
        z,o = torch.zeros_like(q),torch.ones_like(q)
        if axis == 'x':
            entries=(o,z,z,z,c,-s,z,s,c)
        else:
            entries=(c,z,s,z,o,z,-s,z,c)
        return torch.stack(entries,-1).reshape(*q.shape,3,3)

    def forward(self, state, base_com=None):
        p,R,v,w,q,qd = state
        leg = q[...,:12].reshape(*q.shape[:-1],4,3)
        speed = qd[...,:12].reshape_as(leg)
        Rh = R.unsqueeze(-3) @ self.rotations(leg[...,0],'x')
        Rt = Rh @ self.rotations(leg[...,1],'y')
        Rc = Rh @ self.rotations(leg[...,1]+leg[...,2],'y')
        hip = p.unsqueeze(-2)+matvec(R.unsqueeze(-3),constant_like(q, self.mounts))
        thigh = hip+matvec(Rh,constant_like(q, self.lateral))
        knee = thigh+matvec(Rt,constant_like(q, self.calf_offset))
        wheel = knee+matvec(Rc,constant_like(q, self.foot_offset))
        gaps = []
        centers = {}
        for name,origin,rot in (('thigh',thigh,Rt),('calf',knee,Rc),('foot',wheel,Rc)):
            offsets,axes,shape,dimensions = self.collisions[name]
            center = origin+matvec(rot,constant_like(q, offsets))
            if shape == 'cylinder':
                length,radius = dimensions
                nz = matvec(rot,constant_like(q, axes[2]))[...,2].clamp(-1,1)
                extent = length/2*nz.abs()+radius*(1-nz.square()+1e-8).sqrt()
            else:
                vertical = matvec(constant_like(q, axes), rot[...,2,:])
                extent = (vertical.abs()*constant_like(q, dimensions)).sum(-1)
            centers[name] = center
            gaps.append(center[...,2]-extent)
        center = centers['foot']
        cross = lambda a,b: torch.linalg.cross(a,b,dim=-1)
        ah = R[..., :,0].unsqueeze(-2).expand_as(center)
        at = Rh[..., :,1]
        # Isaac Lab root_lin_vel_w is COM velocity, while p is the LINK origin.
        offset = self.base_com if base_com is None else base_com
        offset = offset if isinstance(offset, torch.Tensor) else constant_like(q, offset)
        com = matvec(R,offset)
        link_velocity = v-cross(w,com)
        velocity = link_velocity.unsqueeze(-2)+cross(w.unsqueeze(-2).expand_as(center),center-p.unsqueeze(-2))
        velocity = velocity+cross(ah,center-hip)*speed[...,0,None]
        velocity = velocity+cross(at,center-thigh)*speed[...,1,None]
        velocity = velocity+cross(at,center-knee)*speed[...,2,None]
        base_center = p + matvec(R, constant_like(q, self.base_center))
        return dict(collision_center=torch.cat((base_center.unsqueeze(-2), centers['thigh'], centers['calf']), -2),
                    wheel_center=center,wheel_origin=wheel,thigh_origin=thigh,wheel_velocity=velocity,wheel_clearance=gaps[2],
                    collision_clearance=torch.cat((self.base_clearance(state).unsqueeze(-1),gaps[0],gaps[1]),-1))


@lru_cache(maxsize=1)
def _wheel_kinematics():
    return D5wKinematics()


def wheel_geometry_features(state, *, kinematics=None, plane_height=0.):
    """FL/FR/RL/RR centers relative to base in yaw frame (12), plane gaps (4).

    Uses the CURRENT state, including roll/pitch, link height and true joint
    positions. Gaps use the finite cylindrical wheel support extent, including
    radius and half-width when the axle tilts. No simulator truth is consulted.
    """
    kin = _wheel_kinematics() if kinematics is None else kinematics
    geometry = kin.forward(state)
    relative = geometry['wheel_center'] - state[0].unsqueeze(-2)
    local = matvec(yaw_mat(state[1]).transpose(-1,-2).unsqueeze(-3),relative)
    return torch.cat((local.flatten(-2),geometry['wheel_clearance']-plane_height),-1)
