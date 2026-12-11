"""D5W NumPy reward formulas, matching velocity/mdp/d5w.py.

Physics and terrain representation still differ between simulators. This module
reconstructs the score, not the training domain randomization or curriculum.
"""
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import yaml

TASK_TERMS = ('tracking_lin_vel', 'tracking_ang_vel')
WEIGHTS = dict(tracking_lin_vel=1.5, tracking_ang_vel=.75, lin_vel_z=-2.,
               ang_vel_xy=-.05, base_height=-1., roll=-.2,
               gait_contact_slip=-.2, gait_swing_force=-.2,
               dof_leg_vel=-1e-4, dof_wheel_vel=-1e-4,
               dof_leg_acc=-2.5e-7, dof_wheel_acc=-2.5e-7,
               leg_torques=-1e-5, wheel_torques=-5e-4,
               leg_power=-2e-4, wheel_power=-1e-3,
               leg_action_rate=-.04, wheel_action_rate=-.2, collision=-1.,
               cbf_lower_limits=-.05, cbf_upper_limits=-.05, heading_hip_pos=0.)
FUNCTIONS = dict(tracking_lin_vel='tracking_lin_vel', tracking_ang_vel='tracking_ang_vel',
                 lin_vel_z='lin_vel_z_l2', ang_vel_xy='ang_vel_xy_l2', base_height='base_height',
                 roll='roll', orientation='flat_orientation_l2', gait_contact_slip='gait_contact_slip',
                 gait_swing_force='gait_swing_force', dof_leg_vel='joint_vel_l2',
                 dof_wheel_vel='joint_vel_l2', dof_leg_acc='joint_acceleration',
                 dof_wheel_acc='joint_acceleration', leg_torques='commanded_torque',
                 wheel_torques='commanded_torque', leg_power='positive_power', wheel_power='positive_power',
                 leg_action_rate='action_change', wheel_action_rate='action_change', collision='gym_collision',
                 cbf_lower_limits='cbf_limits', cbf_upper_limits='cbf_limits', heading_hip_pos='heading_hip_pos', stand_still='stand_still', foot_right_below_thigh='foot_right_below_thigh', stumble='stumble', tiptoe_L2='tiptoe_L2', wheel_brake='wheel_brake', run_still='run_still', leg_target_limit='leg_target_limit')


def reward_settings(profile, env_path=None, *, target_height=.482, leg_action_rate_linear_tail=False):
    weights = WEIGHTS.copy()
    if profile == 'flat':
        weights.update(lin_vel_z=-1., orientation=-2., base_height=-5.,
                       leg_torques=-2e-5, wheel_torques=-1e-3, foot_right_below_thigh=-.3)
    result = dict(weights=weights, target_height=target_height, collision_threshold=.1,
                  soft_limit_factor=.9, cdf_sigma=.05, only_positive_rewards=True,
                  source='current nominal '+profile+' defaults')
    if env_path is not None:
        env_path = Path(env_path)
        # BaseLoader reads Python-tagged Isaac Lab YAML as data, never imports it.
        cfg = yaml.load(env_path.read_text(), Loader=yaml.BaseLoader)
        weights = {}
        for name, term in cfg['rewards'].items():
            if not isinstance(term, dict):
                continue
            weight = float(term['weight'])
            if name not in FUNCTIONS:
                if weight:
                    raise ValueError(f'Unsupported active reward {name}; refusing partial total')
                continue
            if term['func'].split(':')[-1] != FUNCTIONS[name]:
                raise ValueError(f'Unexpected reward implementation for {name}: {term["func"]}')
            weights[name] = weight
        result.update(weights=weights, source=str(env_path.resolve()))
        result['only_positive_rewards'] = str(cfg['only_positive_rewards']).lower() == 'true'
        result['soft_limit_factor'] = float(cfg['scene']['robot']['soft_joint_pos_limit_factor'])
        command = cfg['commands']['base_velocity']
        result['cdf_sigma'] = float(command['cdf_sigma'])
        if cfg['rewards'].get('base_height') not in (None, 'null'):
            result['target_height'] = float(cfg['rewards']['base_height']['params']['target_height'])
        result['collision_threshold'] = float(cfg['rewards']['collision']['params']['threshold'])
        # These reward reductions assume the standard named D5W joint/body sets.
        expected = {'collision': ['base_link', '.*_thigh_link', '.*_calf_link']}
        for name, bodies in expected.items():
            actual = cfg['rewards'][name]['params']['sensor_cfg']['body_names']
            if actual != bodies:
                raise ValueError(f'Unsupported {name} body selection: {actual}')
        for name, start, end in [('leg_action_rate', 0, 12), ('wheel_action_rate', 12, 16)]:
            params = cfg['rewards'][name]['params']
            if (int(params['start']), int(params['end'])) != (start, end):
                raise ValueError(f'Unsupported action slice: {name}')
        legs = [f'{leg}_{joint}_joint' for leg in ('FL','FR','RL','RR') for joint in ('hip','thigh','calf')]
        wheels = [f'{leg}_foot_joint' for leg in ('FL','FR','RL','RR')]
        feet = [f'{leg}_foot_link' for leg in ('FL','FR','RL','RR')]
        for name in weights:
            if not weights[name]:
                continue
            params = cfg['rewards'][name].get('params', {})
            if name in ('gait_contact_slip','gait_swing_force'):
                entity = params['asset_cfg' if name=='gait_contact_slip' else 'sensor_cfg']
                if entity['body_names'] != feet:
                    raise ValueError(f'Unsupported foot selection: {name}')
            elif name in ('stand_still','run_still','foot_right_below_thigh','stumble','tiptoe_L2','wheel_brake'):
                # Accept both historical full entities and the minimal per-term configuration.
                entity = params.get('asset_cfg', {})
                if name in ('stand_still','run_still'):
                    if entity.get('joint_names') not in (legs, legs+wheels):
                        raise ValueError(f'Unsupported leg selection: {name}')
                elif name == 'wheel_brake':
                    if entity.get('joint_names') not in (wheels, legs+wheels):
                        raise ValueError(f'Unsupported wheel selection: {name}')
                elif name == 'foot_right_below_thigh':
                    if entity.get('body_names') != feet+[f'{leg}_thigh_link' for leg in ('FL','FR','RL','RR')]:
                        raise ValueError(f'Unsupported posture body selection: {name}')
                else:
                    sensor = params.get('sensor_cfg', {})
                    if sensor.get('name') != 'contact_forces' or sensor.get('body_names') != feet:
                        raise ValueError(f'Unsupported posture contact selection: {name}')
            elif name.startswith(('dof_leg_', 'leg_')) and name != 'leg_action_rate':
                if params['asset_cfg']['joint_names'] != legs:
                    raise ValueError(f'Unsupported leg selection: {name}')
            elif name.startswith(('dof_wheel_', 'wheel_')) and name != 'wheel_action_rate':
                if params['asset_cfg']['joint_names'] != wheels:
                    raise ValueError(f'Unsupported wheel selection: {name}')
            elif name.startswith('cbf_'):
                if params['asset_cfg']['joint_names'] != legs+wheels:
                    raise ValueError(f'Unsupported limit selection: {name}')
        if float(command['phi_contact']) != .5:
            raise ValueError('This deployment requires phi_contact=0.5')
        leg_action_rate_linear_tail = str(
            cfg['rewards']['leg_action_rate']['params'].get('linear_tail', 'false')
        ).lower() == 'true'
    if leg_action_rate_linear_tail:
        result['leg_action_rate_linear_tail'] = True
    factor = result['soft_limit_factor']
    if not 0 < factor <= 1 or result['cdf_sigma'] <= 0:
        raise ValueError('Invalid reward soft limits or gait sigma')
    result['signature'] = hashlib.sha256(json.dumps({k:v for k,v in result.items() if k != 'source'}, sort_keys=True).encode()).hexdigest()
    return result


def contact_forces(model, data):
    """Instantaneous net force on each body in world coordinates (not history max)."""
    forces = np.zeros((model.nbody, 3))
    for i in range(data.ncon):
        contact = data.contact[i]
        force = np.zeros(6)
        mujoco.mj_contactForce(model, data, i, force)
        world = contact.frame.reshape(3, 3).T @ force[:3]
        b1, b2 = model.geom_bodyid[[contact.geom1, contact.geom2]]
        forces[b1] -= world
        forces[b2] += world
    return forces


def contact_probability(gait, sigma):
    phase = np.array([gait.phase, (gait.phase + gait.offset) % 1.])
    phi = gait.cfg['phi_contact']
    phase = np.where(phase <= phi, .5*phase/phi, .5+.5*(phase-phi)/(1-phi))
    feet = phase[[0, 1, 1, 0]]
    def cdf(values):
        return .5*(1+np.array([math.erf(float(x)/(sigma*math.sqrt(2))) for x in values]))
    return cdf(feet)*(1-cdf(feet-.5)) + cdf(feet-1)*(1-cdf(feet-1.5))


class RewardEvaluator:
    def __init__(self, model, base, joints, default, settings, heights=None, custom_xml=False):
        self.model, self.base, self.joints = model, base, joints
        self.default, self.settings, self.heights = default, settings, heights
        self.qids, self.vids = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
        self.feet = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'{leg}_foot_link')
                              for leg in ('FL','FR','RL','RR')])
        if (self.feet < 0).any():
            raise ValueError('Missing D5W foot bodies')
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or '' for i in range(model.nbody)]
        self.penalized = np.array([n=='base_link' or n.endswith(('_thigh_link','_calf_link')) for n in names])
        bounds = model.jnt_range[joints].copy()
        # MuJoCo continuous wheels have no finite position bounds.
        bounds[~model.jnt_limited[joints].astype(bool)] = [-np.inf, np.inf]
        limited = np.isfinite(bounds).all(axis=1)
        middle = bounds[limited].mean(axis=1)
        half = (bounds[limited,1]-bounds[limited,0])*.5*settings['soft_limit_factor']
        bounds[limited] = np.stack((middle-half, middle+half), axis=1)
        self.bounds = bounds
        x,y = np.meshgrid(np.arange(-8,9)/10., np.arange(-5,6)/10., indexing='ij')
        self.points = np.stack((x.ravel(),y.ravel()),axis=1)
        self.custom_xml = custom_xml
        self.thighs=np.array([mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,f"{leg}_thigh_link") for leg in ("FL","FR","RL","RR")])
        self.previous_foot_vz=np.zeros(4)
        self.previous_time=None
        self.local_height_range=0.

    def mean_ground(self, data, yaw):
        c,s = np.cos(yaw),np.sin(yaw)
        xy = self.points @ np.array([[c,s],[-s,c]]) + data.xpos[self.base,:2]
        if self.heights is not None:
            # Training gym_grid integer lookup, rather than bilinear spawn height.
            from d5w_rough_terrain import RESOLUTION
            minimum = -(np.array(self.heights.shape)-1)*RESOLUTION/2
            ij = np.trunc((xy-minimum)/RESOLUTION).astype(int)
            ij = np.clip(ij,0,np.array(self.heights.shape)-1)
            local=self.heights[ij[:,0],ij[:,1]]
            self.local_height_range=float(np.ptp(local))
            return float(local.mean())
        if not self.custom_xml:
            self.local_height_range=0.
            return 0.
        heights=[]
        for x,y in xy:
            geom=np.array([-1],dtype=np.int32)
            # Only static world geometry, excluding robot bodies.
            distance=mujoco.mj_ray(self.model,data,np.array([x,y,100.]),np.array([0.,0.,-1.]),None,1,-1,geom)
            heights.append(100.-distance if distance>=0 else 0.)
        self.local_height_range=float(np.ptp(heights))
        return float(np.mean(heights))

    def evaluate(self, data, velocity, command, gravity, action_delta, previous_velocity,
                 computed_torque, probability, forces, dt, *, leg_target=None):
        if self.previous_time is not None and data.time<self.previous_time:
            self.previous_foot_vz.fill(0.)
        self.previous_time=float(data.time)
        q,v = data.qpos[self.qids],data.qvel[self.vids]
        error = np.array([velocity[3],velocity[4],velocity[2]])-command
        matrix=data.xmat[self.base].reshape(3,3)
        yaw=np.arctan2(matrix[1,0],matrix[0,0])
        sideways=[]
        current_foot_vz=[]
        for body in self.feet:
            world=np.zeros(6)
            mujoco.mj_objectVelocity(self.model,data,mujoco.mjtObj.mjOBJ_BODY,int(body),world,0)
            sideways.append(-np.sin(yaw)*world[3]+np.cos(yaw)*world[4])
            current_foot_vz.append(world[5])
        acc=(v-previous_velocity)/dt
        power=np.maximum(v*computed_torque,0.)
        height=data.xpos[self.base,2]-self.mean_ground(data,yaw)
        raw=dict(tracking_lin_vel=np.exp(-np.square(error[:2]).sum()/.25),
                 tracking_ang_vel=np.exp(-error[2]**2/.25), lin_vel_z=velocity[5]**2,
                 ang_vel_xy=np.square(velocity[:2]).sum(), roll=abs(gravity[1]),
                 orientation=np.square(gravity[:2]).sum(),base_height=abs(height-self.settings['target_height']),
                 gait_contact_slip=np.sum(probability*(1-np.exp(-np.square(sideways)/.8**2))),
                 gait_swing_force=np.sum((1-probability)*(1-np.exp(-np.square(forces[self.feet]).sum(axis=1)/20.**2))),
                 dof_leg_vel=np.square(v[:12]).sum(),dof_wheel_vel=np.square(v[12:]).sum(),
                 dof_leg_acc=np.square(acc[:12]).sum(),dof_wheel_acc=np.square(acc[12:]).sum(),
                 leg_torques=np.square(computed_torque[:12]).sum(),wheel_torques=np.square(computed_torque[12:]).sum(),
                 leg_power=power[:12].sum(),wheel_power=power[12:].sum(),
                 leg_action_rate=np.minimum(np.square(action_delta[:12]),4).sum() + (
                     4.0 * np.maximum(np.abs(action_delta[:12]) - 2.0, 0.0).sum()
                     if self.settings.get('leg_action_rate_linear_tail', False) else 0.0),
                 wheel_action_rate=np.minimum(np.square(action_delta[12:]),4).sum(),
                 collision=np.count_nonzero(np.linalg.norm(forces[self.penalized],axis=1)>self.settings['collision_threshold']),
                 cbf_lower_limits=np.maximum(-(v+30.*(q-self.bounds[:,0])),0).sum(),
                 cbf_upper_limits=np.maximum(v-30.*(self.bounds[:,1]-q),0).sum(),
                 heading_hip_pos=np.abs((q-self.default)[[0,3,6,9]]).sum()*max(1-abs(command[1])*2.5,0)*max(1-abs(command[2])*1.5,0))
        flat=self.local_height_range<.03
        foot_forces=forces[self.feet]
        raw["run_still"] = np.abs(q[:12]-self.default[:12]).sum()*float(np.any(np.abs(command)>=.1))
        raw.update(stand_still=np.abs(q[:12]-self.default[:12]).sum()*float(flat and np.dot(command[:2],command[:2])<.1**2),
            foot_right_below_thigh=np.abs(data.xpos[self.feet,:2]-data.xpos[self.thighs,:2]).sum()*float(flat and abs(command[1])<.1 and abs(command[2])<.1),
            stumble=float(np.any(np.linalg.norm(foot_forces[:,:2],axis=-1)>5*np.abs(foot_forces[:,2]))),
            tiptoe_L2=np.sum(np.minimum(self.previous_foot_vz,0)**2*(np.sum(foot_forces**2,axis=-1)>1.)),
            wheel_brake=np.abs(v[12:]).sum()*float(abs(command[0])<.1))
        self.previous_foot_vz=np.asarray(current_foot_vz)
        if "leg_target_limit" in self.settings["weights"]:
            bounds = self.model.jnt_range[self.joints[:12]]
            margin = (bounds[:, 1] - bounds[:, 0]) * 0.025
            raw["leg_target_limit"] = float(
                (np.maximum(bounds[:, 0] + margin - leg_target, 0)**2
                 + np.maximum(leg_target - (bounds[:, 1] - margin), 0)**2).sum())
        weighted={name:float(raw[name]*weight) for name,weight in self.settings['weights'].items()}
        return weighted, error, float(height)
